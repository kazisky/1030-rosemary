use std::sync::Mutex;

use ash::{Device, vk};
use static_init::dynamic;

/// Bounds for `ROSEMARY_METAL_HEAP_BLOCK_MB`, which overrides the computed
/// block size.
const MIN_BLOCK: u64 = 1 << 20;
const MAX_BLOCK: u64 = 256 << 20;

/// A heap's block is a fraction of its capacity, so a 2 GiB card does not get
/// the same 64 MiB block as a 24 GiB one. The low-memory profile halves the
/// ceiling: small blocks bound how much a single allocation can waste.
const MIN_SCALED_BLOCK: u64 = 4 << 20;
const MAX_SCALED_BLOCK: u64 = 64 << 20;
const LOW_MEMORY_BLOCK: u64 = 16 << 20;
/// Images above this size get a block of exactly their size under the
/// low-memory profile. A class block would hold one large image and leave a
/// hole too small for another request of its size, which fragmented a 2 GiB
/// card's image heap even while hundreds of MiB were free.
const LOW_MEMORY_IMAGE_BLOCK: u64 = 4 << 20;

/// Image blocks are rounded up to one of these, so a 2 MiB texture does not
/// take a 16 MiB block with a remainder no 16 MiB request can use.
const IMAGE_BLOCK_CLASSES: [u64; 4] = [1 << 20, 4 << 20, 16 << 20, 64 << 20];

/// Requests at least this large which do not fit a heap's free ranges are
/// counted as fragmentation, provided their size is available in total.
const FRAGMENTATION_REQUEST: u64 = 1 << 20;

/// Device memory kept in wholly-free dedicated blocks, for the next request of
/// the same size. A texture stream which drops and remakes same-sized assets
/// then reuses a block instead of calling `vkAllocateMemory` each time.
const SPARE_BYTES: u64 = 64 << 20;
const SPARE_BYTES_LOW: u64 = 32 << 20;

fn spare_budget() -> u64 {
    match crate::gpu::low_memory() {
        true => SPARE_BYTES_LOW,
        false => SPARE_BYTES,
    }
}

/// Whether a heap carves mixed small allocations from one default block, or
/// rounds each large request up to a block size class.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum BlockSizing {
    /// Buffers of every size from one block, whose size scales with the heap.
    Shared,
    /// Textures from blocks of the request's size class.
    Images,
    /// One block per allocation, of exactly its size, freed with it. A spilled
    /// resource is accounted byte for byte against the host fallback budget,
    /// and no spare block outlives it.
    Exact,
}

/// `ROSEMARY_METAL_HEAP_BLOCK_MB` sets the buffer heap block size in MiB, and
/// caps the image block classes. Smaller blocks reduce VRAM waste on
/// low-memory GPUs at the cost of more allocations.
#[inline(always)]
fn block_override() -> Option<u64> {
    #[dynamic]
    static SIZE: Option<u64> = std::env::var("ROSEMARY_METAL_HEAP_BLOCK_MB")
        .ok()
        .and_then(|value| value.trim().parse::<u64>().ok())
        .map(|mib| (mib << 20).clamp(MIN_BLOCK, MAX_BLOCK));

    *SIZE
}

/// The block a heap's first allocation makes when nothing overrides it.
fn scaled_block(capacity: u64, low_memory: bool) -> u64 {
    let scaled = (capacity / 64).clamp(MIN_SCALED_BLOCK, MAX_SCALED_BLOCK);
    match low_memory {
        true => scaled.min(LOW_MEMORY_BLOCK),
        false => scaled,
    }
}

fn default_block(capacity: u64) -> u64 {
    block_override().unwrap_or_else(|| scaled_block(capacity, crate::gpu::low_memory()))
}

/// `ROSEMARY_METAL_IMAGE_BLOCK_MB` sets the image block ceiling on its own,
/// without the rest of the low-memory profile. A guest with many differently
/// sized textures can fragment a large class block while a small card cannot
/// spare the waste, yet the profile's other defaults may cost frame pacing.
#[inline(always)]
fn image_block_override() -> Option<u64> {
    #[dynamic]
    static SIZE: Option<u64> = std::env::var("ROSEMARY_METAL_IMAGE_BLOCK_MB")
        .ok()
        .and_then(|value| value.trim().parse::<u64>().ok())
        .map(|mib| (mib << 20).clamp(MIN_BLOCK, MAX_BLOCK));

    *SIZE
}

/// The largest image block class a heap may use: the explicit overrides, or
/// the profile's ceiling. A request above it gets a block of exactly its size,
/// so a small card neither rounds a texture up into a block it cannot spare
/// nor leaves a large hole in a shared one.
fn image_block_ceiling(low_memory: bool) -> u64 {
    image_block_override()
        .or_else(block_override)
        .unwrap_or(match low_memory {
            true => LOW_MEMORY_IMAGE_BLOCK,
            false => MAX_SCALED_BLOCK,
        })
}

/// The smallest image block class which can hold `size` and is no larger than
/// `ceiling`, or `None` when the request needs a block of its own.
fn image_block_class(size: u64, ceiling: u64) -> Option<u64> {
    IMAGE_BLOCK_CLASSES
        .iter()
        .copied()
        .filter(|class| *class <= ceiling)
        .find(|class| *class >= size)
}

/// TEMPORARY: `ROSEMARY_METAL_NOSUBALLOC=1` gives every allocation a block of
/// its own, so a fault caused by two buffers sharing memory can be told from
/// every other kind.
#[inline(always)]
fn dedicate_everything() -> bool {
    #[dynamic]
    static ON: bool = std::env::var_os("ROSEMARY_METAL_NOSUBALLOC").is_some();

    *ON
}

/// Where one buffer lives.
#[derive(Clone, Copy)]
pub struct Allocation {
    pub memory: vk::DeviceMemory,
    pub contents: *mut u8,
    /// The block this came out of, or `None` for a block of its own.
    block: Option<usize>,
    /// Which block held that index when this was carved: a spent block's
    /// index is given to the next one, and a stale free must not reach it.
    generation: u64,
    offset: u64,
    size: u64,
    /// Whether this range has never been handed out before. A driver zeroes
    /// the memory it allocates - it must, or one process would read another's -
    /// so a caller which needs zeros need only write them over a range some
    /// earlier buffer has already used.
    pub pristine: bool,
}

// SAFETY: `contents` is a permanent mapping of device memory, which every
// thread that holds the Metal object may write through - exactly as Metal's
// own `-contents` pointer is.
unsafe impl Send for Allocation {}
unsafe impl Sync for Allocation {}

struct Block {
    memory: vk::DeviceMemory,
    contents: *mut u8,
    size: u64,
    /// Free ranges, kept sorted by offset and merged with their neighbours, so
    /// a block which fills and empties does not fragment into nothing.
    free: Vec<(u64, u64)>,
    /// One past the highest offset ever carved out. Everything above it is
    /// memory as the driver handed it over, which is zeroed.
    reached: u64,
    generation: u64,
}

// SAFETY: as for `Allocation`.
unsafe impl Send for Block {}

/// A wholly-free block kept for the next request of exactly its size, with
/// when it was freed so an idle cache can give it back.
struct Spare {
    memory: vk::DeviceMemory,
    contents: *mut u8,
    size: u64,
    freed: std::time::Instant,
}

// SAFETY: as for `Block`.
unsafe impl Send for Spare {}

#[derive(Default)]
struct State {
    blocks: Vec<Block>,
    /// Blocks a large allocation owns outright, by the index it was given.
    dedicated: Vec<usize>,
    /// Dedicated blocks which were given back and may be handed to the next
    /// allocation of the same size.
    spares: Vec<Spare>,
    generations: u64,
    /// Requests the sizing meant to carve from a shared block which did not
    /// fit a free range although the heap had the bytes, which is the
    /// signature of fragmentation rather than of a full card. A request the
    /// sizing gives a dedicated block is not counted: that block is the
    /// policy, not a failure.
    failed_large_requests: u64,
}

/// What a heap holds: block count, bytes, free bytes, the largest single free
/// range, and how often a request meant for a shared block found only
/// fragmented space.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct Usage {
    pub blocks: usize,
    pub bytes: u64,
    pub free: u64,
    pub largest_free: u64,
    pub failed_large_requests: u64,
}

/// One memory type's blocks.
pub struct Heap {
    memory_type: u32,
    /// Whether blocks are mapped. A private heap's are not: its memory type
    /// need not be host visible, and nothing on the host touches it.
    mapped: bool,
    /// The memory heap's capacity, which scales a shared heap's default block.
    capacity: u64,
    sizing: BlockSizing,
    /// The priority a block names to `VK_EXT_memory_priority`, so the driver
    /// pages this heap's memory before a more important one.
    priority: Option<f32>,
    state: Mutex<State>,
}

impl Heap {
    pub fn new(memory_type: u32, mapped: bool, capacity: u64, sizing: BlockSizing) -> Self {
        Self {
            memory_type,
            mapped,
            capacity,
            sizing,
            priority: None,
            state: Mutex::new(State::default()),
        }
    }

    /// Name the priority this heap's blocks are allocated with. `None` leaves
    /// the driver's default, which is what a device without the extension
    /// gets.
    pub fn with_priority(mut self, priority: Option<f32>) -> Self {
        self.priority = priority;
        self
    }

    /// Carve `size` bytes out, allocating another block where none has room.
    pub fn allocate(
        &self,
        device: &Device,
        size: u64,
        alignment: u64,
    ) -> Result<Allocation, String> {
        let alignment = alignment.max(1);
        let size = size.max(1).next_multiple_of(alignment);
        let mut state = self.state.lock().expect("buffer heap");
        // The block the sizing policy would give this request, or `None` for
        // one of its own. Only a request meant for a shared block can be
        // fragmented; a dedicated block is the policy, not a fallback.
        let sizing = match self.sizing {
            BlockSizing::Shared => {
                let block = default_block(self.capacity);
                (size <= block).then_some(block)
            }
            BlockSizing::Images => {
                image_block_class(size, image_block_ceiling(crate::gpu::low_memory()))
            }
            BlockSizing::Exact => None,
        };
        let dedicate = dedicate_everything();
        if !dedicate && let Some(allocation) = state.carve(size, alignment, sizing.is_some()) {
            return Ok(allocation);
        }
        let (capacity, own_block) = match dedicate {
            true => (size, true),
            false => match sizing {
                Some(class) => (class, false),
                None => (size, true),
            },
        };
        let (block, reused) = match state.take_spare(capacity) {
            Some(spare) => {
                crate::stats::add(crate::stats::Counter::HeapSpareBytes, spare.size);
                (
                    Block {
                        memory: spare.memory,
                        contents: spare.contents,
                        size: spare.size,
                        free: vec![(0, spare.size)],
                        // The whole block held an earlier resource, so a range
                        // cut from it is not memory the driver just zeroed.
                        reached: spare.size,
                        generation: 0,
                    },
                    true,
                )
            }
            None => (
                crate::stats::timed(crate::stats::Counter::BufferBlockMicros, || {
                    self.block(device, capacity)
                })?,
                false,
            ),
        };
        let index = state.place(block);
        if own_block {
            // Its own block, freed when it is: nothing else is cut from it.
            state.dedicated.push(index);
            let block = &mut state.blocks[index];
            block.free.clear();
            block.reached = capacity;
            return Ok(Allocation {
                memory: block.memory,
                contents: block.contents,
                block: Some(index),
                generation: block.generation,
                offset: 0,
                size: capacity,
                pristine: !reused,
            });
        }
        state
            .carve(size, alignment, false)
            .ok_or_else(|| "a fresh block had no room for the allocation".to_owned())
    }

    /// Give a range back. The memory stays mapped and the block stays alive.
    pub fn free(&self, device: &Device, allocation: Allocation) {
        let Some(index) = allocation.block else {
            return;
        };
        let mut state = self.state.lock().expect("buffer heap");
        if !state.owns(index, allocation.generation) {
            debug_assert!(false, "a Metal heap range was freed after its block was");
            return;
        }
        if let Some(at) = state.dedicated.iter().position(|owned| *owned == index) {
            state.dedicated.swap_remove(at);
            let (memory, contents, size) = {
                let block = &mut state.blocks[index];
                let values = (block.memory, block.contents, block.size);
                // The block stays in place so that no later index shifts; it
                // is marked spent by having neither memory nor room.
                block.memory = vk::DeviceMemory::null();
                block.contents = std::ptr::null_mut();
                block.size = 0;
                block.free.clear();
                values
            };
            let mut release = Vec::new();
            match self.sizing {
                // A fallback heap accounts every byte against the host
                // budget, so its blocks always go back.
                BlockSizing::Exact => release.push(memory),
                _ => {
                    let evicted = state.keep_spare(
                        Spare {
                            memory,
                            contents,
                            size,
                            freed: std::time::Instant::now(),
                        },
                        spare_budget(),
                    );
                    release.extend(evicted.into_iter().map(|spare| spare.memory));
                }
            }
            drop(state);
            for memory in release {
                // SAFETY: nothing else was cut from this block, and the
                // caller guarantees the resource bound into it is destroyed
                // and idle.
                unsafe { self.release_memory(device, memory) };
            }
            return;
        }
        state.blocks[index].release(allocation.offset, allocation.size);
        // A burst which needed gigabytes for a second must not hold them for
        // the rest of the run. One empty block is kept, so a program which
        // fills and empties one block does not allocate on every cycle.
        let Some(spare) = state.spare_block() else {
            return;
        };
        let block = &mut state.blocks[spare];
        let memory = std::mem::replace(&mut block.memory, vk::DeviceMemory::null());
        block.contents = std::ptr::null_mut();
        block.size = 0;
        block.free.clear();
        drop(state);
        // SAFETY: the block is entirely free, so no live buffer is bound into
        // it, and every buffer that was is destroyed and idle.
        unsafe { self.release_memory(device, memory) };
    }

    /// Release every block no allocation holds, for a caller which has just
    /// failed to allocate. The allocator normally keeps a spare empty block
    /// per heap, which is worth more to a steady program than to one which is
    /// out of memory now.
    pub fn trim(&self, device: &Device) -> u64 {
        let mut state = self.state.lock().expect("buffer heap");
        let empty = state.empty_blocks();
        let spares = std::mem::take(&mut state.spares);
        let mut memories = Vec::with_capacity(empty.len() + spares.len());
        let mut bytes = 0;
        for index in empty {
            let block = &mut state.blocks[index];
            memories.push(std::mem::replace(
                &mut block.memory,
                vk::DeviceMemory::null(),
            ));
            bytes += block.size;
            block.contents = std::ptr::null_mut();
            block.size = 0;
            block.free.clear();
        }
        for spare in spares {
            bytes += spare.size;
            memories.push(spare.memory);
        }
        drop(state);
        // SAFETY: every block taken was wholly free, so no live resource is
        // bound into it; the same invariant `free` relies on.
        for memory in memories {
            unsafe { self.release_memory(device, memory) };
        }
        bytes
    }

    /// Release spare blocks nothing has asked for since `idle`, so a cache
    /// which a scene no longer uses does not hold device memory for the rest
    /// of the run.
    pub fn trim_idle_spares(&self, device: &Device, idle: std::time::Duration) -> u64 {
        let spares = {
            let mut state = self.state.lock().expect("buffer heap");
            state.take_idle_spares(std::time::Instant::now(), idle)
        };
        let mut bytes = 0;
        for spare in spares {
            bytes += spare.size;
            // SAFETY: a spare is wholly free; nothing is bound into it.
            unsafe { self.release_memory(device, spare.memory) };
        }
        bytes
    }

    /// Blocks held, their bytes, how many of those bytes are free, the largest
    /// single free range, and how often a large request found only fragmented
    /// space.
    pub fn usage(&self) -> Usage {
        let state = self.state.lock().expect("buffer heap");
        let mut usage = Usage {
            failed_large_requests: state.failed_large_requests,
            ..Usage::default()
        };
        for block in state.blocks.iter().filter(|block| block.size > 0) {
            usage.blocks += 1;
            usage.bytes += block.size;
            for (_, size) in &block.free {
                usage.free += size;
                usage.largest_free = usage.largest_free.max(*size);
            }
        }
        for spare in &state.spares {
            usage.blocks += 1;
            usage.bytes += spare.size;
            usage.free += spare.size;
            usage.largest_free = usage.largest_free.max(spare.size);
        }
        usage
    }

    /// # Safety
    ///
    /// No live buffer may be bound into `memory`.
    unsafe fn release_memory(&self, device: &Device, memory: vk::DeviceMemory) {
        // SAFETY: the caller guarantees the memory is idle; it is mapped
        // exactly when the heap maps its blocks.
        unsafe {
            if self.mapped {
                device.unmap_memory(memory);
            }
            device.free_memory(memory, None);
        }
    }

    fn block(&self, device: &Device, size: u64) -> Result<Block, String> {
        let info = vk::MemoryAllocateInfo::default()
            .allocation_size(size)
            .memory_type_index(self.memory_type);
        let mut priority = vk::MemoryPriorityAllocateInfoEXT::default();
        let info = match self.priority {
            Some(value) => {
                priority.priority = value;
                info.push_next(&mut priority)
            }
            None => info,
        };
        // SAFETY: a well-formed allocation on this live device, and the
        // priority structure outlives the call.
        let memory = unsafe { device.allocate_memory(&info, None) }.map_err(|error| {
            crate::stats::count(crate::stats::Counter::AllocationFailures);
            format!("vkAllocateMemory of {size} bytes failed with {error:?}")
        })?;
        if !self.mapped {
            return Ok(Block {
                memory,
                contents: std::ptr::null_mut(),
                size,
                free: vec![(0, size)],
                reached: 0,
                generation: 0,
            });
        }
        // SAFETY: host-visible memory nothing else has mapped.
        let contents =
            unsafe { device.map_memory(memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()) }
                .map_err(|error| {
                    // SAFETY: nothing is bound to it yet.
                    unsafe { device.free_memory(memory, None) };
                    format!("vkMapMemory failed with {error:?}")
                })? as *mut u8;
        Ok(Block {
            memory,
            contents,
            size,
            free: vec![(0, size)],
            reached: 0,
            generation: 0,
        })
    }
}

impl State {
    /// A wholly-free block of exactly `size`, if the cache holds one.
    fn take_spare(&mut self, size: u64) -> Option<Spare> {
        let at = self.spares.iter().position(|spare| spare.size == size)?;
        Some(self.spares.remove(at))
    }

    fn spare_bytes(&self) -> u64 {
        self.spares.iter().map(|spare| spare.size).sum()
    }

    /// Keep `spare` for reuse, evicting the oldest until it fits `budget`. A
    /// size already cached gives the newcomer back: one of each is enough.
    fn keep_spare(&mut self, spare: Spare, budget: u64) -> Vec<Spare> {
        let mut evicted = Vec::new();
        if self.spares.iter().any(|kept| kept.size == spare.size) {
            evicted.push(spare);
            return evicted;
        }
        while !self.spares.is_empty() && self.spare_bytes().saturating_add(spare.size) > budget {
            evicted.push(self.spares.remove(0));
        }
        if spare.size <= budget {
            self.spares.push(spare);
        } else {
            evicted.push(spare);
        }
        evicted
    }

    /// The spare blocks nothing has asked for since `idle`.
    fn take_idle_spares(
        &mut self,
        now: std::time::Instant,
        idle: std::time::Duration,
    ) -> Vec<Spare> {
        let mut gone = Vec::new();
        let mut kept = Vec::with_capacity(self.spares.len());
        for spare in self.spares.drain(..) {
            if now.saturating_duration_since(spare.freed) >= idle {
                gone.push(spare);
            } else {
                kept.push(spare);
            }
        }
        self.spares = kept;
        gone
    }

    fn place(&mut self, mut block: Block) -> usize {
        self.generations += 1;
        block.generation = self.generations;
        match self.blocks.iter().position(|spent| spent.size == 0) {
            Some(index) => {
                self.blocks[index] = block;
                index
            }
            None => {
                self.blocks.push(block);
                self.blocks.len() - 1
            }
        }
    }

    /// Whether the block at `index` is still the one `generation` was cut from.
    fn owns(&self, index: usize, generation: u64) -> bool {
        self.blocks
            .get(index)
            .is_some_and(|block| block.size > 0 && block.generation == generation)
    }

    /// A wholly-free block to give back, once a second one is also free.
    fn spare_block(&self) -> Option<usize> {
        let mut empty = self.empty_blocks().into_iter();
        let _keep = empty.next()?;
        empty.next()
    }

    /// Wholly-free blocks no allocation holds. Dedicated blocks are excluded:
    /// they are freed with the allocation that owns them, not returned to a
    /// pool.
    fn empty_blocks(&self) -> Vec<usize> {
        self.blocks
            .iter()
            .enumerate()
            .filter(|(index, block)| {
                block.size > 0
                    && block.free.len() == 1
                    && block.free[0] == (0, block.size)
                    && !self.dedicated.contains(index)
            })
            .map(|(index, _)| index)
            .collect()
    }

    /// Best fit across the blocks, honouring `alignment` inside the range: the
    /// free run which leaves the smallest remainder, so a large request does
    /// not consume the only run a later one could have used. `count_fragmentation`
    /// says whether a miss is the heap's policy (a dedicated block) or a
    /// fragmented shared block.
    fn carve(
        &mut self,
        size: u64,
        alignment: u64,
        count_fragmentation: bool,
    ) -> Option<Allocation> {
        let mut best: Option<(usize, usize, u64, u64, u64)> = None;
        for (index, block) in self.blocks.iter().enumerate() {
            if block.size == 0 {
                continue;
            }
            for (at, (start, length)) in block.free.iter().copied().enumerate() {
                let aligned = start.next_multiple_of(alignment);
                let head = aligned - start;
                if head + size > length {
                    continue;
                }
                let leftover = length - head - size;
                if best.is_none_or(|(_, _, _, _, best_leftover)| leftover < best_leftover) {
                    best = Some((index, at, aligned, head, leftover));
                }
            }
        }
        let Some((index, at, aligned, head, _)) = best else {
            let free = self
                .blocks
                .iter()
                .flat_map(|block| block.free.iter().map(|(_, size)| size))
                .sum::<u64>();
            if count_fragmentation && size >= FRAGMENTATION_REQUEST && free >= size {
                self.failed_large_requests += 1;
            }
            return None;
        };
        let block = &mut self.blocks[index];
        let (start, length) = block.free.remove(at);
        if head > 0 {
            block.free.insert(at, (start, head));
        }
        let tail = start + length - (aligned + size);
        if tail > 0 {
            let after = at + usize::from(head > 0);
            block.free.insert(after, (aligned + size, tail));
        }
        let pristine = aligned >= block.reached;
        block.reached = block.reached.max(aligned + size);
        Some(Allocation {
            memory: block.memory,
            contents: match block.contents.is_null() {
                true => std::ptr::null_mut(),
                // SAFETY: `aligned` is inside a mapping of `block.size`.
                false => unsafe { block.contents.add(aligned as usize) },
            },
            block: Some(index),
            generation: block.generation,
            offset: aligned,
            size,
            pristine,
        })
    }
}

impl Block {
    /// Return a range, merging it with whichever neighbours are also free.
    fn release(&mut self, offset: u64, size: u64) {
        let at = self.free.partition_point(|(start, _)| *start < offset);
        debug_assert!(
            (at == 0 || self.free[at - 1].0 + self.free[at - 1].1 <= offset)
                && self
                    .free
                    .get(at)
                    .is_none_or(|(next, _)| offset + size <= *next),
            "a Metal heap range was freed twice"
        );
        self.free.insert(at, (offset, size));
        // Merge forward first, so the backward merge sees the whole run.
        if at + 1 < self.free.len() {
            let (next_start, next_size) = self.free[at + 1];
            if offset + size == next_start {
                self.free[at].1 += next_size;
                self.free.remove(at + 1);
            }
        }
        if at > 0 {
            let (previous_start, previous_size) = self.free[at - 1];
            if previous_start + previous_size == offset {
                self.free[at - 1].1 += self.free[at].1;
                self.free.remove(at);
            }
        }
    }
}

impl Allocation {
    pub fn offset(&self) -> u64 {
        self.offset
    }

    /// The bytes this range holds, which a fallback budget accounts for.
    pub fn size(&self) -> u64 {
        self.size
    }

    /// The allocation of a buffer which was never given one. Freeing it is a
    /// no-op, because it holds no range of any block.
    pub fn none() -> Self {
        Self {
            memory: vk::DeviceMemory::null(),
            contents: std::ptr::null_mut(),
            block: None,
            generation: 0,
            offset: 0,
            size: 0,
            pristine: false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn block(size: u64) -> Block {
        Block {
            memory: vk::DeviceMemory::null(),
            contents: std::ptr::null_mut(),
            size,
            free: vec![(0, size)],
            reached: 0,
            generation: 0,
        }
    }

    fn spare(size: u64) -> Spare {
        Spare {
            memory: vk::DeviceMemory::null(),
            contents: std::ptr::null_mut(),
            size,
            freed: std::time::Instant::now(),
        }
    }

    #[test]
    fn a_heap_names_the_priority_its_blocks_are_allocated_with() {
        let heap = Heap::new(0, false, 1 << 30, BlockSizing::Shared).with_priority(Some(0.75));
        assert_eq!(heap.priority, Some(0.75));
        let heap = Heap::new(0, false, 1 << 30, BlockSizing::Shared);
        assert_eq!(heap.priority, None, "no extension leaves the default");
    }

    #[test]
    fn a_freed_range_merges_with_both_of_its_neighbours() {
        let mut block = block(300);
        block.free.clear();
        block.release(0, 100);
        block.release(200, 100);
        assert_eq!(block.free, [(0, 100), (200, 100)]);
        block.release(100, 100);
        assert_eq!(block.free, [(0, 300)]);
    }

    #[test]
    fn carving_honours_alignment_and_keeps_the_skipped_head_free() {
        let mut state = State {
            blocks: vec![block(1024)],
            dedicated: Vec::new(),
            generations: 0,
            failed_large_requests: 0,
            spares: Vec::new(),
        };
        let first = state.carve(8, 1, false).expect("room");
        assert_eq!(first.offset, 0);
        let aligned = state.carve(16, 256, false).expect("room");
        assert_eq!(aligned.offset, 256);
        // The bytes between the two are still available.
        let head = state.carve(8, 1, false).expect("room");
        assert_eq!(head.offset, 8);
    }

    #[test]
    fn best_fit_takes_the_free_range_with_the_smallest_remainder() {
        let mut tight = block(256);
        tight.generation = 7;
        let mut state = State {
            blocks: vec![block(1024), tight],
            dedicated: Vec::new(),
            generations: 0,
            failed_large_requests: 0,
            spares: Vec::new(),
        };
        let allocation = state.carve(128, 1, false).expect("room");
        assert_eq!(allocation.block, Some(1), "the tighter free range wins");
    }

    #[test]
    fn image_blocks_round_up_to_a_size_class() {
        let ceiling = MAX_SCALED_BLOCK;
        assert_eq!(image_block_class(1, ceiling), Some(1 << 20));
        assert_eq!(image_block_class(2 << 20, ceiling), Some(4 << 20));
        assert_eq!(image_block_class(4 << 20, ceiling), Some(4 << 20));
        assert_eq!(image_block_class(33 << 20, ceiling), Some(64 << 20));
        assert_eq!(image_block_class((64 << 20) + 1, ceiling), None);
    }

    #[test]
    fn an_image_ceiling_turns_larger_requests_into_dedicated_blocks() {
        // The low-memory profile stops at 4 MiB, so a 5 MiB texture gets a
        // block of exactly its size instead of a 16 MiB one with 11 MiB left
        // as a hole no other 5 MiB request can use.
        let ceiling = LOW_MEMORY_IMAGE_BLOCK;
        assert_eq!(image_block_class(4 << 20, ceiling), Some(4 << 20));
        assert_eq!(image_block_class((4 << 20) + 1, ceiling), None);
        assert_eq!(image_block_class(8 << 20, ceiling), None);
        assert_eq!(image_block_class(32 << 20, ceiling), None);
        // An explicit override is a ceiling too, and may be below every class.
        assert_eq!(image_block_class(1 << 20, 1 << 20), Some(1 << 20));
        assert_eq!(image_block_class(2 << 20, 1 << 20), None);
    }

    #[test]
    fn a_shared_block_scales_with_its_heap_capacity() {
        assert_eq!(scaled_block(256 << 20, false), 4 << 20);
        assert_eq!(scaled_block(2 << 30, false), 32 << 20);
        assert_eq!(scaled_block(64 << 30, false), 64 << 20);
        // The low-memory profile keeps the block small however large the heap.
        assert_eq!(scaled_block(2 << 30, true), 16 << 20);
        assert_eq!(scaled_block(256 << 20, true), 4 << 20);
    }

    #[test]
    fn a_large_request_which_only_finds_fragments_is_counted() {
        let fragmented = || {
            let mut block = block(1 << 20);
            block.free = vec![(0, 512 << 10), (512 << 10, 512 << 10)];
            block
        };
        let mut state = State {
            blocks: vec![fragmented(), fragmented()],
            dedicated: Vec::new(),
            generations: 0,
            failed_large_requests: 0,
            spares: Vec::new(),
        };
        assert!(
            state.carve(1 << 20, 1, true).is_none(),
            "two halves fit nothing"
        );
        assert_eq!(state.failed_large_requests, 1);
        // A request larger than the heap's total free space is capacity, not
        // fragmentation.
        assert!(state.carve(8 << 20, 1, true).is_none());
        assert_eq!(state.failed_large_requests, 1);
        // A request the sizing gives a dedicated block is the policy, not
        // fragmentation, so it is not counted.
        assert!(state.carve(1 << 20, 1, false).is_none());
        assert_eq!(state.failed_large_requests, 1);
    }

    /// A range some earlier buffer used is not pristine, so its new owner
    /// zeroes it; one above everything ever carved is memory as the driver
    /// handed it over, and needs no writing at all.
    #[test]
    fn only_a_reused_range_is_reported_as_needing_zeroes() {
        let mut state = State {
            blocks: vec![block(1024)],
            dedicated: Vec::new(),
            generations: 0,
            failed_large_requests: 0,
            spares: Vec::new(),
        };
        let first = state.carve(128, 1, false).expect("room");
        assert!(first.pristine);
        let second = state.carve(128, 1, false).expect("room");
        assert!(second.pristine);
        state.blocks[0].release(first.offset, first.size);
        let again = state.carve(128, 1, false).expect("room");
        assert_eq!(again.offset, first.offset);
        assert!(!again.pristine);
    }

    /// Trimming is the pressure path: it gives back every empty block and
    /// every spare, where `free` keeps both for reuse.
    #[test]
    fn trimming_takes_every_empty_block_but_not_a_dedicated_one() {
        let mut state = State {
            blocks: vec![block(1024), block(2048), block(4096), block(0)],
            dedicated: Vec::new(),
            generations: 0,
            failed_large_requests: 0,
            spares: Vec::new(),
        };
        state.dedicated.push(2);
        state.carve(64, 1, false).expect("room");
        assert_eq!(state.empty_blocks(), [1]);
    }

    #[test]
    fn a_spare_is_taken_only_for_its_exact_size() {
        let mut state = State::default();
        state.spares.push(spare(4096));
        assert!(state.take_spare(2048).is_none());
        assert!(state.take_spare(4096).is_some());
        assert!(state.take_spare(4096).is_none(), "it is taken once");
    }

    #[test]
    fn a_new_spare_size_evicts_the_oldest_to_stay_within_budget() {
        let mut state = State::default();
        assert!(state.keep_spare(spare(6 << 20), 8 << 20).is_empty());
        let evicted = state.keep_spare(spare(4 << 20), 8 << 20);
        assert_eq!(evicted.len(), 1, "the 6 MiB spare makes room");
        assert_eq!(evicted[0].size, 6 << 20);
        assert_eq!(state.spare_bytes(), 4 << 20);
    }

    #[test]
    fn a_second_spare_of_one_size_is_given_back() {
        let mut state = State::default();
        assert!(state.keep_spare(spare(4096), 1 << 20).is_empty());
        let evicted = state.keep_spare(spare(4096), 1 << 20);
        assert_eq!(evicted.len(), 1, "one of each size is cached");
        assert_eq!(state.spares.len(), 1);
    }

    #[test]
    fn an_idle_spare_is_given_back_once_its_time_passes() {
        let mut state = State::default();
        state.spares.push(spare(4096));
        let now = std::time::Instant::now();
        assert!(
            state
                .take_idle_spares(now, std::time::Duration::from_secs(60))
                .is_empty()
        );
        let later = now + std::time::Duration::from_secs(61);
        assert_eq!(
            state
                .take_idle_spares(later, std::time::Duration::from_secs(60))
                .len(),
            1
        );
    }

    #[test]
    fn a_fresh_block_takes_the_slot_of_one_given_back() {
        let mut state = State {
            blocks: vec![block(1024), block(1024)],
            dedicated: Vec::new(),
            generations: 0,
            failed_large_requests: 0,
            spares: Vec::new(),
        };
        state.blocks[0].size = 0;
        state.blocks[0].free.clear();
        assert_eq!(state.place(block(2048)), 0);
        assert_eq!(state.place(block(2048)), 2);
        assert_eq!(state.blocks.len(), 3);
    }

    #[test]
    fn a_free_from_before_its_slot_was_reused_does_not_reach_the_new_block() {
        let mut state = State::default();
        let index = state.place(block(1024));
        let stale = state.carve(128, 1, false).expect("room");
        state.blocks[index].size = 0;
        state.blocks[index].free.clear();
        assert_eq!(state.place(block(1024)), index);
        assert!(!state.owns(index, stale.generation));
        let live = state.carve(128, 1, false).expect("room");
        assert!(state.owns(index, live.generation));
    }

    #[test]
    #[cfg(debug_assertions)]
    #[should_panic(expected = "freed twice")]
    fn a_double_free_is_caught() {
        let mut state = State::default();
        state.place(block(1024));
        let taken = state.carve(128, 1, false).expect("room");
        state.carve(128, 1, false).expect("room");
        state.blocks[0].release(taken.offset, taken.size);
        state.blocks[0].release(taken.offset, taken.size);
    }

    #[test]
    fn a_block_which_fills_and_empties_is_whole_again() {
        let mut state = State {
            blocks: vec![block(1024)],
            dedicated: Vec::new(),
            generations: 0,
            failed_large_requests: 0,
            spares: Vec::new(),
        };
        let mut taken = Vec::new();
        while let Some(allocation) = state.carve(128, 1, false) {
            taken.push(allocation);
        }
        assert_eq!(taken.len(), 8);
        for allocation in taken {
            state.blocks[0].release(allocation.offset, allocation.size);
        }
        assert_eq!(state.blocks[0].free, [(0, 1024)]);
    }
}
