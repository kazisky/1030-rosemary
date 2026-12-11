use std::sync::atomic::{AtomicBool, Ordering};

use super::*;
use crate::object;

/// Every Metal buffer can be bound or copied any way, so every one is made
/// with every use.
pub(super) const BUFFER_USAGE: vk::BufferUsageFlags = vk::BufferUsageFlags::from_raw(
    vk::BufferUsageFlags::STORAGE_BUFFER.as_raw()
        | vk::BufferUsageFlags::UNIFORM_BUFFER.as_raw()
        | vk::BufferUsageFlags::VERTEX_BUFFER.as_raw()
        | vk::BufferUsageFlags::INDEX_BUFFER.as_raw()
        | vk::BufferUsageFlags::INDIRECT_BUFFER.as_raw()
        | vk::BufferUsageFlags::UNIFORM_TEXEL_BUFFER.as_raw()
        | vk::BufferUsageFlags::STORAGE_TEXEL_BUFFER.as_raw()
        | vk::BufferUsageFlags::TRANSFER_SRC.as_raw()
        | vk::BufferUsageFlags::TRANSFER_DST.as_raw(),
);

/// What a new buffer must hold before anything is written to it.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Fill {
    /// Zero, as Metal's are: a guest may read one before writing it.
    Zero,
    /// Nothing, because the caller writes all of it before the device or the
    /// guest can read it.
    Overwritten,
}

/// The memory a fresh image is bound into: its own, a heap range, and how
/// much of it came from a system-memory fallback.
#[derive(Clone, Copy, Default)]
struct ImageMemory {
    memory: Option<vk::DeviceMemory>,
    heap: Option<(u32, Allocation)>,
    fallback_bytes: u64,
}

/// A device-local allocation this large asks the budget where to go before it
/// tries the device heap. Smaller ones fail cheaply and reclaim first; the
/// failed allocate-per-resource pattern the budget exists to avoid is what
/// large resources cause under pressure.
const BUDGET_MIN_ALLOCATION: u64 = 4 << 20;

/// Headroom kept free in a device-local heap even when the budget says an
/// allocation would fit: other processes and the driver need some too.
const BUDGET_RESERVE_MIN: u64 = 16 << 20;
const BUDGET_RESERVE_MAX: u64 = 128 << 20;

/// How long a budget snapshot stays current. The number is advisory and moves
/// as the driver reallocates, and querying it per resource is not free.
const BUDGET_REFRESH: std::time::Duration = std::time::Duration::from_secs(1);

/// How long a promoted resource, or a pooled buffer or attachment image, is
/// kept after it was last used before its memory is given back. A promoted
/// resource returns to system memory; a pooled one is freed. The pool is a
/// cache, not a leak, and the device memory a promoted resource holds belongs
/// to the level the guest left rather than the one it is on.
const IDLE_RETENTION: std::time::Duration = std::time::Duration::from_secs(10 * 60);

/// A spilled resource is moved back whenever there is room, down to this size.
/// The budget check already keeps the headroom a move needs, so the floor only
/// keeps trivially small resources (a few vertex constants) from paying for an
/// allocation of their own. It cannot be the pre-spill threshold: most spilled
/// textures are below it, and leaving those in system memory is what makes a
/// sampled texture slow for the rest of the session.
const PROMOTE_MIN_ALLOCATION: u64 = 64 << 10;

/// `ROSEMARY_METAL_IDLE_SECS` overrides how long an unused promoted resource
/// or pooled image is kept. Zero frees at the first sweep.
fn idle_retention() -> std::time::Duration {
    #[static_init::dynamic]
    static SECONDS: Option<u64> = std::env::var("ROSEMARY_METAL_IDLE_SECS")
        .ok()
        .and_then(|value| value.trim().parse::<u64>().ok());

    match *SECONDS {
        Some(seconds) => std::time::Duration::from_secs(seconds),
        None => IDLE_RETENTION,
    }
}

/// A monotonic millisecond clock shared by every promoted resource's timestamp.
fn now_millis() -> u64 {
    #[static_init::dynamic]
    static START: std::time::Instant = std::time::Instant::now();

    START.elapsed().as_millis() as u64
}

/// Every level and array layer of `image`, in one copy region per level and
/// aspect: a combined depth-stencil image needs a region for each, since a
/// copy names exactly one aspect.
fn image_copy_regions(image: &GpuImage) -> Vec<vk::ImageCopy> {
    let both = vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL;
    let aspects: &[vk::ImageAspectFlags] = match image.aspect == both {
        true => &[vk::ImageAspectFlags::DEPTH, vk::ImageAspectFlags::STENCIL],
        false => std::slice::from_ref(&image.aspect),
    };
    aspects
        .iter()
        .flat_map(|aspect| {
            (0..image.levels).map(move |level| {
                let [width, height, depth] = image.level_extent(level);
                let extent = vk::Extent3D {
                    width,
                    height,
                    depth,
                };
                let subresource = vk::ImageSubresourceLayers {
                    aspect_mask: *aspect,
                    mip_level: image.base_level + level,
                    base_array_layer: image.base_layer,
                    layer_count: image.layers,
                };
                vk::ImageCopy::default()
                    .src_subresource(subresource)
                    .dst_subresource(subresource)
                    .extent(extent)
            })
        })
        .collect()
}

/// Whether `bytes` leaves less than the headroom a device-local heap should
/// keep. A budget of zero is a driver which did not answer, not an empty heap.
fn budget_is_short(available: u64, used: u64, bytes: u64) -> bool {
    if available == 0 {
        return false;
    }
    let reserve = (available / 16).clamp(BUDGET_RESERVE_MIN, BUDGET_RESERVE_MAX);
    let used = used.min(available);
    available - used < bytes.saturating_add(reserve)
}

/// Whether an image is a good candidate to pre-spill when the budget says the
/// device-local heap is short: a texture that is only sampled, never an
/// attachment or storage image. An attachment is written every frame, so a
/// system-memory pass costs PCIe bandwidth per pixel; one of those spills only
/// after its allocation has actually failed, where the alternative is worse.
fn image_spill_preferred(usage: vk::ImageUsageFlags) -> bool {
    usage.contains(vk::ImageUsageFlags::SAMPLED)
        && !usage.intersects(
            vk::ImageUsageFlags::COLOR_ATTACHMENT
                | vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT
                | vk::ImageUsageFlags::STORAGE,
        )
}

/// Whether allocations may spill into host memory when device-local memory is
/// exhausted. Enabled by the low-memory profile, and settable on its own.
pub(super) fn host_memory_fallback() -> bool {
    #[static_init::dynamic]
    static ENABLED: bool = match std::env::var("ROSEMARY_METAL_HOST_MEMORY_FALLBACK") {
        Ok(value) => !matches!(
            value.trim().to_ascii_lowercase().as_str(),
            "0" | "off" | "false" | "no"
        ),
        Err(_) => crate::gpu::low_memory(),
    };

    *ENABLED
}

/// `VK_EXT_memory_priority` values: the driver pages lower priorities out
/// first, so render targets stay resident while transient and sampled memory
/// may move. Images are the largest allocations and the costliest to page, so
/// they outrank buffers; a render target outranks a texture only sampled.
const PRIORITY_RENDER: f32 = 0.9;
const PRIORITY_IMAGE: f32 = 0.75;
const PRIORITY_BUFFER: f32 = 0.5;
const PRIORITY_STAGING: f32 = 0.25;

/// System-memory spill is a safety net, not a second GPU. The default limit
/// scales with device-local memory, is capped by the host's own memory so a
/// small machine cannot be pushed into swap, and
/// `ROSEMARY_METAL_HOST_MEMORY_LIMIT_MB` overrides it. Zero refuses every
/// spill.
const HOST_FALLBACK_MIN: u64 = 256 << 20;
const HOST_FALLBACK_MAX: u64 = 2 << 30;

/// Spilling more than an eighth of physical memory on a host of any size
/// risks the pages the guest is actively using.
const HOST_FALLBACK_HOST_FRACTION: u64 = 8;

fn scaled_host_fallback_limit(device_local: u64, host_total: u64) -> u64 {
    let limit = match host_total {
        0 => device_local / 2,
        total => (device_local / 2).min(total / HOST_FALLBACK_HOST_FRACTION),
    };
    limit.clamp(HOST_FALLBACK_MIN, HOST_FALLBACK_MAX)
}

pub(super) fn host_fallback_limit(device_local: u64) -> u64 {
    #[dynamic]
    static OVERRIDE: Option<u64> = std::env::var("ROSEMARY_METAL_HOST_MEMORY_LIMIT_MB")
        .ok()
        .and_then(|value| value.trim().parse::<u64>().ok())
        .map(|mib| mib << 20);

    (*OVERRIDE).unwrap_or_else(|| {
        scaled_host_fallback_limit(device_local, starnix::system::memory().total)
    })
}

/// Whether `bytes` more fit under a limit of `limit`, with no overflow.
fn host_fallback_admits(live: u64, limit: u64, bytes: u64) -> bool {
    live.checked_add(bytes).is_some_and(|total| total <= limit)
}

/// The best memory type to spill an allocation the device-local heaps no
/// longer have room for: a large system-memory heap before a small mappable
/// video-memory window, and a type the device can reach at all before one it
/// cannot.
///
/// `HOST_VISIBLE` is a preference here, not a requirement: on some drivers the
/// system-memory types an optimal-tiled image may use carry no property flags
/// at all, and requiring host visibility would leave textures with nowhere to
/// spill.
fn fallback_memory_type(
    memory: &vk::PhysicalDeviceMemoryProperties,
    bits: u32,
    exclude: u32,
) -> Option<u32> {
    // Another type in the heap that just failed would fail the same way: the
    // heap, not the type, is what ran out.
    let full_heap = memory.memory_types[exclude as usize].heap_index;
    (0..memory.memory_type_count)
        .filter(|index| *index != exclude && bits & (1 << index) != 0)
        .filter(|index| memory.memory_types[*index as usize].heap_index != full_heap)
        .max_by_key(|index| {
            let memory_type = &memory.memory_types[*index as usize];
            let heap = &memory.memory_heaps[memory_type.heap_index as usize];
            let flags = memory_type.property_flags;
            (
                !heap.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL),
                heap.size,
                flags.contains(vk::MemoryPropertyFlags::HOST_VISIBLE),
                flags.contains(vk::MemoryPropertyFlags::HOST_COHERENT),
                std::cmp::Reverse(*index),
            )
        })
}

/// Run `attempt`; if it fails and `reclaim` frees something, run it once more.
///
/// A failed allocation can mean the card is full of live resources, or that
/// the allocator is holding empty blocks and pooled staging buffers. Only the
/// second is worth retrying, so an error with nothing idle behind it is
/// returned untouched.
fn retry_after_reclaim<T>(
    mut attempt: impl FnMut() -> Result<T, String>,
    reclaim: impl FnOnce() -> u64,
) -> Result<T, String> {
    let reason = match attempt() {
        Ok(value) => return Ok(value),
        Err(reason) => reason,
    };
    let freed = reclaim();
    if freed == 0 {
        return Err(reason);
    }
    match attempt() {
        Ok(value) => {
            report_once("device memory was short; reclaimed idle memory and retried");
            Ok(value)
        }
        Err(again) => Err(format!(
            "{reason}; a retry after reclaiming {freed} bytes failed with {again}"
        )),
    }
}

/// A recycled buffer is at most this large; a bigger one is destroyed rather
/// than held for a request that may never come.
const BUFFER_POOL_MAX: u64 = 1 << 20;
/// Buffers smaller than this share the smallest class, so a 16-byte buffer
/// does not make a 16-byte Vulkan buffer.
const BUFFER_POOL_MIN: u64 = 4 << 10;
/// How many retired buffers are kept. Under the low-memory profile the pool
/// is small enough to give back on pressure.
const BUFFER_POOL_LIMIT: usize = 64;
const BUFFER_POOL_LIMIT_LOW: usize = 16;

/// The size class a shared buffer is made at, or `None` where it is too large
/// to pool and is made at its exact length.
fn buffer_pool_class(length: u64) -> Option<u64> {
    (length <= BUFFER_POOL_MAX).then(|| {
        length
            .max(BUFFER_POOL_MIN)
            .next_power_of_two()
            .min(BUFFER_POOL_MAX)
    })
}

fn buffer_pool_limit() -> usize {
    match low_memory() {
        true => BUFFER_POOL_LIMIT_LOW,
        false => BUFFER_POOL_LIMIT,
    }
}

/// How many attachment images are kept for reuse. Enough for a depth and a
/// multisample colour buffer at a few sizes; under the low-memory profile
/// fewer, so the pool gives memory back sooner.
const IMAGE_POOL_LIMIT: usize = 8;
const IMAGE_POOL_LIMIT_LOW: usize = 4;
/// The most attachment memory kept for reuse.
const IMAGE_POOL_BYTES: u64 = 256 << 20;
const IMAGE_POOL_BYTES_LOW: u64 = 96 << 20;
/// The largest single image kept for reuse. A 4K depth buffer fits under the
/// low-memory limit; a huge multisample target does not, and is destroyed
/// rather than held on a card which cannot spare it.
const IMAGE_POOL_IMAGE_BYTES: u64 = 160 << 20;
const IMAGE_POOL_IMAGE_BYTES_LOW: u64 = 64 << 20;

fn image_pool_limit() -> usize {
    match low_memory() {
        true => IMAGE_POOL_LIMIT_LOW,
        false => IMAGE_POOL_LIMIT,
    }
}

fn image_pool_bytes_limit() -> u64 {
    match low_memory() {
        true => IMAGE_POOL_BYTES_LOW,
        false => IMAGE_POOL_BYTES,
    }
}

fn image_pool_image_bytes_limit() -> u64 {
    match low_memory() {
        true => IMAGE_POOL_IMAGE_BYTES_LOW,
        false => IMAGE_POOL_IMAGE_BYTES,
    }
}

/// What an image must be to be worth keeping: a depth/stencil or multisample
/// attachment, which guests commonly create and destroy with every frame.
/// Sampled colour images are not pooled, since a guest usually keeps those.
fn attachment_reuse_candidate(description: &ImageDescription) -> bool {
    let aspect = aspect_of(description.format);
    aspect.intersects(vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL)
        || description.samples > 1
}

/// The parts of an image description which decide whether a pooled image can
/// stand in for a new one. `usage` is the Metal usage, since that is what the
/// view and the image were made from.
#[derive(Clone, Copy, Eq, PartialEq)]
struct ImagePoolKey {
    image_type: vk::ImageType,
    view_type: vk::ImageViewType,
    format: vk::Format,
    width: u32,
    height: u32,
    depth: u32,
    levels: u32,
    layers: u32,
    samples: u64,
    usage: u64,
    vk_usage: vk::ImageUsageFlags,
    cube: bool,
    components: [i32; 4],
}

impl ImagePoolKey {
    fn of(description: &ImageDescription) -> Self {
        Self {
            image_type: description.image_type,
            view_type: description.view_type,
            format: description.format,
            width: description.width.max(1),
            height: description.height.max(1),
            depth: description.depth.max(1),
            levels: description.levels.max(1),
            layers: description.layers.max(1),
            samples: description.samples,
            usage: description.usage,
            vk_usage: Gpu::image_usage(description),
            cube: description.cube,
            components: [
                description.components.r.as_raw(),
                description.components.g.as_raw(),
                description.components.b.as_raw(),
                description.components.a.as_raw(),
            ],
        }
    }

    /// Whether `image` is the image this key was made for, in the fields a
    /// pooled image must agree on.
    fn matches(&self, image: &GpuImage) -> bool {
        image.image != vk::Image::null()
            && image.view != vk::ImageView::null()
            && image.format == self.format
            && image.width == self.width
            && image.height == self.height
            && image.depth == self.depth
            && image.levels == self.levels
            && image.layers == self.layers
            && image.samples == sample_count(self.samples).unwrap_or(vk::SampleCountFlags::TYPE_1)
            && image.usage == self.vk_usage
    }
}

/// A retired attachment image, and the memory its key accounts for.
pub(super) struct PooledImage {
    key: ImagePoolKey,
    image: GpuImage,
    bytes: u64,
    /// When the image was handed back, so an unused shape can be freed rather
    /// than held for the life of the process.
    last_used: std::time::Instant,
}

/// Drop the oldest pooled images until one of `bytes` fits under both limits,
/// answering the images the caller must destroy.
fn evict_for(
    pool: &mut Vec<PooledImage>,
    bytes: u64,
    limit: usize,
    bytes_limit: u64,
) -> Vec<GpuImage> {
    let mut held: u64 = pool.iter().map(|pooled| pooled.bytes).sum();
    let mut evicted = Vec::new();
    while !pool.is_empty() && (pool.len() >= limit || held.saturating_add(bytes) > bytes_limit) {
        let oldest = pool.remove(0);
        held = held.saturating_sub(oldest.bytes);
        evicted.push(oldest.image);
    }
    evicted
}

/// The shape a pool statistic is grouped by, compact enough for one log line.
fn pool_shape(description: &ImageDescription) -> String {
    format!(
        "{}x{}x{}x{}x{}x{}_{:?}",
        description.width.max(1),
        description.height.max(1),
        description.depth.max(1),
        description.levels.max(1),
        description.layers.max(1),
        description.samples,
        description.format,
    )
}

/// The bytes an image of this description is accounted as, for the pool's
/// budget. Mip levels are ignored, so this is a lower bound; the pool limit
/// is generous enough that the difference does not matter. Samples are not:
/// a 4x multisample target holds four times the texels, and the per-image cap
/// exists to keep one such target from filling the pool.
fn image_pool_bytes(description: &ImageDescription) -> u64 {
    let samples = u64::from(
        sample_count(description.samples)
            .unwrap_or(vk::SampleCountFlags::TYPE_1)
            .as_raw(),
    );
    u64::from(texel_size(description.format))
        .saturating_mul(u64::from(description.width.max(1)))
        .saturating_mul(u64::from(description.height.max(1)))
        .saturating_mul(u64::from(description.depth.max(1)))
        .saturating_mul(u64::from(description.layers.max(1)))
        .saturating_mul(samples)
}

impl Gpu {
    /// Try `attempt`; if it fails, give back idle memory and try once more.
    fn with_reclaim<T>(&self, attempt: impl FnMut() -> Result<T, String>) -> Result<T, String> {
        retry_after_reclaim(attempt, || self.reclaim_device_memory())
    }

    /// The priority to allocate memory of this kind with, or `None` where the
    /// device has no memory-priority extension.
    fn priority(&self, value: f32) -> Option<f32> {
        self.memory_priority.then_some(value)
    }

    /// A texture which a pass only samples is more expendable than the
    /// attachment it draws into, so the driver pages it out first.
    fn image_priority(&self, usage: vk::ImageUsageFlags) -> Option<f32> {
        self.priority(match image_spill_preferred(usage) {
            true => PRIORITY_IMAGE,
            false => PRIORITY_RENDER,
        })
    }

    /// Placement heaps are guest-controlled and often hold render targets, so
    /// they outrank ordinary buffers.
    pub(super) fn placement_priority(&self) -> Option<f32> {
        self.priority(PRIORITY_RENDER)
    }

    /// Whether `bytes` more fit under the system-memory fallback limit.
    pub(super) fn host_fallback_admits(&self, bytes: u64) -> bool {
        host_fallback_admits(
            self.host_fallback_live.load(Ordering::Relaxed),
            self.host_fallback_limit,
            bytes,
        )
    }

    /// Claim `bytes` of the system-memory fallback budget, or refuse when the
    /// claim would exceed the limit. A claim which does not become a resource
    /// must be given back with [`Self::release_host_fallback`].
    pub(super) fn reserve_host_fallback(&self, bytes: u64) -> bool {
        let mut live = self.host_fallback_live.load(Ordering::Relaxed);
        loop {
            if !host_fallback_admits(live, self.host_fallback_limit, bytes) {
                return false;
            }
            match self.host_fallback_live.compare_exchange_weak(
                live,
                live + bytes,
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                Ok(_) => return true,
                Err(actual) => live = actual,
            }
        }
    }

    /// Note that `bytes` which now live in system memory were counted, and say
    /// once that the device heap is full.
    pub(super) fn note_host_fallback(&self, bytes: u64) {
        crate::stats::add(crate::stats::Counter::HostFallbackBytes, bytes);
        #[static_init::dynamic]
        static NOTED: AtomicBool = AtomicBool::new(false);
        if !NOTED.swap(true, Ordering::Relaxed) {
            eprintln!(
                "rosemary: Metal: device-local memory is full; placing later resources in system memory (limit {} MiB, ROSEMARY_METAL_HOST_MEMORY_LIMIT_MB)",
                self.host_fallback_limit >> 20
            );
        }
    }

    /// Return `bytes` to the fallback budget when their resource goes.
    pub(super) fn release_host_fallback(&self, bytes: u64) {
        if bytes == 0 {
            return;
        }
        let _ = self
            .host_fallback_live
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |live| {
                Some(live.saturating_sub(bytes))
            });
    }

    /// Say once that a spill was refused because the fallback limit is full.
    pub(super) fn spill_refused(&self, bytes: u64) {
        crate::stats::count(crate::stats::Counter::SpillRefused);
        #[static_init::dynamic]
        static NOTED: AtomicBool = AtomicBool::new(false);
        if !NOTED.swap(true, Ordering::Relaxed) {
            eprintln!(
                "rosemary: Metal: system-memory fallback limit of {} MiB reached; refusing a {} MiB spill (raise it with ROSEMARY_METAL_HOST_MEMORY_LIMIT_MB)",
                self.host_fallback_limit >> 20,
                bytes >> 20
            );
        }
    }

    /// Take a retired shared buffer of `length`'s size class, if one is
    /// pooled. The returned buffer reports `length`, and its contents are
    /// zeroed when the caller asked for that as a fresh one's would be.
    pub(super) fn acquire_buffer(&self, length: u64, zeroed: bool) -> Option<GpuBuffer> {
        let class = buffer_pool_class(length)?;
        let mut pool = self.buffer_pool.lock().expect("buffer pool");
        let index = pool
            .iter()
            .position(|(buffer, _)| buffer.capacity == class)?;
        let mut buffer = pool.swap_remove(index).0;
        buffer.length = length;
        if zeroed && !buffer.contents.is_null() {
            // SAFETY: the mapping covers the whole class, and `length` is
            // inside it. The buffer is retired, so nothing else reads it.
            crate::stats::timed(crate::stats::Counter::BufferZeroMicros, || unsafe {
                std::ptr::write_bytes(buffer.contents, 0, length as usize)
            });
        }
        crate::stats::count(crate::stats::Counter::BuffersReused);
        Some(buffer)
    }

    /// Keep a retired shared buffer for a later request of its size class.
    /// Returns it back when it cannot be pooled.
    fn recycle_buffer(&self, mut buffer: GpuBuffer) -> Result<(), GpuBuffer> {
        if buffer.private || buffer.host_fallback || buffer.placement.is_some() {
            return Err(buffer);
        }
        let class = match buffer_pool_class(buffer.capacity) {
            Some(class) if class == buffer.capacity => class,
            _ => return Err(buffer),
        };
        let mut pool = self.buffer_pool.lock().expect("buffer pool");
        if pool.len() >= buffer_pool_limit() {
            return Err(buffer);
        }
        // A pooled buffer is stored at its class capacity; a later request
        // may be shorter and sets its own length.
        buffer.length = class;
        pool.push((buffer, std::time::Instant::now()));
        Ok(())
    }

    /// Give back every pooled buffer. The caller must be reclaiming, since a
    /// steady program is better served by reusing them.
    fn trim_buffer_pool(&self) -> u64 {
        let buffers = {
            let mut pool = self.buffer_pool.lock().expect("buffer pool");
            std::mem::take(&mut *pool)
        };
        let mut bytes = 0;
        for (buffer, _) in buffers {
            bytes += buffer.capacity;
            self.destroy_buffer_now(buffer);
        }
        bytes
    }

    /// A retired attachment image of `description`'s shape, if one is pooled.
    /// Its contents are undefined, as a fresh image's would be, so the caller
    /// must zero it before anything reads it.
    pub(super) fn take_pooled_image(&self, description: &ImageDescription) -> Option<GpuImage> {
        if !attachment_reuse_candidate(description) {
            return None;
        }
        crate::stats::count(crate::stats::Counter::ImagePoolCandidates);
        let key = ImagePoolKey::of(description);
        let mut pool = self.image_pool.lock().expect("image pool");
        let index = match pool.iter().position(|pooled| pooled.key == key) {
            Some(index) => index,
            None => {
                crate::stats::count(crate::stats::Counter::ImagePoolMisses);
                if crate::stats::enabled() {
                    crate::stats::pool_request(&pool_shape(description), false);
                }
                return None;
            }
        };
        if crate::stats::enabled() {
            crate::stats::pool_request(&pool_shape(description), true);
        }
        let pooled = pool.swap_remove(index);
        crate::stats::count(crate::stats::Counter::ImagesReused);
        Some(pooled.image)
    }

    /// Keep a retired attachment image for a later request of its shape.
    /// Returns it back when it cannot be pooled and must be destroyed.
    pub(super) fn pool_image(
        &self,
        image: GpuImage,
        description: &ImageDescription,
    ) -> Option<GpuImage> {
        if !attachment_reuse_candidate(description) {
            if crate::stats::enabled() {
                crate::stats::pool_unpooled(&pool_shape(description));
            }
            return Some(image);
        }
        if image.placement.is_some()
            || image.host_fallback_bytes > 0
            || image.image == vk::Image::null()
            || image.view == vk::ImageView::null()
        {
            return Some(image);
        }
        let key = ImagePoolKey::of(description);
        if !key.matches(&image) {
            return Some(image);
        }
        let bytes = image_pool_bytes(description);
        if bytes > image_pool_image_bytes_limit() || bytes > image_pool_bytes_limit() {
            return Some(image);
        }
        // The pool keeps the shapes most recently asked for. A full pool which
        // refused every new shape would stay full of one-off startup
        // attachments and never capture the attachment the guest churns, so
        // the oldest entry gives way instead.
        let evicted = {
            let mut pool = self.image_pool.lock().expect("image pool");
            let evicted = evict_for(
                &mut pool,
                bytes,
                image_pool_limit(),
                image_pool_bytes_limit(),
            );
            pool.push(PooledImage {
                key,
                image,
                bytes,
                last_used: std::time::Instant::now(),
            });
            evicted
        };
        for image in evicted {
            self.destroy_image_now(image);
        }
        None
    }

    /// Destroy an image a texture no longer holds, keeping it for reuse when
    /// it is an attachment of a shape the guest is likely to ask for again.
    /// An image a deferred batch still names waits for that batch, as for
    /// [`Self::destroy_image`].
    pub(crate) fn recycle_image(&self, image: GpuImage, description: &ImageDescription) {
        if let Some(image) = self.defer_pooled_destruction(image, *description)
            && let Some(image) = self.pool_image(image, description)
        {
            self.destroy_image_now(image);
        }
    }

    /// Give back every pooled image. The caller must be reclaiming, since a
    /// steady program is better served by reusing them.
    fn trim_image_pool(&self) -> u64 {
        let images = {
            let mut pool = self.image_pool.lock().expect("image pool");
            std::mem::take(&mut *pool)
        };
        let mut bytes = 0;
        for pooled in images {
            bytes += pooled.bytes;
            self.destroy_image_now(pooled.image);
        }
        bytes
    }

    /// Free pooled buffers and images nothing has asked for in
    /// [`idle_retention`]. The pools are a cache of what the guest churns, not
    /// a claim on memory for the session, so what it has moved past goes.
    pub(super) fn trim_idle_pools(&self) {
        let now = std::time::Instant::now();
        let idle = idle_retention();
        let expired = |last: std::time::Instant| now.saturating_duration_since(last) >= idle;
        let buffers: Vec<GpuBuffer> = {
            let mut pool = self.buffer_pool.lock().expect("buffer pool");
            let mut kept = Vec::with_capacity(pool.len());
            let mut gone = Vec::new();
            for (buffer, last_used) in pool.drain(..) {
                match expired(last_used) {
                    true => gone.push(buffer),
                    false => kept.push((buffer, last_used)),
                }
            }
            *pool = kept;
            gone
        };
        let images: Vec<PooledImage> = {
            let mut pool = self.image_pool.lock().expect("image pool");
            let mut kept = Vec::with_capacity(pool.len());
            let mut gone = Vec::new();
            for pooled in pool.drain(..) {
                match expired(pooled.last_used) {
                    true => gone.push(pooled),
                    false => kept.push(pooled),
                }
            }
            *pool = kept;
            gone
        };
        let mut bytes = 0;
        let (buffer_count, image_count) = (buffers.len(), images.len());
        for buffer in buffers {
            bytes += buffer.capacity;
            self.destroy_buffer_now(buffer);
        }
        for pooled in images {
            bytes += pooled.bytes;
            self.destroy_image_now(pooled.image);
        }
        // A spare block is memory a scene stopped using, as a pooled buffer
        // is: give it back on the same clock.
        let mut spare_bytes = 0;
        for heap in [self.buffers.get(), self.private_buffers.get()]
            .into_iter()
            .flatten()
        {
            spare_bytes += heap.trim_idle_spares(&self.device, idle);
        }
        for heap in self.private_images.iter().filter_map(OnceLock::get) {
            spare_bytes += heap.trim_idle_spares(&self.device, idle);
        }
        if spare_bytes > 0 {
            crate::stats::add(crate::stats::Counter::IdlePoolFreed, spare_bytes);
            trace(format!(
                "freed {} KiB of spare heap blocks",
                spare_bytes >> 10
            ));
        }
        if bytes > 0 {
            crate::stats::add(crate::stats::Counter::IdlePoolFreed, bytes);
            trace(format!(
                "freed {buffer_count} pooled buffers and {image_count} pooled images, {} KiB idle",
                bytes >> 10
            ));
        }
    }

    /// Release every block and pooled buffer no resource is using. Returns
    /// the bytes given back, which is zero when nothing was idle.
    pub(super) fn reclaim_device_memory(&self) -> u64 {
        // Retired resources first: their ranges must be free before a heap can
        // give an empty block back.
        let mut bytes = self.trim_buffer_pool();
        bytes += self.trim_image_pool();
        for heap in [self.buffers.get(), self.private_buffers.get()]
            .into_iter()
            .flatten()
        {
            bytes += heap.trim(&self.device);
        }
        for heap in self.private_images.iter().filter_map(OnceLock::get) {
            bytes += heap.trim(&self.device);
        }
        bytes += self.reclaim_staging_buffers();
        if bytes > 0 {
            // The snapshot which sent this allocation into reclaim still says
            // the heap is full; a retry must see what reclaiming freed.
            *self.memory_budget.lock().expect("memory budget") = None;
        }
        crate::stats::add(crate::stats::Counter::ReclaimedBytes, bytes);
        bytes
    }

    /// `VK_EXT_memory_budget`'s snapshot, refreshed at most once a second.
    /// The result is a hint for placement; an allocation still fails safely
    /// when the driver's number was wrong.
    fn memory_budget(&self) -> Option<crate::vulkan::MemoryBudgetSnapshot> {
        let mut cache = self.memory_budget.lock().expect("memory budget");
        let now = std::time::Instant::now();
        if cache
            .as_ref()
            .is_none_or(|cached| now.duration_since(cached.refreshed) >= BUDGET_REFRESH)
        {
            *cache = Some(CachedBudget {
                snapshot: crate::vulkan::memory_budget(self.physical),
                refreshed: now,
            });
        }
        cache.as_ref().and_then(|cached| cached.snapshot)
    }

    /// Whether a `bytes` allocation in a device-local type should go straight
    /// to a fallback heap. Only an enabled spill asks the budget, and only for
    /// large allocations: a small one is cheaper to try and reclaim. The
    /// budget query is cached, so this is not per-allocation driver work.
    fn device_memory_under_pressure(&self, memory_type: u32, bytes: u64) -> bool {
        if !host_memory_fallback() || bytes < BUDGET_MIN_ALLOCATION {
            return false;
        }
        let heap = self.memory.memory_types[memory_type as usize].heap_index as usize;
        if !self.memory.memory_heaps[heap]
            .flags
            .contains(vk::MemoryHeapFlags::DEVICE_LOCAL)
        {
            return false;
        }
        let Some(budget) = self.memory_budget() else {
            return false;
        };
        // `heap_usage` is this process's current use, so it is coherent with
        // the allocation about to be made. A budget-usage pair read once at
        // startup would be stale immediately.
        budget_is_short(budget.heap_budget[heap], budget.heap_usage[heap], bytes)
    }

    pub(super) fn memory_type(&self, bits: u32, wanted: vk::MemoryPropertyFlags) -> Option<u32> {
        (0..self.memory.memory_type_count).find(|index| {
            bits & (1 << index) != 0
                && self.memory.memory_types[*index as usize]
                    .property_flags
                    .contains(wanted)
        })
    }

    /// The capacity of the heap a memory type belongs to, which sizes a
    /// shared heap's default block.
    fn heap_capacity(&self, memory_type: u32) -> u64 {
        let heap = self.memory.memory_types[memory_type as usize].heap_index as usize;
        self.memory.memory_heaps[heap].size
    }

    /// Device-local memory the host cannot see where there is some, which on
    /// a discrete adapter is video memory rather than the small mappable
    /// window into it; otherwise any device-local type, otherwise any.
    fn private_memory_type(&self, bits: u32) -> Option<u32> {
        let local = vk::MemoryPropertyFlags::DEVICE_LOCAL;
        (0..self.memory.memory_type_count)
            .find(|index| {
                let flags = self.memory.memory_types[*index as usize].property_flags;
                bits & (1 << index) != 0
                    && flags.contains(local)
                    && !flags.contains(vk::MemoryPropertyFlags::HOST_VISIBLE)
            })
            .or_else(|| self.memory_type(bits, local))
            .or_else(|| self.memory_type(bits, vk::MemoryPropertyFlags::empty()))
    }

    /// A memory type a device-local image or buffer can spill into.
    pub(super) fn fallback_memory_type(&self, bits: u32, exclude: u32) -> Option<u32> {
        fallback_memory_type(&self.memory, bits, exclude)
    }

    /// A Metal buffer: host visible so `-contents` can hand the guest a
    /// pointer, and usable by every stage Metal allows a buffer in.
    ///
    /// The memory is ordinary host memory, cached where the device offers it.
    /// A heap which is host-visible *and* device-local looks like the better
    /// answer and is the worse one: on a discrete adapter that is the PCI
    /// aperture, a few hundred megabytes wide and uncached, so a game which
    /// streams its world in overruns it and every byte the guest reads back
    /// through `-contents` crosses the bus. `MTLStorageModeShared` on a Mac
    /// with a discrete GPU is system memory too.
    pub fn create_buffer(&self, length: u64) -> Result<GpuBuffer, String> {
        self.create_buffer_with(length, true, false)
    }

    /// An `MTLStorageModePrivate` buffer, in device memory.
    ///
    /// Only the device reads and writes it, and only the device should hold
    /// it: a compute pass over host memory crosses the bus for every access,
    /// which made an FFT over a few megabytes take forty milliseconds a
    /// dispatch. Its `-contents` is null, as Metal's is.
    pub fn create_private_buffer(&self, length: u64, fill: Fill) -> Result<GpuBuffer, String> {
        self.create_buffer_with(length, fill == Fill::Zero, true)
    }

    fn create_buffer_with(
        &self,
        length: u64,
        zeroed: bool,
        private: bool,
    ) -> Result<GpuBuffer, String> {
        if !private && let Some(buffer) = self.acquire_buffer(length, zeroed) {
            return Ok(buffer);
        }
        self.with_reclaim(|| self.create_buffer_once(length, zeroed, private))
    }

    fn create_buffer_once(
        &self,
        length: u64,
        zeroed: bool,
        private: bool,
    ) -> Result<GpuBuffer, String> {
        // A shared buffer is made at its size class, so it can be pooled and
        // reused for a later request no larger than the class. A private one
        // is never pooled and keeps its exact size.
        let capacity = match private {
            true => length.max(4),
            false => buffer_pool_class(length).unwrap_or(length.max(4)),
        };
        let info = vk::BufferCreateInfo::default()
            .size(capacity)
            .usage(BUFFER_USAGE)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        // SAFETY: a well-formed create info on this live device.
        let buffer = unsafe { self.device.create_buffer(&info, None) }
            .map_err(|error| format!("vkCreateBuffer failed with {error:?}"))?;
        // Nothing is bound to the buffer until the guard is taken, so every
        // failure below destroys it on the way out.
        let buffer = Guard::new(buffer, |buffer| {
            // SAFETY: a buffer of this device's which was never bound.
            unsafe { self.device.destroy_buffer(buffer, None) };
        });
        // SAFETY: the buffer was just created by this device.
        let requirements = unsafe { self.device.get_buffer_memory_requirements(*buffer) };
        let private_type = private
            .then(|| self.private_memory_type(requirements.memory_type_bits))
            .flatten();
        // Under pressure the budget can say the device-local heap is about to
        // be full, in which case a failed `vkAllocateMemory` per resource is
        // exactly the churn this avoids. The attempted-then-spilled path stays
        // as the backstop: the number is advisory. A driver which pages
        // device-local memory makes that choice itself, using the priorities
        // set here, so leave it to the driver.
        let prespill = private_type.is_some_and(|memory_type| {
            host_memory_fallback()
                && !self.pageable_memory
                && self.host_fallback_admits(requirements.size)
                && self.device_memory_under_pressure(memory_type, requirements.size)
        });
        let mut host_fallback = prespill;
        let mut heap = if private && prespill {
            self.fallback_buffer_heap(requirements.memory_type_bits, private_type)?
        } else if private {
            match self.private_buffer_heap(requirements.memory_type_bits) {
                Ok(heap) => heap,
                Err(_reason)
                    if host_memory_fallback() && self.host_fallback_admits(requirements.size) =>
                {
                    host_fallback = true;
                    self.fallback_buffer_heap(requirements.memory_type_bits, private_type)?
                }
                Err(reason) => {
                    if host_memory_fallback() {
                        self.spill_refused(requirements.size);
                    }
                    return Err(reason);
                }
            }
        } else {
            self.buffer_heap(requirements.memory_type_bits)?
        };
        let mut allocation = heap.allocate(&self.device, requirements.size, requirements.alignment);
        if allocation.is_err() && private && host_fallback {
            // The budget was wrong, or the host heap is full: the device-local
            // heap is still worth trying before failing the guest.
            let local = self.private_buffer_heap(requirements.memory_type_bits)?;
            if let Ok(local_allocation) =
                local.allocate(&self.device, requirements.size, requirements.alignment)
            {
                heap = local;
                host_fallback = false;
                allocation = Ok(local_allocation);
            }
        }
        if allocation.is_err() && private && !host_fallback && host_memory_fallback() {
            if self.host_fallback_admits(requirements.size) {
                let host =
                    self.fallback_buffer_heap(requirements.memory_type_bits, private_type)?;
                if let Ok(host_allocation) =
                    host.allocate(&self.device, requirements.size, requirements.alignment)
                {
                    heap = host;
                    host_fallback = true;
                    allocation = Ok(host_allocation);
                }
            } else {
                self.spill_refused(requirements.size);
            }
        }
        let allocation = allocation?;
        let allocation = Guard::new(allocation, |allocation| {
            heap.free(&self.device, allocation);
        });
        // SAFETY: a fresh, unbound buffer and a range nothing else holds.
        unsafe {
            self.device
                .bind_buffer_memory(*buffer, allocation.memory, allocation.offset())
        }
        .map_err(|error| format!("vkBindBufferMemory failed with {error:?}"))?;
        if host_fallback {
            if !self.reserve_host_fallback(allocation.size()) {
                self.spill_refused(allocation.size());
                return Err("system-memory fallback limit reached".into());
            }
            crate::stats::count(match prespill {
                true => crate::stats::Counter::Prespill,
                false => crate::stats::Counter::SpillAfterFailure,
            });
            self.note_host_fallback(allocation.size());
        }
        let (buffer, allocation) = (buffer.take(), allocation.take());
        // A guest which reads a fresh buffer before writing it must not see the
        // bytes of a buffer this block last held. Memory the driver has just
        // handed over is already zero, and during a streaming burst - which is
        // where this matters, because it is gigabytes a second - almost all of
        // it is, so only a reused range is written over.
        let gpu_buffer = GpuBuffer {
            buffer,
            allocation,
            // A private buffer which spilled into host memory still reads as
            // `nil` from `-contents`, as a private one does on a Mac.
            contents: match private {
                true => std::ptr::null_mut(),
                false => allocation.contents,
            },
            length,
            capacity,
            private,
            host_fallback,
            placement: None,
        };
        if zeroed && !allocation.pristine {
            if allocation.contents.is_null() {
                // Unmapped, so the device zeroes it ahead of any work which
                // could read it.
                let filled = self.defer(|gpu, batch| {
                    batch.touch_buffer(gpu, buffer, None);
                    // SAFETY: the batch is recording, and the buffer lives
                    // until it has run: see `destroy_buffer`.
                    unsafe {
                        gpu.device.cmd_fill_buffer(
                            batch.command_buffer(),
                            buffer,
                            0,
                            vk::WHOLE_SIZE,
                            0,
                        )
                    };
                    Ok(())
                });
                if let Err(reason) = filled {
                    self.destroy_buffer(gpu_buffer);
                    return Err(reason);
                }
            } else {
                // SAFETY: the mapping covers this whole range.
                crate::stats::timed(crate::stats::Counter::BufferZeroMicros, || unsafe {
                    std::ptr::write_bytes(allocation.contents, 0, length as usize)
                });
            }
        }
        Ok(gpu_buffer)
    }

    /// Copy `bytes` into the start of a buffer the host cannot map, ahead of
    /// whatever is submitted next.
    pub fn upload_to_private(&self, buffer: &GpuBuffer, bytes: &[u8]) -> Result<(), String> {
        let length = (bytes.len() as u64).min(buffer.length);
        if length == 0 {
            return Ok(());
        }
        let target = buffer.buffer;
        self.defer(|gpu, batch| {
            let (staging, offset) = batch.stage(gpu, &bytes[..length as usize], 4)?;
            batch.touch_buffer(gpu, target, buffer.placement.as_deref());
            let region = vk::BufferCopy::default()
                .src_offset(offset)
                .dst_offset(0)
                .size(length);
            // SAFETY: the batch is recording; both buffers outlive it.
            unsafe {
                gpu.device
                    .cmd_copy_buffer(batch.command_buffer(), staging, target, &[region])
            };
            Ok(())
        })
    }

    /// A host-visible buffer whose bytes the caller overwrites in full before
    /// the device reads them, so a reused range is not zeroed first.
    pub fn create_staging_buffer(&self, length: u64) -> Result<GpuBuffer, String> {
        self.create_buffer_with(length, false, false)
    }

    /// Destroy a buffer this device made and return its range to the heap.
    ///
    /// The caller must have waited for every submission which referred to it.
    ///
    /// A private buffer a deferred transfer still names is kept until the
    /// device has run that transfer.
    pub fn destroy_buffer(&self, buffer: GpuBuffer) {
        let buffer = match buffer.private {
            true => match self.defer_buffer_destruction(buffer) {
                Some(buffer) => buffer,
                None => return,
            },
            false => buffer,
        };
        if let Err(buffer) = self.recycle_buffer(buffer) {
            self.destroy_buffer_now(buffer);
        }
    }

    pub(super) fn destroy_buffer_now(&self, buffer: GpuBuffer) {
        self.forget_viewed_buffer(buffer.buffer);
        if buffer.host_fallback {
            self.release_host_fallback(buffer.allocation.size());
        }
        // SAFETY: the caller guarantees the buffer is idle.
        unsafe { self.device.destroy_buffer(buffer.buffer, None) };
        let heap = match (buffer.private, buffer.host_fallback) {
            (true, true) => self.fallback_buffers.get(),
            (true, false) => self.private_buffers.get(),
            _ => self.buffers.get(),
        };
        if let Some(heap) = heap {
            heap.free(&self.device, buffer.allocation);
        }
        // Only now that the buffer is gone may its heap's memory go.
        drop(buffer.placement);
    }

    /// What the buffer and image heaps hold, for `ROSEMARY_METAL_STATS`:
    /// blocks, their size, the free part of it, the largest free range, and
    /// how often a request meant for a shared block found only fragments, or
    /// `None` while every heap is empty. Held minus free is what live
    /// resources occupy, so a heap that grows while little of it is free is a
    /// guest holding resources, and one that grows while much is free is
    /// fragmentation.
    pub fn heap_report(&self) -> Option<String> {
        let shared = self.buffers.get().map_or(Usage::default(), Heap::usage);
        let private = self
            .private_buffers
            .get()
            .map_or(Usage::default(), Heap::usage);
        let images = self
            .private_images
            .iter()
            .filter_map(OnceLock::get)
            .map(Heap::usage)
            .fold(Usage::default(), |mut sum, usage| {
                sum.blocks += usage.blocks;
                sum.bytes += usage.bytes;
                sum.free += usage.free;
                sum.largest_free = sum.largest_free.max(usage.largest_free);
                sum.failed_large_requests += usage.failed_large_requests;
                sum
            });
        let imported = self
            .host_imported
            .load(std::sync::atomic::Ordering::Relaxed);
        let fallback = self.host_fallback_live.load(Ordering::Relaxed);
        if shared.blocks + private.blocks + images.blocks == 0 && imported == 0 && fallback == 0 {
            return None;
        }
        let pooled = {
            let pool = self.image_pool.lock().expect("image pool");
            let bytes: u64 = pool.iter().map(|pooled| pooled.bytes).sum();
            format!("{}/{}MiB", pool.len(), bytes >> 20)
        };
        let usage = |usage: Usage| {
            format!(
                "{}/{}MiB/{}MiB/{}MiB/{}",
                usage.blocks,
                usage.bytes >> 20,
                usage.free >> 20,
                usage.largest_free >> 20,
                usage.failed_large_requests,
            )
        };
        let vram = self.memory_budget().map(|budget| {
            let mut used = 0;
            let mut capacity = 0;
            for (index, heap) in self.memory.memory_heaps[..self.memory.memory_heap_count as usize]
                .iter()
                .enumerate()
            {
                if heap.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL) {
                    let allowed = budget.heap_budget[index];
                    capacity += allowed;
                    used += budget.heap_usage[index].min(allowed);
                }
            }
            format!(
                " vram_used={}MiB vram_budget={}MiB",
                used >> 20,
                capacity >> 20
            )
        });
        let pageable = match self.pageable_memory {
            true => " pageable=1",
            false => " pageable=0",
        };
        Some(format!(
            "shared_heap(blocks/held/free/largest/failed)={} private_heap={} image_heap={} image_pool={} host_imported={}MiB host_fallback={}MiB/{}MiB{}{}",
            usage(shared),
            usage(private),
            usage(images),
            pooled,
            imported >> 20,
            fallback >> 20,
            self.host_fallback_limit >> 20,
            pageable,
            vram.as_deref().unwrap_or_default(),
        ))
    }

    /// The heap every Metal buffer is cut from.
    ///
    /// One heap, not one per requirement mask: every buffer this crate makes is
    /// created with the same usage flags, so every one of them reports the same
    /// admissible memory types.
    fn buffer_heap(&self, bits: u32) -> Result<&Heap, String> {
        if let Some(heap) = self.buffers.get() {
            return Ok(heap);
        }
        let host = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let index = self
            .memory_type(bits, host | vk::MemoryPropertyFlags::HOST_CACHED)
            .or_else(|| self.memory_type(bits, host))
            .ok_or("no Vulkan memory type is host visible and coherent")?;
        Ok(self.buffers.get_or_init(|| {
            Heap::new(index, true, self.heap_capacity(index), BlockSizing::Shared)
                .with_priority(self.priority(PRIORITY_STAGING))
        }))
    }

    /// The heap private buffers are cut from, of `private_memory_type`.
    /// Every buffer reports the same admissible types, so one heap serves.
    fn private_buffer_heap(&self, bits: u32) -> Result<&Heap, String> {
        if let Some(heap) = self.private_buffers.get() {
            return Ok(heap);
        }
        let index = self
            .private_memory_type(bits)
            .ok_or("no Vulkan memory type admits a private buffer")?;
        Ok(self.private_buffers.get_or_init(|| {
            Heap::new(index, false, self.heap_capacity(index), BlockSizing::Shared)
                .with_priority(self.priority(PRIORITY_BUFFER))
        }))
    }

    /// The heap private buffers spill into: a system-memory type outside the
    /// device-local heap which failed. One block per buffer means the fallback
    /// limit accounts for exactly the bytes held, and a free gives the block
    /// back rather than leaving a spare one behind.
    fn fallback_buffer_heap(&self, bits: u32, device_local: Option<u32>) -> Result<&Heap, String> {
        if let Some(heap) = self.fallback_buffers.get() {
            return Ok(heap);
        }
        let host = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let index = match device_local {
            Some(device_local) => self.fallback_memory_type(bits, device_local),
            None => self
                .memory_type(bits, host | vk::MemoryPropertyFlags::HOST_CACHED)
                .or_else(|| self.memory_type(bits, host)),
        }
        .ok_or("no system-memory Vulkan memory type admits a private buffer")?;
        Ok(self
            .fallback_buffers
            .get_or_init(|| Heap::new(index, false, self.heap_capacity(index), BlockSizing::Exact)))
    }

    /// Hold off a resource move while a bind claims the object it is about to
    /// read a handle from, and count references command buffers and one-shot
    /// readbacks hold until the device has finished with a recorded handle.
    pub(crate) fn pin_resources(&self) -> MutexGuard<'_, DeviceReaders> {
        self.pin.lock().expect("resource pin")
    }

    /// Whether a command buffer or one-shot readback still holds `object`, and
    /// so recorded a handle which must not be replaced yet.
    pub(crate) fn has_device_readers(&self, object: Id) -> bool {
        self.pin_resources().contains(object)
    }

    /// Release the references `objects` held, once the work which recorded
    /// their handles has completed or will never run.
    pub(crate) fn release_device_readers<I: IntoIterator<Item = Id>>(&self, objects: I) {
        let mut pin = self.pin_resources();
        for object in objects {
            pin.remove(object);
        }
    }

    /// Whether `bytes` could be taken back into a device-local heap now. The
    /// budget is advisory; a recreate which fails just leaves the resource
    /// where it is.
    fn device_memory_can_take(&self, bytes: u64) -> bool {
        if !host_memory_fallback() || bytes < PROMOTE_MIN_ALLOCATION {
            return false;
        }
        let Some(budget) = self.memory_budget() else {
            return false;
        };
        (0..self.memory.memory_heap_count as usize).any(|index| {
            self.memory.memory_heaps[index]
                .flags
                .contains(vk::MemoryHeapFlags::DEVICE_LOCAL)
                && !budget_is_short(budget.heap_budget[index], budget.heap_usage[index], bytes)
        })
    }

    /// Mark `object` as used so a sweep does not return it to system memory
    /// while the guest still wants it. A texture view or buffer view keeps a
    /// reference which makes its owner unmovable on its own.
    pub(crate) fn note_promoted_use(&self, object: Id) {
        if self.promoted_count.load(Ordering::Relaxed) == 0 {
            return;
        }
        if let Some(entry) = self
            .promoted
            .lock()
            .expect("promoted resources")
            .get_mut(&(object as usize))
        {
            entry.last_used = now_millis();
        }
    }

    /// Seed the registry for a test which exercises the move itself, without
    /// filling video memory until an allocation spills on its own.
    #[cfg(test)]
    pub(crate) fn register_promoted_for_test(&self, object: Id, kind: PromotedKind) {
        self.register_promoted(object, kind);
    }

    #[cfg(test)]
    pub(crate) fn sweep_promoted_for_test(&self) {
        self.sweep_promoted();
    }

    #[cfg(test)]
    pub(crate) fn device_memory_can_take_for_test(&self, bytes: u64) -> bool {
        self.device_memory_can_take(bytes)
    }

    fn register_promoted(&self, object: Id, kind: PromotedKind) {
        let mut promoted = self.promoted.lock().expect("promoted resources");
        if promoted.contains_key(&(object as usize)) {
            return;
        }
        promoted.insert(
            object as usize,
            PromotedResource {
                object: objc::arc::retain(object) as usize,
                kind,
                last_used: now_millis(),
            },
        );
        self.promoted_count.fetch_add(1, Ordering::Relaxed);
    }

    pub(super) fn note_viewed_image(&self, image: vk::Image) {
        if image != vk::Image::null() {
            *self
                .viewed_images
                .lock()
                .expect("viewed images")
                .entry(image)
                .or_default() += 1;
        }
    }

    pub(super) fn forget_viewed_image(&self, image: vk::Image) {
        if image == vk::Image::null() {
            return;
        }
        let mut viewed = self.viewed_images.lock().expect("viewed images");
        if let Some(count) = viewed.get_mut(&image) {
            *count -= 1;
            if *count == 0 {
                viewed.remove(&image);
            }
        }
    }

    pub(crate) fn note_viewed_buffer(&self, buffer: vk::Buffer) {
        if buffer != vk::Buffer::null() {
            *self
                .viewed_buffers
                .lock()
                .expect("viewed buffers")
                .entry(buffer)
                .or_default() += 1;
        }
    }

    pub(crate) fn forget_viewed_buffer(&self, buffer: vk::Buffer) {
        if buffer == vk::Buffer::null() {
            return;
        }
        let mut viewed = self.viewed_buffers.lock().expect("viewed buffers");
        if let Some(count) = viewed.get_mut(&buffer) {
            *count -= 1;
            if *count == 0 {
                viewed.remove(&buffer);
            }
        }
    }

    fn image_has_view(&self, image: vk::Image) -> bool {
        self.viewed_images
            .lock()
            .expect("viewed images")
            .contains_key(&image)
    }

    fn buffer_has_view(&self, buffer: vk::Buffer) -> bool {
        self.viewed_buffers
            .lock()
            .expect("viewed buffers")
            .contains_key(&buffer)
    }

    /// Destroy a texture's cached attachment views, which name the image about
    /// to be replaced. The caller holds the resource pin and has checked that
    /// no command buffer still refers to the texture.
    fn destroy_attachment_views(&self, views: &AttachmentViews) {
        let views = std::mem::take(&mut *views.lock().expect("texture attachment views"));
        for (_, view) in views {
            // SAFETY: the pin is held and nothing retained the texture, so no
            // recorded work names this view.
            unsafe { self.device.destroy_image_view(view, None) };
        }
    }

    /// A private buffer bound into system memory, for a resource returning to
    /// a spill. Its bytes are copied into it by a deferred batch.
    fn create_fallback_buffer(&self, length: u64) -> Result<GpuBuffer, String> {
        let capacity = length.max(4);
        let info = vk::BufferCreateInfo::default()
            .size(capacity)
            .usage(BUFFER_USAGE)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        // SAFETY: a well-formed create info on this live device.
        let buffer = unsafe { self.device.create_buffer(&info, None) }
            .map_err(|error| format!("vkCreateBuffer failed with {error:?}"))?;
        let buffer = Guard::new(buffer, |buffer| {
            // SAFETY: a buffer of this device's which was never bound.
            unsafe { self.device.destroy_buffer(buffer, None) };
        });
        // SAFETY: the buffer was just created by this device.
        let requirements = unsafe { self.device.get_buffer_memory_requirements(*buffer) };
        let heap = self.fallback_buffer_heap(
            requirements.memory_type_bits,
            self.private_memory_type(requirements.memory_type_bits),
        )?;
        let allocation = heap.allocate(&self.device, requirements.size, requirements.alignment)?;
        // Reserve what the block actually holds, which is what freeing it
        // gives back, so the fallback budget stays exact.
        let reserved = allocation.size();
        if !self.reserve_host_fallback(reserved) {
            heap.free(&self.device, allocation);
            self.spill_refused(reserved);
            return Err("system-memory fallback limit reached".into());
        }
        // SAFETY: a fresh, unbound buffer and a range nothing else holds.
        if let Err(error) = unsafe {
            self.device
                .bind_buffer_memory(*buffer, allocation.memory, allocation.offset())
        } {
            heap.free(&self.device, allocation);
            self.release_host_fallback(reserved);
            return Err(format!("vkBindBufferMemory failed with {error:?}"));
        }
        self.note_host_fallback(reserved);
        Ok(GpuBuffer {
            buffer: buffer.take(),
            allocation,
            // A private buffer reads as `nil` from `-contents` wherever it is
            // bound, as on a Mac.
            contents: std::ptr::null_mut(),
            length,
            capacity,
            private: true,
            host_fallback: true,
            placement: None,
        })
    }

    /// Move a spilled private buffer back into device memory, unless a command
    /// buffer still holds it or the budget has no room. Its bytes are copied by
    /// the deferred batch, which the next submission runs before the work that
    /// will use the promoted handle.
    pub(crate) fn promote_buffer(&self, object: Id, buffer: &mut GpuBuffer) -> bool {
        if !buffer.host_fallback
            || buffer.placement.is_some()
            || buffer.length < PROMOTE_MIN_ALLOCATION
        {
            return false;
        }
        let kib = buffer.length >> 10;
        if self.buffer_has_view(buffer.buffer) {
            trace_once(format!(
                "buffer of {kib} KiB stays in system memory: a view names it"
            ));
            return false;
        }
        let Ok(_mover) = self.mover.try_lock() else {
            return false;
        };
        if !buffer.host_fallback || !self.device_memory_can_take(buffer.length) {
            trace_once(format!(
                "buffer of {kib} KiB stays in system memory: no device memory budget"
            ));
            return false;
        }
        // A command buffer or one-shot readback holds a reference to every
        // object it reads a handle from. One held here means a handle recorded
        // by work not yet finished would be replaced.
        if self.has_device_readers(object) {
            trace_once(format!(
                "buffer of {kib} KiB stays in system memory: a command buffer still names it"
            ));
            return false;
        }
        let replacement = match self.create_private_buffer(buffer.length, Fill::Overwritten) {
            Ok(replacement) if !replacement.host_fallback => replacement,
            Ok(spilled) => {
                self.destroy_buffer(spilled);
                return false;
            }
            Err(_) => return false,
        };
        // Record the copy before the swap, so a submission which begins in
        // between cannot run with the replacement still unfilled.
        let copied = self.defer(|gpu, batch| {
            batch.touch_buffer(gpu, buffer.buffer, None);
            batch.touch_buffer(gpu, replacement.buffer, None);
            let region = vk::BufferCopy::default().size(buffer.length);
            // SAFETY: the batch is recording, both buffers outlive it, and the
            // copy is inside both of their lengths.
            unsafe {
                gpu.device.cmd_copy_buffer(
                    batch.command_buffer(),
                    buffer.buffer,
                    replacement.buffer,
                    &[region],
                )
            };
            Ok(())
        });
        if copied.is_err() {
            self.destroy_buffer(replacement);
            return false;
        }
        {
            // A bind which claims the object holds `pin` too, so it either
            // retained before this check or reads the new handle after the
            // swap, never the old one.
            let pin = self.pin_resources();
            // A view made since the check above sees through the handle about
            // to go, so it cannot move either.
            if pin.contains(object) || self.buffer_has_view(buffer.buffer) {
                drop(pin);
                self.destroy_buffer(replacement);
                trace_once(format!(
                    "buffer of {kib} KiB stays in system memory: a command buffer just named it"
                ));
                return false;
            }
            let old = std::mem::replace(buffer, replacement);
            drop(pin);
            self.destroy_buffer(old);
        }
        self.register_promoted(object, PromotedKind::Buffer);
        crate::stats::count(crate::stats::Counter::Promoted);
        trace(format!(
            "promoted buffer of {} KiB back into device memory",
            buffer.length >> 10
        ));
        true
    }

    /// Return a promoted buffer to system memory, so its device memory goes
    /// back to the budget. The guest may bind it again at any time, which
    /// promotes it again if there is room.
    fn demote_buffer(&self, entry: &PromotedResource, buffer: &mut GpuBuffer) -> bool {
        if buffer.host_fallback || buffer.placement.is_some() || buffer.length == 0 {
            return false;
        }
        let replacement = match self.create_fallback_buffer(buffer.length) {
            Ok(replacement) => replacement,
            Err(_) => return false,
        };
        let copied = self.defer(|gpu, batch| {
            batch.touch_buffer(gpu, buffer.buffer, None);
            batch.touch_buffer(gpu, replacement.buffer, None);
            let region = vk::BufferCopy::default().size(buffer.length);
            // SAFETY: the batch is recording, both buffers outlive it, and the
            // copy is inside both of their lengths.
            unsafe {
                gpu.device.cmd_copy_buffer(
                    batch.command_buffer(),
                    buffer.buffer,
                    replacement.buffer,
                    &[region],
                )
            };
            Ok(())
        });
        if copied.is_err() {
            self.destroy_buffer(replacement);
            return false;
        }
        {
            let pin = self.pin_resources();
            // A command buffer which named it, or a view which sees through
            // it, would keep the handle in use. The guest's own references do
            // not: it may rebind the resource, which promotes it again.
            if pin.contains(entry.object as Id) || self.buffer_has_view(buffer.buffer) {
                drop(pin);
                self.destroy_buffer(replacement);
                return false;
            }
            let old = std::mem::replace(buffer, replacement);
            drop(pin);
            self.destroy_buffer(old);
        }
        trace(format!(
            "returned buffer of {} KiB to system memory",
            buffer.length >> 10
        ));
        true
    }

    /// Move a spilled image back into device memory under the same conditions
    /// as [`Self::promote_buffer`]. `description` is the one the image was
    /// made from, which the replacement is made from too.
    pub(crate) fn promote_image(
        &self,
        object: Id,
        image: &mut GpuImage,
        description: &ImageDescription,
        views: &AttachmentViews,
    ) -> bool {
        if image.host_fallback_bytes < PROMOTE_MIN_ALLOCATION
            || image.placement.is_some()
            || image.samples != vk::SampleCountFlags::TYPE_1
        {
            return false;
        }
        let kib = image.host_fallback_bytes >> 10;
        if image.host_fallback_bytes == 0 {
            return false;
        }
        let Ok(_mover) = self.mover.try_lock() else {
            return false;
        };
        if !self.device_memory_can_take(image.host_fallback_bytes) {
            trace_once(format!(
                "texture of {kib} KiB stays in system memory: no device memory budget"
            ));
            return false;
        }
        if self.image_has_view(image.image) {
            trace_once(format!(
                "texture of {kib} KiB stays in system memory: a view names it"
            ));
            return false;
        }
        if self.has_device_readers(object) {
            trace_once(format!(
                "texture of {kib} KiB stays in system memory: a command buffer still names it"
            ));
            return false;
        }
        let bytes = image.host_fallback_bytes;
        let replacement = match self.create_image(description) {
            Ok(replacement)
                if replacement.host_fallback_bytes == 0 && replacement.placement.is_none() =>
            {
                replacement
            }
            Ok(spilled) => {
                self.destroy_image(spilled);
                return false;
            }
            Err(_) => return false,
        };
        let copies = image_copy_regions(image);
        let copied = self.defer(|gpu, batch| {
            batch.touch_image(gpu, image.image);
            batch.touch_image(gpu, replacement.image);
            // SAFETY: the batch is recording, both images outlive it, and every
            // region is inside both images at the same level and layer.
            unsafe {
                gpu.device.cmd_copy_image(
                    batch.command_buffer(),
                    image.image,
                    vk::ImageLayout::GENERAL,
                    replacement.image,
                    vk::ImageLayout::GENERAL,
                    &copies,
                )
            };
            Ok(())
        });
        if copied.is_err() {
            self.destroy_image(replacement);
            return false;
        }
        {
            let pin = self.pin_resources();
            // No command buffer or view may still name the image, and no view
            // may see through it, now that the pin is held.
            if pin.contains(object) || self.image_has_view(image.image) {
                drop(pin);
                self.destroy_image(replacement);
                trace_once(format!(
                    "texture of {kib} KiB stays in system memory: a command buffer just named it"
                ));
                return false;
            }
            // The views see through the image about to go; nothing recorded
            // names one, or the reader count would have been higher.
            self.destroy_attachment_views(views);
            let old = std::mem::replace(image, replacement);
            drop(pin);
            self.destroy_image(old);
        }
        self.register_promoted(object, PromotedKind::Texture);
        crate::stats::count(crate::stats::Counter::Promoted);
        trace(format!(
            "promoted texture of {} KiB back into device memory",
            bytes >> 10
        ));
        true
    }

    /// Return a promoted image to system memory under the same conditions as
    /// [`Self::demote_buffer`]. `description` is the one it was made from.
    pub(crate) fn demote_image(
        &self,
        entry: &PromotedResource,
        image: &mut GpuImage,
        description: &ImageDescription,
        views: &AttachmentViews,
    ) -> bool {
        if image.host_fallback_bytes > 0
            || image.placement.is_some()
            || image.image == vk::Image::null()
            || image.samples != vk::SampleCountFlags::TYPE_1
        {
            return false;
        }
        let replacement = match self.create_fallback_image(description) {
            Ok(replacement) => replacement,
            Err(_) => return false,
        };
        let copies = image_copy_regions(image);
        let copied = self.defer(|gpu, batch| {
            batch.touch_image(gpu, image.image);
            batch.touch_image(gpu, replacement.image);
            // SAFETY: the batch is recording, both images outlive it, and every
            // region is inside both images at the same level and layer.
            unsafe {
                gpu.device.cmd_copy_image(
                    batch.command_buffer(),
                    image.image,
                    vk::ImageLayout::GENERAL,
                    replacement.image,
                    vk::ImageLayout::GENERAL,
                    &copies,
                )
            };
            Ok(())
        });
        if copied.is_err() {
            self.destroy_image(replacement);
            return false;
        }
        {
            let pin = self.pin_resources();
            // A command buffer which named it, or a view which sees through
            // it, keeps the handle in use. The guest's own references do not:
            // binding it again promotes it if there is room.
            if pin.contains(entry.object as Id) || self.image_has_view(image.image) {
                drop(pin);
                self.destroy_image(replacement);
                return false;
            }
            self.destroy_attachment_views(views);
            let old = std::mem::replace(image, replacement);
            drop(pin);
            self.destroy_image(old);
        }
        trace(format!(
            "returned texture of {} KiB to system memory",
            image.host_fallback_bytes >> 10
        ));
        true
    }

    /// Return promoted resources which the guest has not used for
    /// [`IDLE_RETENTION`] to system memory, and free the ones it has let go.
    /// Runs from the same periodic trim as the staging pool, since any one
    /// guest submission is soon enough.
    pub(super) fn sweep_promoted(&self) {
        if self.promoted_count.load(Ordering::Relaxed) == 0 {
            return;
        }
        let Ok(_mover) = self.mover.try_lock() else {
            return;
        };
        let idle = idle_retention().as_millis() as u64;
        let now = now_millis();
        let entries: Vec<PromotedResource> = {
            let mut promoted = self.promoted.lock().expect("promoted resources");
            self.promoted_count.store(0, Ordering::Relaxed);
            promoted.drain().map(|(_, entry)| entry).collect()
        };
        let mut keep = Vec::new();
        for mut entry in entries {
            let object = entry.object as Id;
            // A command buffer still naming it keeps it in use, however long
            // ago the guest last bound it.
            if self.has_device_readers(object) {
                keep.push(entry);
                continue;
            }
            // The registry held the last reference: the guest is done with it,
            // and releasing that reference runs its deallocation.
            if objc::arc::retain_count(object) <= 1 {
                objc::arc::release(object);
                continue;
            }
            if now.saturating_sub(entry.last_used) < idle {
                keep.push(entry);
                continue;
            }
            let demoted = match entry.kind {
                PromotedKind::Buffer => {
                    // SAFETY: the registry holds a reference, and nothing
                    // recorded names the buffer (it would be a reader).
                    let body = unsafe { object::body::<crate::resource::Buffer>(object) };
                    !self.buffer_has_view(body.inner.buffer)
                        && self.demote_buffer(&entry, &mut body.inner)
                }
                PromotedKind::Texture => {
                    // SAFETY: as above; a texture view would have been caught
                    // by `image_has_view` or the reader count.
                    let body = unsafe { object::body::<crate::resource::Texture>(object) };
                    body.demote(&entry)
                }
            };
            if demoted {
                objc::arc::release(object);
                crate::stats::count(crate::stats::Counter::Demoted);
            } else {
                // A demotion which could not proceed waits another idle
                // period rather than retrying on every tick.
                entry.last_used = now;
                keep.push(entry);
            }
        }
        if keep.is_empty() {
            return;
        }
        let mut promoted = self.promoted.lock().expect("promoted resources");
        for entry in keep {
            promoted.insert(entry.object, entry);
            self.promoted_count.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// What `image` needs, and whether the driver prefers or requires it to
    /// have memory of its own.
    fn image_memory_requirements(&self, image: vk::Image) -> (vk::MemoryRequirements, bool) {
        let mut dedicated = vk::MemoryDedicatedRequirements::default();
        let mut requirements = vk::MemoryRequirements2::default().push_next(&mut dedicated);
        let info = vk::ImageMemoryRequirementsInfo2::default().image(image);
        // SAFETY: an image of this device's, and a well-formed query chain.
        unsafe {
            self.device
                .get_image_memory_requirements2(&info, &mut requirements)
        };
        let requirements = requirements.memory_requirements;
        let dedicated = dedicated.prefers_dedicated_allocation == vk::TRUE
            || dedicated.requires_dedicated_allocation == vk::TRUE;
        (requirements, dedicated)
    }

    /// Bind a fresh image into a range of the private-image heap, or into
    /// memory of its own where the driver asks for that or the heap cannot
    /// grow.
    fn bind_private_image(
        &self,
        image: vk::Image,
        requirements: &vk::MemoryRequirements,
        dedicated: bool,
        usage: vk::ImageUsageFlags,
    ) -> Result<ImageMemory, String> {
        let memory_type = self
            .private_memory_type(requirements.memory_type_bits)
            .ok_or("no Vulkan memory type admits the texture")?;
        let priority = self.image_priority(usage);
        let spill = |memory_type: u32| -> Result<ImageMemory, String> {
            if !self.reserve_host_fallback(requirements.size) {
                self.spill_refused(requirements.size);
                return Err("system-memory fallback limit reached".into());
            }
            match self.bind_image_to(image, requirements, dedicated, memory_type, None) {
                Ok((memory, heap)) => Ok(ImageMemory {
                    memory,
                    heap,
                    fallback_bytes: requirements.size,
                }),
                Err(reason) => {
                    self.release_host_fallback(requirements.size);
                    Err(reason)
                }
            }
        };
        // The same budget hint as a private buffer, but only for a sampled
        // texture: an attachment is the one resource whose spill is felt in
        // every frame. A failed pre-spill falls through to device-local,
        // since the hint can be stale. As for a buffer, a pageable driver
        // chooses for itself.
        if host_memory_fallback()
            && !self.pageable_memory
            && self.host_fallback_admits(requirements.size)
            && image_spill_preferred(usage)
            && self.device_memory_under_pressure(memory_type, requirements.size)
            && let Some(fallback) =
                self.fallback_memory_type(requirements.memory_type_bits, memory_type)
            && let Ok(binding) = spill(fallback)
        {
            crate::stats::count(crate::stats::Counter::Prespill);
            self.note_host_fallback(requirements.size);
            return Ok(binding);
        }
        match self.bind_image_to(image, requirements, dedicated, memory_type, priority) {
            Ok((memory, heap)) => Ok(ImageMemory {
                memory,
                heap,
                fallback_bytes: 0,
            }),
            Err(reason)
                if host_memory_fallback() && self.host_fallback_admits(requirements.size) =>
            {
                let Some(fallback) =
                    self.fallback_memory_type(requirements.memory_type_bits, memory_type)
                else {
                    return Err(reason);
                };
                match spill(fallback) {
                    Ok(binding) => {
                        crate::stats::count(crate::stats::Counter::SpillAfterFailure);
                        self.note_host_fallback(requirements.size);
                        Ok(binding)
                    }
                    Err(fallback) => Err(format!(
                        "{reason}; system-memory fallback failed with {fallback}"
                    )),
                }
            }
            Err(reason) => {
                if host_memory_fallback() {
                    self.spill_refused(requirements.size);
                }
                Err(reason)
            }
        }
    }

    /// Bind an image into system memory, for a texture returning to a spill.
    /// The fallback limit holds the same reservation a failed allocation's
    /// spill would, so a demotion cannot push the guest past it.
    fn bind_fallback_image(
        &self,
        image: vk::Image,
        requirements: &vk::MemoryRequirements,
        dedicated: bool,
    ) -> Result<ImageMemory, String> {
        let local = self
            .private_memory_type(requirements.memory_type_bits)
            .ok_or("no Vulkan memory type admits the texture")?;
        let fallback = self
            .fallback_memory_type(requirements.memory_type_bits, local)
            .ok_or("no system-memory Vulkan memory type admits the texture")?;
        if !self.reserve_host_fallback(requirements.size) {
            self.spill_refused(requirements.size);
            return Err("system-memory fallback limit reached".into());
        }
        match self.bind_image_to(image, requirements, dedicated, fallback, None) {
            Ok((memory, heap)) => {
                self.note_host_fallback(requirements.size);
                Ok(ImageMemory {
                    memory,
                    heap,
                    fallback_bytes: requirements.size,
                })
            }
            Err(reason) => {
                self.release_host_fallback(requirements.size);
                Err(reason)
            }
        }
    }

    fn bind_image_to(
        &self,
        image: vk::Image,
        requirements: &vk::MemoryRequirements,
        dedicated: bool,
        memory_type: u32,
        priority: Option<f32>,
    ) -> Result<(Option<vk::DeviceMemory>, Option<(u32, Allocation)>), String> {
        let heap = &self.private_images[memory_type as usize];
        let heap = heap.get_or_init(|| {
            // A system-memory type holds a spilled image, whose size the host
            // fallback budget accounts for. An exact block makes that figure
            // the memory held, and gives it back as soon as the image goes;
            // device-local images share class blocks as before.
            let local = self.memory.memory_heaps
                [self.memory.memory_types[memory_type as usize].heap_index as usize]
                .flags
                .contains(vk::MemoryHeapFlags::DEVICE_LOCAL);
            let sizing = match local {
                true => BlockSizing::Images,
                false => BlockSizing::Exact,
            };
            Heap::new(memory_type, false, self.heap_capacity(memory_type), sizing)
                .with_priority(self.priority(PRIORITY_IMAGE))
        });
        // A heap which cannot allocate another block may still leave room
        // for an allocation of exactly this image's size.
        let pooled = match dedicated {
            true => None,
            false => heap
                .allocate(&self.device, requirements.size, requirements.alignment)
                .ok(),
        };
        if let Some(allocation) = pooled {
            let allocation = Guard::new(allocation, |allocation| {
                heap.free(&self.device, allocation);
            });
            // SAFETY: a fresh, unbound image and a range nothing else holds.
            unsafe {
                self.device
                    .bind_image_memory(image, allocation.memory, allocation.offset())
            }
            .map_err(|error| format!("vkBindImageMemory failed with {error:?}"))?;
            return Ok((None, Some((memory_type, allocation.take()))));
        }
        let mut dedicated = vk::MemoryDedicatedAllocateInfo::default().image(image);
        let info = vk::MemoryAllocateInfo::default()
            .allocation_size(requirements.size)
            .memory_type_index(memory_type)
            .push_next(&mut dedicated);
        let mut priority_info = vk::MemoryPriorityAllocateInfoEXT::default();
        let info = match priority {
            Some(value) => {
                priority_info.priority = value;
                info.push_next(&mut priority_info)
            }
            None => info,
        };
        // SAFETY: a well-formed allocation on this live device, dedicated to
        // an image of its own, and both structures outlive the call.
        let memory = unsafe { self.device.allocate_memory(&info, None) }.map_err(|error| {
            crate::stats::count(crate::stats::Counter::AllocationFailures);
            format!("vkAllocateMemory failed with {error:?}")
        })?;
        let memory = Guard::new(memory, |memory| {
            // SAFETY: memory of this device's, bound to nothing which survives.
            unsafe { self.device.free_memory(memory, None) };
        });
        // SAFETY: fresh, unbound image and memory from this device.
        unsafe { self.device.bind_image_memory(image, *memory, 0) }
            .map_err(|error| format!("vkBindImageMemory failed with {error:?}"))?;
        Ok((Some(memory.take()), None))
    }

    /// The buffer of zeros `zero_image` copies from.
    fn zero_source(&self) -> Result<vk::Buffer, String> {
        if let Some(buffer) = self.zeros.get() {
            return Ok(*buffer);
        }
        let made = self.create_buffer(ZERO_SOURCE)?;
        let kept = *self.zeros.get_or_init(|| made.buffer);
        if kept != made.buffer {
            self.destroy_buffer(made);
        }
        Ok(kept)
    }

    /// Record zeroing every texel of `image`, as fresh memory would read. It
    /// must already be in `GENERAL`.
    fn zero_image(
        &self,
        batch: &mut super::deferred::Batch,
        image: vk::Image,
        description: &ImageDescription,
        range: vk::ImageSubresourceRange,
        zeros: Option<vk::Buffer>,
    ) {
        batch.touch_image(self, image);
        let command_buffer = batch.command_buffer();
        let layout = vk::ImageLayout::GENERAL;
        if range
            .aspect_mask
            .intersects(vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL)
        {
            let value = vk::ClearDepthStencilValue::default();
            // SAFETY: the batch is recording, and the image is this device's.
            unsafe {
                self.device.cmd_clear_depth_stencil_image(
                    command_buffer,
                    image,
                    layout,
                    &value,
                    &[range],
                )
            };
            return;
        }
        // Vulkan cannot clear a block-compressed image, so it is copied over.
        let Some(zeros) = zeros else {
            let value = vk::ClearColorValue::default();
            // SAFETY: as above.
            unsafe {
                self.device
                    .cmd_clear_color_image(command_buffer, image, layout, &value, &[range])
            };
            return;
        };
        let regions = zeroing_copies(description, ZERO_SOURCE);
        // SAFETY: as above; every region reads within the zero source.
        unsafe {
            self.device
                .cmd_copy_buffer_to_image(command_buffer, zeros, image, layout, &regions)
        };
    }

    pub fn create_image(&self, description: &ImageDescription) -> Result<GpuImage, String> {
        self.create_image_in(description, None)
    }

    /// The memory an image of this description needs, which is what a heap
    /// quotes for it.
    pub fn image_requirements(
        &self,
        description: &ImageDescription,
    ) -> Result<vk::MemoryRequirements, String> {
        let (image, _) = self.new_image(description)?;
        // SAFETY: the image was just created by this device.
        let requirements = unsafe { self.device.get_image_memory_requirements(image) };
        // SAFETY: never bound or used.
        unsafe { self.device.destroy_image(image, None) };
        Ok(requirements)
    }

    /// The Vulkan uses an image of this description is made with. A view and
    /// the image it sees must agree on it, so a pooled image is only reused
    /// for a description which derives the same uses.
    fn image_usage(description: &ImageDescription) -> vk::ImageUsageFlags {
        let mut usage = vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST;
        if description.usage & USAGE_SHADER_READ != 0 {
            usage |= vk::ImageUsageFlags::SAMPLED;
        }
        if description.usage & USAGE_SHADER_WRITE != 0 {
            usage |= vk::ImageUsageFlags::STORAGE;
        }
        if description.usage & USAGE_RENDER_TARGET != 0 || description.usage == 0 {
            usage |= match aspect_of(description.format) {
                aspect
                    if aspect.intersects(
                        vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL,
                    ) =>
                {
                    vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT
                }
                _ => vk::ImageUsageFlags::COLOR_ATTACHMENT,
            };
        }
        if description.usage == 0 {
            usage |= vk::ImageUsageFlags::SAMPLED;
        }
        usage
    }

    /// An unbound image for `description`, and the usage it was made with.
    fn new_image(
        &self,
        description: &ImageDescription,
    ) -> Result<(vk::Image, vk::ImageUsageFlags), String> {
        let samples = sample_count(description.samples).ok_or_else(|| {
            format!(
                "texture has invalid Metal sample count {}",
                description.samples
            )
        })?;
        let usage = Self::image_usage(description);
        let mut flags = vk::ImageCreateFlags::empty();
        if description.cube {
            flags |= vk::ImageCreateFlags::CUBE_COMPATIBLE;
        }
        // A texture view of another format needs a mutable-format image.
        // `PixelFormatView` asks for any compatible format; without it Metal
        // still allows the sRGB twin, which a format list names so the driver
        // can keep its compression.
        let twin = [
            description.format,
            srgb_twin(description.format).unwrap_or_default(),
        ];
        let mut format_list = vk::ImageFormatListCreateInfo::default().view_formats(&twin);
        let any_format = description.usage & USAGE_PIXEL_FORMAT_VIEW != 0;
        if any_format || twin[1] != vk::Format::UNDEFINED {
            flags |= vk::ImageCreateFlags::MUTABLE_FORMAT;
        }
        // A storage image whose twin is sRGB needs the extended usage flag:
        // the sRGB format is never a storage format.
        if usage.contains(vk::ImageUsageFlags::STORAGE)
            && (any_format || is_srgb(twin[1]) || is_srgb(twin[0]))
        {
            flags |= vk::ImageCreateFlags::EXTENDED_USAGE;
        }
        let mut info = vk::ImageCreateInfo::default()
            .flags(flags)
            .image_type(description.image_type)
            .format(description.format)
            .extent(vk::Extent3D {
                width: description.width.max(1),
                height: description.height.max(1),
                depth: description.depth.max(1),
            })
            .mip_levels(description.levels.max(1))
            .array_layers(description.layers.max(1))
            .samples(samples)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        if !any_format && twin[1] != vk::Format::UNDEFINED {
            info = info.push_next(&mut format_list);
        }
        // SAFETY: a well-formed create info on this live device.
        let image = unsafe { self.device.create_image(&info, None) }
            .map_err(|error| format!("vkCreateImage failed with {error:?}"))?;
        Ok((image, usage))
    }

    /// An image in memory of its own, or `placed` at an offset into a
    /// placement heap's.
    pub fn create_image_in(
        &self,
        description: &ImageDescription,
        placed: Option<(Arc<Placement>, u64)>,
    ) -> Result<GpuImage, String> {
        self.with_reclaim(|| self.create_image_once(description, placed.clone()))
    }

    fn create_image_once(
        &self,
        description: &ImageDescription,
        placed: Option<(Arc<Placement>, u64)>,
    ) -> Result<GpuImage, String> {
        self.create_image_with(description, placed, false)
    }

    /// An image bound into system memory, for a texture returning to a spill.
    /// Its contents are copied into it by a deferred batch.
    fn create_fallback_image(&self, description: &ImageDescription) -> Result<GpuImage, String> {
        self.with_reclaim(|| self.create_image_with(description, None, true))
    }

    fn create_image_with(
        &self,
        description: &ImageDescription,
        placed: Option<(Arc<Placement>, u64)>,
        fallback: bool,
    ) -> Result<GpuImage, String> {
        let samples = sample_count(description.samples).ok_or_else(|| {
            format!(
                "texture has invalid Metal sample count {}",
                description.samples
            )
        })?;
        if !fallback
            && placed.is_none()
            && let Some(image) = self.take_pooled_image(description)
        {
            let range = vk::ImageSubresourceRange {
                aspect_mask: image.aspect,
                base_mip_level: 0,
                level_count: image.levels,
                base_array_layer: 0,
                layer_count: image.layers,
            };
            let handle = image.image;
            // A pooled image still holds the last frame's attachment; Metal
            // promises a new texture reads as zeros.
            let zeroed = self.defer(|gpu, batch| {
                gpu.zero_image(batch, handle, description, range, None);
                Ok(())
            });
            return match zeroed {
                Ok(()) => Ok(image),
                Err(reason) => {
                    self.destroy_image_now(image);
                    Err(reason)
                }
            };
        }
        let (image, usage) = self.new_image(description)?;
        // Everything below can fail; the guards unwind what has been made so
        // far, and only the last statement of the function takes them.
        let image = Guard::new(image, |image| {
            // SAFETY: an image of this device's, referred to by nothing.
            unsafe { self.device.destroy_image(image, None) };
        });
        let (requirements, dedicated) = self.image_memory_requirements(*image);
        let bind_unplaced = || {
            let memory = match fallback {
                true => self.bind_fallback_image(*image, &requirements, dedicated)?,
                false => self.bind_private_image(*image, &requirements, dedicated, usage)?,
            };
            let memory = Guard::new(memory, |binding: ImageMemory| {
                if let Some(memory) = binding.memory {
                    // SAFETY: memory of this device's, bound to nothing
                    // which survives.
                    unsafe { self.device.free_memory(memory, None) };
                }
                if let Some((memory_type, allocation)) = binding.heap {
                    self.private_images[memory_type as usize]
                        .get()
                        .expect("the heap the range came from")
                        .free(&self.device, allocation);
                }
                self.release_host_fallback(binding.fallback_bytes);
            });
            Ok::<_, String>(memory)
        };
        let (memory, placement) = match placed {
            None => (Some(bind_unplaced()?), None),
            Some((placement, offset)) => {
                match placement.admits(&requirements, offset) {
                    Ok(()) => {
                        // SAFETY: a fresh, unbound image, and a range of the
                        // heap's memory `admits` checked.
                        unsafe {
                            self.device
                                .bind_image_memory(*image, placement.memory, offset)
                        }
                        .map_err(|error| format!("vkBindImageMemory failed with {error:?}"))?;
                        (None, Some(placement))
                    }
                    // A placement heap is one allocation the guest sized
                    // ahead of time, so it can be full while the adapter has
                    // room left; give the texture its own memory instead of
                    // failing the call. This only differs from Metal if the
                    // guest aliased the range with another resource.
                    Err(reason) if host_memory_fallback() => {
                        report_once(format!(
                            "a placement heap could not hold a texture ({reason}); giving it memory of its own"
                        ));
                        (Some(bind_unplaced()?), None)
                    }
                    Err(reason) => return Err(reason),
                }
            }
        };
        let aspect = aspect_of(description.format);
        let levels = description.levels.max(1);
        let layers = description.layers.max(1);
        // Metal's new textures read as zeros; a reused heap range does not. A
        // fallback image is about to receive a full copy, so it needs neither.
        let reused = !fallback
            && memory
                .as_ref()
                .and_then(|memory| memory.heap)
                .is_some_and(|(_, allocation)| !allocation.pristine);
        let zeros = match reused && block_extent(description.format) != (1, 1) {
            true => Some(self.zero_source()?),
            false => None,
        };
        let view = self.create_view(*image, description, usage)?;
        let view = Guard::new(view, |view| {
            // SAFETY: a view of this device's which nothing has used.
            unsafe { self.device.destroy_image_view(view, None) };
        });
        // Every texture stays in `GENERAL` from creation: see `render_pass`.
        // Nothing below may fail once the transition is recorded, because the
        // batch then names the image.
        self.defer(|gpu, batch| {
            batch.name(gpu, *image, placement.as_deref());
            let range = vk::ImageSubresourceRange {
                aspect_mask: aspect,
                base_mip_level: 0,
                level_count: levels,
                base_array_layer: 0,
                layer_count: layers,
            };
            let barrier = vk::ImageMemoryBarrier::default()
                .old_layout(vk::ImageLayout::UNDEFINED)
                .new_layout(vk::ImageLayout::GENERAL)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .image(*image)
                .subresource_range(range)
                .dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE);
            // SAFETY: recording into the batch's command buffer, which the
            // batch lock gives this thread alone.
            unsafe {
                gpu.device.cmd_pipeline_barrier(
                    batch.command_buffer(),
                    vk::PipelineStageFlags::TOP_OF_PIPE,
                    vk::PipelineStageFlags::ALL_COMMANDS,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &[barrier],
                )
            };
            if reused {
                gpu.zero_image(batch, *image, description, range, zeros);
            }
            Ok(())
        })?;
        let view = view.take();
        let binding = memory.map_or(ImageMemory::default(), Guard::take);
        Ok(GpuImage {
            image: image.take(),
            memory: binding.memory,
            heap: binding.heap,
            host_fallback_bytes: binding.fallback_bytes,
            placement,
            view,
            components: view_components(description.components, usage),
            format: description.format,
            aspect: aspect_of(description.format),
            width: description.width.max(1),
            height: description.height.max(1),
            depth: description.depth.max(1),
            levels: description.levels.max(1),
            layers: description.layers.max(1),
            samples,
            base_level: 0,
            base_layer: 0,
            usage,
        })
    }

    fn create_view(
        &self,
        image: vk::Image,
        description: &ImageDescription,
        usage: vk::ImageUsageFlags,
    ) -> Result<vk::ImageView, String> {
        let view_type = description.view_type;
        let info = vk::ImageViewCreateInfo::default()
            .image(image)
            .view_type(view_type)
            .format(description.format)
            .components(view_components(description.components, usage))
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: single_aspect(aspect_of(description.format)),
                base_mip_level: 0,
                level_count: description.levels.max(1),
                base_array_layer: 0,
                layer_count: description.layers.max(1),
            });
        // SAFETY: the image belongs to this device and outlives the view.
        unsafe { self.device.create_image_view(&info, None) }
            .map_err(|error| format!("vkCreateImageView failed with {error:?}"))
    }

    /// A texture view: `source`'s image seen through another format, view
    /// type, or range of its levels and layers. The image is still `source`'s,
    /// and so is its memory; only the view is this image's own.
    #[allow(clippy::too_many_arguments)]
    pub fn create_texture_view(
        &self,
        source: &GpuImage,
        format: vk::Format,
        view_type: vk::ImageViewType,
        levels: std::ops::Range<u32>,
        layers: std::ops::Range<u32>,
        components: vk::ComponentMapping,
        view_aspect: vk::ImageAspectFlags,
    ) -> Result<GpuImage, String> {
        let aspect = aspect_of(format);
        // An sRGB format is never a storage format, so a view of one cannot
        // carry the storage usage its image may have.
        let mut usage = source.usage;
        if is_srgb(format) {
            usage &= !vk::ImageUsageFlags::STORAGE;
        }
        let components = view_components(components, usage);
        let mut view_usage = vk::ImageViewUsageCreateInfo::default().usage(usage);
        let info = vk::ImageViewCreateInfo::default()
            .image(source.image)
            .view_type(view_type)
            .format(format)
            .components(components)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: view_aspect,
                base_mip_level: levels.start,
                level_count: levels.len().max(1) as u32,
                base_array_layer: layers.start,
                layer_count: layers.len().max(1) as u32,
            })
            .push_next(&mut view_usage);
        // SAFETY: the image belongs to this device and outlives the view,
        // because the view texture retains the texture that owns it.
        let view = unsafe { self.device.create_image_view(&info, None) }
            .map_err(|error| format!("vkCreateImageView failed with {error:?}"))?;
        // Its handle cannot be replaced while this view sees through it.
        self.note_viewed_image(source.image);
        Ok(GpuImage {
            image: source.image,
            memory: None,
            heap: None,
            placement: None,
            host_fallback_bytes: 0,
            view,
            components,
            format,
            aspect,
            width: source.width,
            height: source.height,
            depth: source.depth,
            levels: levels.len().max(1) as u32,
            layers: layers.len().max(1) as u32,
            samples: source.samples,
            base_level: levels.start,
            base_layer: layers.start,
            usage,
        })
    }

    /// Destroy only the view of a texture view; the image is its parent's.
    pub fn destroy_view(&self, image: GpuImage) {
        self.forget_viewed_image(image.image);
        let image = GpuImage {
            image: vk::Image::null(),
            memory: None,
            heap: None,
            placement: None,
            host_fallback_bytes: 0,
            ..image
        };
        if let Some(image) = self.defer_destruction(image) {
            self.destroy_image_now(image);
        }
    }

    /// A view of one mip level of one array slice, which is what a framebuffer
    /// attachment must be.
    ///
    /// A texture's own view covers every level and every layer, and is what a
    /// shader samples. Metal names a level and a slice on a render pass
    /// attachment, and a game which renders a blur pyramid names a different
    /// one in every pass.
    pub fn create_attachment_view(
        &self,
        image: &GpuImage,
        level: u32,
        slice: u32,
    ) -> Result<vk::ImageView, String> {
        let info = vk::ImageViewCreateInfo::default()
            .image(image.image)
            .view_type(vk::ImageViewType::TYPE_2D)
            .format(image.format)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: image.aspect,
                base_mip_level: level
                    .clamp(image.base_level, image.base_level + image.levels.max(1) - 1),
                level_count: 1,
                base_array_layer: slice
                    .clamp(image.base_layer, image.base_layer + image.layers.max(1) - 1),
                layer_count: 1,
            });
        // SAFETY: the image belongs to this device and outlives the view.
        unsafe { self.device.create_image_view(&info, None) }
            .map_err(|error| format!("vkCreateImageView failed with {error:?}"))
    }

    /// Destroy an image this device made. The caller must have waited for
    /// every submission which referred to it; a deferred transfer which
    /// still names it keeps it until the device has run that transfer.
    pub fn destroy_image(&self, image: GpuImage) {
        if let Some(image) = self.defer_destruction(image) {
            self.destroy_image_now(image);
        }
    }

    pub(super) fn destroy_image_now(&self, image: GpuImage) {
        self.forget_viewed_image(image.image);
        if image.host_fallback_bytes > 0 {
            self.release_host_fallback(image.host_fallback_bytes);
        }
        // SAFETY: the caller guarantees the image is idle.
        unsafe {
            self.device.destroy_image_view(image.view, None);
            self.device.destroy_image(image.image, None);
            if let Some(memory) = image.memory {
                self.device.free_memory(memory, None);
            }
        }
        if let Some((memory_type, allocation)) = image.heap
            && let Some(heap) = self.private_images[memory_type as usize].get()
        {
            heap.free(&self.device, allocation);
        }
        // Only now that the image is gone may its heap's memory go.
        drop(image.placement);
    }

    pub fn create_shader_module(
        &self,
        words: &[u32],
        entry: &str,
    ) -> Result<vk::ShaderModule, String> {
        dump_spirv(entry, words);
        let info = vk::ShaderModuleCreateInfo::default().code(words);
        // SAFETY: `words` lives across the call and is SPIR-V this process emitted.
        unsafe { self.device.create_shader_module(&info, None) }
            .map_err(|error| format!("vkCreateShaderModule failed with {error:?}"))
    }

    /// One descriptor-set layout per distinct binding shape, shared across the
    /// pipelines which declare it.
    pub fn descriptor_set_layout(
        &self,
        bindings: &[(u32, vk::DescriptorType)],
        stages: vk::ShaderStageFlags,
        push: bool,
    ) -> Result<vk::DescriptorSetLayout, String> {
        let mut key = bindings.to_vec();
        key.sort_unstable();
        key.dedup();
        let key = (key, stages, push);
        // Not held across creation, so a miss cannot block other threads'
        // hits; see `RenderPipeline::variant`.
        if let Some(layout) = self
            .layouts
            .lock()
            .expect("descriptor layout cache")
            .get(&key)
        {
            return Ok(*layout);
        }
        let entries = key
            .0
            .iter()
            .map(|(binding, kind)| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(*binding)
                    .descriptor_type(*kind)
                    .descriptor_count(1)
                    .stage_flags(stages)
            })
            .collect::<Vec<_>>();
        let flags = if push {
            vk::DescriptorSetLayoutCreateFlags::PUSH_DESCRIPTOR_KHR
        } else {
            vk::DescriptorSetLayoutCreateFlags::empty()
        };
        let info = vk::DescriptorSetLayoutCreateInfo::default()
            .flags(flags)
            .bindings(&entries);
        let layout = crate::stats::timed(crate::stats::Counter::DescriptorLayoutMicros, || {
            // SAFETY: the bindings live across the call.
            unsafe { self.device.create_descriptor_set_layout(&info, None) }
                .map_err(|error| format!("vkCreateDescriptorSetLayout failed with {error:?}"))
        })?;
        crate::stats::count(crate::stats::Counter::DescriptorLayoutsCreated);
        let mut cache = self.layouts.lock().expect("descriptor layout cache");
        match cache.entry(key) {
            std::collections::hash_map::Entry::Occupied(made) => {
                // Another thread made it first; this one was never recorded.
                // SAFETY: a layout of this device's which nothing refers to.
                unsafe { self.device.destroy_descriptor_set_layout(layout, None) };
                Ok(*made.get())
            }
            std::collections::hash_map::Entry::Vacant(slot) => Ok(*slot.insert(layout)),
        }
    }

    /// Every attachment is used in `GENERAL` layout.
    ///
    /// Metal has no image layouts: a texture is a texture, and a game rebinds
    /// one as an attachment, a sampled texture and a blit source in any order.
    /// Reconstructing Vulkan's optimal layouts would need per-subresource
    /// tracking across command buffers and threads. `GENERAL` is valid for
    /// every use and costs bandwidth on some hardware, not correctness.
    ///
    /// Using the optimal layout inside the pass and `GENERAL` outside it, which
    /// needs no tracking at all, was measured and is much worse: the home page
    /// went from 6.65 ms of device time a frame to 12.0 ms on a GTX 1660 SUPER,
    /// because each of the twenty-five passes in a frame then decompresses its
    /// attachments on the way out.
    pub fn render_pass(&self, key: &RenderPassKey) -> Result<vk::RenderPass, String> {
        // Not held across creation, so a miss cannot block other threads'
        // hits; see `RenderPipeline::variant`.
        if let Some(pass) = self
            .render_passes
            .lock()
            .expect("render pass cache")
            .get(key)
        {
            return Ok(*pass);
        }
        let mut attachments = Vec::new();
        let mut packed_colors = Vec::new();
        for (format, load, store) in &key.colors {
            packed_colors.push(
                vk::AttachmentReference::default()
                    .attachment(attachments.len() as u32)
                    .layout(vk::ImageLayout::GENERAL),
            );
            attachments.push(
                vk::AttachmentDescription::default()
                    .format(*format)
                    .samples(key.samples)
                    .load_op(*load)
                    .store_op(*store)
                    .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
                    .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
                    .initial_layout(vk::ImageLayout::GENERAL)
                    .final_layout(vk::ImageLayout::GENERAL),
            );
        }
        let colors = key
            .color_slots
            .iter()
            .map(|slot| match slot {
                Some(index) => packed_colors[*index as usize],
                None => vk::AttachmentReference::default().attachment(vk::ATTACHMENT_UNUSED),
            })
            .collect::<Vec<_>>();
        if key.depth.is_some() && key.stencil.is_some() && !key.depth_stencil_shared {
            return Err(
                "Vulkan requires depth and stencil to share one attachment image".to_owned(),
            );
        }
        let depth_stencil = match (key.depth, key.stencil) {
            (
                Some((depth_format, depth_load, depth_store)),
                Some((stencil_format, stencil_load, stencil_store)),
            ) => {
                if depth_format != stencil_format {
                    return Err(
                        "one legacy depth/stencil attachment cannot have two formats".to_owned(),
                    );
                }
                Some((
                    depth_format,
                    depth_load,
                    depth_store,
                    stencil_load,
                    stencil_store,
                ))
            }
            (Some((format, load, store)), None) => Some((
                format,
                load,
                store,
                vk::AttachmentLoadOp::DONT_CARE,
                vk::AttachmentStoreOp::DONT_CARE,
            )),
            (None, Some((format, load, store))) => Some((
                format,
                vk::AttachmentLoadOp::DONT_CARE,
                vk::AttachmentStoreOp::DONT_CARE,
                load,
                store,
            )),
            (None, None) => None,
        };
        let depth = depth_stencil.map(|(format, load, store, stencil_load, stencil_store)| {
            let reference = vk::AttachmentReference::default()
                .attachment(attachments.len() as u32)
                .layout(vk::ImageLayout::GENERAL);
            attachments.push(
                vk::AttachmentDescription::default()
                    .format(format)
                    .samples(key.samples)
                    .load_op(load)
                    .store_op(store)
                    .stencil_load_op(stencil_load)
                    .stencil_store_op(stencil_store)
                    .initial_layout(vk::ImageLayout::GENERAL)
                    .final_layout(vk::ImageLayout::GENERAL),
            );
            reference
        });
        // Metal resolves a multisampled attachment by naming the destination
        // on the pass descriptor; Vulkan does it with a second attachment the
        // subpass names positionally, so a colour without a resolve still needs
        // an entry. The resolve attachments follow the depth one, which is the
        // order `begin_render_pass` builds the framebuffer's views in.
        let mut packed_resolves = Vec::new();
        if key.color_resolves.iter().any(Option::is_some) {
            for format in &key.color_resolves {
                let Some(format) = format else {
                    packed_resolves
                        .push(vk::AttachmentReference::default().attachment(vk::ATTACHMENT_UNUSED));
                    continue;
                };
                packed_resolves.push(
                    vk::AttachmentReference::default()
                        .attachment(attachments.len() as u32)
                        .layout(vk::ImageLayout::GENERAL),
                );
                attachments.push(
                    vk::AttachmentDescription::default()
                        .format(*format)
                        .samples(vk::SampleCountFlags::TYPE_1)
                        .load_op(vk::AttachmentLoadOp::DONT_CARE)
                        .store_op(vk::AttachmentStoreOp::STORE)
                        .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
                        .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
                        .initial_layout(vk::ImageLayout::GENERAL)
                        .final_layout(vk::ImageLayout::GENERAL),
                );
            }
        }
        let resolves = if packed_resolves.is_empty() {
            Vec::new()
        } else {
            key.color_slots
                .iter()
                .map(|slot| match slot {
                    Some(index) => packed_resolves[*index as usize],
                    None => vk::AttachmentReference::default().attachment(vk::ATTACHMENT_UNUSED),
                })
                .collect::<Vec<_>>()
        };
        // Vulkan's depth/stencil resolve destination is one further
        // attachment, after the colour resolves, and the subpass names it
        // through an extension structure `vkCreateRenderPass` cannot carry.
        let depth_resolve = key.depth_resolve.map(|resolve| {
            let reference = vk::AttachmentReference::default()
                .attachment(attachments.len() as u32)
                .layout(vk::ImageLayout::GENERAL);
            attachments.push(
                vk::AttachmentDescription::default()
                    .format(resolve.format)
                    .samples(vk::SampleCountFlags::TYPE_1)
                    .load_op(vk::AttachmentLoadOp::DONT_CARE)
                    .store_op(vk::AttachmentStoreOp::STORE)
                    .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
                    .stencil_store_op(vk::AttachmentStoreOp::STORE)
                    .initial_layout(vk::ImageLayout::GENERAL)
                    .final_layout(vk::ImageLayout::GENERAL),
            );
            (resolve, reference)
        });
        let pass = crate::stats::timed(crate::stats::Counter::RenderPassMicros, || {
            match depth_resolve {
                Some((resolve, reference)) => self.create_depth_resolving_pass(
                    &attachments,
                    &colors,
                    &resolves,
                    depth,
                    resolve,
                    reference,
                ),
                None => {
                    let mut subpass = vk::SubpassDescription::default()
                        .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
                        .color_attachments(&colors);
                    if !resolves.is_empty() {
                        subpass = subpass.resolve_attachments(&resolves);
                    }
                    if let Some(depth) = &depth {
                        subpass = subpass.depth_stencil_attachment(depth);
                    }
                    let subpasses = [subpass];
                    let info = vk::RenderPassCreateInfo::default()
                        .attachments(&attachments)
                        .subpasses(&subpasses);
                    // SAFETY: every borrowed slice lives across the call.
                    unsafe { self.device.create_render_pass(&info, None) }
                        .map_err(|error| format!("vkCreateRenderPass failed with {error:?}"))
                }
            }
        })?;
        crate::stats::count(crate::stats::Counter::RenderPassesCreated);
        let mut cache = self.render_passes.lock().expect("render pass cache");
        match cache.entry(key.clone()) {
            std::collections::hash_map::Entry::Occupied(made) => {
                // Another thread made it first; this one was never recorded.
                // SAFETY: a render pass of this device's which nothing refers to.
                unsafe { self.device.destroy_render_pass(pass, None) };
                Ok(*made.get())
            }
            std::collections::hash_map::Entry::Vacant(slot) => Ok(*slot.insert(pass)),
        }
    }

    /// The same subpass through `vkCreateRenderPass2`, which is the only form
    /// that can name a depth/stencil resolve attachment.
    ///
    /// The version-two structures carry exactly the version-one fields plus a
    /// `pNext`, so the descriptions and references are converted rather than
    /// described twice: one shape of render pass, whichever call creates it.
    fn create_depth_resolving_pass(
        &self,
        attachments: &[vk::AttachmentDescription],
        colors: &[vk::AttachmentReference],
        resolves: &[vk::AttachmentReference],
        depth: Option<vk::AttachmentReference>,
        resolve: DepthResolve,
        reference: vk::AttachmentReference,
    ) -> Result<vk::RenderPass, String> {
        let creation = self
            .depth_stencil_resolve
            .as_ref()
            .ok_or("a render pass resolves depth on a device without depth/stencil resolve")?;
        let attachments = attachments.iter().map(description2).collect::<Vec<_>>();
        let colors = colors.iter().map(reference2).collect::<Vec<_>>();
        let resolves = resolves.iter().map(reference2).collect::<Vec<_>>();
        let depth = depth.map(|depth| reference2(&depth));
        let destination = reference2(&reference);
        let mut resolve_state = vk::SubpassDescriptionDepthStencilResolve::default()
            .depth_resolve_mode(resolve.depth_mode)
            .stencil_resolve_mode(resolve.stencil_mode)
            .depth_stencil_resolve_attachment(&destination);
        let mut subpass = vk::SubpassDescription2::default()
            .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
            .color_attachments(&colors);
        if !resolves.is_empty() {
            subpass = subpass.resolve_attachments(&resolves);
        }
        if let Some(depth) = &depth {
            subpass = subpass.depth_stencil_attachment(depth);
        }
        subpass = subpass.push_next(&mut resolve_state);
        let subpasses = [subpass];
        let info = vk::RenderPassCreateInfo2::default()
            .attachments(&attachments)
            .subpasses(&subpasses);
        // SAFETY: every borrowed slice and the extension structure live across
        // the call, and the entry point is the device's own or the one loaded
        // for `VK_KHR_create_renderpass2`.
        unsafe {
            match &creation.renderpass2 {
                Some(api) => api.create_render_pass2(&info, None),
                None => self.device.create_render_pass2(&info, None),
            }
        }
        .map_err(|error| format!("vkCreateRenderPass2 failed with {error:?}"))
    }

    pub fn create_framebuffer(
        &self,
        pass: vk::RenderPass,
        views: &[vk::ImageView],
        width: u32,
        height: u32,
        layers: u32,
    ) -> Result<vk::Framebuffer, String> {
        let info = vk::FramebufferCreateInfo::default()
            .render_pass(pass)
            .attachments(views)
            .width(width.max(1))
            .height(height.max(1))
            .layers(layers.max(1));
        // SAFETY: the views outlive the framebuffer's use in this frame.
        unsafe { self.device.create_framebuffer(&info, None) }
            .map_err(|error| format!("vkCreateFramebuffer failed with {error:?}"))
    }
}

/// One attachment description in the form `vkCreateRenderPass2` takes.
/// Copies of `source` zero bytes over every texel of a block-compressed
/// image, a band of block rows at a time, every one reading from offset 0.
fn zeroing_copies(description: &ImageDescription, source: u64) -> Vec<vk::BufferImageCopy> {
    let (block_width, block_height) = block_extent(description.format);
    let block_bytes = u64::from(texel_size(description.format));
    let mut copies = Vec::new();
    for level in 0..description.levels.max(1) {
        let width = (description.width >> level).max(1);
        let height = (description.height >> level).max(1);
        let depth = (description.depth >> level).max(1);
        let row_bytes = u64::from(width.div_ceil(block_width)) * block_bytes;
        let band = (source / row_bytes).max(1) as u32 * block_height;
        for layer in 0..description.layers.max(1) {
            for z in 0..depth {
                for y in (0..height).step_by(band as usize) {
                    copies.push(vk::BufferImageCopy {
                        buffer_offset: 0,
                        buffer_row_length: 0,
                        buffer_image_height: 0,
                        image_subresource: vk::ImageSubresourceLayers {
                            aspect_mask: vk::ImageAspectFlags::COLOR,
                            mip_level: level,
                            base_array_layer: layer,
                            layer_count: 1,
                        },
                        image_offset: vk::Offset3D {
                            x: 0,
                            y: y as i32,
                            z: z as i32,
                        },
                        image_extent: vk::Extent3D {
                            width,
                            height: band.min(height - y),
                            depth: 1,
                        },
                    });
                }
            }
        }
    }
    copies
}

fn description2(description: &vk::AttachmentDescription) -> vk::AttachmentDescription2<'static> {
    vk::AttachmentDescription2::default()
        .flags(description.flags)
        .format(description.format)
        .samples(description.samples)
        .load_op(description.load_op)
        .store_op(description.store_op)
        .stencil_load_op(description.stencil_load_op)
        .stencil_store_op(description.stencil_store_op)
        .initial_layout(description.initial_layout)
        .final_layout(description.final_layout)
}

/// One attachment reference in the same form. `aspectMask` is read only for an
/// input attachment, which this runtime never declares, so it stays empty.
fn reference2(reference: &vk::AttachmentReference) -> vk::AttachmentReference2<'static> {
    vk::AttachmentReference2::default()
        .attachment(reference.attachment)
        .layout(reference.layout)
}

/// A storage or attachment view must not swizzle, so an image used that way
/// keeps the identity and a shader writing it sees the stored channel.
fn view_components(
    components: vk::ComponentMapping,
    usage: vk::ImageUsageFlags,
) -> vk::ComponentMapping {
    let identity = vk::ComponentMapping::default();
    let swizzled = [components.r, components.g, components.b, components.a]
        .iter()
        .any(|swizzle| *swizzle != vk::ComponentSwizzle::IDENTITY);
    if swizzled && usage.contains(vk::ImageUsageFlags::STORAGE) {
        super::trace_once("an alpha-only texture is also a storage image, so it is not swizzled");
        return identity;
    }
    components
}

/// The aspect of a texture's own view, which is what a shader reads: depth
/// alone of a depth/stencil image, because a sampled view may name only one.
fn single_aspect(aspect: vk::ImageAspectFlags) -> vk::ImageAspectFlags {
    if aspect.contains(vk::ImageAspectFlags::DEPTH) {
        vk::ImageAspectFlags::DEPTH
    } else {
        aspect
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_depth_stencil_copy_names_one_aspect_per_region() {
        let image = GpuImage {
            width: 8,
            height: 8,
            levels: 2,
            layers: 3,
            aspect: vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL,
            ..GpuImage::none()
        };
        let regions = image_copy_regions(&image);
        assert_eq!(regions.len(), 4);
        assert_eq!(
            regions[0].src_subresource.aspect_mask,
            vk::ImageAspectFlags::DEPTH
        );
        assert_eq!(
            regions[2].src_subresource.aspect_mask,
            vk::ImageAspectFlags::STENCIL
        );
        assert_eq!(regions[1].extent.width, 4);
        assert_eq!(regions[0].src_subresource.layer_count, 3);
    }

    fn memory_properties() -> vk::PhysicalDeviceMemoryProperties {
        let mut memory = vk::PhysicalDeviceMemoryProperties {
            memory_heap_count: 3,
            memory_type_count: 3,
            ..Default::default()
        };
        memory.memory_heaps[0].size = 2 << 30;
        memory.memory_heaps[0].flags = vk::MemoryHeapFlags::DEVICE_LOCAL;
        memory.memory_heaps[1].size = 8 << 30;
        memory.memory_heaps[2].size = 246 << 20;
        memory.memory_heaps[2].flags = vk::MemoryHeapFlags::DEVICE_LOCAL;
        memory.memory_types[0].heap_index = 0;
        memory.memory_types[0].property_flags = vk::MemoryPropertyFlags::DEVICE_LOCAL;
        memory.memory_types[1].heap_index = 1;
        memory.memory_types[1].property_flags =
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        memory.memory_types[2].heap_index = 2;
        memory.memory_types[2].property_flags = vk::MemoryPropertyFlags::DEVICE_LOCAL
            | vk::MemoryPropertyFlags::HOST_VISIBLE
            | vk::MemoryPropertyFlags::HOST_COHERENT;
        memory
    }

    #[test]
    fn the_fallback_limit_scales_with_device_memory() {
        assert_eq!(scaled_host_fallback_limit(0, 0), HOST_FALLBACK_MIN);
        assert_eq!(scaled_host_fallback_limit(512 << 20, 0), HOST_FALLBACK_MIN);
        assert_eq!(scaled_host_fallback_limit(2 << 30, 0), 1 << 30);
        assert_eq!(scaled_host_fallback_limit(8 << 30, 0), HOST_FALLBACK_MAX);
    }

    #[test]
    fn the_fallback_limit_does_not_outgrow_the_host() {
        // 4 GiB of host memory admits 512 MiB even beside an 8 GiB card.
        assert_eq!(scaled_host_fallback_limit(8 << 30, 4 << 30), 512 << 20);
        // The floor still applies on a host so small the fraction is less.
        assert_eq!(
            scaled_host_fallback_limit(8 << 30, 1 << 30),
            HOST_FALLBACK_MIN
        );
        // A host which does not report total memory keeps the device rule.
        assert_eq!(scaled_host_fallback_limit(8 << 30, 0), HOST_FALLBACK_MAX);
    }

    #[test]
    fn a_spill_must_fit_under_the_fallback_limit() {
        assert!(host_fallback_admits(0, 1 << 30, 1 << 20));
        assert!(host_fallback_admits(
            (1 << 30) - (1 << 20),
            1 << 30,
            1 << 20
        ));
        assert!(!host_fallback_admits(1 << 30, 1 << 30, 1));
        assert!(!host_fallback_admits(0, 0, 1), "zero refuses every spill");
        assert!(
            !host_fallback_admits(u64::MAX, 1 << 30, 1),
            "an overflowing sum is not admitted"
        );
    }

    #[test]
    fn fallback_prefers_system_memory_over_the_video_bar() {
        let memory = memory_properties();

        assert_eq!(
            fallback_memory_type(&memory, 0b111, 0),
            Some(1),
            "the large host heap wins over the small mappable video window"
        );
    }

    #[test]
    fn fallback_needs_a_type_outside_the_primary_heap() {
        let memory = memory_properties();

        assert_eq!(
            fallback_memory_type(&memory, 0b001, 0),
            None,
            "another type in the heap that just failed would fail the same way"
        );
    }

    #[test]
    fn fallback_needs_no_host_visible_flag_for_optimal_images() {
        // NVIDIA's Linux driver puts the system-memory types an optimal-tiled
        // image may use in a heap with no flags at all, so requiring
        // HOST_VISIBLE here used to leave textures with nowhere to spill.
        let mut memory = memory_properties();
        memory.memory_types[1].property_flags = vk::MemoryPropertyFlags::empty();

        assert_eq!(
            fallback_memory_type(&memory, 0b011, 0),
            Some(1),
            "a system-memory type the device can reach is enough"
        );
    }

    #[test]
    fn a_sampled_texture_prefers_to_spill_but_an_attachment_does_not() {
        use vk::ImageUsageFlags as Usage;
        assert!(image_spill_preferred(Usage::SAMPLED | Usage::TRANSFER_SRC));
        assert!(!image_spill_preferred(
            Usage::SAMPLED | Usage::COLOR_ATTACHMENT
        ));
        assert!(!image_spill_preferred(
            Usage::SAMPLED | Usage::DEPTH_STENCIL_ATTACHMENT
        ));
        assert!(!image_spill_preferred(Usage::SAMPLED | Usage::STORAGE));
        assert!(!image_spill_preferred(Usage::TRANSFER_DST));
    }

    #[test]
    fn a_shared_buffer_is_pooled_at_a_power_of_two_class() {
        assert_eq!(buffer_pool_class(1), Some(4 << 10));
        assert_eq!(buffer_pool_class(4 << 10), Some(4 << 10));
        assert_eq!(buffer_pool_class((4 << 10) + 1), Some(8 << 10));
        assert_eq!(buffer_pool_class(1 << 20), Some(1 << 20));
        assert_eq!(buffer_pool_class((1 << 20) + 1), None);
    }

    #[test]
    fn a_budget_keeps_headroom_for_large_allocations() {
        const GIB: u64 = 1 << 30;
        // Plenty of room.
        assert!(!budget_is_short(2 * GIB, 0, 4 << 20));
        // Room for the request, but not for the request and the reserve.
        assert!(budget_is_short(2 * GIB, 2 * GIB - (64 << 20), 4 << 20));
        // A driver which did not answer is not an empty heap.
        assert!(!budget_is_short(0, 0, 4 << 20));
        // Usage above the budget still counts as short.
        assert!(budget_is_short(2 * GIB, 3 * GIB, 4 << 20));
    }

    #[test]
    fn an_allocation_with_nothing_idle_to_reclaim_is_not_retried() {
        let mut attempts = 0;
        let result = retry_after_reclaim::<()>(
            || {
                attempts += 1;
                Err("out of memory".into())
            },
            || 0,
        );
        assert_eq!(result.unwrap_err(), "out of memory");
        assert_eq!(attempts, 1, "a retry with nothing freed cannot help");
    }

    #[test]
    fn an_allocation_is_retried_once_after_reclaiming() {
        let mut attempts = 0;
        let result = retry_after_reclaim(
            || {
                attempts += 1;
                match attempts {
                    1 => Err("out of memory".into()),
                    _ => Ok(7),
                }
            },
            || 1 << 20,
        );
        assert_eq!(result.unwrap(), 7);
        assert_eq!(attempts, 2);
    }

    #[test]
    fn a_retry_that_fails_reports_both_causes_and_stops() {
        let mut attempts = 0;
        let result = retry_after_reclaim::<()>(
            || {
                attempts += 1;
                Err("out of memory".into())
            },
            || 1 << 20,
        );
        let reason = result.unwrap_err();
        assert!(reason.contains("out of memory"), "{reason}");
        assert!(reason.contains("retry"), "{reason}");
        assert_eq!(attempts, 2, "only one retry");
    }

    #[test]
    fn zeroing_copies_cover_every_texel_within_the_source() {
        const SOURCE: u64 = 64 << 10;
        let description = ImageDescription {
            image_type: vk::ImageType::TYPE_2D,
            view_type: vk::ImageViewType::TYPE_2D_ARRAY,
            format: vk::Format::BC7_UNORM_BLOCK,
            width: 1030,
            height: 2050,
            depth: 1,
            levels: 12,
            layers: 2,
            samples: 1,
            usage: 0,
            cube: false,
            components: vk::ComponentMapping::default(),
        };
        let copies = zeroing_copies(&description, SOURCE);
        for level in 0..description.levels {
            let width = (description.width >> level).max(1);
            let height = (description.height >> level).max(1);
            for layer in 0..description.layers {
                let mut covered = 0;
                for copy in copies.iter().filter(|copy| {
                    copy.image_subresource.mip_level == level
                        && copy.image_subresource.base_array_layer == layer
                }) {
                    let extent = copy.image_extent;
                    assert_eq!(extent.width, width);
                    assert_eq!(copy.image_offset.y as u32, covered, "bands are contiguous");
                    let bytes = u64::from(extent.width.div_ceil(4))
                        * u64::from(extent.height.div_ceil(4))
                        * 16;
                    assert!(bytes <= SOURCE, "level {level} reads past the source");
                    covered += extent.height;
                }
                assert_eq!(covered, height, "level {level}, layer {layer}");
            }
        }
    }

    fn pooled(bytes: u64, width: u32) -> PooledImage {
        let description = ImageDescription {
            image_type: vk::ImageType::TYPE_2D,
            view_type: vk::ImageViewType::TYPE_2D,
            format: vk::Format::D16_UNORM,
            width,
            height: width,
            depth: 1,
            levels: 1,
            layers: 1,
            samples: 1,
            usage: crate::gpu::USAGE_RENDER_TARGET,
            cube: false,
            components: vk::ComponentMapping::default(),
        };
        PooledImage {
            key: ImagePoolKey::of(&description),
            image: GpuImage::none(),
            bytes,
            last_used: std::time::Instant::now(),
        }
    }

    #[test]
    fn a_full_pool_gives_way_to_a_new_shape() {
        let mut pool = vec![pooled(2 << 20, 8), pooled(2 << 20, 16), pooled(2 << 20, 24)];
        let evicted = evict_for(&mut pool, 2 << 20, 3, 96 << 20);
        assert_eq!(evicted.len(), 1, "the count limit evicts the oldest");
        pool.push(pooled(2 << 20, 32));
        assert_eq!(pool.len(), 3, "the new shape takes its place");

        let mut pool = vec![pooled(40 << 20, 8), pooled(40 << 20, 16)];
        let evicted = evict_for(&mut pool, 40 << 20, 8, 96 << 20);
        assert_eq!(evicted.len(), 1, "the byte limit evicts too");
        pool.push(pooled(40 << 20, 24));
        assert!(
            pool.iter().map(|pooled| pooled.bytes).sum::<u64>() <= 96 << 20,
            "the new shape fits after eviction"
        );
    }

    #[test]
    fn only_depth_and_multisample_images_are_pooled() {
        let color = ImageDescription {
            image_type: vk::ImageType::TYPE_2D,
            view_type: vk::ImageViewType::TYPE_2D,
            format: vk::Format::R8G8B8A8_UNORM,
            width: 64,
            height: 64,
            depth: 1,
            levels: 1,
            layers: 1,
            samples: 1,
            usage: crate::gpu::USAGE_RENDER_TARGET,
            cube: false,
            components: vk::ComponentMapping::default(),
        };
        assert!(
            !attachment_reuse_candidate(&color),
            "a plain colour target is not pooled"
        );
        let multisample = ImageDescription {
            samples: 4,
            ..color
        };
        assert!(attachment_reuse_candidate(&multisample));
        let depth = ImageDescription {
            format: vk::Format::D32_SFLOAT,
            ..color
        };
        assert!(attachment_reuse_candidate(&depth));
    }

    #[test]
    fn a_retired_depth_attachment_is_handed_back_unchanged() {
        if std::env::var_os("ROSEMARY_TEST_VULKAN").is_none() {
            return;
        }
        let Ok(adapters) = crate::vulkan::adapters() else {
            return;
        };
        let Some(adapter) = adapters.first() else {
            return;
        };
        let Ok(gpu) = adapter.gpu() else {
            return;
        };
        let description = ImageDescription {
            image_type: vk::ImageType::TYPE_2D,
            view_type: vk::ImageViewType::TYPE_2D,
            format: vk::Format::D16_UNORM,
            width: 37,
            height: 41,
            depth: 1,
            levels: 1,
            layers: 1,
            samples: 1,
            usage: crate::gpu::USAGE_RENDER_TARGET,
            cube: false,
            components: vk::ComponentMapping::default(),
        };
        let image = gpu.create_image(&description).expect("a depth image");
        let handle = image.image;
        assert!(
            gpu.pool_image(image, &description).is_none(),
            "the depth image is pooled"
        );
        let reused = gpu
            .take_pooled_image(&description)
            .expect("the image comes back");
        assert_eq!(reused.image, handle, "the same image is handed back");
        assert_ne!(reused.view, vk::ImageView::null());
        gpu.destroy_image(reused);
    }

    /// A per-frame attachment is still named by the batch which laid it out
    /// when the guest drops the texture, so it can only be pooled once that
    /// batch has run. Pooling it at the drop instead would destroy it.
    #[test]
    fn an_attachment_named_by_a_batch_is_pooled_after_it_retires() {
        if std::env::var_os("ROSEMARY_TEST_VULKAN").is_none() {
            return;
        }
        let Ok(adapters) = crate::vulkan::adapters() else {
            return;
        };
        let Some(adapter) = adapters.first() else {
            return;
        };
        let Ok(gpu) = adapter.gpu() else {
            return;
        };
        let description = ImageDescription {
            image_type: vk::ImageType::TYPE_2D,
            view_type: vk::ImageViewType::TYPE_2D,
            format: vk::Format::D16_UNORM,
            width: 53,
            height: 59,
            depth: 1,
            levels: 1,
            layers: 1,
            samples: 1,
            usage: crate::gpu::USAGE_RENDER_TARGET,
            cube: false,
            components: vk::ComponentMapping::default(),
        };
        let image = gpu.create_image(&description).expect("a depth image");
        let handle = image.image;
        gpu.defer(|gpu, batch| {
            batch.name(gpu, handle, None);
            Ok::<(), String>(())
        })
        .expect("a batch naming the image");
        gpu.recycle_image(image, &description);
        assert!(
            gpu.take_pooled_image(&description).is_none(),
            "an image a batch still names is not pooled early"
        );
        gpu.wait_queue_idle();
        gpu.retire_deferred();
        let reused = gpu
            .take_pooled_image(&description)
            .expect("the image is pooled once its batch has run");
        assert_eq!(reused.image, handle, "the same image comes back");
        gpu.destroy_image(reused);
    }

    /// The report is how a run says whether the driver may page device-local
    /// memory; the message printed at startup says the same thing, and the
    /// two must not disagree.
    #[test]
    fn the_heap_report_names_pageable_memory() {
        if std::env::var_os("ROSEMARY_TEST_VULKAN").is_none() {
            return;
        }
        let Ok(adapters) = crate::vulkan::adapters() else {
            return;
        };
        let Some(adapter) = adapters.first() else {
            return;
        };
        let Ok(gpu) = adapter.gpu() else {
            return;
        };
        let description = ImageDescription {
            image_type: vk::ImageType::TYPE_2D,
            view_type: vk::ImageViewType::TYPE_2D,
            format: vk::Format::R8G8B8A8_UNORM,
            width: 4,
            height: 4,
            depth: 1,
            levels: 1,
            layers: 1,
            samples: 1,
            usage: crate::gpu::USAGE_SHADER_READ,
            cube: false,
            components: vk::ComponentMapping::default(),
        };
        let image = gpu.create_image(&description).expect("a small image");
        let report = gpu.heap_report().expect("a report");
        let pageable = match gpu.pageable_memory {
            true => "pageable=1",
            false => "pageable=0",
        };
        assert!(report.contains(pageable), "report: {report}");
        gpu.destroy_image(image);
    }
}
