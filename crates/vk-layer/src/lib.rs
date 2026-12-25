//! `libvulkan_rusthud.so` — a Vulkan implicit layer that counts presented
//! frames and (phase 2) draws the rusthud HUD into the presented image.
//!
//! The layer chains itself between the Vulkan loader and the next layer or
//! driver, forwards every call it does not care about, and:
//!
//! * after each successful `vkQueuePresentKHR` appends the present timestamp
//!   to the current process's frame ring (see `rusthud-core`);
//! * before each `vkQueuePresentKHR` the HUD canvas (drawn on the CPU by
//!   `rusthud-overlay`) is uploaded to a small RGBA texture and drawn as one
//!   blended quad into the swapchain image, inside a render pass that keeps
//!   the game's pixels (loadOp = LOAD, layouts PRESENT_SRC_KHR in and out).
//!
//! The layer is fail-open: if anything about the loader chain or the overlay
//! setup is not what it expects, that call returns an error or the overlay is
//! skipped, and a present call never panics into the game (the recording and
//! drawing paths are wrapped in `catch_unwind`).

#![allow(non_snake_case)]

use ash::vk;
use ash::vk::Handle;
use rusthud_core::{now_monotonic_ns, stats_from_frames, FrameStats, RingWriter};
use rusthud_overlay::{place_hud, HudFont, HudOptions, HudRenderer};
use rusthud_control::{control_for_process, Control};
use rusthud_metrics::Collector;
use std::collections::{HashMap, VecDeque};
use std::ffi::{c_char, c_void, CStr};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::{Arc, Mutex, OnceLock};

const LAYER_NEGOTIATE_INTERFACE_STRUCT: u32 = 1;
const LOADER_INSTANCE_CREATE_INFO: u32 = 47;
const LOADER_DEVICE_CREATE_INFO: u32 = 48;
const LAYER_LINK_INFO: u32 = 0;

const HUD_VERT_SPV: &[u8] = include_bytes!("../shaders/hud.vert.spv");
const HUD_FRAG_SPV: &[u8] = include_bytes!("../shaders/hud.frag.spv");
/// How often the HUD canvas (text, graph) is rebuilt; presents in between
/// reuse the same texture and only submit the quad.
const HUD_REFRESH_NS: u64 = 200_000_000;

// --- loader/layer private structures (include/vulkan/vk_layer.h) -----------

#[repr(C)]
struct LayerInstanceLink {
    p_next: *mut LayerInstanceLink,
    pfn_next_gipa: vk::PFN_vkGetInstanceProcAddr,
    pfn_next_gpad: *const c_void,
}

#[repr(C)]
union LayerInstanceCreateInfoU {
    p_layer_info: *mut LayerInstanceLink,
    _pad: [u64; 2],
}

#[repr(C)]
struct LayerInstanceCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    function: u32,
    u: LayerInstanceCreateInfoU,
}

#[repr(C)]
struct LayerDeviceLink {
    p_next: *mut LayerDeviceLink,
    pfn_next_gipa: vk::PFN_vkGetInstanceProcAddr,
    pfn_next_gdpa: vk::PFN_vkGetDeviceProcAddr,
}

#[repr(C)]
union LayerDeviceCreateInfoU {
    p_layer_info: *mut LayerDeviceLink,
    _pad: [u64; 2],
}

#[repr(C)]
struct LayerDeviceCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    function: u32,
    u: LayerDeviceCreateInfoU,
}

#[repr(C)]
pub struct NegotiateLayerInterface {
    s_type: u32,
    p_next: *mut c_void,
    loader_layer_interface_version: u32,
    pfn_get_instance_proc_addr: Option<vk::PFN_vkGetInstanceProcAddr>,
    pfn_get_device_proc_addr: Option<vk::PFN_vkGetDeviceProcAddr>,
    pfn_get_physical_device_proc_addr: Option<unsafe extern "system" fn() -> vk::PFN_vkVoidFunction>,
}

// --- device-level function table ---------------------------------------------

struct VkFns {
    create_render_pass: vk::PFN_vkCreateRenderPass,
    destroy_render_pass: vk::PFN_vkDestroyRenderPass,
    create_framebuffer: vk::PFN_vkCreateFramebuffer,
    destroy_framebuffer: vk::PFN_vkDestroyFramebuffer,
    create_image_view: vk::PFN_vkCreateImageView,
    destroy_image_view: vk::PFN_vkDestroyImageView,
    create_image: vk::PFN_vkCreateImage,
    destroy_image: vk::PFN_vkDestroyImage,
    get_image_memory_requirements: vk::PFN_vkGetImageMemoryRequirements,
    allocate_memory: vk::PFN_vkAllocateMemory,
    free_memory: vk::PFN_vkFreeMemory,
    bind_image_memory: vk::PFN_vkBindImageMemory,
    create_buffer: vk::PFN_vkCreateBuffer,
    destroy_buffer: vk::PFN_vkDestroyBuffer,
    get_buffer_memory_requirements: vk::PFN_vkGetBufferMemoryRequirements,
    bind_buffer_memory: vk::PFN_vkBindBufferMemory,
    map_memory: vk::PFN_vkMapMemory,
    unmap_memory: vk::PFN_vkUnmapMemory,
    create_sampler: vk::PFN_vkCreateSampler,
    destroy_sampler: vk::PFN_vkDestroySampler,
    create_shader_module: vk::PFN_vkCreateShaderModule,
    destroy_shader_module: vk::PFN_vkDestroyShaderModule,
    create_pipeline_layout: vk::PFN_vkCreatePipelineLayout,
    destroy_pipeline_layout: vk::PFN_vkDestroyPipelineLayout,
    create_graphics_pipelines: vk::PFN_vkCreateGraphicsPipelines,
    destroy_pipeline: vk::PFN_vkDestroyPipeline,
    create_descriptor_set_layout: vk::PFN_vkCreateDescriptorSetLayout,
    destroy_descriptor_set_layout: vk::PFN_vkDestroyDescriptorSetLayout,
    create_descriptor_pool: vk::PFN_vkCreateDescriptorPool,
    destroy_descriptor_pool: vk::PFN_vkDestroyDescriptorPool,
    allocate_descriptor_sets: vk::PFN_vkAllocateDescriptorSets,
    update_descriptor_sets: vk::PFN_vkUpdateDescriptorSets,
    create_command_pool: vk::PFN_vkCreateCommandPool,
    destroy_command_pool: vk::PFN_vkDestroyCommandPool,
    allocate_command_buffers: vk::PFN_vkAllocateCommandBuffers,
    reset_command_pool: vk::PFN_vkResetCommandPool,
    begin_command_buffer: vk::PFN_vkBeginCommandBuffer,
    end_command_buffer: vk::PFN_vkEndCommandBuffer,
    cmd_begin_render_pass: vk::PFN_vkCmdBeginRenderPass,
    cmd_end_render_pass: vk::PFN_vkCmdEndRenderPass,
    cmd_bind_pipeline: vk::PFN_vkCmdBindPipeline,
    cmd_bind_descriptor_sets: vk::PFN_vkCmdBindDescriptorSets,
    cmd_push_constants: vk::PFN_vkCmdPushConstants,
    cmd_set_viewport: vk::PFN_vkCmdSetViewport,
    cmd_set_scissor: vk::PFN_vkCmdSetScissor,
    cmd_draw: vk::PFN_vkCmdDraw,
    cmd_pipeline_barrier: vk::PFN_vkCmdPipelineBarrier,
    cmd_copy_buffer_to_image: vk::PFN_vkCmdCopyBufferToImage,
    queue_submit: vk::PFN_vkQueueSubmit,
    create_fence: vk::PFN_vkCreateFence,
    destroy_fence: vk::PFN_vkDestroyFence,
    wait_for_fences: vk::PFN_vkWaitForFences,
    reset_fences: vk::PFN_vkResetFences,
    device_wait_idle: vk::PFN_vkDeviceWaitIdle,
    get_physical_device_memory_properties: vk::PFN_vkGetPhysicalDeviceMemoryProperties,
}

fn load_named<T>(gdpa: vk::PFN_vkGetDeviceProcAddr, device: vk::Device, name: &str) -> Option<T> {
    let cname = std::ffi::CString::new(name).ok()?;
    let proc = unsafe { gdpa(device, cname.as_ptr()) };
    // SAFETY: every `T` used here is an `Option<unsafe extern "system" fn ...>`.
    unsafe { std::mem::transmute_copy::<vk::PFN_vkVoidFunction, Option<T>>(&proc) }
}

macro_rules! need {
    ($gdpa:expr, $device:expr, $name:literal, $ty:ty) => {
        match load_named::<$ty>($gdpa, $device, $name) {
            Some(f) => f,
            None => {
                log(concat!("missing device function ", $name));
                return None;
            }
        }
    };
}

impl VkFns {
    unsafe fn load(
        gdpa: vk::PFN_vkGetDeviceProcAddr,
        gipa: vk::PFN_vkGetInstanceProcAddr,
        instance: vk::Instance,
        device: vk::Device,
    ) -> Option<Self> {
        let phys = |name: &CStr| -> vk::PFN_vkVoidFunction {
            gipa(instance, name.as_ptr())
        };
        let mem_proc = phys(c"vkGetPhysicalDeviceMemoryProperties");
        if mem_proc.is_none() {
            log("missing instance function vkGetPhysicalDeviceMemoryProperties");
        }
        let get_phys_mem: vk::PFN_vkGetPhysicalDeviceMemoryProperties =
            std::mem::transmute_copy(&mem_proc);
        Some(Self {
            create_render_pass: need!(gdpa, device, "vkCreateRenderPass", vk::PFN_vkCreateRenderPass),
            destroy_render_pass: need!(gdpa, device, "vkDestroyRenderPass", vk::PFN_vkDestroyRenderPass),
            create_framebuffer: need!(gdpa, device, "vkCreateFramebuffer", vk::PFN_vkCreateFramebuffer),
            destroy_framebuffer: need!(gdpa, device, "vkDestroyFramebuffer", vk::PFN_vkDestroyFramebuffer),
            create_image_view: need!(gdpa, device, "vkCreateImageView", vk::PFN_vkCreateImageView),
            destroy_image_view: need!(gdpa, device, "vkDestroyImageView", vk::PFN_vkDestroyImageView),
            create_image: need!(gdpa, device, "vkCreateImage", vk::PFN_vkCreateImage),
            destroy_image: need!(gdpa, device, "vkDestroyImage", vk::PFN_vkDestroyImage),
            get_image_memory_requirements: need!(gdpa, device, "vkGetImageMemoryRequirements", vk::PFN_vkGetImageMemoryRequirements),
            allocate_memory: need!(gdpa, device, "vkAllocateMemory", vk::PFN_vkAllocateMemory),
            free_memory: need!(gdpa, device, "vkFreeMemory", vk::PFN_vkFreeMemory),
            bind_image_memory: need!(gdpa, device, "vkBindImageMemory", vk::PFN_vkBindImageMemory),
            create_buffer: need!(gdpa, device, "vkCreateBuffer", vk::PFN_vkCreateBuffer),
            destroy_buffer: need!(gdpa, device, "vkDestroyBuffer", vk::PFN_vkDestroyBuffer),
            get_buffer_memory_requirements: need!(gdpa, device, "vkGetBufferMemoryRequirements", vk::PFN_vkGetBufferMemoryRequirements),
            bind_buffer_memory: need!(gdpa, device, "vkBindBufferMemory", vk::PFN_vkBindBufferMemory),
            map_memory: need!(gdpa, device, "vkMapMemory", vk::PFN_vkMapMemory),
            unmap_memory: need!(gdpa, device, "vkUnmapMemory", vk::PFN_vkUnmapMemory),
            create_sampler: need!(gdpa, device, "vkCreateSampler", vk::PFN_vkCreateSampler),
            destroy_sampler: need!(gdpa, device, "vkDestroySampler", vk::PFN_vkDestroySampler),
            create_shader_module: need!(gdpa, device, "vkCreateShaderModule", vk::PFN_vkCreateShaderModule),
            destroy_shader_module: need!(gdpa, device, "vkDestroyShaderModule", vk::PFN_vkDestroyShaderModule),
            create_pipeline_layout: need!(gdpa, device, "vkCreatePipelineLayout", vk::PFN_vkCreatePipelineLayout),
            destroy_pipeline_layout: need!(gdpa, device, "vkDestroyPipelineLayout", vk::PFN_vkDestroyPipelineLayout),
            create_graphics_pipelines: need!(gdpa, device, "vkCreateGraphicsPipelines", vk::PFN_vkCreateGraphicsPipelines),
            destroy_pipeline: need!(gdpa, device, "vkDestroyPipeline", vk::PFN_vkDestroyPipeline),
            create_descriptor_set_layout: need!(gdpa, device, "vkCreateDescriptorSetLayout", vk::PFN_vkCreateDescriptorSetLayout),
            destroy_descriptor_set_layout: need!(gdpa, device, "vkDestroyDescriptorSetLayout", vk::PFN_vkDestroyDescriptorSetLayout),
            create_descriptor_pool: need!(gdpa, device, "vkCreateDescriptorPool", vk::PFN_vkCreateDescriptorPool),
            destroy_descriptor_pool: need!(gdpa, device, "vkDestroyDescriptorPool", vk::PFN_vkDestroyDescriptorPool),
            allocate_descriptor_sets: need!(gdpa, device, "vkAllocateDescriptorSets", vk::PFN_vkAllocateDescriptorSets),
            update_descriptor_sets: need!(gdpa, device, "vkUpdateDescriptorSets", vk::PFN_vkUpdateDescriptorSets),
            create_command_pool: need!(gdpa, device, "vkCreateCommandPool", vk::PFN_vkCreateCommandPool),
            destroy_command_pool: need!(gdpa, device, "vkDestroyCommandPool", vk::PFN_vkDestroyCommandPool),
            allocate_command_buffers: need!(gdpa, device, "vkAllocateCommandBuffers", vk::PFN_vkAllocateCommandBuffers),
            reset_command_pool: need!(gdpa, device, "vkResetCommandPool", vk::PFN_vkResetCommandPool),
            begin_command_buffer: need!(gdpa, device, "vkBeginCommandBuffer", vk::PFN_vkBeginCommandBuffer),
            end_command_buffer: need!(gdpa, device, "vkEndCommandBuffer", vk::PFN_vkEndCommandBuffer),
            cmd_begin_render_pass: need!(gdpa, device, "vkCmdBeginRenderPass", vk::PFN_vkCmdBeginRenderPass),
            cmd_end_render_pass: need!(gdpa, device, "vkCmdEndRenderPass", vk::PFN_vkCmdEndRenderPass),
            cmd_bind_pipeline: need!(gdpa, device, "vkCmdBindPipeline", vk::PFN_vkCmdBindPipeline),
            cmd_bind_descriptor_sets: need!(gdpa, device, "vkCmdBindDescriptorSets", vk::PFN_vkCmdBindDescriptorSets),
            cmd_push_constants: need!(gdpa, device, "vkCmdPushConstants", vk::PFN_vkCmdPushConstants),
            cmd_set_viewport: need!(gdpa, device, "vkCmdSetViewport", vk::PFN_vkCmdSetViewport),
            cmd_set_scissor: need!(gdpa, device, "vkCmdSetScissor", vk::PFN_vkCmdSetScissor),
            cmd_draw: need!(gdpa, device, "vkCmdDraw", vk::PFN_vkCmdDraw),
            cmd_pipeline_barrier: need!(gdpa, device, "vkCmdPipelineBarrier", vk::PFN_vkCmdPipelineBarrier),
            cmd_copy_buffer_to_image: need!(gdpa, device, "vkCmdCopyBufferToImage", vk::PFN_vkCmdCopyBufferToImage),
            queue_submit: need!(gdpa, device, "vkQueueSubmit", vk::PFN_vkQueueSubmit),
            create_fence: need!(gdpa, device, "vkCreateFence", vk::PFN_vkCreateFence),
            destroy_fence: need!(gdpa, device, "vkDestroyFence", vk::PFN_vkDestroyFence),
            wait_for_fences: need!(gdpa, device, "vkWaitForFences", vk::PFN_vkWaitForFences),
            reset_fences: need!(gdpa, device, "vkResetFences", vk::PFN_vkResetFences),
            device_wait_idle: need!(gdpa, device, "vkDeviceWaitIdle", vk::PFN_vkDeviceWaitIdle),
            get_physical_device_memory_properties: get_phys_mem,
        })
    }
}

// --- layer state -------------------------------------------------------------

struct DeviceState {
    physical_device: vk::PhysicalDevice,
    next_gdpa: vk::PFN_vkGetDeviceProcAddr,
    next_present: Option<vk::PFN_vkQueuePresentKHR>,
    next_get_queue: Option<vk::PFN_vkGetDeviceQueue>,
    next_get_queue2: Option<vk::PFN_vkGetDeviceQueue2>,
    fns: Option<VkFns>,
    memory_properties: vk::PhysicalDeviceMemoryProperties,
}

/// One swapchain's overlay resources. Raw Vulkan handles are kept as their
/// numeric wrappers; all access happens under the layer mutex.
struct SwapchainOverlay {
    device: u64,
    extent: vk::Extent2D,
    queue_family: u32,
    framebuffers: Vec<vk::Framebuffer>,
    image_views: Vec<vk::ImageView>,
    render_pass: vk::RenderPass,
    pipeline_layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    descriptor_layout: vk::DescriptorSetLayout,
    descriptor_pool: vk::DescriptorPool,
    descriptor_set: vk::DescriptorSet,
    sampler: vk::Sampler,
    command_pool: vk::CommandPool,
    command_buffer: vk::CommandBuffer,
    fence: vk::Fence,
    upload: Option<Atlas>,
    last_draw_ns: u64,
    last_metrics_ns: u64,
    /// Newest system-metrics sample (also written to the CSV logger).
    last_metrics: Option<rusthud_metrics::Metrics>,
    frames: VecDeque<u64>,
    hud: HudRenderer,
    collector: Collector,
    control: Arc<Mutex<Control>>,
    control_version: u64,
}

struct Atlas {
    image: vk::Image,
    image_view: vk::ImageView,
    memory: vk::DeviceMemory,
    staging: vk::Buffer,
    staging_memory: vk::DeviceMemory,
    staging_size: u64,
    width: u32,
    height: u32,
    layout_known: bool,
}

struct HudHandle {
    control: Arc<Mutex<Control>>,
    font: Option<HudFont>,
}

#[derive(Default)]
struct LayerState {
    instance_gipa: Option<vk::PFN_vkGetInstanceProcAddr>,
    instance: u64,
    devices: HashMap<u64, Arc<DeviceState>>,
    queues: HashMap<u64, (u64, u32)>, // VkQueue raw -> (VkDevice raw, family index)
    swapchains: HashMap<u64, SwapchainOverlay>,
    fallback_present: Option<vk::PFN_vkQueuePresentKHR>,
    hud: Option<HudHandle>,
}

fn layer_state() -> &'static Mutex<LayerState> {
    static STATE: OnceLock<Mutex<LayerState>> = OnceLock::new();
    STATE.get_or_init(|| Mutex::new(LayerState::default()))
}

fn log_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("RUSTHUD_LOG").is_some())
}

fn log(message: &str) {
    if log_enabled() {
        static T0: OnceLock<std::time::Instant> = OnceLock::new();
        let t = T0.get_or_init(std::time::Instant::now).elapsed();
        eprintln!("rusthud[vk] [{:7.2}s]: {message}", t.as_secs_f64());
    }
}

// --- frame recording -----------------------------------------------------------

fn record_present() -> Option<u64> {
    static WRITER: OnceLock<Option<RingWriter>> = OnceLock::new();
    static PRESENT_LOCK: Mutex<()> = Mutex::new(());
    // Several present calls at once (rare) must not interleave the seqlock
    // writes; the lock is uncontended in the normal single-queue case.
    let _guard = PRESENT_LOCK.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    let writer = WRITER.get_or_init(|| {
        if std::env::var_os("RUSTHUD").is_none() {
            return None;
        }
        rusthud_core::cleanup_stale(std::process::id());
        let pid = std::process::id();
        let name = rusthud_core::ring_file_name(pid);
        for dir in rusthud_core::runtime_dirs() {
            let path = dir.join(&name);
            match RingWriter::create(&path, pid, rusthud_core::DEFAULT_CAPACITY) {
                Ok(writer) => {
                    log(&format!("ring {}", path.display()));
                    return Some(writer);
                }
                Err(error) => log(&format!("ring {} failed: {error}", path.display())),
            }
        }
        None
    });
    let writer = writer.as_ref()?;
    let ts = now_monotonic_ns()?;
    writer.record(ts);
    Some(ts)
}

// --- helpers -------------------------------------------------------------------

unsafe fn find_layer_chain<T>(mut p_next: *const c_void, s_type: u32) -> Option<*mut T> {
    // Every Vulkan struct starts with sType (u32) and pNext (pointer at
    // offset 8), and the loader's link node has `function` at offset 16.
    while !p_next.is_null() {
        let raw = p_next as *const u8;
        let st = (raw as *const u32).read_unaligned();
        let next = (raw.add(8) as *const *const c_void).read_unaligned();
        if st == s_type {
            let function = (raw.add(16) as *const u32).read_unaligned();
            if function == LAYER_LINK_INFO {
                return Some(p_next as *mut T);
            }
        }
        p_next = next;
    }
    None
}

macro_rules! export_fn {
    ($f:expr) => {{
        // SAFETY: function items are just code addresses; a Vulkan proc
        // pointer is an Option of a system fn with no arguments.
        Some(unsafe {
            std::mem::transmute::<*const (), unsafe extern "system" fn()>($f as *const ())
        })
    }};
}

fn transmute_proc<T>(proc: vk::PFN_vkVoidFunction) -> Option<T> {
    // SAFETY: `T` is always a `PFN_*` system function pointer; `None` stays
    // null because `Option<fn>` is a nullable function pointer.
    unsafe { std::mem::transmute_copy::<vk::PFN_vkVoidFunction, Option<T>>(&proc) }
}

unsafe fn find_memory_type(
    props: &vk::PhysicalDeviceMemoryProperties,
    type_bits: u32,
    required: vk::MemoryPropertyFlags,
) -> Option<u32> {
    for index in 0..props.memory_type_count {
        let bit = 1u32 << index;
        if type_bits & bit != 0
            && props.memory_types[index as usize].property_flags.contains(required)
        {
            return Some(index);
        }
    }
    None
}

// --- overlay rendering ----------------------------------------------------------

/// Builds the swapchain's overlay resources. Returns `None` on any failure:
/// the swapchain then simply goes without a HUD, the game is unaffected.
#[allow(clippy::too_many_arguments)]
unsafe fn build_overlay(
    device: vk::Device,
    state: &DeviceState,
    swapchain: vk::SwapchainKHR,
    get_swapchain_images: vk::PFN_vkGetSwapchainImagesKHR,
    format: vk::Format,
    extent: vk::Extent2D,
    queue_family: u32,
    options: HudOptions,
    font: Option<HudFont>,
    control: Arc<Mutex<Control>>,
) -> Option<SwapchainOverlay> {
    let fns = state.fns.as_ref()?;
    let dev = device;

    // Swapchain images and views.
    let mut count = 0u32;
    if (get_swapchain_images)(dev, swapchain, &mut count, std::ptr::null_mut()) != vk::Result::SUCCESS || count == 0 {
        return None;
    }
    let mut images = vec![vk::Image::null(); count as usize];
    if (get_swapchain_images)(dev, swapchain, &mut count, images.as_mut_ptr()) != vk::Result::SUCCESS {
        return None;
    }

    let mut image_views = Vec::with_capacity(images.len());
    for &image in &images {
        let mut view_ci = vk::ImageViewCreateInfo::default();
        view_ci.image = image;
        view_ci.view_type = vk::ImageViewType::TYPE_2D;
        view_ci.format = format;
        view_ci.components = vk::ComponentMapping::default();
        view_ci.subresource_range = vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        };
        let mut view = vk::ImageView::null();
        if (fns.create_image_view)(dev, &view_ci, std::ptr::null(), &mut view) != vk::Result::SUCCESS {
            for v in image_views {
                (fns.destroy_image_view)(dev, v, std::ptr::null());
            }
            return None;
        }
        image_views.push(view);
    }

    // Render pass: keep what the game drew, start and end in the layout the
    // presentation engine expects.
    let attachment = vk::AttachmentDescription {
        flags: vk::AttachmentDescriptionFlags::empty(),
        format,
        samples: vk::SampleCountFlags::TYPE_1,
        load_op: vk::AttachmentLoadOp::LOAD,
        store_op: vk::AttachmentStoreOp::STORE,
        stencil_load_op: vk::AttachmentLoadOp::DONT_CARE,
        stencil_store_op: vk::AttachmentStoreOp::DONT_CARE,
        initial_layout: vk::ImageLayout::PRESENT_SRC_KHR,
        final_layout: vk::ImageLayout::PRESENT_SRC_KHR,
    };
    let color_ref = vk::AttachmentReference {
        attachment: 0,
        layout: vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
    };
    let subpass = vk::SubpassDescription {
        flags: vk::SubpassDescriptionFlags::empty(),
        pipeline_bind_point: vk::PipelineBindPoint::GRAPHICS,
        input_attachment_count: 0,
        p_input_attachments: std::ptr::null(),
        color_attachment_count: 1,
        p_color_attachments: &color_ref,
        p_resolve_attachments: std::ptr::null(),
        p_depth_stencil_attachment: std::ptr::null(),
        preserve_attachment_count: 0,
        p_preserve_attachments: std::ptr::null(),
        _marker: Default::default(),
    };
    let dependencies = [
        vk::SubpassDependency {
            src_subpass: vk::SUBPASS_EXTERNAL,
            dst_subpass: 0,
            src_stage_mask: vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
            dst_stage_mask: vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
            src_access_mask: vk::AccessFlags::empty(),
            dst_access_mask: vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
            dependency_flags: vk::DependencyFlags::empty(),
        },
        vk::SubpassDependency {
            src_subpass: 0,
            dst_subpass: vk::SUBPASS_EXTERNAL,
            src_stage_mask: vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
            dst_stage_mask: vk::PipelineStageFlags::BOTTOM_OF_PIPE,
            src_access_mask: vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
            dst_access_mask: vk::AccessFlags::empty(),
            dependency_flags: vk::DependencyFlags::empty(),
        },
    ];
    let attachments = [attachment];
    let subpasses = [subpass];
    let rp_ci = vk::RenderPassCreateInfo::default()
        .attachments(&attachments)
        .subpasses(&subpasses)
        .dependencies(&dependencies);
    let mut render_pass = vk::RenderPass::null();
    if (fns.create_render_pass)(dev, &rp_ci, std::ptr::null(), &mut render_pass) != vk::Result::SUCCESS {
        for v in image_views {
            (fns.destroy_image_view)(dev, v, std::ptr::null());
        }
        return None;
    }

    let mut framebuffers = Vec::with_capacity(image_views.len());
    for &view in &image_views {
        let views = [view];
        let mut fb_ci = vk::FramebufferCreateInfo::default()
            .attachments(&views)
            .width(extent.width)
            .height(extent.height)
            .layers(1);
        fb_ci.render_pass = render_pass;
        let mut fb = vk::Framebuffer::null();
        if (fns.create_framebuffer)(dev, &fb_ci, std::ptr::null(), &mut fb) != vk::Result::SUCCESS {
            for f in framebuffers {
                (fns.destroy_framebuffer)(dev, f, std::ptr::null());
            }
            (fns.destroy_render_pass)(dev, render_pass, std::ptr::null());
            for v in image_views {
                (fns.destroy_image_view)(dev, v, std::ptr::null());
            }
            return None;
        }
        framebuffers.push(fb);
    }

    // Descriptor set layout: one combined image sampler.
    let mut binding = vk::DescriptorSetLayoutBinding::default();
    binding.binding = 0;
    binding.descriptor_type = vk::DescriptorType::COMBINED_IMAGE_SAMPLER;
    binding.descriptor_count = 1;
    binding.stage_flags = vk::ShaderStageFlags::FRAGMENT;
    let bindings = [binding];
    let dsl_ci = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);
    let mut descriptor_layout = vk::DescriptorSetLayout::null();
    if (fns.create_descriptor_set_layout)(dev, &dsl_ci, std::ptr::null(), &mut descriptor_layout) != vk::Result::SUCCESS {
        destroy_swapchain_resources_partial(fns, dev, &framebuffers, &image_views, render_pass, vk::PipelineLayout::null(), vk::Pipeline::null(), vk::DescriptorSetLayout::null(), vk::DescriptorPool::null());
        return None;
    }

    // Shader modules and pipeline.
    let vert = shader_module(fns, dev, HUD_VERT_SPV)?;
    let frag = match shader_module(fns, dev, HUD_FRAG_SPV) {
        Some(m) => m,
        None => {
            (fns.destroy_shader_module)(dev, vert, std::ptr::null());
            return None;
        }
    };

    let push_range = vk::PushConstantRange {
        stage_flags: vk::ShaderStageFlags::VERTEX,
        offset: 0,
        size: 16,
    };
    let set_layouts = [descriptor_layout];
    let push_ranges = [push_range];
    let pl_ci = vk::PipelineLayoutCreateInfo::default()
        .set_layouts(&set_layouts)
        .push_constant_ranges(&push_ranges);
    let mut pipeline_layout = vk::PipelineLayout::null();
    let pl_ok = (fns.create_pipeline_layout)(dev, &pl_ci, std::ptr::null(), &mut pipeline_layout) == vk::Result::SUCCESS;

    let mut pipeline = vk::Pipeline::null();
    if pl_ok {
        let entry = c"main".as_ptr();
        let mut stage_vert = vk::PipelineShaderStageCreateInfo::default();
        stage_vert.stage = vk::ShaderStageFlags::VERTEX;
        stage_vert.module = vert;
        stage_vert.p_name = entry;
        let mut stage_frag = vk::PipelineShaderStageCreateInfo::default();
        stage_frag.stage = vk::ShaderStageFlags::FRAGMENT;
        stage_frag.module = frag;
        stage_frag.p_name = entry;
        let stages = [stage_vert, stage_frag];
        let stages_slice = &stages;

        let vertex_input = vk::PipelineVertexInputStateCreateInfo::default();
        let mut assembly = vk::PipelineInputAssemblyStateCreateInfo::default();
        assembly.topology = vk::PrimitiveTopology::TRIANGLE_STRIP;
        let mut viewport_state = vk::PipelineViewportStateCreateInfo::default();
        viewport_state.viewport_count = 1;
        viewport_state.scissor_count = 1;
        let mut raster = vk::PipelineRasterizationStateCreateInfo::default();
        raster.polygon_mode = vk::PolygonMode::FILL;
        raster.cull_mode = vk::CullModeFlags::NONE;
        raster.front_face = vk::FrontFace::CLOCKWISE;
        raster.line_width = 1.0;
        let mut multisample = vk::PipelineMultisampleStateCreateInfo::default();
        multisample.rasterization_samples = vk::SampleCountFlags::TYPE_1;
        let mut blend_attachment = vk::PipelineColorBlendAttachmentState::default();
        blend_attachment.blend_enable = vk::TRUE;
        blend_attachment.src_color_blend_factor = vk::BlendFactor::ONE;
        blend_attachment.dst_color_blend_factor = vk::BlendFactor::ONE_MINUS_SRC_ALPHA;
        blend_attachment.color_blend_op = vk::BlendOp::ADD;
        blend_attachment.src_alpha_blend_factor = vk::BlendFactor::ONE;
        blend_attachment.dst_alpha_blend_factor = vk::BlendFactor::ONE_MINUS_SRC_ALPHA;
        blend_attachment.alpha_blend_op = vk::BlendOp::ADD;
        blend_attachment.color_write_mask = vk::ColorComponentFlags::R | vk::ColorComponentFlags::G | vk::ColorComponentFlags::B | vk::ColorComponentFlags::A;
        let blend_attachments = [blend_attachment];
        let blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&blend_attachments);
        let dynamic_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
        let dynamic = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic_states);

        let mut gp_ci = vk::GraphicsPipelineCreateInfo::default();
        gp_ci.p_stages = stages_slice.as_ptr();
        gp_ci.stage_count = stages_slice.len() as u32;
        gp_ci.p_vertex_input_state = &vertex_input;
        gp_ci.p_input_assembly_state = &assembly;
        gp_ci.p_viewport_state = &viewport_state;
        gp_ci.p_rasterization_state = &raster;
        gp_ci.p_multisample_state = &multisample;
        gp_ci.p_color_blend_state = &blend;
        gp_ci.p_dynamic_state = &dynamic;
        gp_ci.layout = pipeline_layout;
        gp_ci.render_pass = render_pass;
        gp_ci.subpass = 0;
        let result = (fns.create_graphics_pipelines)(
            dev,
            vk::PipelineCache::null(),
            1,
            &gp_ci,
            std::ptr::null(),
            &mut pipeline,
        );
        if result != vk::Result::SUCCESS {
            pipeline = vk::Pipeline::null();
        }
    }
    (fns.destroy_shader_module)(dev, vert, std::ptr::null());
    (fns.destroy_shader_module)(dev, frag, std::ptr::null());
    if pipeline.is_null() {
        if !pipeline_layout.is_null() {
            (fns.destroy_pipeline_layout)(dev, pipeline_layout, std::ptr::null());
        }
        destroy_swapchain_resources_partial(fns, dev, &framebuffers, &image_views, render_pass, vk::PipelineLayout::null(), vk::Pipeline::null(), descriptor_layout, vk::DescriptorPool::null());
        return None;
    }

    // Descriptor pool and set (filled when the atlas exists).
    let mut pool_size = vk::DescriptorPoolSize::default();
    pool_size.ty = vk::DescriptorType::COMBINED_IMAGE_SAMPLER;
    pool_size.descriptor_count = 1;
    let pool_sizes = [pool_size];
    let mut pool_ci = vk::DescriptorPoolCreateInfo::default().pool_sizes(&pool_sizes);
    pool_ci.max_sets = 1;
    let mut descriptor_pool = vk::DescriptorPool::null();
    if (fns.create_descriptor_pool)(dev, &pool_ci, std::ptr::null(), &mut descriptor_pool) != vk::Result::SUCCESS {
        (fns.destroy_pipeline)(dev, pipeline, std::ptr::null());
        (fns.destroy_pipeline_layout)(dev, pipeline_layout, std::ptr::null());
        destroy_swapchain_resources_partial(fns, dev, &framebuffers, &image_views, render_pass, vk::PipelineLayout::null(), vk::Pipeline::null(), descriptor_layout, vk::DescriptorPool::null());
        return None;
    }
    let alloc_layouts = [descriptor_layout];
    let mut alloc_info = vk::DescriptorSetAllocateInfo::default().set_layouts(&alloc_layouts);
    alloc_info.descriptor_pool = descriptor_pool;
    let mut descriptor_set = vk::DescriptorSet::null();
    if (fns.allocate_descriptor_sets)(dev, &alloc_info, &mut descriptor_set) != vk::Result::SUCCESS {
        (fns.destroy_descriptor_pool)(dev, descriptor_pool, std::ptr::null());
        (fns.destroy_pipeline)(dev, pipeline, std::ptr::null());
        (fns.destroy_pipeline_layout)(dev, pipeline_layout, std::ptr::null());
        destroy_swapchain_resources_partial(fns, dev, &framebuffers, &image_views, render_pass, vk::PipelineLayout::null(), vk::Pipeline::null(), descriptor_layout, vk::DescriptorPool::null());
        return None;
    }

    // Sampler (linear filtering, clamp to edge).
    let mut sampler_ci = vk::SamplerCreateInfo::default();
    sampler_ci.mag_filter = vk::Filter::LINEAR;
    sampler_ci.min_filter = vk::Filter::LINEAR;
    sampler_ci.mipmap_mode = vk::SamplerMipmapMode::NEAREST;
    sampler_ci.address_mode_u = vk::SamplerAddressMode::CLAMP_TO_EDGE;
    sampler_ci.address_mode_v = vk::SamplerAddressMode::CLAMP_TO_EDGE;
    sampler_ci.address_mode_w = vk::SamplerAddressMode::CLAMP_TO_EDGE;
    sampler_ci.max_lod = 0.0;
    let mut sampler = vk::Sampler::null();
    if (fns.create_sampler)(dev, &sampler_ci, std::ptr::null(), &mut sampler) != vk::Result::SUCCESS {
        (fns.destroy_descriptor_pool)(dev, descriptor_pool, std::ptr::null());
        (fns.destroy_pipeline)(dev, pipeline, std::ptr::null());
        (fns.destroy_pipeline_layout)(dev, pipeline_layout, std::ptr::null());
        destroy_swapchain_resources_partial(fns, dev, &framebuffers, &image_views, render_pass, vk::PipelineLayout::null(), vk::Pipeline::null(), descriptor_layout, vk::DescriptorPool::null());
        return None;
    }

    // The command pool, command buffer and fence are created lazily on the
    // first present, once the queue the application actually presents on (and
    // so its family) is known: recording graphics commands into a pool of a
    // transfer-only family crashes the driver.
    Some(SwapchainOverlay {
        device: dev.as_raw(),
        extent,
        queue_family,
        framebuffers,
        image_views,
        render_pass,
        pipeline_layout,
        pipeline,
        descriptor_layout,
        descriptor_pool,
        descriptor_set,
        sampler,
        command_pool: vk::CommandPool::null(),
        command_buffer: vk::CommandBuffer::null(),
        fence: vk::Fence::null(),
        upload: None,
        last_draw_ns: 0,
        last_metrics_ns: 0,
        last_metrics: None,
        frames: VecDeque::new(),
        hud: HudRenderer::new(options, font),
        collector: Collector::new(),
        control,
        control_version: 0,
    })
}

unsafe fn shader_module(fns: &VkFns, device: vk::Device, bytes: &[u8]) -> Option<vk::ShaderModule> {
    // SPIR-V is a stream of 32-bit words; copy into aligned storage.
    let words: Vec<u32> = bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let mut ci = vk::ShaderModuleCreateInfo::default();
    ci.code_size = words.len() * 4;
    ci.p_code = words.as_ptr();
    let mut module = vk::ShaderModule::null();
    if (fns.create_shader_module)(device, &ci, std::ptr::null(), &mut module) == vk::Result::SUCCESS {
        Some(module)
    } else {
        None
    }
}

unsafe fn destroy_swapchain_resources_partial(
    fns: &VkFns,
    device: vk::Device,
    framebuffers: &[vk::Framebuffer],
    image_views: &[vk::ImageView],
    render_pass: vk::RenderPass,
    pipeline_layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    descriptor_layout: vk::DescriptorSetLayout,
    descriptor_pool: vk::DescriptorPool,
) {
    let null = std::ptr::null();
    for &fb in framebuffers {
        (fns.destroy_framebuffer)(device, fb, null);
    }
    if !pipeline.is_null() {
        (fns.destroy_pipeline)(device, pipeline, null);
    }
    if !pipeline_layout.is_null() {
        (fns.destroy_pipeline_layout)(device, pipeline_layout, null);
    }
    if !descriptor_pool.is_null() {
        (fns.destroy_descriptor_pool)(device, descriptor_pool, null);
    }
    if !descriptor_layout.is_null() {
        (fns.destroy_descriptor_set_layout)(device, descriptor_layout, null);
    }
    if !render_pass.is_null() {
        (fns.destroy_render_pass)(device, render_pass, null);
    }
    for &view in image_views {
        (fns.destroy_image_view)(device, view, null);
    }
}

/// Creates the RGBA texture for `width` x `height` and uploads the canvas for
/// the first time (the command buffer uploads later updates).
unsafe fn create_atlas(
    fns: &VkFns,
    device: vk::Device,
    state: &DeviceState,
    overlay: &mut SwapchainOverlay,
    width: u32,
    height: u32,
) -> bool {
    let null = std::ptr::null();
    let mut image_ci = vk::ImageCreateInfo::default();
    image_ci.image_type = vk::ImageType::TYPE_2D;
    image_ci.format = vk::Format::R8G8B8A8_UNORM;
    image_ci.extent = vk::Extent3D { width, height, depth: 1 };
    image_ci.mip_levels = 1;
    image_ci.array_layers = 1;
    image_ci.samples = vk::SampleCountFlags::TYPE_1;
    image_ci.tiling = vk::ImageTiling::OPTIMAL;
    image_ci.usage = vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::SAMPLED;
    image_ci.sharing_mode = vk::SharingMode::EXCLUSIVE;
    image_ci.initial_layout = vk::ImageLayout::UNDEFINED;
    let mut image = vk::Image::null();
    if (fns.create_image)(device, &image_ci, null, &mut image) != vk::Result::SUCCESS {
        return false;
    }
    let mut requirements = vk::MemoryRequirements::default();
    (fns.get_image_memory_requirements)(device, image, &mut requirements);
    let Some(memory_type) = find_memory_type(&state.memory_properties, requirements.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL) else {
        (fns.destroy_image)(device, image, null);
        return false;
    };
    let mut alloc = vk::MemoryAllocateInfo::default();
    alloc.allocation_size = requirements.size;
    alloc.memory_type_index = memory_type;
    let mut memory = vk::DeviceMemory::null();
    if (fns.allocate_memory)(device, &alloc, null, &mut memory) != vk::Result::SUCCESS {
        (fns.destroy_image)(device, image, null);
        return false;
    }
    if (fns.bind_image_memory)(device, image, memory, 0) != vk::Result::SUCCESS {
        (fns.free_memory)(device, memory, null);
        (fns.destroy_image)(device, image, null);
        return false;
    }
    let mut view_ci = vk::ImageViewCreateInfo::default();
    view_ci.image = image;
    view_ci.view_type = vk::ImageViewType::TYPE_2D;
    view_ci.format = vk::Format::R8G8B8A8_UNORM;
    view_ci.subresource_range = vk::ImageSubresourceRange {
        aspect_mask: vk::ImageAspectFlags::COLOR,
        base_mip_level: 0,
        level_count: 1,
        base_array_layer: 0,
        layer_count: 1,
    };
    let mut image_view = vk::ImageView::null();
    if (fns.create_image_view)(device, &view_ci, null, &mut image_view) != vk::Result::SUCCESS {
        (fns.free_memory)(device, memory, null);
        (fns.destroy_image)(device, image, null);
        return false;
    }
    let staging_size = (width as u64) * (height as u64) * 4;
    let mut buffer_ci = vk::BufferCreateInfo::default();
    buffer_ci.size = staging_size;
    buffer_ci.usage = vk::BufferUsageFlags::TRANSFER_SRC;
    buffer_ci.sharing_mode = vk::SharingMode::EXCLUSIVE;
    let mut staging = vk::Buffer::null();
    if (fns.create_buffer)(device, &buffer_ci, null, &mut staging) != vk::Result::SUCCESS {
        (fns.destroy_image_view)(device, image_view, null);
        (fns.free_memory)(device, memory, null);
        (fns.destroy_image)(device, image, null);
        return false;
    }
    let mut buffer_req = vk::MemoryRequirements::default();
    (fns.get_buffer_memory_requirements)(device, staging, &mut buffer_req);
    let Some(buffer_type) = find_memory_type(
        &state.memory_properties,
        buffer_req.memory_type_bits,
        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
    ) else {
        (fns.destroy_buffer)(device, staging, null);
        (fns.destroy_image_view)(device, image_view, null);
        (fns.free_memory)(device, memory, null);
        (fns.destroy_image)(device, image, null);
        return false;
    };
    let mut buffer_alloc = vk::MemoryAllocateInfo::default();
    buffer_alloc.allocation_size = buffer_req.size;
    buffer_alloc.memory_type_index = buffer_type;
    let mut staging_memory = vk::DeviceMemory::null();
    if (fns.allocate_memory)(device, &buffer_alloc, null, &mut staging_memory) != vk::Result::SUCCESS {
        (fns.destroy_buffer)(device, staging, null);
        (fns.destroy_image_view)(device, image_view, null);
        (fns.free_memory)(device, memory, null);
        (fns.destroy_image)(device, image, null);
        return false;
    }
    if (fns.bind_buffer_memory)(device, staging, staging_memory, 0) != vk::Result::SUCCESS {
        (fns.free_memory)(device, staging_memory, null);
        (fns.destroy_buffer)(device, staging, null);
        (fns.destroy_image_view)(device, image_view, null);
        (fns.free_memory)(device, memory, null);
        (fns.destroy_image)(device, image, null);
        return false;
    }
    overlay.upload = Some(Atlas {
        image,
        image_view,
        memory,
        staging,
        staging_memory,
        staging_size,
        width,
        height,
        layout_known: false,
    });
    let mut info = vk::DescriptorImageInfo::default();
    info.sampler = overlay.sampler;
    info.image_view = image_view;
    info.image_layout = vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;
    let infos = [info];
    let mut write = vk::WriteDescriptorSet::default().image_info(&infos);
    write.dst_set = overlay.descriptor_set;
    write.dst_binding = 0;
    write.dst_array_element = 0;
    write.descriptor_count = 1;
    write.descriptor_type = vk::DescriptorType::COMBINED_IMAGE_SAMPLER;
    (fns.update_descriptor_sets)(device, 1, &write, 0, std::ptr::null());
    true
}

/// Copies the canvas pixels into the staging buffer.
unsafe fn stage_canvas(fns: &VkFns, device: vk::Device, atlas: &Atlas, pixels: &[u8]) {
    let mut ptr: *mut c_void = std::ptr::null_mut();
    if (fns.map_memory)(device, atlas.staging_memory, 0, atlas.staging_size, vk::MemoryMapFlags::empty(), &mut ptr) != vk::Result::SUCCESS || ptr.is_null() {
        return;
    }
    let count = pixels.len().min(atlas.staging_size as usize);
    std::ptr::copy_nonoverlapping(pixels.as_ptr(), ptr as *mut u8, count);
    (fns.unmap_memory)(device, atlas.staging_memory);
}

impl SwapchainOverlay {
    /// Sample system metrics even with the HUD hidden while a log is active,
    /// so the CSV gets its cpu/gpu/ram columns.
    fn collector_wanted(&self) -> bool {
        self.control.lock().map(|c| c.logger.is_active()).unwrap_or(false)
    }
}

/// Draws the HUD into swapchain image `image_index` on `queue`.
unsafe fn draw_hud(
    device: vk::Device,
    state: &DeviceState,
    overlay: &mut SwapchainOverlay,
    queue: vk::Queue,
    image_index: u32,
    frame_ts_ns: u64,
) -> bool {
    let Some(fns) = state.fns.as_ref() else {
        return false;
    };
    if image_index as usize >= overlay.framebuffers.len() {
        return false;
    }
    // Frame history feeds the HUD graph, the logger and the stats.
    overlay.frames.push_back(frame_ts_ns);
    while overlay.frames.len() > 240 {
        overlay.frames.pop_front();
    }
    // Keep the renderer's own history in step (it feeds the frametime graph).
    overlay.hud.push_frame(frame_ts_ns);
    let stats: Option<FrameStats> = {
        let frames: Vec<u64> = overlay.frames.iter().copied().collect();
        stats_from_frames(&frames, 1.0)
    };
    // Pick up control changes (toggle, preset, position, reload) and run the
    // CSV logger; logging works while the HUD is hidden too.
    {
        let mut control = overlay.control.lock().unwrap_or_else(|p| p.into_inner());
        if control.version != overlay.control_version {
            overlay.control_version = control.version;
            overlay.hud.options = control.options.clone();
            overlay.hud.set_system_lines(Vec::new());
            overlay.last_draw_ns = 0;
            overlay.last_metrics_ns = 0;
        }
        control.logger.tick_with_metrics(frame_ts_ns, stats.as_ref(), overlay.last_metrics.as_ref());
        if !control.visible || !control.options.enabled {
            return false;
        }
    }

    let test_mode: u32 = std::env::var("RUSTHUD_TEST_MODE").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
    if test_mode == 1 {
        // No-op submit only: does submitting on the game's queue itself break it?
        if overlay.command_pool.is_null() {
            let mut cmd_pool_ci = vk::CommandPoolCreateInfo::default();
            cmd_pool_ci.queue_family_index = overlay.queue_family;
            cmd_pool_ci.flags = vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER;
            let mut pool = vk::CommandPool::null();
            if (fns.create_command_pool)(device, &cmd_pool_ci, std::ptr::null(), &mut pool) != vk::Result::SUCCESS { return false; }
            let mut cmd_alloc = vk::CommandBufferAllocateInfo::default();
            cmd_alloc.command_pool = pool;
            cmd_alloc.level = vk::CommandBufferLevel::PRIMARY;
            cmd_alloc.command_buffer_count = 1;
            let mut buffer = vk::CommandBuffer::null();
            if (fns.allocate_command_buffers)(device, &cmd_alloc, &mut buffer) != vk::Result::SUCCESS {
                (fns.destroy_command_pool)(device, pool, std::ptr::null());
                return false;
            }
            let mut fence_ci = vk::FenceCreateInfo::default();
            fence_ci.flags = vk::FenceCreateFlags::SIGNALED;
            let mut fence = vk::Fence::null();
            if (fns.create_fence)(device, &fence_ci, std::ptr::null(), &mut fence) != vk::Result::SUCCESS {
                (fns.destroy_command_pool)(device, pool, std::ptr::null());
                return false;
            }
            overlay.command_pool = pool;
            overlay.command_buffer = buffer;
            overlay.fence = fence;
        }
        let wr = (fns.wait_for_fences)(device, 1, &overlay.fence, vk::TRUE, 1_000_000_000);
        if wr != vk::Result::SUCCESS { log(&format!("noop fence wait: {:?}", wr)); }
        let _ = (fns.reset_fences)(device, 1, &overlay.fence);
        let _ = (fns.reset_command_pool)(device, overlay.command_pool, vk::CommandPoolResetFlags::empty());
        let mut begin = vk::CommandBufferBeginInfo::default();
        begin.flags = vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT;
        if (fns.begin_command_buffer)(overlay.command_buffer, &begin) != vk::Result::SUCCESS { return false; }
        if (fns.end_command_buffer)(overlay.command_buffer) != vk::Result::SUCCESS { return false; }
        let cmd_buffers = [overlay.command_buffer];
        let submit = vk::SubmitInfo::default().command_buffers(&cmd_buffers);
        let sr = (fns.queue_submit)(queue, 1, &submit, overlay.fence);
        if sr != vk::Result::SUCCESS { log(&format!("noop queue_submit: {:?}", sr)); }
        return sr == vk::Result::SUCCESS;
    }

    // Refresh the canvas at most every HUD_REFRESH_NS; between refreshes the
    // previous texture is reused and only the quad is drawn.
    let refresh = overlay.last_draw_ns == 0 || frame_ts_ns.saturating_sub(overlay.last_draw_ns) >= HUD_REFRESH_NS;
    let mut updated = false;
    let canvas_size = if refresh {
        // System metrics once a second (nvidia-smi is not free); the own
        // process stands in for the game until the window's pid is wired in.
        if overlay.last_metrics_ns == 0 || frame_ts_ns.saturating_sub(overlay.last_metrics_ns) >= 1_000_000_000 {
            overlay.last_metrics_ns = frame_ts_ns;
            let options = overlay.hud.options.clone();
            if options.has_system() || overlay.collector_wanted() {
                let metrics = overlay.collector.sample(Some(std::process::id()));
                let lines = HudRenderer::format_system_lines(&options, &metrics);
                overlay.hud.set_system_lines(lines);
                overlay.last_metrics = Some(metrics);
            }
        }
        let canvas = overlay.hud.draw(stats.as_ref());
        let (w, h) = (canvas.width, canvas.height);
        let pixels = canvas.pixels.clone();
        let need_atlas = match &overlay.upload {
            Some(atlas) => atlas.width != w || atlas.height != h,
            None => true,
        };
        if need_atlas && !create_atlas(fns, device, state, overlay, w, h) {
            return false;
        }
        if let Some(atlas) = &overlay.upload {
            stage_canvas(fns, device, atlas, &pixels);
            overlay.last_draw_ns = frame_ts_ns;
            updated = true;
        }
        (w, h)
    } else {
        match &overlay.upload {
            Some(atlas) => (atlas.width, atlas.height),
            None => return false,
        }
    };
    let Some(atlas) = overlay.upload.as_ref() else {
        return false;
    };

    if overlay.command_pool.is_null() {
        let mut cmd_pool_ci = vk::CommandPoolCreateInfo::default();
        cmd_pool_ci.queue_family_index = overlay.queue_family;
        cmd_pool_ci.flags = vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER;
        let mut pool = vk::CommandPool::null();
        if (fns.create_command_pool)(device, &cmd_pool_ci, std::ptr::null(), &mut pool) != vk::Result::SUCCESS {
            return false;
        }
        let mut cmd_alloc = vk::CommandBufferAllocateInfo::default();
        cmd_alloc.command_pool = pool;
        cmd_alloc.level = vk::CommandBufferLevel::PRIMARY;
        cmd_alloc.command_buffer_count = 1;
        let mut buffer = vk::CommandBuffer::null();
        if (fns.allocate_command_buffers)(device, &cmd_alloc, &mut buffer) != vk::Result::SUCCESS {
            (fns.destroy_command_pool)(device, pool, std::ptr::null());
            return false;
        }
        let mut fence_ci = vk::FenceCreateInfo::default();
        fence_ci.flags = vk::FenceCreateFlags::SIGNALED;
        let mut fence = vk::Fence::null();
        if (fns.create_fence)(device, &fence_ci, std::ptr::null(), &mut fence) != vk::Result::SUCCESS {
            (fns.destroy_command_pool)(device, pool, std::ptr::null());
            return false;
        }
        overlay.command_pool = pool;
        overlay.command_buffer = buffer;
        overlay.fence = fence;
    }

    // Wait for the previous frame's HUD submit before reusing the structures.
    let wr = (fns.wait_for_fences)(device, 1, &overlay.fence, vk::TRUE, 1_000_000_000);
    if wr != vk::Result::SUCCESS {
        log(&format!("overlay fence wait: {:?}", wr));
    }
    let _ = (fns.reset_fences)(device, 1, &overlay.fence);
    let _ = (fns.reset_command_pool)(device, overlay.command_pool, vk::CommandPoolResetFlags::empty());

    let mut begin = vk::CommandBufferBeginInfo::default();
    begin.flags = vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT;
    if (fns.begin_command_buffer)(overlay.command_buffer, &begin) != vk::Result::SUCCESS {
        return false;
    }
    let cmd = overlay.command_buffer;

    if updated || !atlas.layout_known {
        let range = vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        };
        let old_layout = if atlas.layout_known {
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
        } else {
            vk::ImageLayout::UNDEFINED
        };
        let mut barrier = vk::ImageMemoryBarrier::default();
        barrier.src_access_mask = vk::AccessFlags::empty();
        barrier.dst_access_mask = vk::AccessFlags::TRANSFER_WRITE;
        barrier.old_layout = old_layout;
        barrier.new_layout = vk::ImageLayout::TRANSFER_DST_OPTIMAL;
        barrier.src_queue_family_index = vk::QUEUE_FAMILY_IGNORED;
        barrier.dst_queue_family_index = vk::QUEUE_FAMILY_IGNORED;
        barrier.image = atlas.image;
        barrier.subresource_range = range;
        (fns.cmd_pipeline_barrier)(
            cmd,
            vk::PipelineStageFlags::TOP_OF_PIPE,
            vk::PipelineStageFlags::TRANSFER,
            vk::DependencyFlags::empty(),
            0,
            std::ptr::null(),
            0,
            std::ptr::null(),
            1,
            &barrier,
        );
        let mut region = vk::BufferImageCopy::default();
        region.buffer_offset = 0;
        region.buffer_row_length = 0;
        region.buffer_image_height = 0;
        region.image_subresource = vk::ImageSubresourceLayers {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            mip_level: 0,
            base_array_layer: 0,
            layer_count: 1,
        };
        region.image_offset = vk::Offset3D { x: 0, y: 0, z: 0 };
        region.image_extent = vk::Extent3D { width: atlas.width, height: atlas.height, depth: 1 };
        (fns.cmd_copy_buffer_to_image)(
            cmd,
            atlas.staging,
            atlas.image,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            1,
            &region,
        );
        let mut barrier2 = vk::ImageMemoryBarrier::default();
        barrier2.src_access_mask = vk::AccessFlags::TRANSFER_WRITE;
        barrier2.dst_access_mask = vk::AccessFlags::SHADER_READ;
        barrier2.old_layout = vk::ImageLayout::TRANSFER_DST_OPTIMAL;
        barrier2.new_layout = vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;
        barrier2.src_queue_family_index = vk::QUEUE_FAMILY_IGNORED;
        barrier2.dst_queue_family_index = vk::QUEUE_FAMILY_IGNORED;
        barrier2.image = atlas.image;
        barrier2.subresource_range = range;
        (fns.cmd_pipeline_barrier)(
            cmd,
            vk::PipelineStageFlags::TRANSFER,
            vk::PipelineStageFlags::FRAGMENT_SHADER,
            vk::DependencyFlags::empty(),
            0,
            std::ptr::null(),
            0,
            std::ptr::null(),
            1,
            &barrier2,
        );
        overlay.upload.as_mut().unwrap().layout_known = true;
    }

    let viewport = vk::Viewport {
        x: 0.0,
        y: 0.0,
        width: overlay.extent.width as f32,
        height: overlay.extent.height as f32,
        min_depth: 0.0,
        max_depth: 1.0,
    };
    let scissor = vk::Rect2D {
        offset: vk::Offset2D { x: 0, y: 0 },
        extent: overlay.extent,
    };
    let (px, py) = place_hud(
        overlay.hud.options.position,
        (overlay.extent.width, overlay.extent.height),
        canvas_size,
        overlay.hud.options.margin,
        overlay.hud.options.offset_x,
        overlay.hud.options.offset_y,
    );
    let w = overlay.extent.width as f32;
    let h = overlay.extent.height as f32;
    let rect: [f32; 4] = [
        px as f32 / w * 2.0 - 1.0,
        1.0 - py as f32 / h * 2.0,
        canvas_size.0 as f32 / w * 2.0,
        -(canvas_size.1 as f32 / h * 2.0),
    ];

    let mut rp_begin = vk::RenderPassBeginInfo::default();
    rp_begin.render_pass = overlay.render_pass;
    rp_begin.framebuffer = overlay.framebuffers[image_index as usize];
    rp_begin.render_area = vk::Rect2D {
        offset: vk::Offset2D { x: 0, y: 0 },
        extent: overlay.extent,
    };
    rp_begin.clear_value_count = 0;
    (fns.cmd_begin_render_pass)(cmd, &rp_begin, vk::SubpassContents::INLINE);
    (fns.cmd_bind_pipeline)(cmd, vk::PipelineBindPoint::GRAPHICS, overlay.pipeline);
    (fns.cmd_set_viewport)(cmd, 0, 1, &viewport);
    (fns.cmd_set_scissor)(cmd, 0, 1, &scissor);
    (fns.cmd_bind_descriptor_sets)(
        cmd,
        vk::PipelineBindPoint::GRAPHICS,
        overlay.pipeline_layout,
        0,
        1,
        &overlay.descriptor_set,
        0,
        std::ptr::null(),
    );
    (fns.cmd_push_constants)(
        cmd,
        overlay.pipeline_layout,
        vk::ShaderStageFlags::VERTEX,
        0,
        (rect.len() * std::mem::size_of::<f32>()) as u32,
        rect.as_ptr() as *const c_void,
    );
    (fns.cmd_draw)(cmd, 4, 1, 0, 0);
    (fns.cmd_end_render_pass)(cmd);
    if (fns.end_command_buffer)(cmd) != vk::Result::SUCCESS {
        return false;
    }

    let cmd_buffers = [cmd];
    let submit = vk::SubmitInfo::default().command_buffers(&cmd_buffers);
    let sr = (fns.queue_submit)(queue, 1, &submit, overlay.fence);
    if sr != vk::Result::SUCCESS {
        log(&format!("overlay queue_submit: {:?}", sr));
    }
    sr == vk::Result::SUCCESS
}

unsafe fn destroy_overlay(device: vk::Device, state: &DeviceState, mut overlay: SwapchainOverlay) {
    let Some(fns) = state.fns.as_ref() else {
        return;
    };
    let null = std::ptr::null();
    let _ = (fns.device_wait_idle)(device);
    if let Some(atlas) = overlay.upload.take() {
        (fns.destroy_buffer)(device, atlas.staging, null);
        (fns.free_memory)(device, atlas.staging_memory, null);
        (fns.destroy_image_view)(device, atlas.image_view, null);
        (fns.destroy_image)(device, atlas.image, null);
        (fns.free_memory)(device, atlas.memory, null);
    }
    if !overlay.fence.is_null() {
        (fns.destroy_fence)(device, overlay.fence, null);
    }
    if !overlay.command_pool.is_null() {
        (fns.destroy_command_pool)(device, overlay.command_pool, null);
    }
    (fns.destroy_sampler)(device, overlay.sampler, null);
    (fns.destroy_descriptor_pool)(device, overlay.descriptor_pool, null);
    (fns.destroy_pipeline)(device, overlay.pipeline, null);
    (fns.destroy_pipeline_layout)(device, overlay.pipeline_layout, null);
    (fns.destroy_descriptor_set_layout)(device, overlay.descriptor_layout, null);
    for fb in overlay.framebuffers.drain(..) {
        (fns.destroy_framebuffer)(device, fb, null);
    }
    for view in overlay.image_views.drain(..) {
        (fns.destroy_image_view)(device, view, null);
    }
    (fns.destroy_render_pass)(device, overlay.render_pass, null);
}

// --- intercepted commands --------------------------------------------------------

unsafe extern "system" fn rusthud_create_instance(
    create_info: *const vk::InstanceCreateInfo<'_>,
    allocator: *const vk::AllocationCallbacks<'_>,
    instance: *mut vk::Instance,
) -> vk::Result {
    if create_info.is_null() || instance.is_null() {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    }
    let Some(chain) = find_layer_chain::<LayerInstanceCreateInfo>(
        (*create_info).p_next,
        LOADER_INSTANCE_CREATE_INFO,
    ) else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    let link = (*chain).u.p_layer_info;
    if link.is_null() {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    }
    let next_gipa = (*link).pfn_next_gipa;
    // Hand the next layer the rest of the chain, as the loader expects.
    (*chain).u.p_layer_info = (*link).p_next;

    let Some(next_create) =
        transmute_proc::<vk::PFN_vkCreateInstance>(next_gipa(vk::Instance::null(), c"vkCreateInstance".as_ptr()))
    else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    let result = next_create(create_info, allocator, instance);
    if result == vk::Result::SUCCESS {
        if let Ok(mut state) = layer_state().lock() {
            state.instance_gipa = Some(next_gipa);
            state.instance = (*instance).as_raw();
        }
    }
    result
}

unsafe extern "system" fn rusthud_create_device(
    physical_device: vk::PhysicalDevice,
    create_info: *const vk::DeviceCreateInfo<'_>,
    allocator: *const vk::AllocationCallbacks<'_>,
    device: *mut vk::Device,
) -> vk::Result {
    if create_info.is_null() || device.is_null() {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    }
    let Some(chain) = find_layer_chain::<LayerDeviceCreateInfo>(
        (*create_info).p_next,
        LOADER_DEVICE_CREATE_INFO,
    ) else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    let link = (*chain).u.p_layer_info;
    if link.is_null() {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    }
    let next_gipa = (*link).pfn_next_gipa;
    let next_gdpa = (*link).pfn_next_gdpa;
    (*chain).u.p_layer_info = (*link).p_next;

    let (instance_raw, stored_gipa) = match layer_state().lock() {
        Ok(state) => (state.instance, state.instance_gipa),
        Err(_) => (0, None),
    };
    let instance = vk::Instance::from_raw(instance_raw);
    let gipa = stored_gipa.unwrap_or(next_gipa);
    let Some(next_create) =
        transmute_proc::<vk::PFN_vkCreateDevice>(gipa(instance, c"vkCreateDevice".as_ptr()))
    else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    let result = next_create(physical_device, create_info, allocator, device);
    if result == vk::Result::SUCCESS {
        let created = *device;
        let next_present =
            transmute_proc::<vk::PFN_vkQueuePresentKHR>(next_gdpa(created, c"vkQueuePresentKHR".as_ptr()));
        let next_get_queue =
            transmute_proc::<vk::PFN_vkGetDeviceQueue>(next_gdpa(created, c"vkGetDeviceQueue".as_ptr()));
        let next_get_queue2 =
            transmute_proc::<vk::PFN_vkGetDeviceQueue2>(next_gdpa(created, c"vkGetDeviceQueue2".as_ptr()));
        let fns = VkFns::load(next_gdpa, gipa, instance, created);
        let mut memory_properties = vk::PhysicalDeviceMemoryProperties::default();
        if let Some(f) = &fns {
            (f.get_physical_device_memory_properties)(physical_device, &mut memory_properties);
        } else {
            log("overlay functions unavailable on this device; counting only");
        }
        if let Ok(mut state) = layer_state().lock() {
            state.fallback_present = next_present;
            state.devices.insert(
                created.as_raw(),
                Arc::new(DeviceState {
                    physical_device,
                    next_gdpa,
                    next_present,
                    next_get_queue,
                    next_get_queue2,
                    fns,
                    memory_properties,
                }),
            );
        }
    }
    result
}

unsafe extern "system" fn rusthud_get_device_queue(
    device: vk::Device,
    queue_family_index: u32,
    queue_index: u32,
    queue: *mut vk::Queue,
) {
    let next = layer_state()
        .lock()
        .ok()
        .and_then(|state| state.devices.get(&device.as_raw()).and_then(|d| d.next_get_queue));
    let Some(next) = next else {
        return;
    };
    next(device, queue_family_index, queue_index, queue);
    if !queue.is_null() {
        if let Ok(mut state) = layer_state().lock() {
            state
                .queues
                .insert((*queue).as_raw(), (device.as_raw(), queue_family_index));
        }
    }
}

unsafe extern "system" fn rusthud_get_device_queue2(
    device: vk::Device,
    queue_info: *const vk::DeviceQueueInfo2<'_>,
    queue: *mut vk::Queue,
) {
    let next = layer_state()
        .lock()
        .ok()
        .and_then(|state| state.devices.get(&device.as_raw()).and_then(|d| d.next_get_queue2));
    let Some(next) = next else {
        return;
    };
    next(device, queue_info, queue);
    if !queue.is_null() {
        let family = if queue_info.is_null() { 0 } else { (*queue_info).queue_family_index };
        if let Ok(mut state) = layer_state().lock() {
            state.queues.insert((*queue).as_raw(), (device.as_raw(), family));
        }
    }
}

/// Maps a normalized present-mode name to the Vulkan enum.
fn present_mode_from_name(name: &str) -> Option<vk::PresentModeKHR> {
    match name {
        "IMMEDIATE_KHR" | "IMMEDIATE" => Some(vk::PresentModeKHR::IMMEDIATE),
        "MAILBOX_KHR" | "MAILBOX" => Some(vk::PresentModeKHR::MAILBOX),
        "FIFO_KHR" | "FIFO" => Some(vk::PresentModeKHR::FIFO),
        "FIFO_RELAXED_KHR" | "FIFO_RELAXED" => Some(vk::PresentModeKHR::FIFO_RELAXED),
        _ => None,
    }
}

/// Asks the driver which present modes the surface supports.
unsafe fn supported_present_modes(
    device_state: &DeviceState,
    device: vk::Device,
    surface: vk::SurfaceKHR,
) -> Vec<vk::PresentModeKHR> {
    let Some(get_modes) = transmute_proc::<vk::PFN_vkGetPhysicalDeviceSurfacePresentModesKHR>(
        (device_state.next_gdpa)(device, c"vkGetPhysicalDeviceSurfacePresentModesKHR".as_ptr()),
    ) else {
        return Vec::new();
    };
    let mut count = 0u32;
    if get_modes(device_state.physical_device, surface, &mut count, std::ptr::null_mut()) != vk::Result::SUCCESS || count == 0 {
        return Vec::new();
    }
    let mut modes = vec![vk::PresentModeKHR::FIFO; count as usize];
    if get_modes(device_state.physical_device, surface, &mut count, modes.as_mut_ptr()) != vk::Result::SUCCESS {
        return Vec::new();
    }
    modes.truncate(count as usize);
    modes
}

unsafe extern "system" fn rusthud_create_swapchain(
    device: vk::Device,
    create_info: *const vk::SwapchainCreateInfoKHR<'_>,
    allocator: *const vk::AllocationCallbacks<'_>,
    swapchain: *mut vk::SwapchainKHR,
) -> vk::Result {
    let next_gdpa = match layer_state().lock() {
        Ok(state) => state.devices.get(&device.as_raw()).map(|d| d.next_gdpa),
        Err(_) => None,
    };
    let Some(next_gdpa) = next_gdpa else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    log(&format!("vkCreateSwapchainKHR pid {} fmt {:?} extent {}x{} images {} present {:?} usage {:?} old {:?}",
        std::process::id(),
        create_info.as_ref().map(|c| c.image_format),
        create_info.as_ref().map(|c| c.image_extent.width).unwrap_or(0),
        create_info.as_ref().map(|c| c.image_extent.height).unwrap_or(0),
        create_info.as_ref().map(|c| c.min_image_count).unwrap_or(0),
        create_info.as_ref().map(|c| c.present_mode),
        create_info.as_ref().map(|c| c.image_usage),
        create_info.as_ref().map(|c| c.old_swapchain)));
    let next = transmute_proc::<vk::PFN_vkCreateSwapchainKHR>(next_gdpa(device, c"vkCreateSwapchainKHR".as_ptr()));
    let Some(next) = next else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    if create_info.is_null() {
        return next(device, create_info, allocator, swapchain);
    }
    // vsync / vulkan_present_mode: force the configured present mode when the
    // surface supports it, otherwise leave the game's choice alone.
    let mut forced: Option<vk::SwapchainCreateInfoKHR<'_>> = None;
    let (want, dev_state) = {
        let control = control_for_process().0;
        let want = control.lock().unwrap_or_else(|p| p.into_inner()).vulkan_present_mode().map(str::to_string);
        let dev = layer_state().lock().ok().and_then(|state| state.devices.get(&device.as_raw()).cloned());
        (want, dev)
    };
    if let (Some(want), Some(dev_state)) = (want, dev_state) {
        if let Some(mode) = present_mode_from_name(&want) {
            let surface = (*create_info).surface;
            let supported = supported_present_modes(&dev_state, device, surface);
            if supported.contains(&mode) {
                if (*create_info).present_mode != mode {
                    // Copy the create info and swap the present mode.
                    let mut copy: vk::SwapchainCreateInfoKHR<'_> = std::mem::zeroed();
                    std::ptr::copy_nonoverlapping(
                        create_info as *const u8,
                        &mut copy as *mut _ as *mut u8,
                        std::mem::size_of::<vk::SwapchainCreateInfoKHR<'_>>(),
                    );
                    copy.present_mode = mode;
                    forced = Some(copy);
                }
            } else if log_enabled() {
                log(&format!("present mode {want} not supported by the surface; keeping the game's"));
            }
        }
    }
    let info_ptr: *const vk::SwapchainCreateInfoKHR<'_> = match &forced {
        Some(copy) => copy as *const _,
        None => create_info,
    };
    let result = next(device, info_ptr, allocator, swapchain);
    if result != vk::Result::SUCCESS || swapchain.is_null() {
        return result;
    }
    let mode: u32 = std::env::var("RUSTHUD_TEST_MODE").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
    if mode >= 3 {
        return result;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| {
        // HUD control and font are loaded the first time a swapchain appears;
        // the overlay itself is built even when the HUD starts hidden, so a
        // later `rusthud-ctl hud on` works without recreating the swapchain.
        let (control, font, device_state) = match layer_state().lock() {
            Ok(mut state) => {
                if state.hud.is_none() {
                    let (control, font) = control_for_process();
                    state.hud = Some(HudHandle { control, font });
                }
                let handle = match &state.hud {
                    Some(handle) => handle,
                    None => return,
                };
                let dev_state = match state.devices.get(&device.as_raw()) {
                    Some(d) => d.clone(),
                    None => return,
                };
                (handle.control.clone(), handle.font.clone(), dev_state)
            }
            Err(_) => return,
        };
        if device_state.fns.is_none() {
            return;
        }
        let options = control.lock().unwrap_or_else(|p| p.into_inner()).options.clone();
        // The real family is settled at the first present (see draw_hud); keep
        // the first queue of this device as a hint only.
        let family = match layer_state().lock() {
            Ok(state) => state
                .queues
                .values()
                .find(|(dev, _)| *dev == device.as_raw())
                .map(|(_, family)| *family)
                .unwrap_or(0),
            Err(_) => 0,
        };
        let format = (*create_info).image_format;
        let extent = (*create_info).image_extent;
        let Some(get_images) = transmute_proc::<vk::PFN_vkGetSwapchainImagesKHR>((device_state.next_gdpa)(device, c"vkGetSwapchainImagesKHR".as_ptr())) else {
            log("vkGetSwapchainImagesKHR is unavailable");
            return;
        };
        log(&format!("build_overlay family {family} fmt {:?} extent {}x{}", format, extent.width, extent.height));
        let overlay = build_overlay(device, &device_state, *swapchain, get_images, format, extent, family, options, font, control);
        match overlay {
            Some(overlay) => {
                if let Ok(mut state) = layer_state().lock() {
                    state.swapchains.insert((*swapchain).as_raw(), overlay);
                }
            }
            None => log("could not build the HUD overlay for this swapchain"),
        }
    }));
    result
}

unsafe extern "system" fn rusthud_destroy_swapchain(
    device: vk::Device,
    swapchain: vk::SwapchainKHR,
    allocator: *const vk::AllocationCallbacks<'_>,
) {
    log(&format!("vkDestroySwapchainKHR pid {} sc {:?}", std::process::id(), swapchain.as_raw()));
    let (device_state, overlay) = match layer_state().lock() {
        Ok(mut state) => (
            state.devices.get(&device.as_raw()).cloned(),
            state.swapchains.remove(&swapchain.as_raw()),
        ),
        Err(_) => (None, None),
    };
    let next = device_state.as_ref().and_then(|d| {
        transmute_proc::<vk::PFN_vkDestroySwapchainKHR>((d.next_gdpa)(device, c"vkDestroySwapchainKHR".as_ptr()))
    });
    if let (Some(overlay), Some(device_state)) = (overlay, device_state) {
        let _ = catch_unwind(AssertUnwindSafe(|| {
            destroy_overlay(device, &device_state, overlay);
        }));
    }
    if let Some(next) = next {
        next(device, swapchain, allocator);
    }
}

/// Frame limiter state: the monotonic time (ns) the last limited frame was
/// scheduled for.
static LAST_PACE_NS: Mutex<u64> = Mutex::new(0);

fn sleep_until_ns(target: u64) {
    loop {
        let now = now_monotonic_ns().unwrap_or(target);
        if now >= target {
            break;
        }
        let delta = target - now;
        if delta > 2_000_000 {
            std::thread::sleep(std::time::Duration::from_nanos(delta - 1_000_000));
        } else {
            std::thread::yield_now();
        }
    }
}

/// Returns the target present time for the current frame when a limit is on.
fn limit_target(limit_fps: f64, now: u64) -> Option<u64> {
    if !(limit_fps > 0.0) || !limit_fps.is_finite() {
        return None;
    }
    let period = (1e9 / limit_fps) as u64;
    let mut last = LAST_PACE_NS.lock().unwrap_or_else(|p| p.into_inner());
    if *last == 0 {
        *last = now;
        return None;
    }
    let target = last.saturating_add(period);
    if target == 0 {
        return None;
    }
    Some(target)
}

fn limit_commit(target: Option<u64>) {
    if let Some(target) = target {
        let now = now_monotonic_ns().unwrap_or(target);
        let mut last = LAST_PACE_NS.lock().unwrap_or_else(|p| p.into_inner());
        *last = target.max(now);
    }
}

unsafe extern "system" fn rusthud_queue_present(
    queue: vk::Queue,
    present_info: *const vk::PresentInfoKHR<'_>,
) -> vk::Result {
    {
        static LOGGED: OnceLock<()> = OnceLock::new();
        if LOGGED.set(()).is_ok() {
            log(&format!("vkQueuePresentKHR hooked (pid {})", std::process::id()));
        }
    }
    let (next, device_state, queue_device_raw) = {
        match layer_state().lock() {
            Ok(state) => {
                let entry = state.queues.get(&queue.as_raw()).copied();
                let device_id = entry.map(|(dev, _)| dev);
                let device = device_id.and_then(|id| state.devices.get(&id).cloned());
                let next = device
                    .as_ref()
                    .and_then(|d| d.next_present)
                    .or(state.fallback_present);
                (next, device, device_id.unwrap_or(0))
            }
            Err(_) => (None, None, 0),
        }
    };
    let Some(next) = next else {
        // No chain to the driver: fail the present rather than deadlock, the
        // same way a broken layer would be reported.
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };

    // Draw the HUD into the image about to be presented, before presenting it.
    if let Some(dev) = &device_state {
        if !present_info.is_null() {
            let info = &*present_info;
            if info.swapchain_count > 0 && !info.p_swapchains.is_null() && !info.p_image_indices.is_null() {
                let swapchain = *info.p_swapchains;
                let image_index = *info.p_image_indices;
                let _ = catch_unwind(AssertUnwindSafe(|| {
                    if let Ok(mut state) = layer_state().lock() {
                        let family = state.queues.get(&queue.as_raw()).map(|(_, family)| *family);
                        if let Some(overlay) = state.swapchains.get_mut(&swapchain.as_raw()) {
                            if let Some(family) = family {
                                overlay.queue_family = family;
                            }
                            let mode: u32 = std::env::var("RUSTHUD_TEST_MODE").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
                            if overlay.device == queue_device_raw && mode < 2 {
                                if let Some(ts) = now_monotonic_ns() {
                                    let _ = draw_hud(queue_device(overlay), dev, overlay, queue, image_index, ts);
                                }
                            }
                        }
                    }
                }));
            }
        }
    }

    // Frame limiter: `late` (default) presents immediately and sleeps after,
    // for the lowest latency; `early` sleeps before presenting.
    let (limit_fps, limit_late) = {
        let control = control_for_process().0;
        let c = control.lock().unwrap_or_else(|p| p.into_inner());
        (c.limit.current(), c.limit.late)
    };
    {
        static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let n = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if n < 3 {
            log(&format!("present #{n} queue {:?} queue_device {:?} queue_family {:?}", queue.as_raw(), queue_device_raw,
                layer_state().lock().ok().and_then(|s| s.queues.get(&queue.as_raw()).map(|(_, f)| *f))));
        }
    }
    let now = now_monotonic_ns().unwrap_or(0);
    let target = limit_target(limit_fps, now);
    let mut paced = false;
    if let (Some(target), false) = (target, limit_late) {
        if target > now {
            sleep_until_ns(target);
        }
        paced = true;
    }
    let result = next(queue, present_info);
    if result != vk::Result::SUCCESS && result != vk::Result::SUBOPTIMAL_KHR {
        log(&format!("game present: {:?} image {}", result, if present_info.is_null() { 999 } else { *(*present_info).p_image_indices }));
    }
    if result == vk::Result::SUBOPTIMAL_KHR {
        static SUB: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let n = SUB.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if log_enabled() && (n < 5 || n % 1000 == 0) {
            log(&format!("game present SUBOPTIMAL #{}", n));
        }
    }
    if let Some(target) = target {
        if limit_late {
            let after = now_monotonic_ns().unwrap_or(now);
            if target > after {
                sleep_until_ns(target);
            }
        }
    }
    if paced {
        limit_commit(target);
    } else if target.is_some() {
        limit_commit(target);
    }
    if result == vk::Result::SUCCESS || result == vk::Result::SUBOPTIMAL_KHR {
        // Never let a counter bug panic into the game.
        let _ = catch_unwind(AssertUnwindSafe(record_present));
    }
    result
}

fn queue_device(overlay: &SwapchainOverlay) -> vk::Device {
    vk::Device::from_raw(overlay.device)
}

// --- exported entry points --------------------------------------------------------
//
// The loader (and other libraries) already export vkGetInstanceProcAddr and
// vkGetDeviceProcAddr globally (libvulkan), and ELF symbol interposition would
// bind any unqualified reference in this library to libvulkan's symbols. All
// internal references therefore go through private functions, and the public
// C symbols are thin wrappers. Without this the layer's own function pointers
// pointed back into the loader's trampolines (an endless chain or a missing
// vkCreateInstance).

unsafe fn negotiate_impl(version: *mut NegotiateLayerInterface) -> vk::Result {
    if version.is_null() || (*version).s_type != LAYER_NEGOTIATE_INTERFACE_STRUCT {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    }
    (*version).loader_layer_interface_version = 2;
    (*version).pfn_get_instance_proc_addr = Some(gipa_impl);
    (*version).pfn_get_device_proc_addr = Some(gdpa_impl);
    (*version).pfn_get_physical_device_proc_addr = None;
    vk::Result::SUCCESS
}

unsafe extern "system" fn gipa_impl(
    instance: vk::Instance,
    name: *const c_char,
) -> vk::PFN_vkVoidFunction {
    if name.is_null() {
        return None;
    }
    let Ok(name) = CStr::from_ptr(name).to_str() else {
        return None;
    };
    match name {
        "vkGetInstanceProcAddr" => export_fn!(gipa_impl),
        "vkGetDeviceProcAddr" => export_fn!(gdpa_impl),
        "vkCreateInstance" => export_fn!(rusthud_create_instance),
        "vkCreateDevice" => export_fn!(rusthud_create_device),
        "vkGetDeviceQueue" => export_fn!(rusthud_get_device_queue),
        "vkGetDeviceQueue2" => export_fn!(rusthud_get_device_queue2),
        "vkQueuePresentKHR" => export_fn!(rusthud_queue_present),
        "vkCreateSwapchainKHR" => export_fn!(rusthud_create_swapchain),
        "vkDestroySwapchainKHR" => export_fn!(rusthud_destroy_swapchain),
        _ => {
            let next = match layer_state().lock() {
                Ok(state) => state.instance_gipa,
                Err(_) => None,
            };
            match next {
                Some(gipa) => gipa(instance, name.as_ptr() as *const c_char),
                None => None,
            }
        }
    }
}

unsafe extern "system" fn gdpa_impl(
    device: vk::Device,
    name: *const c_char,
) -> vk::PFN_vkVoidFunction {
    if name.is_null() {
        return None;
    }
    let Ok(name) = CStr::from_ptr(name).to_str() else {
        return None;
    };
    match name {
        "vkGetDeviceProcAddr" => export_fn!(gdpa_impl),
        "vkGetInstanceProcAddr" => export_fn!(gipa_impl),
        "vkCreateDevice" => export_fn!(rusthud_create_device),
        "vkGetDeviceQueue" => export_fn!(rusthud_get_device_queue),
        "vkGetDeviceQueue2" => export_fn!(rusthud_get_device_queue2),
        "vkQueuePresentKHR" => export_fn!(rusthud_queue_present),
        "vkCreateSwapchainKHR" => export_fn!(rusthud_create_swapchain),
        "vkDestroySwapchainKHR" => export_fn!(rusthud_destroy_swapchain),
        _ => {
            let next = match layer_state().lock() {
                Ok(state) => state.devices.get(&device.as_raw()).map(|d| d.next_gdpa),
                Err(_) => None,
            };
            match next {
                Some(gdpa) => gdpa(device, name.as_ptr() as *const c_char),
                None => None,
            }
        }
    }
}

#[no_mangle]
pub unsafe extern "system" fn vkNegotiateLoaderLayerInterfaceVersion(
    version: *mut NegotiateLayerInterface,
) -> vk::Result {
    negotiate_impl(version)
}

#[no_mangle]
pub unsafe extern "system" fn vkGetInstanceProcAddr(
    instance: vk::Instance,
    name: *const c_char,
) -> vk::PFN_vkVoidFunction {
    gipa_impl(instance, name)
}

#[no_mangle]
pub unsafe extern "system" fn vkGetDeviceProcAddr(
    device: vk::Device,
    name: *const c_char,
) -> vk::PFN_vkVoidFunction {
    gdpa_impl(device, name)
}
