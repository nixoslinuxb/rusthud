//! `libvulkan_rusthud.so` — a Vulkan implicit layer that counts presented
//! frames.
//!
//! Phase 1 of rusthud: no drawing yet. The layer chains itself between the
//! Vulkan loader and the next layer/driver, forwards every call it does not
//! care about, and after each successful `vkQueuePresentKHR` appends the
//! present timestamp to the current process's frame ring (see
//! `rusthud-core`). `rusthud` (the CLI) or a future HUD/daemon reads that ring
//! to compute FPS and frame times.
//!
//! The layer is fail-open: if anything about the loader chain is not what it
//! expects it returns an error for that call only, and a present call never
//! panics into the game (the recording path is wrapped in `catch_unwind`).

#![allow(non_snake_case)]

use ash::vk;
use ash::vk::Handle;
use rusthud_core::RingWriter;
use std::collections::HashMap;
use std::ffi::{c_char, c_void, CStr};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::{Mutex, OnceLock};

const LAYER_NEGOTIATE_INTERFACE_STRUCT: u32 = 1;
const LOADER_INSTANCE_CREATE_INFO: u32 = 47;
const LOADER_DEVICE_CREATE_INFO: u32 = 48;
const LAYER_LINK_INFO: u32 = 0;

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

// --- layer state -------------------------------------------------------------

struct DeviceState {
    next_gdpa: vk::PFN_vkGetDeviceProcAddr,
    next_present: Option<vk::PFN_vkQueuePresentKHR>,
    next_get_queue: Option<vk::PFN_vkGetDeviceQueue>,
    next_get_queue2: Option<vk::PFN_vkGetDeviceQueue2>,
}

#[derive(Default)]
struct LayerState {
    instance_gipa: Option<vk::PFN_vkGetInstanceProcAddr>,
    instance: u64,
    devices: HashMap<u64, DeviceState>,
    queues: HashMap<u64, u64>, // VkQueue raw -> VkDevice raw
    fallback_present: Option<vk::PFN_vkQueuePresentKHR>,
}

fn layer_state() -> &'static Mutex<LayerState> {
    static STATE: OnceLock<Mutex<LayerState>> = OnceLock::new();
    STATE.get_or_init(|| Mutex::new(LayerState::default()))
}

// --- frame recording -----------------------------------------------------------

fn record_present() {
    static WRITER: OnceLock<Option<RingWriter>> = OnceLock::new();
    static PRESENT_LOCK: Mutex<()> = Mutex::new(());
    // Several present calls at once (rare) must not interleave the seqlock
    // writes; the lock is uncontended in the normal single-queue case.
    let _guard = PRESENT_LOCK.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    let writer = WRITER.get_or_init(|| {
        if std::env::var_os("RUSTHUD").is_none() {
            return None;
        }
        let pid = std::process::id();
        let name = rusthud_core::ring_file_name(pid);
        for dir in rusthud_core::runtime_dirs() {
            let path = dir.join(&name);
            if let Ok(writer) =
                RingWriter::create(&path, pid, rusthud_core::DEFAULT_CAPACITY)
            {
                return Some(writer);
            }
        }
        None
    });
    if let Some(writer) = writer {
        if let Some(ts) = rusthud_core::now_monotonic_ns() {
            writer.record(ts);
        }
    }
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
        if let Ok(mut state) = layer_state().lock() {
            state.fallback_present = next_present;
            state.devices.insert(
                created.as_raw(),
                DeviceState {
                    next_gdpa,
                    next_present,
                    next_get_queue,
                    next_get_queue2,
                },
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
            state.queues.insert((*queue).as_raw(), device.as_raw());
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
        if let Ok(mut state) = layer_state().lock() {
            state.queues.insert((*queue).as_raw(), device.as_raw());
        }
    }
}

unsafe extern "system" fn rusthud_queue_present(
    queue: vk::Queue,
    present_info: *const vk::PresentInfoKHR<'_>,
) -> vk::Result {
    let next = {
        match layer_state().lock() {
            Ok(state) => state
                .queues
                .get(&queue.as_raw())
                .and_then(|device| state.devices.get(device))
                .and_then(|d| d.next_present)
                .or(state.fallback_present),
            Err(_) => None,
        }
    };
    let Some(next) = next else {
        // No chain to the driver: fail the present rather than deadlock, the
        // same way a broken layer would be reported.
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    let result = next(queue, present_info);
    if result == vk::Result::SUCCESS || result == vk::Result::SUBOPTIMAL_KHR {
        // Never let a counter bug panic into the game.
        let _ = catch_unwind(AssertUnwindSafe(record_present));
    }
    result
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
    (*version).pfn_get_instance_proc_addr = Some(gipa_exported());
    (*version).pfn_get_device_proc_addr = Some(gdpa_exported());
    (*version).pfn_get_physical_device_proc_addr = None;
    vk::Result::SUCCESS
}

unsafe extern "system" fn gipa_impl(instance: vk::Instance, name: *const c_char) -> vk::PFN_vkVoidFunction {
    if name.is_null() {
        return None;
    }
    let Ok(name) = CStr::from_ptr(name).to_str() else {
        return None;
    };
    match name {
        "vkGetInstanceProcAddr" => export_fn!(gipa_exported),
        "vkGetDeviceProcAddr" => export_fn!(gdpa_exported),
        "vkCreateInstance" => export_fn!(rusthud_create_instance),
        "vkCreateDevice" => export_fn!(rusthud_create_device),
        "vkGetDeviceQueue" => export_fn!(rusthud_get_device_queue),
        "vkGetDeviceQueue2" => export_fn!(rusthud_get_device_queue2),
        "vkQueuePresentKHR" => export_fn!(rusthud_queue_present),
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

unsafe extern "system" fn gdpa_impl(device: vk::Device, name: *const c_char) -> vk::PFN_vkVoidFunction {
    if name.is_null() {
        return None;
    }
    let Ok(name) = CStr::from_ptr(name).to_str() else {
        return None;
    };
    match name {
        "vkGetDeviceProcAddr" => export_fn!(gdpa_exported),
        "vkGetInstanceProcAddr" => export_fn!(gipa_exported),
        "vkCreateDevice" => export_fn!(rusthud_create_device),
        "vkGetDeviceQueue" => export_fn!(rusthud_get_device_queue),
        "vkGetDeviceQueue2" => export_fn!(rusthud_get_device_queue2),
        "vkQueuePresentKHR" => export_fn!(rusthud_queue_present),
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

/// Internal addresses used when handing our functions to the loader. Taking
/// private function items (not the exported symbol names) keeps the pointers
/// bound to this library.
fn gipa_exported() -> vk::PFN_vkGetInstanceProcAddr {
    gipa_impl
}

fn gdpa_exported() -> vk::PFN_vkGetDeviceProcAddr {
    gdpa_impl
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
