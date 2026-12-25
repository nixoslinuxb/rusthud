//! `librusthud_gl.so` — an LD_PRELOAD shim that gives OpenGL games the same
//! rusthud HUD the Vulkan layer provides.
//!
//! It hooks `eglSwapBuffers`, `eglSwapBuffersWithDamageKHR` and
//! `glXSwapBuffers`. Before each swap it counts the frame into the process's
//! frame ring (identical to the Vulkan layer, so `rusthud stats` and the
//! control socket see OpenGL games too) and, every 200 ms, uploads the HUD
//! canvas as a texture and draws it as one blended quad over whatever the game
//! rendered. All GL entry points are resolved at runtime through
//! `eglGetProcAddress`/`dlsym`, so the shim links against nothing but libc.
//!
//! OpenGL state touched by the HUD (program, VAO, texture bindings, blend,
//! depth test, cull, scissor, viewport, active texture) is saved and restored
//! around the draw. Everything is fail-open: a failure skips the HUD for that
//! frame, never the game's swap.

#![allow(non_snake_case)]

use rusthud_control::control_for_process;
use rusthud_core::{now_monotonic_ns, stats_from_frames, FrameStats, RingWriter};
use rusthud_metrics::Collector;
use rusthud_overlay::{place_hud, HudRenderer};
use std::ffi::{c_char, c_void, CStr, CString};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::{Arc, Mutex, OnceLock};

type GlEnum = u32;
type GlUint = u32;
type GlInt = i32;
type GlSizei = i32;
type GlFloat = f32;
type GlBoolean = u8;
type GlChar = i8;

const GL_FALSE: GlBoolean = 0;
const GL_TEXTURE_2D: GlEnum = 0x0DE1;
const GL_RGBA: GlEnum = 0x1908;
const GL_UNSIGNED_BYTE: GlEnum = 0x1401;
const GL_RGBA8: GlInt = 0x8058;
const GL_TEXTURE_MIN_FILTER: GlEnum = 0x2801;
const GL_TEXTURE_MAG_FILTER: GlEnum = 0x2800;
const GL_TEXTURE_WRAP_S: GlEnum = 0x2802;
const GL_TEXTURE_WRAP_T: GlEnum = 0x2803;
const GL_LINEAR: GlInt = 0x2601;
const GL_CLAMP_TO_EDGE: GlInt = 0x812F;
const GL_BLEND: GlEnum = 0x0BE2;
const GL_DEPTH_TEST: GlEnum = 0x0B71;
const GL_CULL_FACE: GlEnum = 0x0B44;
const GL_SCISSOR_TEST: GlEnum = 0x0C11;
const GL_VERTEX_SHADER: GlEnum = 0x8B31;
const GL_FRAGMENT_SHADER: GlEnum = 0x8B30;
const GL_COMPILE_STATUS: GlEnum = 0x8B81;
const GL_LINK_STATUS: GlEnum = 0x8B82;
const GL_ACTIVE_TEXTURE: GlEnum = 0x84E0;
const GL_TEXTURE_BINDING_2D: GlEnum = 0x8069;
const GL_VIEWPORT: GlEnum = 0x0BA2;
const GL_CURRENT_PROGRAM: GlEnum = 0x8B8D;
const GL_VERTEX_ARRAY_BINDING: GlEnum = 0x85B5;
const GL_TEXTURE0: GlEnum = 0x84C0;
const GL_ONE: GlEnum = 1;
const GL_ONE_MINUS_SRC_ALPHA: GlEnum = 0x0303;
const GL_TRIANGLE_STRIP: GlEnum = 0x0005;
const GL_UNPACK_ALIGNMENT: GlEnum = 0x0CF5;
const GL_UNPACK_ROW_LENGTH: GlEnum = 0x0CF2;
const GL_UNPACK_SKIP_PIXELS: GlEnum = 0x0CF3;
const GL_UNPACK_SKIP_ROWS: GlEnum = 0x0CF4;
const GL_FRAMEBUFFER_SRGB: GlEnum = 0x8DB9;
const GL_FRAMEBUFFER_BINDING: GlEnum = 0x8CA6;
const EGL_WIDTH: i32 = 0x3057;
const EGL_HEIGHT: i32 = 0x3056;

// --- runtime-loaded GL functions ------------------------------------------------

#[derive(Clone, Copy)]
struct GlFns {
    get_string: Option<unsafe extern "C" fn(GlEnum) -> *const c_char>,
    get_error: unsafe extern "C" fn() -> GlEnum,
    get_integerv: unsafe extern "C" fn(GlEnum, *mut GlInt),
    enable: unsafe extern "C" fn(GlEnum),
    disable: unsafe extern "C" fn(GlEnum),
    is_enabled: unsafe extern "C" fn(GlEnum) -> GlBoolean,
    blend_func: unsafe extern "C" fn(GlEnum, GlEnum),
    viewport: unsafe extern "C" fn(GlInt, GlInt, GlSizei, GlSizei),
    active_texture: unsafe extern "C" fn(GlEnum),
    bind_texture: unsafe extern "C" fn(GlEnum, GlUint),
    gen_textures: unsafe extern "C" fn(GlSizei, *mut GlUint),
    tex_image_2d: unsafe extern "C" fn(GlEnum, GlInt, GlInt, GlSizei, GlSizei, GlInt, GlEnum, GlEnum, *const c_void),
    tex_sub_image_2d: unsafe extern "C" fn(GlEnum, GlInt, GlInt, GlInt, GlSizei, GlSizei, GlEnum, GlEnum, *const c_void),
    tex_parameteri: unsafe extern "C" fn(GlEnum, GlEnum, GlInt),
    pixel_storei: unsafe extern "C" fn(GlEnum, GlInt),
    create_shader: unsafe extern "C" fn(GlEnum) -> GlUint,
    shader_source: unsafe extern "C" fn(GlUint, GlSizei, *const *const GlChar, *const GlInt),
    compile_shader: unsafe extern "C" fn(GlUint),
    get_shaderiv: unsafe extern "C" fn(GlUint, GlEnum, *mut GlInt),
    get_shader_info_log: unsafe extern "C" fn(GlUint, GlSizei, *mut GlSizei, *mut GlChar),
    create_program: unsafe extern "C" fn() -> GlUint,
    attach_shader: unsafe extern "C" fn(GlUint, GlUint),
    link_program: unsafe extern "C" fn(GlUint),
    get_programiv: unsafe extern "C" fn(GlUint, GlEnum, *mut GlInt),
    use_program: unsafe extern "C" fn(GlUint),
    get_uniform_location: unsafe extern "C" fn(GlUint, *const c_char) -> GlInt,
    uniform4f: unsafe extern "C" fn(GlInt, GlFloat, GlFloat, GlFloat, GlFloat),
    uniform1i: unsafe extern "C" fn(GlInt, GlInt),
    gen_vertex_arrays: unsafe extern "C" fn(GlSizei, *mut GlUint),
    bind_vertex_array: unsafe extern "C" fn(GlUint),
    draw_arrays: unsafe extern "C" fn(GlEnum, GlInt, GlSizei),
    delete_shader: unsafe extern "C" fn(GlUint),
    delete_program: unsafe extern "C" fn(GlUint),
    bind_framebuffer: unsafe extern "C" fn(GlEnum, GlUint),
    color_mask: unsafe extern "C" fn(GlBoolean, GlBoolean, GlBoolean, GlBoolean),
    get_booleanv: unsafe extern "C" fn(GlEnum, *mut GlBoolean),
    bind_buffer: unsafe extern "C" fn(GlEnum, GlUint),
}

impl GlFns {
    unsafe fn load() -> Option<Self> {
        // libGL is usually opened privately by libEGL (dlopen with RTLD_LOCAL),
        // so RTLD_DEFAULT cannot see the GL functions. Resolve them through
        // eglGetProcAddress / glXGetProcAddress, and fall back to dlsym on the
        // already-loaded library handles.
        let lib_handle = |names: &[&str]| -> *mut c_void {
            for name in names {
                let Ok(cname) = CString::new(*name) else { continue };
                // RTLD_NOLOAD: only look at libraries already in the process.
                let handle = libc::dlopen(cname.as_ptr(), libc::RTLD_LAZY | libc::RTLD_NOLOAD);
                if !handle.is_null() {
                    return handle;
                }
            }
            std::ptr::null_mut()
        };
        let egl_handle = lib_handle(&["libEGL.so.1", "libEGL.so"]);
        let gl_handle = lib_handle(&["libGL.so.1", "libGL.so", "libOpenGL.so.0", "libGLX.so.0"]);
        let egl_get: Option<unsafe extern "C" fn(*const c_char) -> *const c_void> = {
            let mut p = real_dlsym(libc::RTLD_DEFAULT, c"eglGetProcAddress".as_ptr());
            if p.is_null() && !egl_handle.is_null() {
                p = real_dlsym(egl_handle, c"eglGetProcAddress".as_ptr());
            }
            if p.is_null() { None } else { Some(std::mem::transmute_copy::<*mut c_void, unsafe extern "C" fn(*const c_char) -> *const c_void>(&p)) }
        };
        let glx_get: Option<unsafe extern "C" fn(*const c_char) -> *const c_void> = {
            let mut p = real_dlsym(libc::RTLD_DEFAULT, c"glXGetProcAddress".as_ptr());
            if p.is_null() && !gl_handle.is_null() {
                p = real_dlsym(gl_handle, c"glXGetProcAddress".as_ptr());
                if p.is_null() {
                    p = real_dlsym(gl_handle, c"glXGetProcAddressARB".as_ptr());
                }
            }
            if p.is_null() { None } else { Some(std::mem::transmute_copy::<*mut c_void, unsafe extern "C" fn(*const c_char) -> *const c_void>(&p)) }
        };
        let get = |name: &str| -> Option<*const c_void> {
            let cname = CString::new(name).ok()?;
            let mut sym = real_dlsym(libc::RTLD_DEFAULT, cname.as_ptr()) as *const c_void;
            if !sym.is_null() {
                return Some(sym);
            }
            if !gl_handle.is_null() {
                sym = real_dlsym(gl_handle, cname.as_ptr()) as *const c_void;
                if !sym.is_null() {
                    return Some(sym);
                }
            }
            for getter in [egl_get, glx_get] {
                if let Some(f) = getter {
                    let p = f(cname.as_ptr());
                    if !p.is_null() {
                        return Some(p);
                    }
                }
            }
            None
        };
        macro_rules! f {
            ($name:literal, $ty:ty) => {
                match get($name) {
                    Some(p) => std::mem::transmute::<*const c_void, $ty>(p),
                    None => {
                        eprintln!("rusthud[gl]: missing {}", $name);
                        return None;
                    }
                }
            };
        }
        let get_string: Option<unsafe extern "C" fn(GlEnum) -> *const c_char> = get("glGetString").map(|p| std::mem::transmute::<*const c_void, unsafe extern "C" fn(GlEnum) -> *const c_char>(p));
        Some(Self {
            get_string,
            get_error: f!("glGetError", unsafe extern "C" fn() -> GlEnum),
            get_integerv: f!("glGetIntegerv", unsafe extern "C" fn(GlEnum, *mut GlInt)),
            enable: f!("glEnable", unsafe extern "C" fn(GlEnum)),
            disable: f!("glDisable", unsafe extern "C" fn(GlEnum)),
            is_enabled: f!("glIsEnabled", unsafe extern "C" fn(GlEnum) -> GlBoolean),
            blend_func: f!("glBlendFunc", unsafe extern "C" fn(GlEnum, GlEnum)),
            viewport: f!("glViewport", unsafe extern "C" fn(GlInt, GlInt, GlSizei, GlSizei)),
            active_texture: f!("glActiveTexture", unsafe extern "C" fn(GlEnum)),
            bind_texture: f!("glBindTexture", unsafe extern "C" fn(GlEnum, GlUint)),
            gen_textures: f!("glGenTextures", unsafe extern "C" fn(GlSizei, *mut GlUint)),
            tex_image_2d: f!("glTexImage2D", unsafe extern "C" fn(GlEnum, GlInt, GlInt, GlSizei, GlSizei, GlInt, GlEnum, GlEnum, *const c_void)),
            tex_sub_image_2d: f!("glTexSubImage2D", unsafe extern "C" fn(GlEnum, GlInt, GlInt, GlInt, GlSizei, GlSizei, GlEnum, GlEnum, *const c_void)),
            tex_parameteri: f!("glTexParameteri", unsafe extern "C" fn(GlEnum, GlEnum, GlInt)),
            pixel_storei: f!("glPixelStorei", unsafe extern "C" fn(GlEnum, GlInt)),
            create_shader: f!("glCreateShader", unsafe extern "C" fn(GlEnum) -> GlUint),
            shader_source: f!("glShaderSource", unsafe extern "C" fn(GlUint, GlSizei, *const *const GlChar, *const GlInt)),
            compile_shader: f!("glCompileShader", unsafe extern "C" fn(GlUint)),
            get_shaderiv: f!("glGetShaderiv", unsafe extern "C" fn(GlUint, GlEnum, *mut GlInt)),
            get_shader_info_log: f!("glGetShaderInfoLog", unsafe extern "C" fn(GlUint, GlSizei, *mut GlSizei, *mut GlChar)),
            create_program: f!("glCreateProgram", unsafe extern "C" fn() -> GlUint),
            attach_shader: f!("glAttachShader", unsafe extern "C" fn(GlUint, GlUint)),
            link_program: f!("glLinkProgram", unsafe extern "C" fn(GlUint)),
            get_programiv: f!("glGetProgramiv", unsafe extern "C" fn(GlUint, GlEnum, *mut GlInt)),
            use_program: f!("glUseProgram", unsafe extern "C" fn(GlUint)),
            get_uniform_location: f!("glGetUniformLocation", unsafe extern "C" fn(GlUint, *const c_char) -> GlInt),
            uniform4f: f!("glUniform4f", unsafe extern "C" fn(GlInt, GlFloat, GlFloat, GlFloat, GlFloat)),
            uniform1i: f!("glUniform1i", unsafe extern "C" fn(GlInt, GlInt)),
            gen_vertex_arrays: f!("glGenVertexArrays", unsafe extern "C" fn(GlSizei, *mut GlUint)),
            bind_vertex_array: f!("glBindVertexArray", unsafe extern "C" fn(GlUint)),
            draw_arrays: f!("glDrawArrays", unsafe extern "C" fn(GlEnum, GlInt, GlSizei)),
            delete_shader: f!("glDeleteShader", unsafe extern "C" fn(GlUint)),
            delete_program: f!("glDeleteProgram", unsafe extern "C" fn(GlUint)),
            bind_framebuffer: f!("glBindFramebuffer", unsafe extern "C" fn(GlEnum, GlUint)),
            color_mask: f!("glColorMask", unsafe extern "C" fn(GlBoolean, GlBoolean, GlBoolean, GlBoolean)),
            get_booleanv: f!("glGetBooleanv", unsafe extern "C" fn(GlEnum, *mut GlBoolean)),
            bind_buffer: f!("glBindBuffer", unsafe extern "C" fn(GlEnum, GlUint)),
        })
    }
}

const HUD_VERT_GLSL: &str = r#"#version 330 core
uniform vec4 rect;
out vec2 uv;
void main() {
    // p: 0..1 quad corners in screen orientation (y down); rect is NDC
    // (x, y_top, width, -height).
    vec2 p = vec2(float(gl_VertexID & 1), float(gl_VertexID >> 1));
    gl_Position = vec4(rect.x + p.x * rect.z, rect.y + p.y * rect.w, 0.0, 1.0);
    uv = p; // texture row 0 is the top row of the canvas
}
"#;

const HUD_FRAG_GLSL: &str = r#"#version 330 core
uniform sampler2D tex;
in vec2 uv;
out vec4 color;
void main() {
    // Canvas pixels are premultiplied RGBA8.
    color = texture(tex, uv);
}
"#;

// --- HUD renderer state -----------------------------------------------------------

struct GlHud {
    fns: GlFns,
    program: GlUint,
    vao: GlUint,
    texture: GlUint,
    rect_loc: GlInt,
    tex_loc: GlInt,
    texture_w: u32,
    texture_h: u32,
    last_draw_ns: u64,
    last_metrics_ns: u64,
    /// Newest system-metrics sample (also written to the CSV logger).
    last_metrics: Option<rusthud_metrics::Metrics>,
    frames: std::collections::VecDeque<u64>,
    renderer: HudRenderer,
    collector: Collector,
    control: Arc<Mutex<rusthud_control::Control>>,
    control_version: u64,
}

unsafe fn compile_shader(fns: &GlFns, kind: GlEnum, source: &str) -> Option<GlUint> {
    let shader = (fns.create_shader)(kind);
    if shader == 0 {
        return None;
    }
    let cstr = CString::new(source).ok()?;
    let ptr = cstr.as_ptr();
    (fns.shader_source)(shader, 1, &ptr, std::ptr::null());
    (fns.compile_shader)(shader);
    let mut status: GlInt = 0;
    (fns.get_shaderiv)(shader, GL_COMPILE_STATUS, &mut status);
    if status == 0 {
        let mut log_buf = [0i8; 512];
        let mut len: GlSizei = 0;
        (fns.get_shader_info_log)(shader, 512, &mut len, log_buf.as_mut_ptr());
        let end = (len.max(0) as usize).min(511);
        let text = String::from_utf8_lossy(&std::mem::transmute::<[i8; 512], [u8; 512]>(log_buf)[..end]).to_string();
        log(&format!("shader compile error: {}", text.trim()));
        (fns.delete_shader)(shader);
        return None;
    }
    Some(shader)
}

impl GlHud {
    unsafe fn new() -> Option<Self> {
        let fns = GlFns::load()?;
        // Diagnostics: GL version / GLSL version, for context mismatches.
        unsafe fn gl_string(fns: &GlFns, which: GlEnum) -> String {
            match fns.get_string {
                Some(f) => {
                    let p = f(which);
                    if p.is_null() { String::new() } else { CStr::from_ptr(p).to_string_lossy().to_string() }
                }
                None => String::new(),
            }
        }
        log(&format!("GL_VERSION={:?} GL_RENDERER={:?} GLSL={:?}",
            gl_string(&fns, 0x1F02), gl_string(&fns, 0x1F01), gl_string(&fns, 0x8B8C)));
        let vert = match compile_shader(&fns, GL_VERTEX_SHADER, HUD_VERT_GLSL) {
            Some(s) => s,
            None => {
                log(&format!("vertex shader failed; GL_VERSION={:?} GLSL={:?}", gl_string(&fns, 0x1F02), gl_string(&fns, 0x8B8C)));
                return None;
            }
        };
        let frag = match compile_shader(&fns, GL_FRAGMENT_SHADER, HUD_FRAG_GLSL) {
            Some(s) => s,
            None => {
                (fns.delete_shader)(vert);
                log(&format!("fragment shader failed; GL_VERSION={:?} GLSL={:?}", gl_string(&fns, 0x1F02), gl_string(&fns, 0x8B8C)));
                return None;
            }
        };
        let program = (fns.create_program)();
        (fns.attach_shader)(program, vert);
        (fns.attach_shader)(program, frag);
        (fns.link_program)(program);
        let mut status: GlInt = 0;
        (fns.get_programiv)(program, GL_LINK_STATUS, &mut status);
        (fns.delete_shader)(vert);
        (fns.delete_shader)(frag);
        if status == 0 {
            (fns.delete_program)(program);
            return None;
        }
        let mut vao: GlUint = 0;
        (fns.gen_vertex_arrays)(1, &mut vao);
        let mut texture: GlUint = 0;
        (fns.gen_textures)(1, &mut texture);
        let rect_loc = (fns.get_uniform_location)(program, c"rect".as_ptr());
        let tex_loc = (fns.get_uniform_location)(program, c"tex".as_ptr());
        let (control, _font) = control_for_process();
        let options = control.lock().unwrap_or_else(|p| p.into_inner()).options.clone();
        let font = rusthud_overlay::HudFont::discover(&rusthud_control::load_layered_config().0)
            .map(|(f, _)| f);
        Some(Self {
            fns,
            program,
            vao,
            texture,
            rect_loc,
            tex_loc,
            texture_w: 0,
            texture_h: 0,
            last_draw_ns: 0,
            last_metrics_ns: 0,
            last_metrics: None,
            frames: std::collections::VecDeque::new(),
            renderer: {
                let mut renderer = HudRenderer::new(options, font);
                renderer.set_font_discovered();
                renderer
            },
            collector: Collector::new(),
            control,
            control_version: 0,
        })
    }

    unsafe fn draw(&mut self, ts_ns: u64, width: i32, height: i32) -> bool {
        {
            // A GL call with no context current on this thread is a silent
            // no-op: the swap may come from another thread (Wine does this).
            let no_context = match self.fns.get_string {
                Some(get) => get(0x1F02).is_null(), // GL_VERSION
                None => false,
            };
            if no_context {
                static LOGGED: OnceLock<()> = OnceLock::new();
                if LOGGED.set(()).is_ok() {
                    log("eglSwapBuffers called with no current GL context; HUD skipped");
                }
                self.frames.pop_back();
                self.renderer.history_pop();
                return false;
            }
        }
        self.frames.push_back(ts_ns);
        while self.frames.len() > 240 {
            self.frames.pop_front();
        }
        self.renderer.push_frame(ts_ns);
        let stats: Option<FrameStats> = {
            let frames: Vec<u64> = self.frames.iter().copied().collect();
            stats_from_frames(&frames, 1.0)
        };
        // Pick up control changes (toggle, preset, position, reload) and run the
        // CSV logger; logging works while the HUD is hidden too.
        {
            let mut control = self.control.lock().unwrap_or_else(|p| p.into_inner());
            if control.version != self.control_version {
                self.control_version = control.version;
                self.renderer.options = control.options.clone();
                self.renderer.set_system_lines(Vec::new());
                self.last_draw_ns = 0;
                self.last_metrics_ns = 0;
            }
            control.logger.tick_with_metrics(ts_ns, stats.as_ref(), self.last_metrics.as_ref());
            if !control.visible || !control.options.enabled {
                return false;
            }
        }
        let refresh = self.last_draw_ns == 0 || ts_ns.saturating_sub(self.last_draw_ns) >= 200_000_000;
        if width <= 0 || height <= 0 || (self.texture_w == 0 && !refresh) {
            return false;
        }
        let mut new_pixels: Option<Vec<u8>> = None;
        if refresh {
            self.last_draw_ns = ts_ns;
            if self.last_metrics_ns == 0 || ts_ns.saturating_sub(self.last_metrics_ns) >= 1_000_000_000 {
                self.last_metrics_ns = ts_ns;
                let options = self.renderer.options.clone();
                let log_active = self.control.lock().map(|c| c.logger.is_active()).unwrap_or(false);
                if options.has_system() || log_active {
                    let metrics = self.collector.sample(Some(std::process::id()));
                    let lines = HudRenderer::format_system_lines(&options, &metrics);
                    self.renderer.set_system_lines(lines);
                    self.last_metrics = Some(metrics);
                }
            }
            let canvas = self.renderer.draw(stats.as_ref());
            if canvas.width > 0 && canvas.height > 0 {
                new_pixels = Some(canvas.pixels.clone());
            }
        }
        let (cw, ch) = (self.texture_w, self.texture_h);
        if cw == 0 || ch == 0 {
            // First frame: the refresh above produced the first canvas.
            if let Some(pixels) = new_pixels.take() {
                let fns = self.fns;
                (fns.active_texture)(GL_TEXTURE0);
                (fns.bind_texture)(GL_TEXTURE_2D, self.texture);
                let canvas = self.renderer.canvas().expect("canvas after draw");
                let (w, h) = (canvas.width, canvas.height);
                (fns.pixel_storei)(GL_UNPACK_ALIGNMENT, 1);
                (fns.tex_image_2d)(GL_TEXTURE_2D, 0, GL_RGBA8, w as GlSizei, h as GlSizei, 0, GL_RGBA, GL_UNSIGNED_BYTE, std::ptr::null());
                (fns.tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
                (fns.tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
                (fns.tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
                (fns.tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
                (fns.tex_sub_image_2d)(GL_TEXTURE_2D, 0, 0, 0, w as GlSizei, h as GlSizei, GL_RGBA, GL_UNSIGNED_BYTE, pixels.as_ptr() as *const c_void);
                self.texture_w = w;
                self.texture_h = h;
            }
            return false;
        }
        let pixels = new_pixels;
        let fns = self.fns;

        // Save the GL state the HUD touches.
        let mut prev_program: GlInt = 0;
        let mut prev_vao: GlInt = 0;
        let mut prev_active: GlInt = 0;
        let mut prev_tex: GlInt = 0;
        let mut prev_viewport = [0i32; 4];
        let mut prev_fbo: GlInt = 0;
        let mut prev_unpack_align: GlInt = 0;
        let mut prev_row_len: GlInt = 0;
        let mut prev_skip_px: GlInt = 0;
        let mut prev_skip_rows: GlInt = 0;
        let mut prev_unpack_buffer: GlInt = 0;
        let mut prev_pack_buffer: GlInt = 0;
        (fns.get_integerv)(GL_CURRENT_PROGRAM, &mut prev_program);
        (fns.get_integerv)(GL_VERTEX_ARRAY_BINDING, &mut prev_vao);
        (fns.get_integerv)(GL_ACTIVE_TEXTURE, &mut prev_active);
        (fns.get_integerv)(GL_TEXTURE_BINDING_2D, &mut prev_tex);
        (fns.get_integerv)(GL_VIEWPORT, prev_viewport.as_mut_ptr());
        (fns.get_integerv)(GL_FRAMEBUFFER_BINDING, &mut prev_fbo);
        (fns.get_integerv)(GL_UNPACK_ALIGNMENT, &mut prev_unpack_align);
        (fns.get_integerv)(GL_UNPACK_ROW_LENGTH, &mut prev_row_len);
        (fns.get_integerv)(GL_UNPACK_SKIP_PIXELS, &mut prev_skip_px);
        (fns.get_integerv)(GL_UNPACK_SKIP_ROWS, &mut prev_skip_rows);
        (fns.get_integerv)(0x88EF, &mut prev_unpack_buffer); // GL_PIXEL_UNPACK_BUFFER_BINDING
        (fns.get_integerv)(0x88E1, &mut prev_pack_buffer); // GL_PIXEL_PACK_BUFFER_BINDING
        let blend_on = (fns.is_enabled)(GL_BLEND) != GL_FALSE;
        let depth_on = (fns.is_enabled)(GL_DEPTH_TEST) != GL_FALSE;
        let cull_on = (fns.is_enabled)(GL_CULL_FACE) != GL_FALSE;
        let scissor_on = (fns.is_enabled)(GL_SCISSOR_TEST) != GL_FALSE;
        let srgb_on = (fns.is_enabled)(GL_FRAMEBUFFER_SRGB) != GL_FALSE;
        let stencil_on = (fns.is_enabled)(0x0B90) != GL_FALSE; // GL_STENCIL_TEST
        let raster_discard_on = (fns.is_enabled)(0x8C89) != GL_FALSE; // GL_RASTERIZER_DISCARD
        let mut prev_color_mask = [1u8; 4];
        (fns.get_booleanv)(0x0C23, prev_color_mask.as_mut_ptr()); // GL_COLOR_WRITEMASK
        let mut had_errors = true;
        for _ in 0..16 {
            if (fns.get_error)() == 0 {
                had_errors = false;
                break;
            }
        }

        // Upload the canvas into the texture when it was redrawn (resize when
        // the canvas size changed); presents in between reuse the texture and
        // only draw the quad, which is what stays on the swapped backbuffer.
        if let Some(pixels) = pixels {
            let canvas = self.renderer.canvas().expect("canvas after draw");
            let (nw, nh) = (canvas.width, canvas.height);
            // A pixel unpack buffer bound by the game would make glTexSubImage2D
            // treat our pixel pointer as an offset into that buffer.
            if prev_unpack_buffer != 0 {
                (fns.bind_buffer)(0x88EB, 0); // GL_PIXEL_UNPACK_BUFFER
            }
            (fns.active_texture)(GL_TEXTURE0);
            (fns.bind_texture)(GL_TEXTURE_2D, self.texture);
            (fns.pixel_storei)(GL_UNPACK_ALIGNMENT, 1);
            (fns.pixel_storei)(GL_UNPACK_ROW_LENGTH, 0);
            (fns.pixel_storei)(GL_UNPACK_SKIP_PIXELS, 0);
            (fns.pixel_storei)(GL_UNPACK_SKIP_ROWS, 0);
            if self.texture_w != nw || self.texture_h != nh || self.texture == 0 {
                (fns.tex_image_2d)(
                    GL_TEXTURE_2D, 0, GL_RGBA8, nw as GlSizei, nh as GlSizei, 0,
                    GL_RGBA, GL_UNSIGNED_BYTE, std::ptr::null(),
                );
                (fns.tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
                (fns.tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
                (fns.tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
                (fns.tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
                self.texture_w = nw;
                self.texture_h = nh;
            }
            (fns.tex_sub_image_2d)(
                GL_TEXTURE_2D, 0, 0, 0, nw as GlSizei, nh as GlSizei,
                GL_RGBA, GL_UNSIGNED_BYTE, pixels.as_ptr() as *const c_void,
            );
        }
        let (cw, ch) = (self.texture_w, self.texture_h);
        if cw == 0 || ch == 0 {
            return false;
        }

        // Draw the quad over the frame, in the framebuffer's pixel space.
        let (px, py) = place_hud(
            self.renderer.options.position,
            (width as u32, height as u32),
            (cw, ch),
            self.renderer.options.margin,
            self.renderer.options.offset_x,
            self.renderer.options.offset_y,
        );
        let w = width as f32;
        let h = height as f32;
        let rect = [
            (px as f32 / w) * 2.0 - 1.0,
            1.0 - (py as f32 / h) * 2.0,
            (cw as f32 / w) * 2.0,
            -(ch as f32 / h) * 2.0,
        ];
        // The game may have left its own framebuffer bound; the HUD belongs on
        // the backbuffer that is about to be swapped.
        (fns.bind_framebuffer)(0x8D40, 0);
        (fns.viewport)(0, 0, width, height);
        (fns.disable)(GL_DEPTH_TEST);
        if cull_on {
            (fns.disable)(GL_CULL_FACE);
        }
        if scissor_on {
            (fns.disable)(GL_SCISSOR_TEST);
        }
        if stencil_on {
            (fns.disable)(0x0B90);
        }
        if raster_discard_on {
            (fns.disable)(0x8C89);
        }
        if srgb_on {
            (fns.disable)(GL_FRAMEBUFFER_SRGB);
        }
        (fns.color_mask)(1, 1, 1, 1);
        (fns.enable)(GL_BLEND);
        (fns.blend_func)(GL_ONE, GL_ONE_MINUS_SRC_ALPHA);
        // Bind our texture on unit 0 on every draw: between canvas refreshes
        // the game's own texture was restored after the previous frame.
        (fns.active_texture)(GL_TEXTURE0);
        (fns.bind_texture)(GL_TEXTURE_2D, self.texture);
        (fns.use_program)(self.program);
        (fns.bind_vertex_array)(self.vao);
        (fns.uniform4f)(self.rect_loc, rect[0], rect[1], rect[2], rect[3]);
        (fns.uniform1i)(self.tex_loc, 0);
        (fns.draw_arrays)(GL_TRIANGLE_STRIP, 0, 4);
        {
            static LAST_SIZE: OnceLock<Mutex<(i32, i32)>> = OnceLock::new();
            let cell = LAST_SIZE.get_or_init(|| Mutex::new((0, 0)));
            let mut last = cell.lock().unwrap_or_else(|p| p.into_inner());
            if *last != (width, height) {
                *last = (width, height);
                log(&format!("HUD draw: {cw}x{ch} at ({px},{py}) in {width}x{height}; gl error after draw: {:#x}", (fns.get_error)()));
            }
        }

        // Restore what the game had.
        (fns.bind_framebuffer)(0x8D40, prev_fbo as GlUint);
        (fns.bind_vertex_array)(prev_vao as GlUint);
        (fns.use_program)(prev_program as GlUint);
        (fns.bind_texture)(GL_TEXTURE_2D, prev_tex as GlUint);
        (fns.active_texture)(prev_active as GlEnum);
        (fns.viewport)(prev_viewport[0], prev_viewport[1], prev_viewport[2], prev_viewport[3]);
        (fns.color_mask)((prev_color_mask[0] != 0) as u8, (prev_color_mask[1] != 0) as u8, (prev_color_mask[2] != 0) as u8, (prev_color_mask[3] != 0) as u8);
        if !blend_on {
            (fns.disable)(GL_BLEND);
        }
        if depth_on {
            (fns.enable)(GL_DEPTH_TEST);
        }
        if cull_on {
            (fns.enable)(GL_CULL_FACE);
        }
        if scissor_on {
            (fns.enable)(GL_SCISSOR_TEST);
        }
        if stencil_on {
            (fns.enable)(0x0B90);
        }
        if raster_discard_on {
            (fns.enable)(0x8C89);
        }
        if srgb_on {
            (fns.enable)(GL_FRAMEBUFFER_SRGB);
        }
        (fns.pixel_storei)(GL_UNPACK_ALIGNMENT, prev_unpack_align);
        (fns.pixel_storei)(GL_UNPACK_ROW_LENGTH, prev_row_len);
        (fns.pixel_storei)(GL_UNPACK_SKIP_PIXELS, prev_skip_px);
        (fns.pixel_storei)(GL_UNPACK_SKIP_ROWS, prev_skip_rows);
        if prev_unpack_buffer != 0 {
            (fns.bind_buffer)(0x88EB, prev_unpack_buffer as GlUint);
        }
        if prev_pack_buffer != 0 {
            (fns.bind_buffer)(0x88E1, prev_pack_buffer as GlUint);
        }
        if had_errors {
            for _ in 0..16 {
                if (fns.get_error)() == 0 {
                    break;
                }
            }
        }
        true
    }
}

fn hud_state() -> &'static Mutex<Option<GlHud>> {
    static STATE: OnceLock<Mutex<Option<GlHud>>> = OnceLock::new();
    STATE.get_or_init(|| Mutex::new(None))
}

fn log(message: &str) {
    static ON: OnceLock<bool> = OnceLock::new();
    if *ON.get_or_init(|| std::env::var_os("RUSTHUD_LOG").is_some()) {
        eprintln!("rusthud[gl]: {message}");
    }
}

// --- frame ring ------------------------------------------------------------------

fn record_frame() {
    static WRITER: OnceLock<Option<RingWriter>> = OnceLock::new();
    static LOCK: Mutex<()> = Mutex::new(());
    let _guard = LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let writer = WRITER.get_or_init(|| {
        if std::env::var_os("RUSTHUD").is_none() {
            return None;
        }
        rusthud_core::cleanup_stale(std::process::id());
        let pid = std::process::id();
        let name = rusthud_core::ring_file_name(pid);
        for dir in rusthud_core::runtime_dirs() {
            if let Ok(writer) = RingWriter::create(&dir.join(&name), pid, rusthud_core::DEFAULT_CAPACITY) {
                return Some(writer);
            }
        }
        None
    });
    if let Some(writer) = writer {
        if let Some(ts) = now_monotonic_ns() {
            writer.record(ts);
        }
    }
}

/// Counts the frame and draws the HUD; returns whether a HUD quad was drawn
/// into the backbuffer this call.
unsafe fn before_swap(width: i32, height: i32) -> bool {
    let Some(ts) = now_monotonic_ns() else {
        return false;
    };
    record_frame();
    let mut state = hud_state().lock().unwrap_or_else(|p| p.into_inner());
    if state.is_none() {
        match GlHud::new() {
            Some(hud) => *state = Some(hud),
            None => {
                // Only complain once; keep counting frames regardless.
                static COMPLAINED: OnceLock<()> = OnceLock::new();
                if COMPLAINED.set(()).is_ok() {
                    log("GL functions unavailable; counting frames without a HUD");
                }
                return false;
            }
        }
    }
    if let Some(hud) = state.as_mut() {
        return hud.draw(ts, width, height);
    }
    false
}

// --- EGL / GLX hooks -------------------------------------------------------------

type EglSwapBuffersFn = unsafe extern "C" fn(*mut c_void, *mut c_void) -> u32;
type EglSwapBuffersWithDamageFn = unsafe extern "C" fn(*mut c_void, *mut c_void, *const i32, i32) -> u32;
type EglQuerySurfaceFn = unsafe extern "C" fn(*mut c_void, *mut c_void, i32, *mut i32) -> u32;
type GlxSwapBuffersFn = unsafe extern "C" fn(*mut c_void, u64);

fn real_symbol<T>(name: &CStr) -> Option<T> {
    unsafe {
        let mut sym = real_dlsym(libc::RTLD_NEXT, name.as_ptr()) as *const c_void;
        if sym.is_null() {
            // When the app loads libEGL/libGL privately, RTLD_NEXT may not see
            // them either; look in the already-loaded libraries directly.
            for lib in [c"libEGL.so.1", c"libGL.so.1"] {
                let handle = libc::dlopen(lib.as_ptr(), libc::RTLD_LAZY | libc::RTLD_NOLOAD);
                if handle.is_null() {
                    continue;
                }
                sym = real_dlsym(handle, name.as_ptr()) as *const c_void;
                if !sym.is_null() {
                    break;
                }
            }
        }
        if sym.is_null() {
            return None;
        }
        Some(std::mem::transmute_copy::<*const c_void, T>(&sym))
    }
}

unsafe fn surface_size(dpy: *mut c_void, surface: *mut c_void) -> (i32, i32) {
    let mut w = 0i32;
    let mut h = 0i32;
    if let Some(query) = real_symbol::<EglQuerySurfaceFn>(c"eglQuerySurface") {
        query(dpy, surface, EGL_WIDTH, &mut w);
        query(dpy, surface, EGL_HEIGHT, &mut h);
    }
    (w, h)
}

#[no_mangle]
pub unsafe extern "C" fn eglSwapBuffersWithDamageEXT(
    dpy: *mut c_void,
    surface: *mut c_void,
    rects: *const i32,
    n_rects: i32,
) -> u32 {
    eglSwapBuffersWithDamageKHR(dpy, surface, rects, n_rects)
}

type EglGetProcAddressFn = unsafe extern "C" fn(*const c_char) -> *const c_void;
type EglSwapIntervalFn = unsafe extern "C" fn(*mut c_void, i32) -> u32;

/// `gl_vsync`: the game's `eglSwapInterval` call is overridden with the
/// configured value (0 off, 1 on, -1 adaptive, n sync to refresh/n).
#[no_mangle]
pub unsafe extern "C" fn eglSwapInterval(dpy: *mut c_void, interval: i32) -> u32 {
    let next = real_symbol::<EglSwapIntervalFn>(c"eglSwapInterval");
    let effective = cached_control()
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .gl_swap_interval()
        .unwrap_or(interval);
    match next {
        Some(f) => f(dpy, effective),
        None => 0,
    }
}

/// The process's control block, loaded lazily (so `eglSwapInterval` never
/// starts the socket before the first swap does).
fn cached_control() -> Arc<Mutex<rusthud_control::Control>> {
    static CONTROL: OnceLock<Arc<Mutex<rusthud_control::Control>>> = OnceLock::new();
    CONTROL.get_or_init(|| control_for_process().0).clone()
}

/// Frame limiter state for the OpenGL swap hook.
static GL_LAST_PACE_NS: Mutex<u64> = Mutex::new(0);

fn gl_limit_target(limit_fps: f64, now: u64) -> Option<u64> {
    if !(limit_fps > 0.0) || !limit_fps.is_finite() {
        return None;
    }
    let period = (1e9 / limit_fps) as u64;
    let mut last = GL_LAST_PACE_NS.lock().unwrap_or_else(|p| p.into_inner());
    if *last == 0 {
        *last = now;
        return None;
    }
    Some(last.saturating_add(period))
}

fn gl_limit_commit(target: Option<u64>) {
    if let Some(target) = target {
        let now = now_monotonic_ns().unwrap_or(target);
        let mut last = GL_LAST_PACE_NS.lock().unwrap_or_else(|p| p.into_inner());
        *last = target.max(now);
    }
}

fn gl_sleep_until(target: u64) {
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

fn gl_limit_before() -> (Option<u64>, bool) {
    let control = cached_control();
    let (limit, late) = {
        let c = control.lock().unwrap_or_else(|p| p.into_inner());
        (c.limit.current(), c.limit.late)
    };
    let now = now_monotonic_ns().unwrap_or(0);
    let target = gl_limit_target(limit, now);
    if let (Some(t), false) = (target, late) {
        if t > now {
            gl_sleep_until(t);
        }
    }
    (target, late)
}

fn gl_limit_after(target: Option<u64>, late: bool) {
    if let Some(t) = target {
        if late {
            let now = now_monotonic_ns().unwrap_or(t);
            if t > now {
                gl_sleep_until(t);
            }
        }
        gl_limit_commit(Some(t));
    }
}

/// Some renderers (libplacebo, Electron, SDL) resolve the swap entry points
/// through `eglGetProcAddress` / `glXGetProcAddress` and call those pointers
/// directly, bypassing the exported symbols. Hand them our wrappers instead.
#[no_mangle]
pub unsafe extern "C" fn eglGetProcAddress(name: *const c_char) -> *const c_void {
    if !name.is_null() {
        if let Ok(name) = CStr::from_ptr(name).to_str() {
            match name {
                "eglSwapBuffers" => return eglSwapBuffers as *const c_void,
                "eglSwapBuffersWithDamageKHR" => return eglSwapBuffersWithDamageKHR as *const c_void,
                "eglSwapBuffersWithDamageEXT" => return eglSwapBuffersWithDamageEXT as *const c_void,
                "eglSwapInterval" => return eglSwapInterval as *const c_void,
                _ => {}
            }
        }
    }
    let next: Option<EglGetProcAddressFn> = real_symbol_next_ref(c"eglGetProcAddress");
    match next {
        Some(f) => f(name),
        None => std::ptr::null(),
    }
}

#[no_mangle]
pub unsafe extern "C" fn glXGetProcAddressARB(name: *const c_char) -> *const c_void {
    if !name.is_null() {
        if let Ok(name) = CStr::from_ptr(name).to_str() {
            if name == "glXSwapBuffers" {
                return glXSwapBuffers as *const c_void;
            }
        }
    }
    let next: Option<EglGetProcAddressFn> = real_symbol_next_ref(c"glXGetProcAddressARB")
        .or_else(|| real_symbol_next_ref(c"glXGetProcAddress"));
    match next {
        Some(f) => f(name),
        None => std::ptr::null(),
    }
}

#[no_mangle]
pub unsafe extern "C" fn glXGetProcAddress(name: *const c_char) -> *const c_void {
    glXGetProcAddressARB(name)
}

/// The real dlsym, bypassing this library's own interposer (used internally
/// so resolving the functions we wrap never loops back into `dlsym`).
unsafe fn real_dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void {
    type DlsymFn = unsafe extern "C" fn(*mut c_void, *const c_char) -> *mut c_void;
    static REAL: OnceLock<usize> = OnceLock::new();
    let real = *REAL.get_or_init(|| {
        let ptr = libc::dlvsym(libc::RTLD_NEXT, c"dlsym".as_ptr(), c"GLIBC_2.2.5".as_ptr());
        if ptr.is_null() {
            libc::dlvsym(libc::RTLD_NEXT, c"dlsym".as_ptr(), c"GLIBC_2.34".as_ptr()) as usize
        } else {
            ptr as usize
        }
    });
    if real == 0 {
        return std::ptr::null_mut();
    }
    let real: DlsymFn = std::mem::transmute(real);
    real(handle, symbol)
}

/// dlsym interposition: Wine (and some engines) `dlopen`s libGL/libEGL and
/// resolves symbols from that specific handle, which bypasses normal symbol
/// interposition. Redirect the entry points we wrap so a game under
/// Proton/Wine is still counted and still gets the HUD. Every other lookup
/// goes straight to the real dlsym.
#[no_mangle]
pub unsafe extern "C" fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void {
    if !symbol.is_null() {
        if let Ok(name) = CStr::from_ptr(symbol).to_str() {
            let replacement: *mut c_void = match name {
                "glXSwapBuffers" => glXSwapBuffers as *mut c_void,
                "glXGetProcAddress" => glXGetProcAddress as *mut c_void,
                "glXGetProcAddressARB" => glXGetProcAddressARB as *mut c_void,
                "eglSwapBuffers" => eglSwapBuffers as *mut c_void,
                "eglSwapBuffersWithDamageKHR" => eglSwapBuffersWithDamageKHR as *mut c_void,
                "eglSwapBuffersWithDamageEXT" => eglSwapBuffersWithDamageEXT as *mut c_void,
                "eglSwapInterval" => eglSwapInterval as *mut c_void,
                "eglGetProcAddress" => eglGetProcAddress as *mut c_void,
                _ => std::ptr::null_mut(),
            };
            if !replacement.is_null() {
                return replacement;
            }
        }
    }
    real_dlsym(handle, symbol)
}

/// The next definition in the search order (skipping this library), looked up
/// with RTLD_NEXT; falls back to the loaded lib's exported symbol.
fn real_symbol_next_ref(name: &CStr) -> Option<EglGetProcAddressFn> {
    unsafe {
        let mut sym = real_dlsym(libc::RTLD_NEXT, name.as_ptr()) as *const c_void;
        if sym.is_null() {
            for lib in [c"libEGL.so.1", c"libGL.so.1"] {
                let handle = libc::dlopen(lib.as_ptr(), libc::RTLD_LAZY | libc::RTLD_NOLOAD);
                if handle.is_null() {
                    continue;
                }
                sym = real_dlsym(handle, name.as_ptr()) as *const c_void;
                if !sym.is_null() {
                    break;
                }
            }
        }
        if sym.is_null() {
            return None;
        }
        Some(std::mem::transmute_copy::<*const c_void, EglGetProcAddressFn>(&sym))
    }
}

#[no_mangle]
pub unsafe extern "C" fn eglSwapBuffers(dpy: *mut c_void, surface: *mut c_void) -> u32 {
    let next = real_symbol::<EglSwapBuffersFn>(c"eglSwapBuffers");
    {
        static LOGGED: OnceLock<()> = OnceLock::new();
        if LOGGED.set(()).is_ok() {
            log(&format!("eglSwapBuffers hooked (next found: {})", next.is_some()));
        }
    }
    let _ = catch_unwind(AssertUnwindSafe(|| {
        let (w, h) = surface_size(dpy, surface);
        before_swap(w, h);
    }));
    let (target, late) = gl_limit_before();
    let result = match next {
        Some(f) => f(dpy, surface),
        None => 0,
    };
    gl_limit_after(target, late);
    result
}

#[no_mangle]
pub unsafe extern "C" fn eglSwapBuffersWithDamageKHR(
    dpy: *mut c_void,
    surface: *mut c_void,
    rects: *const i32,
    n_rects: i32,
) -> u32 {
    let next = real_symbol::<EglSwapBuffersWithDamageFn>(c"eglSwapBuffersWithDamageKHR")
        .or_else(|| real_symbol::<EglSwapBuffersWithDamageFn>(c"eglSwapBuffersWithDamageEXT"));
    let (w, h) = surface_size(dpy, surface);
    let mut hud_drawn = false;
    let _ = catch_unwind(AssertUnwindSafe(|| {
        hud_drawn = before_swap(w, h);
    }));
    let (target, late) = gl_limit_before();
    // The HUD lives outside the video's damage rect (in a corner border): a
    // partial-damage swap would never commit those pixels, so when the HUD
    // was drawn this frame, swap the whole surface instead.
    let result = match next {
        Some(f) => {
            if hud_drawn && w > 0 && h > 0 {
                let full = [0i32, 0, w, h];
                f(dpy, surface, full.as_ptr(), 1)
            } else {
                f(dpy, surface, rects, n_rects)
            }
        }
        None => 0,
    };
    gl_limit_after(target, late);
    result
}

#[no_mangle]
pub unsafe extern "C" fn glXSwapBuffers(dpy: *mut c_void, drawable: u64) {
    {
        static LOGGED: OnceLock<()> = OnceLock::new();
        if LOGGED.set(()).is_ok() {
            log("glXSwapBuffers hooked");
        }
    }
    let next = real_symbol::<GlxSwapBuffersFn>(c"glXSwapBuffers");
    let _ = catch_unwind(AssertUnwindSafe(|| {
        // X11 drawable size: query through libGL's glXQueryDrawable when there.
        type GlxQueryDrawableFn = unsafe extern "C" fn(*mut c_void, u64, i32, *mut u32);
        const GLX_WIDTH: i32 = 0x801D;
        const GLX_HEIGHT: i32 = 0x801E;
        let mut w = 0u32;
        let mut h = 0u32;
        if let Some(query) = real_symbol::<GlxQueryDrawableFn>(c"glXQueryDrawable") {
            query(dpy, drawable, GLX_WIDTH, &mut w);
            query(dpy, drawable, GLX_HEIGHT, &mut h);
        }
        before_swap(w as i32, h as i32);
    }));
    if let Some(f) = next {
        f(dpy, drawable);
    }
}
