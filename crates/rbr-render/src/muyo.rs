//! The Rust side of the Muyo backend's C ABI (`muyo/native/include/rerbr_muyo.h`).
//!
//! The native library (`rerbr_muyo.dll` beside its compiled `shaders/`) is
//! built separately with CMake and loaded at run time, so a viewer build does
//! not depend on it and the wgpu backend stays the default. `--backend muyo`
//! selects it for a session (`crates/rbr-render/src/bin/viewer/muyo.rs` drives
//! the stage-only slice).

use std::ffi::{c_char, c_void, CStr, CString};
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// The ABI version this binding was written against (`RERBR_MUYO_ABI_VERSION`).
pub const ABI_VERSION: u32 = 4;
pub const CAP_MESH_SHADER: u32 = 1 << 0;
pub const CAP_DESCRIPTOR_HEAP: u32 = 1 << 1;
pub const CAP_UNTYPED_POINTERS: u32 = 1 << 2;
pub const CAP_PRESENT: u32 = 1 << 3;
/// The Vulkan features the backend cannot run without.
pub const REQUIRED_CAPS: u32 = CAP_MESH_SHADER | CAP_DESCRIPTOR_HEAP | CAP_UNTYPED_POINTERS;

#[repr(C)]
struct SessionConfig {
    width: u32,
    height: u32,
    shader_dir: *const c_char,
    validation: u32,
    windowed: u32,
    window_title: *const c_char,
}

/// Counters and geometry of the last rendered frame (debugging and tests).
#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct FrameStats {
    pub opaque_draw_count: u32,
    pub sky_draw_count: u32,
    /// Cut-out mesh tasks (alpha-tested meshlets; one per 64-triangle slice).
    pub cutout_draw_count: u32,
    pub candidate_count: u32,
    /// Pixels the geometry pass covered in the last frame read back.
    pub covered_pixels: u32,
    /// Non-zero once a colour readback filled `covered_pixels`.
    pub coverage_valid: u32,
    pub width: u32,
    pub height: u32,
}

type FnAbiVersion = unsafe extern "C" fn() -> u32;
type FnProbe = unsafe extern "C" fn() -> u32;
type FnCreate = unsafe extern "C" fn(*const SessionConfig, *mut c_char, u32) -> *mut c_void;
type FnDestroy = unsafe extern "C" fn(*mut c_void);
type FnLoadPackage = unsafe extern "C" fn(*mut c_void, *const c_char, *mut c_char, u32) -> i32;
type FnSetView =
    unsafe extern "C" fn(*mut c_void, *const f32, *const f32, *const f32, *const f32, *mut c_char, u32) -> i32;
type FnRenderRgba = unsafe extern "C" fn(*mut c_void, *mut u8, usize, *mut c_char, u32) -> i32;
type FnPresentFrame = unsafe extern "C" fn(*mut c_void, *mut c_char, u32) -> i32;
type FnLastFrameStats = unsafe extern "C" fn(*mut c_void, *mut FrameStats) -> i32;
type FnSetMeshPositions = unsafe extern "C" fn(*mut c_void, u32, *const f32, u32, *mut c_char, u32) -> i32;

/// The loaded `rerbr_muyo` library and its resolved entry points.
pub struct MuyoLibrary {
    // Frees the library only once the function pointers below are no longer used.
    _library: libloading::Library,
    abi_version: FnAbiVersion,
    probe: FnProbe,
    create: FnCreate,
    destroy: FnDestroy,
    load_package: FnLoadPackage,
    set_view: FnSetView,
    render_rgba: FnRenderRgba,
    readback_rgba: FnRenderRgba,
    present_frame: FnPresentFrame,
    last_frame_stats: FnLastFrameStats,
    set_mesh_positions: FnSetMeshPositions,
    path: PathBuf,
}

impl MuyoLibrary {
    /// Loads the library from `path`. Its compiled shaders are expected in
    /// `shaders/` beside it (`shader_dir`).
    pub fn load(path: &Path) -> Result<Self, String> {
        // SAFETY: every symbol below is a `extern "C"` entry point declared in
        // `muyo/native/include/rerbr_muyo.h`; the library is kept alive inside
        // `Self` for as long as the pointers are called.
        unsafe fn symbol<T: Copy>(library: &libloading::Library, name: &[u8]) -> Result<T, String> {
            library.get::<T>(name).map(|symbol| *symbol).map_err(|error| {
                format!("rerbr_muyo: missing symbol {}: {error}", String::from_utf8_lossy(&name[..name.len() - 1]))
            })
        }
        let library =
            unsafe { libloading::Library::new(path) }.map_err(|error| format!("{}: {error}", path.display()))?;
        let (
            abi_version,
            probe,
            create,
            destroy,
            load_package,
            set_view,
            render_rgba,
            readback_rgba,
            present_frame,
            last_frame_stats,
            set_mesh_positions,
        ) = unsafe {
            (
                symbol::<FnAbiVersion>(&library, b"rerbr_muyo_abi_version\0")?,
                symbol::<FnProbe>(&library, b"rerbr_muyo_probe\0")?,
                symbol::<FnCreate>(&library, b"rerbr_muyo_create\0")?,
                symbol::<FnDestroy>(&library, b"rerbr_muyo_destroy\0")?,
                symbol::<FnLoadPackage>(&library, b"rerbr_muyo_load_package\0")?,
                symbol::<FnSetView>(&library, b"rerbr_muyo_set_view\0")?,
                symbol::<FnRenderRgba>(&library, b"rerbr_muyo_render_rgba\0")?,
                symbol::<FnRenderRgba>(&library, b"rerbr_muyo_readback_rgba\0")?,
                symbol::<FnPresentFrame>(&library, b"rerbr_muyo_present_frame\0")?,
                symbol::<FnLastFrameStats>(&library, b"rerbr_muyo_last_frame_stats\0")?,
                symbol::<FnSetMeshPositions>(&library, b"rerbr_muyo_set_mesh_positions\0")?,
            )
        };
        let version = unsafe { abi_version() };
        if version != ABI_VERSION {
            return Err(format!(
                "{}: ABI version {version}, this viewer speaks {ABI_VERSION} (rebuild the library)",
                path.display()
            ));
        }
        Ok(Self {
            _library: library,
            abi_version,
            probe,
            create,
            destroy,
            load_package,
            set_view,
            render_rgba,
            readback_rgba,
            present_frame,
            last_frame_stats,
            set_mesh_positions,
            path: path.to_owned(),
        })
    }

    /// The library file this session was loaded from.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// The ABI version the library reports.
    pub fn abi_version(&self) -> u32 {
        unsafe { (self.abi_version)() }
    }

    /// The compiled shaders directory: `shaders/` beside the library.
    pub fn shader_dir(&self) -> PathBuf {
        self.path.parent().map(|parent| parent.join("shaders")).unwrap_or_else(|| PathBuf::from("shaders"))
    }

    /// Probes the local Vulkan device without keeping one: a capability mask
    /// (0 when no usable device or extension set exists).
    pub fn probe(&self) -> u32 {
        unsafe { (self.probe)() }
    }
}

fn error_text(buffer: &[c_char; 1024]) -> String {
    // SAFETY: the library always NUL-terminates the message (or leaves the
    // zeroed buffer alone on success).
    unsafe { CStr::from_ptr(buffer.as_ptr()) }.to_string_lossy().into_owned()
}

/// An open Muyo session: one Vulkan device and one loaded stage package.
/// All calls come from one thread.
pub struct Session {
    library: Arc<MuyoLibrary>,
    handle: *mut c_void,
    width: u32,
    height: u32,
}

// SAFETY: the session is a single-threaded render object (Muyo's contract);
// the pointer is owned by this struct and only used by `&self` methods.
unsafe impl Send for Session {}

impl Session {
    /// Creates a session and its own Vulkan device. `windowed` adds the Win32
    /// window and swapchain for [`Session::present_frame`]; `title` is the
    /// window title (optional). With `validation` on, the Vulkan validation
    /// layers are enabled (slow; development only).
    pub fn create(
        library: Arc<MuyoLibrary>,
        width: u32,
        height: u32,
        validation: bool,
        windowed: bool,
        title: Option<&str>,
    ) -> Result<Self, String> {
        let shader_dir = CString::new(library.shader_dir().to_string_lossy().into_owned())
            .map_err(|error| format!("shader dir: {error}"))?;
        let title = match title {
            Some(title) => Some(CString::new(title).map_err(|error| format!("window title: {error}"))?),
            None => None,
        };
        let config = SessionConfig {
            width,
            height,
            shader_dir: shader_dir.as_ptr(),
            validation: validation as u32,
            windowed: windowed as u32,
            window_title: title.as_ref().map_or(std::ptr::null(), |title| title.as_ptr()),
        };
        let mut error = [0 as c_char; 1024];
        let handle = unsafe { (library.create)(&config, error.as_mut_ptr(), error.len() as u32) };
        if handle.is_null() {
            return Err(format!("muyo: create failed: {}", error_text(&error)));
        }
        Ok(Self { library, handle, width, height })
    }

    /// Loads a `.rerbrscene` package (built by `crate::muyo_package`). The
    /// package's width and height must match the session's.
    pub fn load_package(&self, path: &Path) -> Result<(), String> {
        let path =
            CString::new(path.to_string_lossy().into_owned()).map_err(|error| format!("package path: {error}"))?;
        let mut error = [0 as c_char; 1024];
        let result =
            unsafe { (self.library.load_package)(self.handle, path.as_ptr(), error.as_mut_ptr(), error.len() as u32) };
        if result == 0 {
            Ok(())
        } else {
            Err(format!("muyo: load_package failed: {}", error_text(&error)))
        }
    }

    /// Sets the camera: the world-to-clip matrix (16 floats column-major,
    /// Vulkan clip space with the y flip, reversed-Z), the flipped projection
    /// alone (recomposing the view as the windowed fly camera moves), and the
    /// stage-space eye and forward direction.
    pub fn set_view(
        &self,
        view_projection: &[f32; 16],
        projection: &[f32; 16],
        eye: [f32; 3],
        forward: [f32; 3],
    ) -> Result<(), String> {
        let mut error = [0 as c_char; 1024];
        let result = unsafe {
            (self.library.set_view)(
                self.handle,
                view_projection.as_ptr(),
                projection.as_ptr(),
                eye.as_ptr(),
                forward.as_ptr(),
                error.as_mut_ptr(),
                error.len() as u32,
            )
        };
        if result == 0 {
            Ok(())
        } else {
            Err(format!("muyo: set_view failed: {}", error_text(&error)))
        }
    }

    /// Renders one frame off-screen and fills `rgba_out` (`width * height * 4`
    /// bytes, R,G,B,255 per pixel).
    pub fn render_rgba(&self, rgba_out: &mut [u8]) -> Result<(), String> {
        self.rgba(self.library.render_rgba, rgba_out, "render_rgba")
    }

    /// Reads the last frame's colour back as RGBA8 (`width * height * 4` bytes),
    /// after a presented frame too. A readback, for screenshots and tests.
    pub fn readback_rgba(&self, rgba_out: &mut [u8]) -> Result<(), String> {
        self.rgba(self.library.readback_rgba, rgba_out, "readback_rgba")
    }

    fn rgba(&self, entry: FnRenderRgba, rgba_out: &mut [u8], name: &str) -> Result<(), String> {
        let needed = self.width as usize * self.height as usize * 4;
        if rgba_out.len() < needed {
            return Err(format!("muyo: {name} buffer {} bytes, needs {needed}", rgba_out.len()));
        }
        let mut error = [0 as c_char; 1024];
        let result = unsafe {
            entry(self.handle, rgba_out.as_mut_ptr(), rgba_out.len(), error.as_mut_ptr(), error.len() as u32)
        };
        if result == 0 {
            Ok(())
        } else {
            Err(format!("muyo: {name} failed: {}", error_text(&error)))
        }
    }

    /// Windowed sessions: renders and presents one frame with the fly camera
    /// (W/A/S/D move, Space/C up/down, Shift fast, left mouse drag looks).
    /// Returns `true` while the window stays open, `false` once it closed.
    pub fn present_frame(&self) -> Result<bool, String> {
        let mut error = [0 as c_char; 1024];
        let result = unsafe { (self.library.present_frame)(self.handle, error.as_mut_ptr(), error.len() as u32) };
        match result {
            1 => Ok(true),
            0 => Ok(false),
            _ => Err(format!("muyo: present_frame failed: {}", error_text(&error))),
        }
    }

    /// Counters of the last rendered frame. This reads the GPU cull's counts back
    /// (waiting for the frame), so it is for debug output, not for every frame;
    /// `covered_pixels` holds a value only after a colour readback (`coverage_valid`).
    /// Replaces one exported mesh's vertex positions (`xyz` per vertex, the mesh's vertex count) before the
    /// next frame; every meshlet copy is rewritten and those meshlets' bounds refreshed. ABI version 4.
    pub fn set_mesh_positions(&self, mesh_id: u32, xyz: &[f32]) -> Result<(), String> {
        let mut error = [0 as c_char; 1024];
        let result = unsafe {
            (self.library.set_mesh_positions)(
                self.handle,
                mesh_id,
                xyz.as_ptr(),
                (xyz.len() / 3) as u32,
                error.as_mut_ptr(),
                error.len() as u32,
            )
        };
        if result == 0 {
            Ok(())
        } else {
            Err(error_text(&error))
        }
    }

    pub fn stats(&self) -> FrameStats {
        let mut stats = FrameStats::default();
        let result = unsafe { (self.library.last_frame_stats)(self.handle, &mut stats) };
        if result == 0 {
            stats
        } else {
            FrameStats::default()
        }
    }
}

impl Drop for Session {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe { (self.library.destroy)(self.handle) };
            self.handle = std::ptr::null_mut();
        }
    }
}

/// Finds `rerbr_muyo.dll`: `RERBR_MUYO_DLL` first, then beside the executable,
/// then the CMake build directory (`build/muyo-native-vs2/bin`) under the
/// workspace or the current directory.
pub fn find_library() -> Result<PathBuf, String> {
    if let Some(path) = std::env::var_os("RERBR_MUYO_DLL") {
        let path = PathBuf::from(path);
        if path.is_file() {
            return Ok(path);
        }
        return Err(format!("RERBR_MUYO_DLL={} is not a file", path.display()));
    }
    let name = if cfg!(windows) { "rerbr_muyo.dll" } else { "librerbr_muyo.so" };
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Ok(executable) = std::env::current_exe() {
        if let Some(directory) = executable.parent() {
            candidates.push(directory.join(name));
            // target/release/viewer.exe -> <workspace>/build/muyo-native-vs2/bin/rerbr_muyo.dll
            for levels in [2usize, 3] {
                if let Some(root) = directory.ancestors().nth(levels) {
                    candidates.push(root.join("build").join("muyo-native-vs2").join("bin").join(name));
                }
            }
        }
    }
    if let Ok(current) = std::env::current_dir() {
        candidates.push(current.join("build").join("muyo-native-vs2").join("bin").join(name));
        candidates.push(current.join("muyo").join("native").join("build").join("bin").join(name));
    }
    for candidate in &candidates {
        if candidate.is_file() {
            return Ok(candidate.clone());
        }
    }
    Err(format!(
        "cannot find {name}: build it with `cmake --build build/muyo-native-vs2 --target rerbr_muyo --config Release`, \
         put it beside the executable, or set RERBR_MUYO_DLL. Looked in: {}",
        candidates.iter().map(|candidate| candidate.display().to_string()).collect::<Vec<_>>().join(", ")
    ))
}
