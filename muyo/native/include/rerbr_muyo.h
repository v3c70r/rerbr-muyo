/*
 * ReRBR's Muyo backend: the C ABI the Rust viewer loads (`rerbr_muyo.dll`).
 *
 * The Muyo backend is a separate renderer (GPU-driven mesh-shader visibility
 * buffer) that coexists with the wgpu backend; it owns its own Vulkan device.
 * Everything crossing this boundary is POD: opaque handles, fixed-size arrays
 * and UTF-8 strings. C++ exceptions never leave the library; every entry point
 * catches and reports through `error` (a NUL-terminated message written up to
 * `error_capacity` bytes when that is non-zero). Look up functions with
 * rerbr_muyo_abi_version first: the struct layouts are versioned by this ABI
 * version.
 */
#ifndef RERBR_MUYO_H
#define RERBR_MUYO_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C"
{
#endif

#if defined(_WIN32)
#ifdef RERBR_MUYO_BUILDING_DLL
#define RERBR_MUYO_API __declspec(dllexport)
#else
#define RERBR_MUYO_API
#endif
#else
#define RERBR_MUYO_API
#endif

/* Bump on any ABI change (signature, struct layout, behaviour of an entry). */
#define RERBR_MUYO_ABI_VERSION 4u

/* Capability bits returned by rerbr_muyo_probe. The backend is usable only
 * when all three Vulkan feature bits are present. */
#define RERBR_MUYO_CAP_MESH_SHADER (1u << 0)
#define RERBR_MUYO_CAP_DESCRIPTOR_HEAP (1u << 1)
#define RERBR_MUYO_CAP_UNTYPED_POINTERS (1u << 2)
/* The Win32 window + swapchain present path is compiled in. */
#define RERBR_MUYO_CAP_PRESENT (1u << 3)

#define RERBR_MUYO_OK 0
#define RERBR_MUYO_ERROR (-1)

/* An open session: one Vulkan device, one render graph allocator, one loaded
 * stage package. All calls must come from one thread (Muyo's render thread
 * contract). */
typedef struct RerbrMuyo RerbrMuyo;

typedef struct RerbrMuyoConfig
{
    /* Output size in pixels. The loaded package's size must match. */
    uint32_t width;
    uint32_t height;
    /* UTF-8 directory holding the compiled .spv shaders (nul-terminated). */
    const char* shader_dir;
    /* Non-zero: enable the Vulkan validation layers (slow, development only). */
    uint32_t validation;
    /* Non-zero: create a Win32 window and swapchain for present_frame. */
    uint32_t windowed;
    /* UTF-8 window title (optional, windowed sessions only). */
    const char* window_title;
} RerbrMuyoConfig;

/* The ABI version this library was built for (RERBR_MUYO_ABI_VERSION). */
RERBR_MUYO_API uint32_t rerbr_muyo_abi_version(void);

/* Probes the local Vulkan device for the features the backend needs without
 * keeping a device. Returns a capability mask; 0 when no usable device or
 * extension set exists. */
RERBR_MUYO_API uint32_t rerbr_muyo_probe(void);

/* Creates a session and its own Vulkan device. Returns NULL on failure and
 * writes a UTF-8 message into `error`. */
RERBR_MUYO_API RerbrMuyo* rerbr_muyo_create(const RerbrMuyoConfig* config, char* error, uint32_t error_capacity);

/* Destroys a session (ordered: queue idle, swapchain, window, scene, device). */
RERBR_MUYO_API void rerbr_muyo_destroy(RerbrMuyo* handle);

/* Loads a `.rerbrscene` package (`muyo-export`'s output) into the session.
 * The package's width and height must equal the session's. */
RERBR_MUYO_API int rerbr_muyo_load_package(RerbrMuyo* handle, const char* path, char* error,
                                           uint32_t error_capacity);

/* Sets the camera. `view_projection` is 16 floats, column-major, world -> clip
 * in Vulkan clip space (y flipped, reversed-Z); `projection` is that
 * projection alone, used to recompose the view as the windowed fly camera
 * moves; `eye` and `forward` are stage-space vectors (forward need not be
 * unit length). */
RERBR_MUYO_API int rerbr_muyo_set_view(RerbrMuyo* handle, const float* view_projection, const float* projection,
                                       const float* eye, const float* forward, char* error,
                                       uint32_t error_capacity);

/* Renders one frame off-screen and copies RGBA8 pixels (R,G,B,255; the
 * resolve's 0..1 colour scaled to 0..255) into `out`, which must hold
 * width * height * 4 bytes. */
RERBR_MUYO_API int rerbr_muyo_render_rgba(RerbrMuyo* handle, uint8_t* out, size_t out_capacity, char* error,
                                          uint32_t error_capacity);

/* Windowed sessions: pumps messages, moves the fly camera with W/A/S/D (move),
 * Space/C (up/down), Shift (fast) and the left mouse button (look), renders a
 * frame and presents it. Returns 1 while the window is open, 0 once it has
 * closed (Escape or the close button), -1 on error. */
RERBR_MUYO_API int rerbr_muyo_present_frame(RerbrMuyo* handle, char* error, uint32_t error_capacity);

/* Reads the last frame's colour back as RGBA8 (width * height * 4 bytes), after a
 * render_rgba or a presented frame. A readback: for screenshots and tests. */
RERBR_MUYO_API int rerbr_muyo_readback_rgba(RerbrMuyo* handle, uint8_t* out, size_t out_capacity, char* error,
                                           uint32_t error_capacity);

/* Counters and geometry of the last rendered frame (debugging and tests):
 * what the GPU cull emitted and how many pixels the resolve lit. */
typedef struct RerbrMuyoFrameStats
{
    uint32_t opaque_draw_count;
    uint32_t sky_draw_count;
    /* The cut-out stream's mesh-task count (alpha-tested meshlets; one task per 64-triangle slice). */
    uint32_t cutout_draw_count;
    uint32_t candidate_count;
    /* Pixels the geometry pass covered in the last frame read back (0 when none was). */
    uint32_t covered_pixels;
    /* Non-zero once a colour readback (render_rgba, readback_rgba) filled covered_pixels. */
    uint32_t coverage_valid;
    uint32_t width;
    uint32_t height;
} RerbrMuyoFrameStats;

RERBR_MUYO_API int rerbr_muyo_last_frame_stats(RerbrMuyo* handle, RerbrMuyoFrameStats* stats);

/* Replaces one exported mesh's vertex positions (xyz per vertex, `count` of them: the mesh's vertex
 * count, in the package's order) before the next rendered or presented frame. Every copy its meshlets
 * made of each vertex is rewritten and those meshlets' bounds are refreshed; the topology (meshlet
 * vertex indices, triangles) is fixed. Returns RERBR_MUYO_ERROR when `mesh_id` is not in the package or
 * `count` is wrong. ABI version 4. */
RERBR_MUYO_API int rerbr_muyo_set_mesh_positions(RerbrMuyo* handle, uint32_t mesh_id, const float* xyz,
                                                  uint32_t count, char* error, uint32_t error_capacity);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* RERBR_MUYO_H */
