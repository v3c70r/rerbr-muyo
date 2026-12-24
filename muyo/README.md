# ReRBR Muyo backend

Experimental native work for the Muyo rendering backend. It is isolated from the Rust workspace's wgpu renderer;
the Rust viewer reaches it through a C ABI shared library (`rerbr_muyo.dll`, `--backend muyo`) that is built
separately and loaded at run time. The wgpu backend stays the default and shipping renderer.

The backend links only `muyo_rg` and `muyo_device` from Muyo. It does not link or include `muyo_renderer`'s
`helloVulkan` pipeline, scene importer or resource managers.

## Current slice

The first renderable, GPU-driven opaque scene is implemented in `muyo/native`:

- **Scene representation.** `RenderScene` owns stable id maps for meshes and nodes, a parent/child node graph, the
  preprocessed mesh streams and persistent GPU buffers for positions, meshlet streams, meshlet records, node
  instances and candidates. The buffers stay GPU-resident across frames; a per-frame graph only reuses them.
- **All meshes preprocessed up front.** `PreprocessMeshes` deterministically splits every input mesh into
  fixed-profile 64v/126t meshlets (greedy in triangle order), flattening the shared position, colour and uv streams
  (attributes are appended in each meshlet's own vertex order, so the shader reads them straight through
  `range.x + i`). Every input index is validated and every input triangle lands in exactly one meshlet.
- **Graph dirty + sparse uploads.** `SetNodeLocal` dirties a node and walks its child lists to mark the full
  descendant subtree. `FlushDirty` recomputes only those world transforms in parent-before-child order, writes only
  those `MeshletInstance` records to a persistent staging buffer, and supplies ranges for a graph copy node that
  copies just those slices into the resident instance buffer. No unrelated node data is touched.
- **GPU-driven geometry.** Compute culling writes `VkDrawMeshTasksIndirectCommandEXT` commands, a count and draw
  data; `vkCmdDrawMeshTasksIndirectCountEXT` runs mesh shaders that write two `R32_UINT` visibility IDs and D32
  reversed-Z depth. No CPU per-object draw list reaches the GPU.
- **Visibility resolve with textures.** A compute pass reads the visibility buffer, reconstructs the winning
  triangle's barycentrics by re-projecting its three vertices, interpolates vertex colour and uv0, samples the
  draw's texture through a static descriptor-heap image slot plus a shared sampler, applies the stage's alpha test
  against the texture alpha only (the game's opaque shaders ignore the ground vertices' D3DCOLOR alpha, which is
  0), and lights by a simple sun term along the face normal. Every stage texture gets a full mip chain generated at
  upload (`vkCmdBlitImage` per level); a compute shader has no derivatives, so the resolve derives the LOD from the
  screen-space triangle analytically (solve the 2x2 edge system between NDC positions and corner UVs, scale to
  texels per pixel) and blends two adjacent levels (trilinear).

### Real stage: track-10_O

`muyo-export` (a Rust binary in `crates/rbr-render`) loads a real stage through the same code the wgpu renderer
uses (`rbr_render::stage::load` + `load_textures`), splits every exported draw into its own mesh with a flat
position/colour/uv vertex stream, decodes every DDS layout to RGBA8 (`rbr_image`), and writes a self-describing
`.rerbrscene` package with the start camera's view-projection already resolved for Vulkan's clip space (stage space
is y-up; Vulkan's clip y points down, so the exporter applies the flip and also stores the flipped projection so
the backend can recompose any camera as `projection * view`).

track-10_O exports 1021 opaque draws (everything: sky layer, near and far LOD lists), 29 materials and 24 textures
(0 missing), 321k triangles; the native side preprocesses them into 15 831 meshlets. Rendered on the RTX 3060 with
validation enabled: the GPU cull applies the game's per-block LOD gates per meshlet (near shows below 600 m, far
above 550 m, always draws; sky faces exempt — they sit far outside every gate) and splits the visible mesh tasks
into two indirect streams, opaque and sky, consumed by two mesh nodes. The resolve skips the sun term for sky
materials (their light is baked into the vertex colours) and exempts them from the alpha test (the panorama
strips' alpha is not an object cutout). At the start position: 5985 opaque + 58 sky mesh tasks draw; the image
shows the start gantry, pine trees, guardrails, the road and spectators; a second camera 25 m along the heading
re-renders with changed output and no sparse upload. Both paths exit cleanly.

The sky strips are fully occluded by the forest in this view (correct depth behaviour); the wgpu renderer's
procedurally based sky fills the region above the treeline and is the next visual slice for the Muyo backend.

**Nsight Graphics validation (2026.4.0).** `--present` renders the frames into a window (Win32 surface +
swapchain, colour blit to the acquired image, FIFO), which gives Nsight the frame boundary the offscreen mode
lacks. `ngfx-capture --capture-frame 2 -n 1` catches the second full render (frame 1 is pipeline warm-up; the
app's fail-fast validation layer must be off under capture with `--no-validation`, or Nsight's injected acquire
handling trips it). The 50 MB capture imports into `ngfx-mcp` (workflow HTTP profile) and was inspected with a
minimal Node MCP client (`build/ngfx/mcp-inspect.mjs` in the build tree): frame 2 contains exactly the intended
submissions — two `vkCmdDispatch` (meshlet cull, visibility resolve), one draw (the indirect mesh-task draw), the
present blit — plus all named GPU-resident scene buffers and 25 images, and imports/replays cleanly. Two captured
findings fixed: the PPM writer applied a linear→sRGB encode onto already gamma-space samples (double-brightened
every surface; the resolve samples textures as UNORM like the game's D3D9 output, so the writer now stores the
values unchanged), and the present path needed its acquire semaphore waited in the touching submit plus a queue
drain before swapchain destruction. Remaining visual gaps (mip filtering, real material/lighting model, sky,
blended draws) are the next slices, not capture artefacts.

Two cross-language bugs this surfaced, both worth remembering for the bridge:

- **`glm::vecN(reader.F32(), ...)` reverses a sequential read** under MSVC (arguments evaluate right to left), so
  the reader of the package swapped every vertex's x/z and the eye/forward's x/z. Read scalars into locals first.
- **Alpha test reads the texture alpha only.** RBR's opaque ground vertices carry D3DCOLOR alpha 0; multiplying
  the vertex colour into the tested alpha discarded every opaque pixel.

The visual look is not final: the lighting is a placeholder sun term, the sky is the clear colour (the stage's
sky strips are occluded by the forest at this view), and blended draws are skipped.

## C ABI and the viewer (`--backend muyo`)

`muyo/native` builds `rerbr_muyo.dll` (target `rerbr_muyo`) alongside the spike executable. The header
`include/rerbr_muyo.h` is the boundary: versioned (`rerbr_muyo_abi_version`), POD-only, opaque session handle, and
every entry point catches C++ exceptions into the caller's error buffer. The Rust binding is
`crates/rbr-render/src/muyo.rs` (loads the DLL with `libloading` at run time, so a viewer build has no link-time
dependency on it) and `muyo_package.rs` (the `.rerbrscene` exporter, shared by `muyo-export` and the viewer).

The session API: `rerbr_muyo_probe` (capability mask: mesh shader, descriptor heap, untyped pointers, present),
`rerbr_muyo_create` (own Vulkan device; `windowed` adds a Win32 window + swapchain), `rerbr_muyo_load_package`,
`rerbr_muyo_set_view` (column-major view-projection + projection + eye + forward), `rerbr_muyo_render_rgba`
(off-screen RGBA8 readback), `rerbr_muyo_present_frame` (window: pumps messages, fly camera, renders, presents;
returns 0 when the window closes) and `rerbr_muyo_last_frame_stats`.

The viewer selects it for a session:

```powershell
$env:RBR_DATA = '<install>'
target/release/viewer track-10_O --backend muyo --screenshot build/muyo.png     # off-screen PNG
target/release/viewer track-10_O --muyo --size 1280x720 --camera ex,ey,ez,fx,fy,fz --screenshot out.png
target/release/viewer track-10_O --muyo --quit-after 10                           # Muyo window, fly camera
```

`--screenshot` renders one frame off-screen through the C ABI and writes a PNG; without it the Muyo window opens
with a fly camera (W/A/S/D move, Space/C up/down, Shift fast, left mouse drag looks, Escape or the close button
ends it; `--quit-after S` closes it after S seconds). `--camera`, `--size` and `--fov` apply as for wgpu
screenshots. This slice is stage-only: `--car`, `--live`, `--drive`, `--replay`, `--video` and `--flyby` are
refused. The viewer builds the package in-process (a temporary `.rerbrscene`, removed after the native library
loads it) and looks for the DLL via `RERBR_MUYO_DLL`, beside the executable, or `build/muyo-native-vs2/bin`.
`RERBR_MUYO_VALIDATION=1` turns the Vulkan validation layers on; `RERBR_MUYO_PACKAGE_DIR` sets where the temporary
package goes.

Evidence on the RTX 3060 (driver 621.14): the viewer's `--muyo --screenshot` PNG is pixel-identical to the spike's
start frame (`muyo-export` package + `rerbr-muyo-spike --stage`), the stats read 5985 opaque + 58 sky mesh tasks,
15831 candidate meshlets, 608130 pixels lit; a `--camera` 25 m along the heading matches the spike's moved view
(a few thousand pixels differ at the tolerance boundary from the free-fly camera's yaw/pitch round trip);
`--size 640x360` works; the window path presented for 3.4 s and closed by `--quit-after 3` with exit 0; the default
(`--backend wgpu`) screenshot is unchanged and still exits 0.

## Build and run

Requirements: Vulkan SDK (including `slangc`, `glslangValidator` and optionally `spirv-val`), CMake, a working
generator, GLM headers, and a Muyo checkout at `39b83a9` with its submodules (`SPIRV-Reflect`, `RenderDoc`)
initialized. The Muyo and GLM locations default to the sibling `../muyo-renderer` checkout; override them with
`-DRERBR_MUYO_SOURCE_DIR=...` and `-DRERBR_GLM_INCLUDE_DIR=...`.

Build the exporter first (needs `RBR_DATA` at export time only):

```sh
cargo build --release -p rbr-render --bin muyo-export
RBR_DATA=<install> target/release/muyo-export track-10_O --out stage.rerbrscene --width 1280 --height 720
```

On Windows:

```powershell
cmake -S muyo/native -B build/muyo-native -A x64 `
  -DFETCHCONTENT_SOURCE_DIR_VMA=C:/Users/mcvec/Projects/muyo-renderer/build-Release/_deps/vma-src
cmake --build build/muyo-native --config Release --target rerbr-muyo-spike rerbr_muyo --parallel 1
build/muyo-native/bin/rerbr-muyo-spike.exe --stage stage.rerbrscene --out build/stage.ppm
build/muyo-native/bin/rerbr-muyo-spike.exe --out build/render.ppm   # the procedural three-frame test
```

`rerbr_muyo` is the viewer's shared library (same `bin/` directory, with the compiled `shaders/` beside it). The
viewer then runs against it with `--backend muyo` (see above); `RERBR_MUYO_DLL` overrides the library path.

`-DFETCHCONTENT_SOURCE_DIR_VMA` is optional when CMake can fetch Muyo's pinned VMA revision. The stage run writes
`<stem>-frame0.ppm` (the start view) and `<stem>-frame1.ppm` (25 m along the heading); the procedural run writes
three frames. Both return non-zero with a named message when the device lacks `VK_EXT_descriptor_heap`,
`VK_KHR_shader_untyped_pointers`, `VK_EXT_mesh_shader`, or the 64v/126t mesh-shader limits.

## Known limits of this slice

- The visual look is a first pass: the lighting is a placeholder sun term (vertex colour x texture, alpha test,
  no normal maps or material properties), the sky is the clear colour, blended draws (water, glass) are skipped,
  and spectators/trees come through their alpha test but without the game's material model.
- The viewer integration is a stage-only slice: the `--backend muyo` path draws the stage from its own Vulkan
  device, not in a wgpu shared swapchain, and does not yet run cars, HUD, weather, particles, shadows or post.
  The wgpu renderer is untouched and remains the default and the shipping backend.
- The procedural dirty-graph test still runs (`--out` without `--stage`) and passes: pivot rotation uploads exactly
  `[200, 210, 220, 230]`, arm rotation `[220, 230]`, and the GPU instance readbacks match the CPU worlds.
- The meshlet builder is a simple greedy serializer. It marks generated meshlets double-sided and does not yet
  compute normal cones or Hi-Z data.
- The present path still reads the resolved colour back on the CPU every frame (the shared `RenderFrame` does the
  readback for the spike's tests); the shipping path will present without a readback.
- On this RTX 3060 + Muyo `39b83a9` combination, putting the sparse COPY on Muyo's `QueueType::COPY` transfer queue
  hit a validation error in the graph's descriptor-heap barrier; this slice keeps that shaderless copy node on the
  graphics queue (the graph still orders it before culling). Revisit when Muyo's NVIDIA transfer-queue path is fixed.
- The macOS/Linux viewer window path has no present implementation yet (the C ABI reports no `PRESENT` capability);
  `--screenshot` is off-screen and portable. The wgpu backend remains the shipping one.
