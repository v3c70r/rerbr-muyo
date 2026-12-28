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
- **Visibility resolve with textures.** A compute pass reads the visibility buffer, solves the winning triangle's
  perspective-correct barycentrics from its three clip positions, interpolates vertex colour and uv0, samples the
  draw's texture through a static descriptor-heap image slot plus a shared sampler, and applies the stage's alpha
  test against the texture alpha only (the game's opaque shaders ignore the ground vertices' D3DCOLOR alpha, which
  is 0). Every stage texture gets a full mip chain generated at upload (`vkCmdBlitImage` per level); a compute
  shader has no derivatives, so the resolve derives the LOD analytically from the same barycentric solve one pixel
  to the right and one down, and blends two adjacent levels (trilinear).
- **The stage's light from its weather row.** RBR bakes the stage's light into the vertex colours (a luminance
  of about 0.4 on open ground); the resolve keeps only the bake's *hue* (its colour over its brightest channel, as the
  wgpu renderer's `own_light` does) and computes the light: the weather row's `Ambient + Diffuse * max(n . sun)` on
  the face's normal (turned to the eye), in display space. A draw with a second texture blends it in by its alpha
  and the vertex alpha at `uv1` (`RLDoubleTexture`, as `shade_stage` in `shader.wgsl`): the road's picture with its
  tracks is that second sample. Steep faces (past about 32 degrees, `terrain_steep`) read the ground texture one
  level blurrier (`terrain_even`); the wgpu renderer's triplanar banks and synthetic detail are not ported. A pixel
  no geometry covers shows the sky: a gradient from the weather's haze colour
  at the horizon to its zenith colour overhead, with the sun's glow; stage geometry fades into the same haze colour
  with distance using the weather row's fog range (the game's linear fog). The stage's own sky faces are drawn as
  before and take no fog. The `.rerbrscene` package (version 4) carries these numbers as a 6-row `Atmosphere`
  block: sun direction, fog colour, zenith, section ambient and diffuse light, fog start/end and the use-fog and
  night flags (`rbr_render::atmosphere::Atmosphere`; `atmosphere_rows` in `muyo_package.rs`).

### Real stage: track-10_O

`muyo-export` (a Rust binary in `crates/rbr-render`) loads a real stage through the same code the wgpu renderer
uses (`rbr_render::stage::load` + `load_textures`), splits every exported draw into its own mesh with a flat
position/colour/uv vertex stream, decodes every DDS layout to RGBA8 (`rbr_image`), and writes a self-describing
`.rerbrscene` package with the start camera's view-projection already resolved for Vulkan's clip space (stage space
is y-up; Vulkan's clip y points down, so the exporter applies the flip and also stores the flipped projection so
the backend can recompose any camera as `projection * view`).

track-10_O exports 1194 opaque draws (the sky layer, the near and far LOD lists, and the 104 interactive instances),
47 materials and 42 textures (0 missing), 325k triangles; the native side preprocesses them into 16 145 meshlets.
Rendered on the RTX 3060 with validation enabled: the GPU cull applies the game's per-block LOD gates per meshlet
(near shows below 600 m, far above 550 m, always draws; sky faces exempt — they sit far outside every gate) and
splits the visible mesh tasks into three indirect streams — opaque, sky and the alpha-tested cut-out stream —
consumed by three mesh nodes. The resolve skips the sun term for sky materials (their light is baked into the
vertex colours) and exempts them from the alpha test (the panorama strips' alpha is not an object cutout). At the
start position: 570 opaque + 5634 cut-out + 58 sky mesh tasks draw; the image shows the start gantry, pine trees,
guardrails, the road, spectators, and the trackside signs and banners; a second camera 25 m along the heading
re-renders with changed output and no sparse upload. Both paths exit cleanly.

**Cut-out pass (ported from muyo-renderer #48 / PR #50).** Alpha-tested materials (an alpha reference and a texture,
not sky) no longer take part in the opaque visibility pass: the cull writes them to the third stream, one mesh task
per 64-triangle slice, and a mesh + fragment node (`rerbrOpaqueCutout.*`) rasterises them after the opaque and sky
passes into the same `R32_UINT` targets and `D32` depth. Its fragment stage samples texture 0 at the resolve's LOD
and discards texels at or below the material's alpha reference *before* the depth test writes, then stores the same
meshlet/triangle/instance ids. The pixel keeps the nearest *surviving* fragment, so a cut-out texel shows the opaque
or cut-out geometry behind it instead of the sky. The resolve no longer tests cut-out materials (it would re-test a
trilinearly sampled mip and could write the sky back); an alpha-referenced material without a texture keeps the old
path. The tree line is now full instead of eaten; A/B Muyo mean (160, 158, 161) against wgpu (147, 145, 145),
MAD 44/255 (was 48), 33% within 24/255 (was 31%).

**Characters at the start view (static pose).** `viewer --muyo` now loads the stage's characters the way the wgpu
backend does (`characters::load_with`: the 32 crowd figures of our own GLB models, the retail `.sga` characters, the
same seed/winter options) and skins the visible, near/far-chosen ones for the start camera (`Characters::skin_stage`,
the selection of `Characters::apply` without a renderer) straight into their stage meshes before the package is
built. On track-10_O that adds 19 character meshes (the two marshals beside the start camera; the far figures are out
of view), 27k triangles: 1213 draws, 55 materials, 50 textures, 352,339 triangles, 17435 candidate meshlets. The
left-hand marshal of the wgpu frame is now in the Muyo frame too (A/B mean (159, 158, 159) against wgpu's
(147, 145, 145), MAD 44/255, 33% within 24/255). In the window they animate: each frame steps `Characters`, re-skins
and uploads the chosen meshes through `rerbr_muyo_set_mesh_positions` (ABI version 4: a dynamic mesh keeps its
vertex order in the package; the backend rewrites every meshlet copy of each vertex and refreshes those meshlets'
spheres, one staging write per stream per frame). 50 fps with and without the animation; the marshal's idle
changes thousands of pixels a second while static scenery changes none. The `muyo-export` CLI stays stage-only. The
right-hand pair in both frames is the stage's own cut-out spectator card — the wgpu frame only recolours it with its
relight.

The stage's `(1,6)` interactive objects (`stage.interactive`) are exported too — the Hertz and ARCTIC RALLY boards,
the chevron signs, the start board's lamps and the fence pieces. Each of the 104 instances gets its 4x4 placement
applied to the shared local mesh's vertices and is drawn as an ordinary alpha-tested solid mesh (173 draws, 4 209
triangles, 8 116 vertices; the object lanes' state: texture 0, alpha test, no blend, no second texture). The start
clock's digits are wgpu's dynamic face texture (`start_board`), not geometry: the package carries the placeholder
texels. `stage.placed` (BTB instanced models) is not exported; it is empty on track-10_O. The stage's people are
not in the package yet (see "Known limits").

The sky strips lie behind the forest at this view; the pixels above the treeline are the analytic sky the resolve
now draws for uncovered pixels. (Before the barycentric fix, cut-out texels wrote the old clear colour and the
forest read as black silhouettes; see below.)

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

The look is the game's own 1.02-style lighting (baked vertex light) with an analytic sky and haze, not yet the
wgpu renderer's physically based light, terrain detail, foliage crowns or post-processing; see "Known limits".

## The look: barycentrics, light, sky and the A/B script

Three things changed the picture in this slice, and one bug was found on the way:

- **The pixel's NDC point, and perspective-correct barycentrics.** Two bugs, one symptom: every triangle's
  attributes were taken from the wrong place inside it, so textures tore at every triangle edge — most visibly
  tree-crown cards sampling the atlas's cut-out texels (dropped, showing the background: **the "black trees"**) and
  the road's picture cut and offset at every tile.
  1. *The pixel was mirrored vertically.* The resolve mapped a pixel to NDC with `y = 1 - 2 * (py + 0.5) / height`
     ("NDC +y is the top of the image": D3D's convention, from the first spike). Vulkan's viewport is
     `y_fb = (y_ndc + 1) / 2 * height`, so the point was the pixel's mirror image and the barycentrics came out
     outside [0, 1] (read back: sums of 1.66 and 1.13 on road pixels; after the fix 1.000 on 15 360 sampled pixels,
     worst 0.004). This was the dominant cause of both artefacts.
  2. *The barycentrics were affine.* They were solved from the projected vertices (`clip.xy / clip.w`) and used
     as they were; that is linear in screen space, not in the scene, so across a triangle whose vertices differ in
     depth the attributes bent further. They are now the ones linear in clip space (sum(lambda) = 1,
     sum(lambda_i * clip_i.xy) = point * sum(lambda_i * clip_i.w)).
  How it was found: debug renders (material index, uv, uv1, the barycentrics as colour), a CPU reference that
  re-projects the package's triangles to the same pixels (`build/uv_reference.py` in the build tree), and a
  float32 precision probe of the solve on the stage's own triangles. (An earlier note blamed the affine
  barycentrics alone and "verified" the clip-space solve in float64: that ruled out the algebra, not the mapping.)
- **The game's light.** The placeholder `0.6 + 0.4 * |dot(n, l)|` sun term is gone: stage draws are unlit in RBR
  (the bake is the light), and the wgpu renderer's own light replaces it only through its relight path. The
  resolve is now `vertex colour x texture`, with the sky/clear colour replaced by the analytic sky above.
- **Fog and sky from the weather row.** `muyo_package.rs` writes the stage's atmosphere (see the bullet above); the
  resolve does the linear haze with the row's fog range and draws a sky gradient as the background.

`scripts/muyo-ab.py` renders the same stage, camera and size through both backends and writes a labelled side-by-side
sheet plus the numbers to compare:

```powershell
$env:RBR_DATA = '<install>'
python scripts/muyo-ab.py --out build/muyo-native-vs2/ab                     # start view, 1280x720
python scripts/muyo-ab.py --camera ex,ey,ez,fx,fy,fz --size 640x360 --out build/ab
python scripts/muyo-ab.py --wgpu-args "--no-relight"                         # the wgpu run without our relight
```

It runs `viewer STAGE --screenshot ...` (wgpu) and `viewer STAGE --muyo --screenshot ...` (Muyo), and prints each
image's mean colour, the mean absolute channel difference and the share of pixels that agree within 24/255. On the
track-10_O start view at 1280x720, before this slice's fixes: wgpu mean RGB (147, 145, 145) against Muyo (109, 109,
114), mean absolute channel difference 71/255, 11% of pixels within 24/255. After the pixel-mapping fix, the
weather row's light and the second texture: Muyo (168, 166, 172), difference 47/255, 31% within 24/255 — the same
trees, road with its tracks and banks in both. With the interactive objects exported the signs and banners join both:
Muyo mean (164, 162, 166) against wgpu (147, 145, 145), difference 48/255, 31% within 24/255. With the cut-out
pass: Muyo (160, 158, 161), difference 44/255, 33% within 24/255. What remains is listed under "Known limits".

## C ABI and the viewer (`--backend muyo`)

`muyo/native` builds `rerbr_muyo.dll` (target `rerbr_muyo`) alongside the spike executable. The header
`include/rerbr_muyo.h` is the boundary: versioned (`rerbr_muyo_abi_version`), POD-only, opaque session handle, and
every entry point catches C++ exceptions into the caller's error buffer. The Rust binding is
`crates/rbr-render/src/muyo.rs` (loads the DLL with `libloading` at run time, so a viewer build has no link-time
dependency on it) and `muyo_package.rs` (the `.rerbrscene` exporter, shared by `muyo-export` and the viewer).

The session API: `rerbr_muyo_probe` (capability mask: mesh shader, descriptor heap, untyped pointers, present),
`rerbr_muyo_create` (own Vulkan device; `windowed` adds a Win32 window + swapchain), `rerbr_muyo_load_package`,
`rerbr_muyo_set_view` (column-major view-projection + projection + eye + forward), `rerbr_muyo_render_rgba`
(off-screen RGBA8 readback), `rerbr_muyo_readback_rgba` (the last frame's colour, for screenshots/tests),
`rerbr_muyo_present_frame` (window: pumps messages, fly camera, renders, presents; returns 0 when the window closes)
and `rerbr_muyo_last_frame_stats`. ABI version 2 added `readback_rgba` and replaced the colour-based `lit_pixels`
with `covered_pixels` (pixels the geometry pass covered in the visibility buffer) because the resolve now paints the
sky where no geometry is. ABI version 3 adds `cutout_draw_count` to `RerbrMuyoFrameStats` (the cut-out stream's mesh
tasks; `opaque_draw_count` now counts the opaque stream only). ABI version 4 adds `rerbr_muyo_set_mesh_positions`
(per-frame vertex positions of a dynamic mesh).

**No readback on the presented path.** A session declares one persistent frame graph and executes it per frame
(`FrameRenderer` in `frame_renderer.cpp`): the camera is data the nodes read when they execute, so the graph is
built once and Muyo reuses its compiled pipelines, descriptor slots and transient arenas. `present_frame` only
records, blits the resolved colour into the swapchain (GENERAL -> TRANSFER_SRC -> GENERAL around the blit) and
presents; the colour never comes back to the CPU. `last_frame_stats` reads the GPU cull counts on request (a debug
readback), and `render_rgba`/`readback_rgba` are the only colour readbacks. Measured on the RTX 3060: `--quit-after 5`
presented 303 frames in 5.8 s (about 52 frames/s, FIFO vsync) with validation clean.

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
start frame (`muyo-export` package + `rerbr-muyo-spike --stage`) — checked again with the interactive objects
exported: 6204 opaque + 58 sky mesh tasks, 16145 candidate meshlets, 805506 pixels covered; a `--camera` 25 m along
the heading matches the spike's moved view (with the cut-out pass: 570 opaque + 5634 cut-out + 58 sky, 769712
covered, spike checksum 0x6baf9b0d1e46a98d)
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

- The look is the weather row's light on the bake's hue, with an analytic sky and the row's linear fog. It is not
  the wgpu renderer's modern light yet: no physical sky LUT / relight / sun shadows (the analytic sky is the fog
  colour's lavender-grey where an overcast's is near white, and the frame reads about a tenth brighter), no
  triplanar terrain banks, relief or synthetic detail, no foliage crowns (the stage's own tree cards are drawn), no
  sRGB/HDR tone mapping or post, no normal maps, no blended draws (water, glass).
- The people's look: the characters animate (per-frame positions, ABI v4), but with the weather-row light on
  face normals and no normals stream (wgpu: vertex normals + `own_light`), and a character that comes into view
  only later (a far LOD mesh left out of the package) is not drawn until the package is rebuilt. Upstream:
  dynamic/skinned vertex streams v3c70r/muyo-renderer#49 (its design is ported here). The cut-out layers were the other
  gap (#48): now drawn — the pass is ported here from PR #50. The "trackside billboards" once called a blended draw
  are interactive objects, not blended — they are drawn too.
- Not exported: a BTB stage's `stage.placed` instanced models (`track-10_O` has none).
- The earlier "bright/dark patchwork on the road" was the mirrored pixel mapping (above), not terrain processing;
  that note was wrong.
- The viewer integration is a stage-only slice: the `--backend muyo` path draws the stage from its own Vulkan
  device, not in a wgpu shared swapchain, and does not yet run cars, HUD, weather, particles, shadows or post.
  The wgpu renderer is untouched and remains the default and the shipping backend.
- The procedural dirty-graph test still runs (`--out` without `--stage`) and passes: pivot rotation uploads exactly
  `[200, 210, 220, 230]`, arm rotation `[220, 230]`, and the GPU instance readbacks match the CPU worlds.
- The meshlet builder is a simple greedy serializer. It marks generated meshlets double-sided and does not yet
  compute normal cones or Hi-Z data.
- On this RTX 3060 + Muyo `39b83a9` combination, putting the sparse COPY on Muyo's `QueueType::COPY` transfer queue
  hit a validation error in the graph's descriptor-heap barrier; this slice keeps that shaderless copy node on the
  graphics queue (the graph still orders it before culling). Revisit when Muyo's NVIDIA transfer-queue path is fixed.
- The macOS/Linux viewer window path has no present implementation yet (the C ABI reports no `PRESENT` capability);
  `--screenshot` is off-screen and portable. The wgpu backend remains the shipping one.
