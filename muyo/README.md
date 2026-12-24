# ReRBR Muyo backend

Experimental native work for the Muyo rendering backend. It is isolated from the Rust workspace and the shipping
wgpu renderer; nothing here builds unless `muyo/native` is configured explicitly.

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
  draw's texture through a static descriptor-heap image slot plus a shared sampler
  (`SampleLevel`, mip 0), applies the stage's alpha test against the texture alpha only (the game's opaque shaders
  ignore the ground vertices' D3DCOLOR alpha, which is 0), and lights by a simple sun term along the face normal.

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

The visual look is not final: textures sample without mip chains or sRGB handling, the lighting is a placeholder
sun term, the sky is the clear colour, and blended draws are skipped. Those are the next slices.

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
cmake --build build/muyo-native --config Release --target rerbr-muyo-spike --parallel 1
build/muyo-native/bin/rerbr-muyo-spike.exe --stage stage.rerbrscene --out build/stage.ppm
build/muyo-native/bin/rerbr-muyo-spike.exe --out build/render.ppm   # the procedural three-frame test
```

`-DFETCHCONTENT_SOURCE_DIR_VMA` is optional when CMake can fetch Muyo's pinned VMA revision. The stage run writes
`<stem>-frame0.ppm` (the start view) and `<stem>-frame1.ppm` (25 m along the heading); the procedural run writes
three frames. Both return non-zero with a named message when the device lacks `VK_EXT_descriptor_heap`,
`VK_KHR_shader_untyped_pointers`, `VK_EXT_mesh_shader`, or the 64v/126t mesh-shader limits.

## Known limits of this slice

- The visual look is a first pass: textures sample at mip 0 without sRGB handling, the lighting is a placeholder
  sun term, the sky is the clear colour, blended draws and the sky layer are skipped, and spectators/trees come
  through their alpha test but without the game's material model.
- The procedural dirty-graph test still runs (`--out` without `--stage`) and passes: pivot rotation uploads exactly
  `[200, 210, 220, 230]`, arm rotation `[220, 230]`, and the GPU instance readbacks match the CPU worlds.
- The meshlet builder is a simple greedy serializer. It marks generated meshlets double-sided and does not yet
  compute normal cones or Hi-Z data.
- On this RTX 3060 + Muyo `39b83a9` combination, putting the sparse COPY on Muyo's `QueueType::COPY` transfer queue
  hit a validation error in the graph's descriptor-heap barrier; this slice keeps that shaderless copy node on the
  graphics queue (the graph still orders it before culling). Revisit when Muyo's NVIDIA transfer-queue path is fixed.
- The production Muyo backend must still sit behind ReRBR's backend-neutral presentation boundary before `viewer` can
  select it; the wgpu backend remains the shipping one.
