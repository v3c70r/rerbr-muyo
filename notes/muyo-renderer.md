# Muyo backend and GPU-driven renderer: plan

Goal (user, 2026-12-21; refined the same day): keep the wgpu and Muyo rendering backends coexisting. The Muyo backend
may use only Muyo's render graph and render device (`muyo_rg` and `muyo_device`) and rebuild ReRBR's rendering
pipeline from scratch rather than adopt Muyo's example pipeline. The first implementation order is opaque only, and
that first opaque path must be a fully GPU-driven geometry pass using mesh shaders and a visibility buffer.
Presentation still reads physics and gameplay state only; renderer work changes no physics, gameplay, timings or
replays.

## State (2026-12-21)

- `muyo/native` has the first offscreen implementation, wired only to `muyo_rg` and `muyo_device`: a synthetic
  opaque scene is uploaded through the graph allocator, compute culling writes GPU indirect mesh-task commands and a
  count, a mesh shader writes two R32_UINT visibility targets plus D32 reversed-Z depth, and the host reads them back
  only as a test/debug check.
- Verified on Windows with an NVIDIA GeForce RTX 3060 (driver 621.14), Vulkan validation enabled and `muyo` source
  `39b83a9`: the 3-candidate scene emits candidates 0 and 1, the centre pixel is meshlet 1 with triangle 0, and depth
  `0.102564` equals the CPU reversed-Z projection. This is one-device evidence, not a support-matrix row.
- The next slice is in `muyo/native`: `RenderScene` preprocesses all meshes into 64v/126t meshlets up front, stores a
  stable mesh/node map and node graph, and keeps the meshlet streams, candidates and instance records in persistent
  GPU buffers. `SetNodeLocal` dirties a subtree through child links; `FlushDirty` recomputes only those worlds and a
  graph copy node updates only their instance records from staging. A compute resolve reads the visibility IDs and
  writes a diagnostic colour image. On the RTX 3060 the 3-mesh/8-node/7-candidate test draws 6 candidates across
  three frames, uploads `[200,210,220,230]` after a pivot change and `[220,230]` after an arm change, and its GPU
  instance readback matches all CPU worlds; validation stays clean.
- **Real stage rendered (same day).** `muyo-export` (`crates/rbr-render`) loads a stage through
  `rbr_render::stage` (the wgpu renderer's own load path), splits each draw into a flat position/colour/uv mesh,
  decodes all DDS layouts to RGBA8 (`rbr_image`) and writes a versioned `.rerbrscene` package with the start
  camera's Vulkan-clip view-projection (y-flip applied) plus the flipped projection for recomposing other cameras.
  track-10_O: 1021 draws (sky layer + near/far LOD lists), 29 materials, 24 textures, 321k triangles -> 15 831
  meshlets. The GPU cull applies the game's per-block LOD gates per meshlet (near <600 m, far >550 m, always; sky
  exempt) and splits visible mesh tasks into two indirect streams (opaque + sky) consumed by two mesh nodes; the
  resolve exempts sky materials from the sun term and the alpha test. On the RTX 3060 the start view draws 5985
  opaque + 58 sky mesh tasks, lights 599 905 of 921 600 pixels, and the image shows the start gantry, pines,
  guardrails, road and spectators; a camera 25 m along the heading re-renders with changed output and no sparse
  upload. Both test paths exit cleanly with validation on.
- Findings: `glm::vecN(reader.F32(), ...)` reverses a sequential read under MSVC (right-to-left argument
  evaluation) — the package reader swapped every vertex's x/z and the eye/forward's x/z until scalars were read
  into locals; and the stage's alpha test must read the texture alpha only (opaque ground vertices carry
  D3DCOLOR alpha 0, which the game's opaque shaders ignore) — multiplying the vertex alpha in discarded every
  opaque pixel. Also: Muyo `39b83a9`'s `QueueType::COPY` segment triggers a descriptor-heap read-barrier
  validation error on the NVIDIA transfer queue, so the shaderless sparse copy node runs on the graphics queue.
  And: the stage's Layer::Sky geometry (backdrop strips) carries LOD-list values that place it outside every
  gate — the exporter pins sky draws to LOD-always, and the sky must be exempt from the alpha test (its
  panorama alpha is not an object cutout).
- The sky strips are fully occluded by the forest at the start position (correct depth behaviour); the region
  above the treeline is where the wgpu renderer's procedural sky would draw. That procedural sky, the C ABI
  bridge, mip filtering/sRGB, the real material model, Hi-Z/cone culling, backend selection in the viewer and
  wgpu A/B parity are the next slices. The wgpu backend remains the shipping one.

## Starting point

Verified against `C:/Users/mcvec/Projects/muyo-renderer` at `8ca0186` and Muyo `39b83a9` on 2026-12-21:

- **Use Muyo as libraries, not as ReRBR's renderer.** `muyo_renderer`'s `helloVulkan` pipeline, GLFW host, scene
  importer and resource managers are out of scope for the Muyo backend. Its fixed GBuffer -> lighting -> UI -> final
  example does not meet this design. Build only on `muyo_rg`'s render graph and `muyo_device`'s Vulkan device/queues;
  ReRBR owns the backend, passes, shaders, scene representation and frame graph.
- **The required building blocks exist.** Muyo's graph/device support mesh-shader pipeline stages, indirect mesh-task
  draws, reversed-Z depth, descriptor heap and GPU culling. The headless `MeshletScene` +
  `MeshletVisibilityPass` slice (`src/RenderResources/`, covered by `[MeshletVisibility]` tests) is the reference:
  compute culling writes `VkDrawMeshTasksIndirectCommandEXT` commands/counts, a mesh + fragment node consumes them
  through `vkCmdDrawMeshTasksIndirectCountEXT`, and writes two R32_UINT ID targets plus a D32 reversed-Z depth target.
  It is fixed-LOD, 64v/126t, and headless; it has no app wiring, Hi-Z, debug/material resolve or alpha bucket, and its
  instance/triangle packing is not yet a ReRBR contract. Copy its proven shape, not its data limits.
- **Hardware floor.** Muyo's graph is descriptor-heap-only: Vulkan 1.4, `VK_EXT_descriptor_heap`,
  `VK_KHR_shader_untyped_pointers`; this path adds `VK_EXT_mesh_shader` with `meshShader`. The recorded acceptance
  matrix is Linux/RADV RDNA2-RDNA4; Windows is untested and macOS has no Muyo/MoltenVK path. The backend must query
  these features and be unavailable without them; wgpu remains the backend for those platforms and GPUs.
- **Dependency gates.** Pin Muyo and every submodule cleanly: the local Muyo checkouts currently disagree and are
  dirty. Neither Muyo repository has a root `LICENSE`; confirm GPL-3.0-or-later compatibility for the libraries and
  their transitive dependencies before distribution. The Vulkan SDK supplies shader compilation.
- **ReRBR boundary.** `rbr-formats`/`rbr-image` decoding and presentation data (stage, car, camera, HUD model,
  particle simulation, weather) stay in Rust. Today `bin/viewer` drives a concrete wgpu `Renderer` with encoders and
  targets directly, and `renderer`, `particles`, `glass`, `volumetrics`, `dials` and `grass` contain wgpu code. Split
  the backend-neutral data from those backends before adding the Muyo one.

## Architecture

1. **Two backends, one CPU contract.** Extract GPU-independent presentation data from `rbr-render`: stable
   mesh/material/texture/node ids, CPU upload packets, camera/view data, per-frame transforms/lights/weather,
   transient effect and UI draw data. Both a wgpu adapter and a Muyo adapter consume it. Keep the wgpu backend
   supported and visually unchanged, as the reference and fallback; the backends coexist in source, builds, CI and
   packaging. They never share a device, surface, swapchain or textures. Selecting one selects it for the session;
   it is not two renderers drawing one frame.
2. **Muyo backend boundary.** A thin C ABI bridge (versioned init/capabilities/upload/update/render/readback/resize/
   shutdown, POD structs and opaque handles) is compiled with the Muyo libraries as a DLL/shared library. Do not pass
   STL, GLM, ImGui or Rust types across it; catch C++ exceptions at every entry point. Muyo's current contract keeps
   graph build/execute and descriptor state on one render thread: the device, render graph, resources and upload
   consumption belong to that thread; Rust loading threads decode and queue upload packets. Muyo must own its Vulkan
   device and surface; it cannot share wgpu's.
3. **Rust owns RBR data and meshlet preparation.** Decode RBR formats in Rust, then produce a deterministic,
   versioned meshlet representation for the Muyo backend: meshlets with vertex/triangle ranges, bounds, normal cones,
   material id and opaque/alpha/double-sided flags; compressed meshlet streams plus the ordinary vertex/index streams
   needed by later material fetch/ray tracing. Start with fixed-LOD 64v/126t; every input triangle belongs to
   exactly one meshlet. Partition at material boundaries. Cache the result by source hash and rebuild asynchronously
   for changed content; never put this decoder in Muyo's scene importer.
4. **Muyo's opaque pipeline is built from scratch.** No expanded G-buffer and no CPU draw list. The visibility buffer
   stores ids only; a later compute resolve decodes them and reads material data. All geometry for the Muyo backend is
   submitted by GPU-produced indirect commands; wgpu's passes and WGSL shaders remain inside the wgpu backend and are
   not shared or translated one-for-one.

### Target frame (Muyo, opaque first)

```
upload opaque meshes/materials + instance records
  -> GPU instance cull + meshlet cull (compute)
       frustum, meshlet bounds/cones; later previous-depth Hi-Z and two-phase history
       append mesh-task commands + draw data + GPU count
  -> vkCmdDrawMeshTasksIndirectCountEXT
       mesh shader per meshlet, no task shader in the first cut
       emits vertices/primitives from meshlet buffers
       visibility ids (two R32_UINT) + reversed-Z D32 depth, clear 0, GREATER
  -> compute visibility resolve
       nearest/storage fetch of ids; reconstruct triangle and material; write surface/HDR result
  -> diagnostic or opaque material lighting -> output
```

For the first cut, use two R32_UINT targets to stay within the proven slice's limits and leave the final ID bit
allocation as an ADR when ReRBR's instance/triangle counts need more bits. The mesh/fragment geometry pass writes no
lighting or material textures. Do not put the old expanded G-buffer layout back into the mesh shader. Hi-Z is added
after the frustum/cone indirect path is correct, before the geometry milestone is complete.

**Fully GPU-driven acceptance:** the CPU uploads scene/instance data and records a fixed number of passes; it emits no
per-object or per-meshlet draw command. Cull counts, indirect commands and draw data stay in GPU buffers and are
consumed on the GPU by the indirect-count mesh draw. GPU-to-CPU readback is forbidden in the shipping frame path and
exists only for explicit debug/test counters. A test-only classic vertex-input path may be built to compare geometry
against the same visibility output, but it is never a product fallback.

**Coexistence:** until Muyo passes its opaque gate it stays an offscreen, behind-a-feature backend; the current wgpu
viewer keeps playing the game. Once live, Muyo is selectable on hardware that reports all required features, and wgpu
remains the supported backend everywhere else and remains selectable rather than being retired.

## Phases and gates

| | Work | Gate |
| --- | --- | --- |
| 0 | Pin Muyo/submodules; licence check; build a minimal host against only `muyo_rg` + `muyo_device` (not `muyo_renderer`'s app pipeline); probe required extensions/device limits on the target OS/GPUs; capture current wgpu reference shots | Clean reproducible build and a written capability matrix; Muyo backend returns unavailable, not a crash, where the tier is missing |
| 1 | Backend-neutral presentation data + wgpu adapter + backend selection scaffolding; wgpu path remains the current user path | Existing renderer captures, screenshot paths, HUD, launcher and performance unchanged; no physics/standalone change |
| 2 | Muyo offscreen backend skeleton: C ABI library, render graph/device, upload RBR opaque meshes/materials/instances; deterministic meshlet builder | One real RBR stage's opaque geometry uploads; packages validate/deterministically rebuild; resource create/destroy leak-free |
| 3 | GPU-driven opaque geometry: compute cull -> GPU task commands/count -> mesh shader -> visibility buffer + reversed-Z depth; diagnostic compute resolve; cheap CPU raster/ID reference tests | All opaque geometry is visible from GPU-generated commands; ID/depth and coverage agree with CPU/cull-off references; clean validation/sync; no CPU per-object draw and no shipping readback |
| 4 | Opaque parity slice: opaque material resolve, BC textures, vertex colour/tangents/custom material inputs, basic lighting; Hi-Z/two-phase occlusion after the indirect path is correct; compare same cameras with wgpu | Reviewed A/B opaque captures; complete stage/car opaque geometry; GPU timings/culling counters and CPU submission counts reported; Muyo still feature-flagged |
| 5 | Live Muyo window/input/surface and UI path, then non-opaque feature slices one by one: alpha-mask bucket (not an occluder) -> transparent -> skinned/animated cars -> sky/shadows/HDR/post -> terrain/weather/vegetation -> particles/glass/mirrors -> HUD/menus/multiple views | Each slice has a reviewed capture, clean validation, wgpu still selectable, and no input-latency or physics regression; enable Muyo by default only on validated devices |

The order is deliberate: no sky/shadow/particle/UI work is needed to prove the first GPU-driven opaque visibility
path. Alpha-masked foliage and transparent materials are not allowed into the opaque visibility buffer as solid
geometry; they come after the opaque gate in their own buckets.

## Checks

- Physics/gameplay invariance: rendering work touches no physics step, `rbr-standalone` or gameplay logic; the normal
  gate proves it where a shared hook changes.
- Geometry invariants: every source triangle appears once in a meshlet; bounds/cones contain their meshlets; packages
  are deterministic and reject bad version/profile/ranges; culling is conservative for affine, mirrored and sheared
  instances. GPU cull/ID/depth results agree with CPU references, and moving-camera sequences lose no geometry.
- GPU-driven invariants: render-graph trace/validation shows only GPU-generated mesh-task commands and count; CPU
  draw/diagnostic counts do not scale with scene objects or meshlets; no readback in normal frames. Same-camera A/B
  against wgpu and the cull-off ID reference.
- Visual/performance: `viewer --screenshot` and `scripts/render-shots.py` reference captures per slice; named GPU,
  driver, resolution and commit for timings; compare wgpu and Muyo geometry/resolve cost, culling ratios and input
  latency (`scripts/bench.py`, `RBR_LATENCY`, `--profile`). Muyo is not made default on a device until its gates pass
  there.
- Reliability: window resize/alt-tab, pause/restart/close, screenshot/video output, device teardown without a crash;
  backend selection falls back to wgpu when capabilities are missing. Record each phase's commit and decision here.
