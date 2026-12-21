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
  fixed-profile 64v/126t meshlets (greedy in triangle order). It flattens the shared position stream, meshlet vertex
  indices, packed local triangles and bounds, and validates every index. The demo preprocesses 3 meshes: a
  128-triangle backdrop grid becomes 2 meshlets, a cube 1 and a pyramid 1.
- **Graph dirty + sparse uploads.** `SetNodeLocal` dirties a node and walks its child lists to mark the full
  descendant subtree. `FlushDirty` recomputes only those world transforms in parent-before-child order, writes only
  those `MeshletInstance` records to a persistent staging buffer, and supplies ranges for a graph COPY node that
  copies just those slices into the resident instance buffer. No unrelated node data is touched.
- **GPU-driven geometry.** Compute culling writes `VkDrawMeshTasksIndirectCommandEXT` commands, a count and draw
  data; `vkCmdDrawMeshTasksIndirectCountEXT` runs mesh shaders that write two `R32_UINT` visibility IDs and D32
  reversed-Z depth. No CPU per-object draw list reaches the GPU.
- **Diagnostic resolve.** A compute pass reads the visibility buffer, reconstructs the winning triangle and instance,
  and writes an RGBA32F colour image using debug material colours, simple face lighting and a visible background.
  This is a renderability/debug pass, not the final opaque material resolve.

The test scene has 8 nodes and 7 node-meshlet candidates (a backdrop, cube, pyramid, two-level pivot/arm/cube
hierarchy and an off-screen node). Each run renders three frames at 256x256: initial, pivot rotated 22 degrees, then
arm rotated -28 degrees. It asserts the sparse upload sets, GPU world matrices against the CPU scene, the culled node,
and changing colour output.

On Windows with an NVIDIA GeForce RTX 3060 (driver 621.14), Vulkan validation enabled and Muyo `39b83a9`, the run
passes:

- 6 of 7 candidates are drawn (the off-screen node is rejected);
- pivot rotation uploads exactly `[200, 210, 220, 230]` (its whole descendant subtree);
- arm rotation uploads exactly `[220, 230]` (the arm and its child, not its parent or siblings);
- all three GPU instance-buffer readbacks match the scene's CPU world matrices.

## Build and run

Requirements: Vulkan SDK (including `slangc`, `glslangValidator` and optionally `spirv-val`), CMake, a working
generator, GLM headers, and a Muyo checkout at `39b83a9` with its submodules (`SPIRV-Reflect`, `RenderDoc`)
initialized. The Muyo and GLM locations default to the sibling `../muyo-renderer` checkout; override them with
`-DRERBR_MUYO_SOURCE_DIR=...` and `-DRERBR_GLM_INCLUDE_DIR=...`.

On Windows:

```powershell
cmake -S muyo/native -B build/muyo-native -A x64 `
  -DFETCHCONTENT_SOURCE_DIR_VMA=C:/Users/mcvec/Projects/muyo-renderer/build-Release/_deps/vma-src
cmake --build build/muyo-native --config Release --target rerbr-muyo-spike --parallel 1
build/muyo-native/bin/rerbr-muyo-spike.exe --out build/muyo-native/render.ppm
```

`-DFETCHCONTENT_SOURCE_DIR_VMA` is optional when CMake can fetch Muyo's pinned VMA revision. The executable writes
`<stem>-frame0.ppm`, `<stem>-frame1.ppm` and `<stem>-frame2.ppm` beside the requested output. It returns non-zero with
a named message when the device lacks `VK_EXT_descriptor_heap`, `VK_KHR_shader_untyped_pointers`,
`VK_EXT_mesh_shader`, or the 64v/126t mesh-shader limits.

## Known limits of this slice

- Mesh inputs are still the procedural test scene; the Rust RBR stage/car adapter and C ABI bridge are next.
- The meshlet builder is a simple greedy serializer. It marks generated meshlets double-sided and does not yet
  compute normal cones or Hi-Z data.
- The debug resolve uses per-material colours and face lighting; it does not read real textures/lighting yet.
- On this RTX 3060 + Muyo `39b83a9` combination, putting the sparse COPY on Muyo's `QueueType::COPY` transfer queue
  hit a validation error in the graph's descriptor-heap barrier; this slice keeps that shaderless copy node on the
  graphics queue (the graph still orders it before culling). Revisit when Muyo's NVIDIA transfer-queue path is fixed.
- The production Muyo backend must still sit behind ReRBR's backend-neutral presentation boundary before `viewer` can
  select it; the wgpu backend remains the shipping one.
