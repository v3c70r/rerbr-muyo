# ReRBR Muyo backend

Experimental native work for the Muyo rendering backend. It is isolated from the Rust workspace and the shipping
wgpu renderer; nothing here builds unless `muyo/native` is configured explicitly.

The backend links only `muyo_rg` and `muyo_device` from Muyo. It does not link or include `muyo_renderer`'s
`helloVulkan` pipeline, scene importer or resource managers. The first target is opaque-only, fully GPU-driven
geometry:

1. compute culling writes indirect mesh-task commands, counts and parallel draw records on the GPU;
2. one indirect-count draw runs mesh shaders;
3. the mesh shader emits meshlet geometry into two `R32_UINT` visibility targets and a reversed-Z `D32` depth target.

The current executable builds a small synthetic scene (two visible quads and one out-of-frustum quad), runs that
graph offscreen, reads the visibility buffer and depth back for verification, and writes a diagnostic PPM. CPU
readback is debug/test output only, not a shipping frame path.

## Build and run

Requirements: Vulkan SDK (including `slangc`, `glslangValidator` and optionally `spirv-val`), CMake, a working
generator, GLM headers, and a Muyo checkout at `39b83a9` with its submodules (`SPIRV-Reflect`, `RenderDoc`)
initialized. The Muyo and GLM locations default to the sibling `../muyo-renderer` checkout; override them with
`-DRERBR_MUYO_SOURCE_DIR=...` and `-DRERBR_GLM_INCLUDE_DIR=...`.

On Windows, with an existing VMA source tree to avoid FetchContent network access:

```powershell
cmake -S muyo/native -B build/muyo-native -A x64 `
  -DFETCHCONTENT_SOURCE_DIR_VMA=C:/Users/mcvec/Projects/muyo-renderer/build-Release/_deps/vma-src
cmake --build build/muyo-native --config Release --target rerbr-muyo-spike --parallel 1
build/muyo-native/bin/rerbr-muyo-spike.exe --out build/muyo-native/visibility.ppm
```

`-DFETCHCONTENT_SOURCE_DIR_VMA` is optional when CMake can fetch Muyo's pinned VMA revision. The executable returns
non-zero with a named message when the device lacks `VK_EXT_descriptor_heap`, `VK_KHR_shader_untyped_pointers`,
`VK_EXT_mesh_shader`, or the 64v/126t mesh-shader limits.

## Status

First spike verified on Windows with an NVIDIA GeForce RTX 3060 (driver 621.14, Vulkan validation enabled):
GPU culling emitted 2 of 3 synthetic opaque meshlets, the mesh shader filled both R32_UINT visibility targets plus
D32 reversed-Z depth, and the readback matched the CPU expectation. The test scene is synthetic; RBR stage/car
upload, the deterministic meshlet builder, the material resolve and the C ABI bridge are next. The production Muyo
backend must still be placed behind ReRBR's backend-neutral presentation boundary before the viewer can select it.
