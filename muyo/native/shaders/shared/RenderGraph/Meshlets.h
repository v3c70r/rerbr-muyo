#pragma once
// Opaque meshlet records shared by the native backend and its shaders. This is
// ReRBR's own copy: the backend links only muyo_rg and muyo_device, not the
// muyo_renderer resource classes.

#include "../Types.h"

static const GPU_UINT RERBR_MESHLET_MAX_VERTICES = 64;
static const GPU_UINT RERBR_MESHLET_MAX_TRIANGLES = 126;
static const GPU_UINT RERBR_MESHLET_WORKGROUP_SIZE = 32;

/// Alpha-tested (cut-out) meshlets are rasterised by a second pipeline whose fragment stage samples the
/// texture and discards below the material's alpha reference, before the depth test writes. That stage
/// emits unshared vertices (three per triangle) so every fragment carries its triangle and material id
/// (`PerPrimitiveEXT` is not emitted by the toolchain, slang #7019): one workgroup holds one slice of a
/// meshlet and one thread is one triangle.
static const GPU_UINT RERBR_CUTOUT_MAX_TRIANGLES = 64;
static const GPU_UINT RERBR_CUTOUT_MAX_VERTICES = 3 * RERBR_CUTOUT_MAX_TRIANGLES;

static const GPU_UINT RERBR_MESHLET_FLAG_DOUBLE_SIDED = 1u << 0;
static const GPU_UINT RERBR_MESHLET_FLAG_ALPHA_MASK = 1u << 1;
static const GPU_UINT RERBR_MESHLET_FLAG_ALPHA_BLEND = 1u << 2;

static const GPU_UINT RERBR_VISIBILITY_BACKGROUND = 0xFFFFFFFFu;
static const GPU_UINT RERBR_TRIANGLE_ID_SHIFT = 24;
static const GPU_UINT RERBR_INSTANCE_ID_BITS = 24;
static const GPU_UINT RERBR_INSTANCE_ID_MASK = 0x00FFFFFFu;

struct MeshletGpuRecord
{
    // x = first vertex in the shared attribute streams, y = packed triangle offset, z = vertex count, w = triangle count.
    GPU_UINT4 range;
    // x = mesh index, y = material index, z = flags, w = reserved.
    GPU_UINT4 info;
    // xyz = local sphere centre, w = radius.
    GPU_FLOAT4 sphere;
    // xyz = local cone apex, w = cutoff cosine.
    GPU_FLOAT4 coneApex;
    // xyz = local cone axis, w = reserved.
    GPU_FLOAT4 coneAxis;
};

struct MeshletInstance
{
    GPU_MAT4 world;
};

struct MeshletDrawData
{
    GPU_UINT meshletIndex;
    GPU_UINT instanceIndex;
    GPU_UINT meshIndex;
    GPU_UINT materialIndex;
};

struct MeshTaskCommand
{
    GPU_UINT groupCountX;
    GPU_UINT groupCountY;
    GPU_UINT groupCountZ;
};

/// One slice of an alpha-masked meshlet in the cut-out stream: the mesh shader is indexed by the indirect
/// command's draw index and emits triangles `[triangleBase, triangleBase + RERBR_CUTOUT_MAX_TRIANGLES)`.
struct MeshletCutoutDrawData
{
    GPU_UINT meshletIndex;
    GPU_UINT instanceIndex;
    GPU_UINT triangleBase;
    GPU_UINT materialIndex;
};

/// The cut-out mesh and fragment stages' push block: the mesh stage reads geometry and uv, the fragment
/// stage samples texture 0 of `materialIndex` through the heap and tests its alpha against `alphaRef`.
struct MeshletCutoutPush
{
    GPU_MAT4 viewProj;
    GPU_UINT2 drawData;
    GPU_UINT2 instances;
    GPU_UINT2 meshlets;
    GPU_UINT2 meshletTriangles;
    GPU_UINT2 positions;
    GPU_UINT2 uv0;
    GPU_UINT2 textureTable;
    GPU_UINT2 materials;
    GPU_UINT sampler;
    GPU_UINT padding0;
    GPU_UINT padding1;
    GPU_UINT padding2;
};

struct MeshletCullPush
{
    GPU_FLOAT4 frustumPlanes[6];
    GPU_FLOAT4 cameraPosition;
    GPU_UINT2 candidates;
    GPU_UINT2 instances;
    GPU_UINT2 meshlets;
    GPU_UINT2 commands;
    GPU_UINT2 count;
    GPU_UINT2 drawData;
    GPU_UINT2 materials;
    GPU_UINT2 skyCommands;
    GPU_UINT2 skyCount;
    GPU_UINT2 skyDrawData;
    GPU_UINT candidateCount;
    GPU_UINT maxCommands;
    GPU_UINT padding0;
    GPU_UINT padding1;
    /// The cut-out stream: alpha-masked meshlets (alpha reference set, a texture, not sky), one command
    /// per 64-triangle slice of a meshlet.
    GPU_UINT2 cutoutCommands;
    GPU_UINT2 cutoutCount;
    GPU_UINT2 cutoutDrawData;
    GPU_UINT cutoutMaxCommands;
    GPU_UINT padding2;
};

struct MeshletMeshPush
{
    GPU_MAT4 viewProj;
    GPU_UINT2 drawData;
    GPU_UINT2 instances;
    GPU_UINT2 meshlets;
    GPU_UINT2 meshletTriangles;
    GPU_UINT2 positions;
    GPU_UINT2 colors;
    GPU_UINT2 uv0;
};

struct OpaqueResolvePush
{
    GPU_MAT4 viewProj;
    GPU_UINT2 visibilityMeshlet;
    GPU_UINT2 visibilityTriangle;
    GPU_UINT2 meshlets;
    GPU_UINT2 meshletTriangles;
    GPU_UINT2 positions;
    GPU_UINT2 colors;
    GPU_UINT2 uv0;
    GPU_UINT2 instances;
    GPU_UINT2 color;
    GPU_UINT2 materials;
    GPU_UINT2 textureTable;
    GPU_UINT sampler;
    GPU_UINT width;
    GPU_UINT height;
    /// Padding: `atmosphere` (a uint2) aligns to 8 in the shader's layout.
    GPU_UINT padding0;
    /// The stage's light and haze (`Atmosphere`), one record.
    GPU_UINT2 atmosphere;
    /// The eye and the sky's ray basis: the direction of the NDC point (x, y)
    /// is `normalize(rayC + x * rayA + y * rayB)` (world space).
    GPU_FLOAT4 eye;
    GPU_FLOAT4 rayA;
    GPU_FLOAT4 rayB;
    GPU_FLOAT4 rayC;
    /// The second texture's coordinates (`uv1`).
    GPU_UINT2 uv1;
};

/// The stage's light and haze, from the package's weather row (`rbr_render::atmosphere`).
struct Atmosphere
{
    /// The direction the sunlight travels (world space, pointing down), unit.
    GPU_FLOAT4 sun;
    /// The fog's colour: with the weather's fog the land fades into it, else the far
    /// sky-blue haze does; the sky meets it at the horizon.
    GPU_FLOAT4 fog;
    /// The sky's colour overhead.
    GPU_FLOAT4 zenith;
    /// The section's ambient and diffuse light.
    GPU_FLOAT4 ambient;
    GPU_FLOAT4 diffuse;
    /// x, y: the fog's start and end, metres from the eye; z 1 with the weather's fog;
    /// w 1 at night.
    GPU_FLOAT4 params;
};

/// One export material, scalars only (no array-typed members: #262).
struct OpaqueMaterial
{
    /// Static sampled-image heap indices; `NO_TEXTURE` when the slot is unused.
    GPU_UINT texture0;
    GPU_UINT texture1;
    /// Alpha test threshold in 1/255, or `NO_TEXTURE` when opaque.
    GPU_UINT alphaRef;
    GPU_UINT flags;
};

static const GPU_UINT RERBR_MATERIAL_BLEND = 1u << 0;
static const GPU_UINT RERBR_MATERIAL_CULL_BACK = 1u << 1;
static const GPU_UINT RERBR_MATERIAL_SKY = 1u << 2;
static const GPU_UINT RERBR_NO_TEXTURE = 0xFFFFFFFFu;

/// The game's per-block LOD lists, carried in MeshletGpuRecord.info.w, with
/// the near-to-far switch distance and band width, metres (the game's high
/// preset and 0x10027590): near shows below the distance, far above distance
/// minus band, both inside the band.
static const GPU_UINT RERBR_LOD_ALWAYS = 0u;
static const GPU_UINT RERBR_LOD_NEAR = 1u;
static const GPU_UINT RERBR_LOD_FAR = 3u;
static const GPU_FLOAT RERBR_LOD_DISTANCE = 600.0;
static const GPU_FLOAT RERBR_LOD_BAND = 50.0;

#if !defined(SHADER_CODE)
#include <cstddef>

static_assert(sizeof(MeshletGpuRecord) == 80, "MeshletGpuRecord must match the shader layout");
static_assert(sizeof(MeshletInstance) == 64, "MeshletInstance must match the shader layout");
static_assert(sizeof(MeshletDrawData) == 16, "MeshletDrawData must match the shader layout");
static_assert(sizeof(MeshletCutoutDrawData) == 16, "MeshletCutoutDrawData must match the shader layout");
static_assert(sizeof(MeshTaskCommand) == sizeof(VkDrawMeshTasksIndirectCommandEXT),
              "MeshTaskCommand must match VkDrawMeshTasksIndirectCommandEXT");
static_assert(sizeof(MeshletCullPush) == 240, "MeshletCullPush must fit the 256-byte push-data floor");
static_assert(offsetof(MeshletCullPush, cutoutCommands) == 208, "MeshletCullPush cutoutCommands offset");
static_assert(offsetof(MeshletCullPush, cutoutMaxCommands) == 232, "MeshletCullPush cutoutMaxCommands offset");
static_assert(offsetof(MeshletCullPush, cameraPosition) == 96, "MeshletCullPush camera offset");
static_assert(offsetof(MeshletCullPush, candidateCount) == 192, "MeshletCullPush candidateCount offset");
static_assert(offsetof(MeshletCullPush, materials) == 160, "MeshletCullPush materials offset");
static_assert(sizeof(MeshletMeshPush) == 120, "MeshletMeshPush must fit the 256-byte push-data floor");
static_assert(sizeof(MeshletCutoutPush) == 144, "MeshletCutoutPush must fit the 256-byte push-data floor");
static_assert(offsetof(MeshletCutoutPush, sampler) == 128, "MeshletCutoutPush sampler offset");
static_assert(offsetof(MeshletMeshPush, drawData) == 64, "MeshletMeshPush drawData offset");
static_assert(offsetof(OpaqueResolvePush, sampler) == 152, "OpaqueResolvePush sampler offset");
static_assert(sizeof(OpaqueResolvePush) == 248, "OpaqueResolvePush layout");
static_assert(offsetof(OpaqueResolvePush, uv1) == 240, "OpaqueResolvePush uv1 offset");
static_assert(offsetof(OpaqueResolvePush, eye) == 176, "OpaqueResolvePush eye offset");
static_assert(sizeof(Atmosphere) == 96, "Atmosphere layout");
static_assert(sizeof(OpaqueMaterial) == 16, "OpaqueMaterial layout");
#endif
