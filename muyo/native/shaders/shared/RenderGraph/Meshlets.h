#pragma once
// Opaque meshlet records shared by the native backend and its shaders. This is
// ReRBR's own copy: the backend links only muyo_rg and muyo_device, not the
// muyo_renderer resource classes.

#include "../Types.h"

static const GPU_UINT RERBR_MESHLET_MAX_VERTICES = 64;
static const GPU_UINT RERBR_MESHLET_MAX_TRIANGLES = 126;
static const GPU_UINT RERBR_MESHLET_WORKGROUP_SIZE = 32;

static const GPU_UINT RERBR_MESHLET_FLAG_DOUBLE_SIDED = 1u << 0;
static const GPU_UINT RERBR_MESHLET_FLAG_ALPHA_MASK = 1u << 1;
static const GPU_UINT RERBR_MESHLET_FLAG_ALPHA_BLEND = 1u << 2;

static const GPU_UINT RERBR_VISIBILITY_BACKGROUND = 0xFFFFFFFFu;
static const GPU_UINT RERBR_TRIANGLE_ID_SHIFT = 24;
static const GPU_UINT RERBR_INSTANCE_ID_BITS = 24;
static const GPU_UINT RERBR_INSTANCE_ID_MASK = 0x00FFFFFFu;

struct MeshletGpuRecord
{
    // x = meshletVertexIndices offset, y = packed triangle offset, z = vertex count, w = triangle count.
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
    GPU_UINT candidateCount;
    GPU_UINT maxCommands;
    GPU_UINT padding0;
    GPU_UINT padding1;
};

struct MeshletMeshPush
{
    GPU_MAT4 viewProj;
    GPU_UINT2 drawData;
    GPU_UINT2 instances;
    GPU_UINT2 meshlets;
    GPU_UINT2 meshletVertexIndices;
    GPU_UINT2 meshletTriangles;
    GPU_UINT2 positions;
};

struct OpaqueResolvePush
{
    GPU_UINT2 visibilityMeshlet;
    GPU_UINT2 visibilityTriangle;
    GPU_UINT2 meshlets;
    GPU_UINT2 meshletVertexIndices;
    GPU_UINT2 meshletTriangles;
    GPU_UINT2 positions;
    GPU_UINT2 instances;
    GPU_UINT2 color;
    GPU_UINT width;
    GPU_UINT height;
    GPU_UINT padding0;
    GPU_UINT padding1;
};

#if !defined(SHADER_CODE)
#include <cstddef>

static_assert(sizeof(MeshletGpuRecord) == 80, "MeshletGpuRecord must match the shader layout");
static_assert(sizeof(MeshletInstance) == 64, "MeshletInstance must match the shader layout");
static_assert(sizeof(MeshletDrawData) == 16, "MeshletDrawData must match the shader layout");
static_assert(sizeof(MeshTaskCommand) == sizeof(VkDrawMeshTasksIndirectCommandEXT),
              "MeshTaskCommand must match VkDrawMeshTasksIndirectCommandEXT");
static_assert(sizeof(MeshletCullPush) == 176, "MeshletCullPush must fit the 256-byte push-data floor");
static_assert(offsetof(MeshletCullPush, cameraPosition) == 96, "MeshletCullPush camera offset");
static_assert(offsetof(MeshletCullPush, candidateCount) == 160, "MeshletCullPush candidateCount offset");
static_assert(sizeof(MeshletMeshPush) == 112, "MeshletMeshPush must fit the 256-byte push-data floor");
static_assert(offsetof(MeshletMeshPush, drawData) == 64, "MeshletMeshPush drawData offset");
static_assert(sizeof(OpaqueResolvePush) == 80, "OpaqueResolvePush layout");
#endif
