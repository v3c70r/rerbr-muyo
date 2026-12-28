#pragma once

#include <cstdint>
#include <glm/glm.hpp>
#include <vector>

#include "shared/RenderGraph/Meshlets.h"

/// One authored mesh supplied to the renderer before any node instances it.
struct MeshAsset
{
    uint32_t id = 0;
    uint32_t materialId = 0;
    /// The game's LOD list: 0 always, 1 near (<600 m), 3 far (>550 m).
    uint32_t lod = 0;
    std::vector<glm::vec3> positions;
    /// Per vertex, parallel to `positions`.
    std::vector<glm::vec4> colors;
    std::vector<glm::vec2> uv0;
    /// The second texture's coordinates, where the draw has one (else zero).
    std::vector<glm::vec2> uv1;
    std::vector<uint32_t> indices;
};

struct MeshAssetInfo
{
    uint32_t id = 0;
    uint32_t meshIndex = 0;
    uint32_t materialId = 0;
    uint32_t meshletOffset = 0;
    uint32_t meshletCount = 0;
    uint32_t triangleCount = 0;
};

/// Where a mesh's vertices landed in the shared attribute streams: meshlets own their vertices, so a
/// source vertex shared by two meshlets is written twice. `offsets[vertex]` is a range into `slots`,
/// which lists every stream position that vertex was copied to.
struct MeshVertexMap
{
    std::vector<uint32_t> offsets;
    std::vector<uint32_t> slots;
};

/// All mesh streams are flattened once, up front. Meshlets use the fixed
/// 64v/126t profile and reference vertices in the shared `positions` stream.
struct MeshStreams
{
    std::vector<glm::vec4> positions;
    std::vector<glm::vec4> colors;
    std::vector<glm::vec2> uv0;
    std::vector<glm::vec2> uv1;
    std::vector<uint32_t> meshletTriangles;
    std::vector<MeshletGpuRecord> meshlets;
    std::vector<MeshAssetInfo> meshes;
    /// One per mesh, parallel to `meshes`: the vertex copies for per-frame updates.
    std::vector<MeshVertexMap> vertexMaps;
};

/// Deterministically preprocess every mesh in the scene. Every input triangle
/// lands in exactly one meshlet. The first slice marks meshlets double-sided
/// (normal-cone bounds are a later preprocessing refinement).
MeshStreams PreprocessMeshes(const std::vector<MeshAsset>& meshes);
