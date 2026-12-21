#include "mesh_preprocess.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>

namespace
{
[[noreturn]] void Fail(const std::string& message) { throw std::runtime_error("mesh preprocessing: " + message); }

glm::vec3 BoundsCenter(const std::vector<glm::vec3>& positions, const std::vector<uint32_t>& localToMesh)
{
    glm::vec3 minimum(std::numeric_limits<float>::max());
    glm::vec3 maximum(std::numeric_limits<float>::lowest());
    for (uint32_t vertex : localToMesh)
    {
        minimum = glm::min(minimum, positions[vertex]);
        maximum = glm::max(maximum, positions[vertex]);
    }
    return (minimum + maximum) * 0.5F;
}
}  // namespace

MeshStreams PreprocessMeshes(const std::vector<MeshAsset>& meshes)
{
    MeshStreams streams;
    std::unordered_map<uint32_t, uint32_t> meshIds;

    for (uint32_t meshIndex = 0; meshIndex < meshes.size(); ++meshIndex)
    {
        const MeshAsset& mesh = meshes[meshIndex];
        if (mesh.id == 0) Fail("mesh id 0 is reserved");
        if (mesh.positions.empty()) Fail("mesh " + std::to_string(mesh.id) + " has no vertices");
        if (mesh.indices.empty() || mesh.indices.size() % 3 != 0)
        {
            Fail("mesh " + std::to_string(mesh.id) + " indices must describe complete triangles");
        }
        if (!meshIds.emplace(mesh.id, meshIndex).second)
        {
            Fail("duplicate mesh id " + std::to_string(mesh.id));
        }
        for (uint32_t index : mesh.indices)
        {
            if (index >= mesh.positions.size())
            {
                Fail("mesh " + std::to_string(mesh.id) + " references vertex " + std::to_string(index) + " outside " +
                     std::to_string(mesh.positions.size()) + " vertices");
            }
        }

        const uint32_t meshVertexBase = static_cast<uint32_t>(streams.positions.size());
        for (const glm::vec3& position : mesh.positions)
        {
            streams.positions.emplace_back(position.x, position.y, position.z, 1.0F);
        }

        const uint32_t meshletOffset = static_cast<uint32_t>(streams.meshlets.size());
        std::vector<uint32_t> localVertices;  // positions-stream indices
        std::vector<std::array<uint8_t, 3>> localTriangles;
        std::unordered_map<uint32_t, uint8_t> localIndexByVertex;
        uint32_t trianglesInMeshlets = 0;

        const auto flushMeshlet = [&]()
        {
            if (localTriangles.empty()) return;
            if (localVertices.size() > RERBR_MESHLET_MAX_VERTICES ||
                localTriangles.size() > RERBR_MESHLET_MAX_TRIANGLES)
            {
                Fail("internal meshlet size overflow in mesh " + std::to_string(mesh.id));
            }

            const uint32_t vertexOffset = static_cast<uint32_t>(streams.meshletVertexIndices.size());
            const uint32_t triangleOffset = static_cast<uint32_t>(streams.meshletTriangles.size());
            streams.meshletVertexIndices.insert(streams.meshletVertexIndices.end(), localVertices.begin(),
                                                localVertices.end());
            for (const std::array<uint8_t, 3>& triangle : localTriangles)
            {
                streams.meshletTriangles.push_back(static_cast<uint32_t>(triangle[0]) |
                                                   (static_cast<uint32_t>(triangle[1]) << 8) |
                                                   (static_cast<uint32_t>(triangle[2]) << 16));
            }

            std::vector<uint32_t> meshLocalIndices;
            meshLocalIndices.reserve(localVertices.size());
            for (uint32_t vertex : localVertices) meshLocalIndices.push_back(vertex - meshVertexBase);
            const glm::vec3 center = BoundsCenter(mesh.positions, meshLocalIndices);
            float radius = 0.0F;
            for (uint32_t vertex : meshLocalIndices)
            {
                radius = std::max(radius, glm::length(mesh.positions[vertex] - center));
            }

            MeshletGpuRecord record{};
            record.range = glm::uvec4(vertexOffset, triangleOffset, static_cast<uint32_t>(localVertices.size()),
                                      static_cast<uint32_t>(localTriangles.size()));
            record.info = glm::uvec4(meshIndex, mesh.materialId, RERBR_MESHLET_FLAG_DOUBLE_SIDED, 0u);
            record.sphere = glm::vec4(center, radius);
            record.coneApex = glm::vec4(center, 0.5F);
            record.coneAxis = glm::vec4(0.0F, 0.0F, 1.0F, 0.0F);
            streams.meshlets.push_back(record);
            trianglesInMeshlets += static_cast<uint32_t>(localTriangles.size());

            localVertices.clear();
            localTriangles.clear();
            localIndexByVertex.clear();
        };

        for (size_t triangle = 0; triangle < mesh.indices.size() / 3; ++triangle)
        {
            const uint32_t global[3] = {
                meshVertexBase + mesh.indices[triangle * 3 + 0],
                meshVertexBase + mesh.indices[triangle * 3 + 1],
                meshVertexBase + mesh.indices[triangle * 3 + 2],
            };
            uint32_t newVertices = 0;
            for (uint32_t vertex : global)
            {
                if (localIndexByVertex.find(vertex) == localIndexByVertex.end()) ++newVertices;
            }
            if (!localTriangles.empty() &&
                (localVertices.size() + newVertices > RERBR_MESHLET_MAX_VERTICES ||
                 localTriangles.size() + 1 > RERBR_MESHLET_MAX_TRIANGLES))
            {
                flushMeshlet();
            }

            std::array<uint8_t, 3> packed{};
            for (uint32_t corner = 0; corner < 3; ++corner)
            {
                const uint32_t vertex = global[corner];
                auto inserted = localIndexByVertex.emplace(vertex, static_cast<uint8_t>(localVertices.size()));
                if (inserted.second) localVertices.push_back(vertex);
                packed[corner] = inserted.first->second;
            }
            localTriangles.push_back(packed);
        }
        flushMeshlet();

        if (trianglesInMeshlets != mesh.indices.size() / 3)
        {
            Fail("mesh " + std::to_string(mesh.id) + " lost triangles during meshlet preprocessing");
        }

        MeshAssetInfo info{};
        info.id = mesh.id;
        info.meshIndex = meshIndex;
        info.materialId = mesh.materialId;
        info.meshletOffset = meshletOffset;
        info.meshletCount = static_cast<uint32_t>(streams.meshlets.size()) - meshletOffset;
        info.triangleCount = trianglesInMeshlets;
        streams.meshes.push_back(info);
    }

    return streams;
}
