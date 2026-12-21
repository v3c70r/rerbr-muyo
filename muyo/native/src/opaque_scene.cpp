#include "opaque_scene.h"

#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>

#include "RenderGraph/RenderGraphResources.h"

using namespace Muyo::RenderGraph;

namespace
{
template <typename T>
std::unique_ptr<IGraphBuffer> UploadStorage(IGraphResourceAllocator& allocator, const std::vector<T>& values,
                                            const char* name)
{
    if (values.empty())
    {
        throw std::runtime_error(std::string("opaque scene: empty upload stream ") + name);
    }
    const size_t bytes = values.size() * sizeof(T);
    auto buffer = allocator.CreateBuffer(bytes,
                                         VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                                             VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                                         GraphMemoryUsage::GpuOnly, name);
    buffer->SetData(values.data(), bytes);
    return buffer;
}
}  // namespace

uint32_t OpaqueScene::AddQuad(glm::vec2 center, float halfWidth, float halfHeight, float z, uint32_t flags)
{
    if (instances.empty())
    {
        instances.push_back(MeshletInstance{glm::mat4(1.0F)});
    }
    if (candidates.size() >= (1u << RERBR_INSTANCE_ID_BITS))
    {
        throw std::runtime_error("opaque scene: instance id limit exceeded");
    }

    const uint32_t meshletIndex = static_cast<uint32_t>(meshlets.size());
    const uint32_t vertexOffset = static_cast<uint32_t>(meshletVertexIndices.size());
    const uint32_t triangleOffset = static_cast<uint32_t>(meshletTriangles.size());

    const glm::vec3 corners[4] = {
        glm::vec3(center.x - halfWidth, center.y - halfHeight, z),
        glm::vec3(center.x + halfWidth, center.y - halfHeight, z),
        glm::vec3(center.x - halfWidth, center.y + halfHeight, z),
        glm::vec3(center.x + halfWidth, center.y + halfHeight, z),
    };
    for (const glm::vec3& corner : corners)
    {
        const uint32_t globalVertex = static_cast<uint32_t>(positions.size());
        positions.emplace_back(corner.x, corner.y, corner.z, 1.0F);
        meshletVertexIndices.push_back(globalVertex);
    }
    // Two triangles over local vertices 0..3.
    meshletTriangles.push_back(0u | (1u << 8) | (2u << 16));
    meshletTriangles.push_back(1u | (3u << 8) | (2u << 16));

    MeshletGpuRecord record{};
    record.range = glm::uvec4(vertexOffset, triangleOffset, 4u, 2u);
    record.info = glm::uvec4(meshletIndex, 0u, flags, 0u);
    record.sphere = glm::vec4(center.x, center.y, z, std::sqrt(halfWidth * halfWidth + halfHeight * halfHeight));
    record.coneApex = glm::vec4(center.x, center.y, z, 0.5F);
    record.coneAxis = glm::vec4(0.0F, 0.0F, 1.0F, 0.0F);
    meshlets.push_back(record);

    candidates.push_back(MeshletDrawData{meshletIndex, 0u, meshletIndex, 0u});
    return meshletIndex;
}

void OpaqueScene::Upload(IGraphResourceAllocator& allocator)
{
    if (positions.empty() || meshlets.empty() || meshletVertexIndices.empty() || meshletTriangles.empty() ||
        instances.empty() || candidates.empty())
    {
        throw std::runtime_error("opaque scene: cannot upload an empty scene");
    }
    positionsBuffer = UploadStorage(allocator, positions, "rerbr-opaque-positions");
    meshletVertexIndicesBuffer = UploadStorage(allocator, meshletVertexIndices, "rerbr-opaque-meshlet-vertex-indices");
    meshletTrianglesBuffer = UploadStorage(allocator, meshletTriangles, "rerbr-opaque-meshlet-triangles");
    meshletsBuffer = UploadStorage(allocator, meshlets, "rerbr-opaque-meshlets");
    instancesBuffer = UploadStorage(allocator, instances, "rerbr-opaque-instances");
    candidatesBuffer = UploadStorage(allocator, candidates, "rerbr-opaque-candidates");
}

OpaqueScene MakeTestOpaqueScene()
{
    OpaqueScene scene;
    // The backdrop fills the view; the foreground quad wins the centre depth.
    scene.AddQuad(glm::vec2(0.0F, 0.0F), 2.0F, 2.0F, -2.0F, RERBR_MESHLET_FLAG_DOUBLE_SIDED);
    scene.AddQuad(glm::vec2(0.25F, 0.0F), 0.5F, 0.5F, 0.0F, RERBR_MESHLET_FLAG_DOUBLE_SIDED);
    // Far outside the horizontal frustum: GPU culling must discard it.
    scene.AddQuad(glm::vec2(12.0F, 0.0F), 0.5F, 0.5F, 0.0F, RERBR_MESHLET_FLAG_DOUBLE_SIDED);
    return scene;
}
