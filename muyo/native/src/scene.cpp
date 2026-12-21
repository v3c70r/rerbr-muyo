#include "scene.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

#include <glm/gtc/matrix_transform.hpp>

using namespace Muyo::RenderGraph;

namespace
{
template <typename T>
std::unique_ptr<IGraphBuffer> UploadStorage(IGraphResourceAllocator& allocator, const std::vector<T>& values,
                                            const char* name)
{
    if (values.empty()) throw std::runtime_error(std::string("render scene: empty upload stream ") + name);
    const size_t bytes = values.size() * sizeof(T);
    auto buffer = allocator.CreateBuffer(bytes,
                                         VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                                             VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                                             VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                                         GraphMemoryUsage::GpuOnly, name);
    buffer->SetData(values.data(), bytes);
    return buffer;
}

MeshAsset MakeBackdrop()
{
    MeshAsset mesh;
    mesh.id = 1;
    mesh.materialId = 0;
    constexpr uint32_t cells = 8;
    constexpr float halfWidth = 4.0F;
    constexpr float halfHeight = 3.0F;
    for (uint32_t y = 0; y <= cells; ++y)
    {
        for (uint32_t x = 0; x <= cells; ++x)
        {
            const float px = -halfWidth + 2.0F * halfWidth * static_cast<float>(x) / static_cast<float>(cells);
            const float py = -halfHeight + 2.0F * halfHeight * static_cast<float>(y) / static_cast<float>(cells);
            mesh.positions.emplace_back(px, py, 0.0F);
        }
    }
    for (uint32_t y = 0; y < cells; ++y)
    {
        for (uint32_t x = 0; x < cells; ++x)
        {
            const uint32_t a = y * (cells + 1) + x;
            const uint32_t b = a + 1;
            const uint32_t c = a + cells + 1;
            const uint32_t d = c + 1;
            mesh.indices.insert(mesh.indices.end(), {a, b, c, b, d, c});
        }
    }
    return mesh;
}

MeshAsset MakeCube()
{
    MeshAsset mesh;
    mesh.id = 2;
    mesh.materialId = 1;
    mesh.positions = {
        {-0.5F, -0.5F, -0.5F}, {0.5F, -0.5F, -0.5F}, {0.5F, 0.5F, -0.5F}, {-0.5F, 0.5F, -0.5F},
        {-0.5F, -0.5F, 0.5F},  {0.5F, -0.5F, 0.5F},  {0.5F, 0.5F, 0.5F},  {-0.5F, 0.5F, 0.5F},
    };
    mesh.indices = {
        0, 2, 1, 0, 3, 2,  // -Z face
        4, 5, 6, 4, 6, 7,  // +Z face
        0, 1, 5, 0, 5, 4,  // -Y face
        3, 6, 2, 3, 7, 6,  // +Y face
        0, 4, 7, 0, 7, 3,  // -X face
        1, 2, 6, 1, 6, 5,  // +X face
    };
    return mesh;
}

MeshAsset MakePyramid()
{
    MeshAsset mesh;
    mesh.id = 3;
    mesh.materialId = 2;
    mesh.positions = {
        {-0.55F, -0.55F, 0.55F},
        {0.55F, -0.55F, 0.55F},
        {0.55F, 0.55F, 0.55F},
        {-0.55F, 0.55F, 0.55F},
        {0.0F, 0.0F, -0.65F},
    };
    mesh.indices = {
        0, 1, 4, 1, 2, 4, 2, 3, 4, 3, 0, 4,  // sides
        0, 2, 1, 0, 3, 2,                     // base
    };
    return mesh;
}

glm::mat4 Model(const glm::vec3& translation, const glm::vec3& scale, float rotationZDegrees = 0.0F)
{
    glm::mat4 result = glm::translate(glm::mat4(1.0F), translation);
    if (rotationZDegrees != 0.0F)
    {
        result = glm::rotate(result, glm::radians(rotationZDegrees), glm::vec3(0.0F, 0.0F, 1.0F));
    }
    return glm::scale(result, scale);
}
}  // namespace

void RenderScene::Build(const SceneDescription& description, IGraphResourceAllocator& allocator)
{
    meshes_.clear();
    nodes_.clear();
    candidates_.clear();
    stagingRecords_.clear();
    pendingUploadRanges_.clear();
    lastUploadedNodeIds_.clear();
    dirtySlots_.clear();
    nodeById_.clear();
    meshById_.clear();
    positionsBuffer.reset();
    meshletVertexIndicesBuffer.reset();
    meshletTrianglesBuffer.reset();
    meshletsBuffer.reset();
    instancesBuffer.reset();
    candidatesBuffer.reset();
    stagingBuffer.reset();

    MeshStreams streams = PreprocessMeshes(description.meshes);
    meshes_ = streams.meshes;
    for (uint32_t slot = 0; slot < meshes_.size(); ++slot)
    {
        if (!meshById_.emplace(meshes_[slot].id, slot).second)
        {
            throw std::runtime_error("render scene: duplicate preprocessed mesh id");
        }
    }

    nodes_.resize(description.nodes.size());
    for (uint32_t slot = 0; slot < description.nodes.size(); ++slot)
    {
        const NodeDesc& source = description.nodes[slot];
        if (!nodeById_.emplace(source.id, slot).second)
        {
            throw std::runtime_error("render scene: duplicate node id " + std::to_string(source.id));
        }
        RenderNode& node = nodes_[slot];
        node.id = source.id;
        node.local = source.local;
    }
    for (uint32_t slot = 0; slot < description.nodes.size(); ++slot)
    {
        const NodeDesc& source = description.nodes[slot];
        RenderNode& node = nodes_[slot];
        if (source.parentId.has_value())
        {
            const auto parent = nodeById_.find(*source.parentId);
            if (parent == nodeById_.end()) throw std::runtime_error("render scene: node parent does not exist");
            if (parent->second == slot) throw std::runtime_error("render scene: node cannot parent itself");
            node.parent = parent->second;
            nodes_[parent->second].children.push_back(slot);
        }
        if (source.meshId.has_value())
        {
            const auto mesh = meshById_.find(*source.meshId);
            if (mesh == meshById_.end()) throw std::runtime_error("render scene: node mesh does not exist");
            node.hasMesh = true;
            node.meshSlot = mesh->second;
        }
        uint32_t depth = 0;
        uint32_t cursor = slot;
        while (nodes_[cursor].parent != UINT32_MAX)
        {
            cursor = nodes_[cursor].parent;
            if (++depth > nodes_.size())
            {
                throw std::runtime_error("render scene: node graph contains a cycle");
            }
        }
        node.depth = depth;
    }

    std::vector<uint32_t> buildOrder(nodes_.size());
    for (uint32_t slot = 0; slot < buildOrder.size(); ++slot) buildOrder[slot] = slot;
    std::stable_sort(buildOrder.begin(), buildOrder.end(),
                     [&](uint32_t a, uint32_t b) { return nodes_[a].depth < nodes_[b].depth; });
    for (uint32_t slot : buildOrder)
    {
        RenderNode& node = nodes_[slot];
        node.world = node.parent == UINT32_MAX ? node.local : nodes_[node.parent].world * node.local;
    }

    for (uint32_t slot = 0; slot < nodes_.size(); ++slot)
    {
        const RenderNode& node = nodes_[slot];
        if (!node.hasMesh) continue;
        const MeshAssetInfo& mesh = meshes_[node.meshSlot];
        for (uint32_t local = 0; local < mesh.meshletCount; ++local)
        {
            candidates_.push_back(MeshletDrawData{mesh.meshletOffset + local, slot, mesh.meshIndex, mesh.materialId});
        }
    }

    std::vector<MeshletInstance> instances;
    instances.reserve(nodes_.size());
    for (const RenderNode& node : nodes_) instances.push_back(MeshletInstance{node.world});

    positionsBuffer = UploadStorage(allocator, streams.positions, "rerbr scene positions");
    meshletVertexIndicesBuffer =
        UploadStorage(allocator, streams.meshletVertexIndices, "rerbr scene meshlet vertex indices");
    meshletTrianglesBuffer =
        UploadStorage(allocator, streams.meshletTriangles, "rerbr scene meshlet triangles");
    meshletsBuffer = UploadStorage(allocator, streams.meshlets, "rerbr scene meshlets");
    instancesBuffer = UploadStorage(allocator, instances, "rerbr scene instances");
    candidatesBuffer = UploadStorage(allocator, candidates_, "rerbr scene candidates");

    const size_t stagingBytes = std::max<size_t>(1, nodes_.size()) * sizeof(MeshletInstance);
    stagingBuffer = allocator.CreateBuffer(stagingBytes,
                                           VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                                               VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                                           GraphMemoryUsage::GpuOnly, "rerbr scene instance staging");
}

void RenderScene::MarkSubtreeDirty(uint32_t slot)
{
    std::vector<uint32_t> stack{slot};
    while (!stack.empty())
    {
        const uint32_t current = stack.back();
        stack.pop_back();
        RenderNode& node = nodes_[current];
        if (node.dirty) continue;
        node.dirty = true;
        dirtySlots_.push_back(current);
        for (uint32_t child : node.children) stack.push_back(child);
    }
}

bool RenderScene::SetNodeLocal(uint32_t nodeId, const glm::mat4& local)
{
    const auto found = nodeById_.find(nodeId);
    if (found == nodeById_.end()) return false;
    nodes_[found->second].local = local;
    MarkSubtreeDirty(found->second);
    return true;
}

bool RenderScene::FlushDirty()
{
    if (dirtySlots_.empty())
    {
        pendingUploadRanges_.clear();
        lastUploadedNodeIds_.clear();
        return false;
    }

    std::sort(dirtySlots_.begin(), dirtySlots_.end(),
              [&](uint32_t a, uint32_t b)
              {
                  if (nodes_[a].depth != nodes_[b].depth) return nodes_[a].depth < nodes_[b].depth;
                  return a < b;
              });

    stagingRecords_.resize(dirtySlots_.size());
    pendingUploadRanges_.clear();
    lastUploadedNodeIds_.clear();
    pendingUploadRanges_.reserve(dirtySlots_.size());
    lastUploadedNodeIds_.reserve(dirtySlots_.size());
    for (uint32_t index = 0; index < dirtySlots_.size(); ++index)
    {
        const uint32_t slot = dirtySlots_[index];
        RenderNode& node = nodes_[slot];
        node.world = node.parent == UINT32_MAX ? node.local : nodes_[node.parent].world * node.local;
        stagingRecords_[index] = MeshletInstance{node.world};
        pendingUploadRanges_.push_back(UploadRange{index, slot});
        lastUploadedNodeIds_.push_back(node.id);
    }
    for (uint32_t slot : dirtySlots_) nodes_[slot].dirty = false;
    dirtySlots_.clear();

    stagingBuffer->SetData(stagingRecords_.data(), stagingRecords_.size() * sizeof(MeshletInstance));
    return true;
}

void RenderScene::ClearPendingUploads() { pendingUploadRanges_.clear(); }

const RenderNode& RenderScene::Node(uint32_t nodeId) const { return nodes_[nodeById_.at(nodeId)]; }

const MeshAssetInfo& RenderScene::Mesh(uint32_t meshId) const { return meshes_[meshById_.at(meshId)]; }

SceneDescription MakeRenderableTestScene()
{
    SceneDescription description;
    description.meshes = {MakeBackdrop(), MakeCube(), MakePyramid()};
    description.nodes = {
        NodeDesc{100, std::nullopt, 1, Model({0.0F, 0.0F, -1.6F}, {1.0F, 1.0F, 1.0F})},
        NodeDesc{110, std::nullopt, 2, Model({-1.3F, -0.1F, 0.0F}, {0.85F, 0.85F, 0.85F}, 18.0F)},
        NodeDesc{120, std::nullopt, 3, Model({1.25F, 0.0F, 0.05F}, {0.8F, 0.8F, 0.8F}, -15.0F)},
        NodeDesc{200, std::nullopt, std::nullopt, glm::mat4(1.0F)},
        NodeDesc{210, 200, 2, Model({0.15F, 0.3F, 0.45F}, {0.42F, 0.42F, 0.42F}, 10.0F)},
        NodeDesc{220, 200, std::nullopt, glm::mat4(1.0F)},
        NodeDesc{230, 220, 2, Model({0.85F, 0.0F, 0.25F}, {0.3F, 0.3F, 0.3F}, 25.0F)},
        NodeDesc{300, std::nullopt, 2, Model({20.0F, 0.0F, 0.0F}, {0.4F, 0.4F, 0.4F})},
    };
    return description;
}
