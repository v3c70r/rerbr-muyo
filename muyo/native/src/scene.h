#pragma once

#include <cstdint>
#include <glm/glm.hpp>
#include <memory>
#include <optional>
#include <unordered_map>
#include <vector>

#include "RenderGraph/RenderGraphResources.h"
#include "mesh_preprocess.h"
#include "stage_package.h"
#include "shared/RenderGraph/Meshlets.h"

namespace Muyo
{
class DescriptorHeapService;
class VkMemoryAllocator;
class VkRenderDevice;
class VkGraphResourceAllocator;
}  // namespace
class SceneTexture;

struct NodeDesc
{
    uint32_t id = 0;
    std::optional<uint32_t> parentId;
    std::optional<uint32_t> meshId;
    glm::mat4 local{1.0F};
};

struct SceneDescription
{
    std::vector<MeshAsset> meshes;
    std::vector<NodeDesc> nodes;
};

/// One row of the sparse persistent-instance upload. `sourceRecord` indexes the
/// staging buffer; `destinationNode` is the node's stable slot in the resident
/// instance buffer.
struct UploadRange
{
    uint32_t sourceRecord = 0;
    uint32_t destinationNode = 0;
};

struct RenderNode
{
    uint32_t id = 0;
    uint32_t parent = UINT32_MAX;
    std::vector<uint32_t> children;
    bool hasMesh = false;
    uint32_t meshSlot = 0;
    uint32_t depth = 0;
    bool dirty = false;
    glm::mat4 local{1.0F};
    glm::mat4 world{1.0F};
};

/// Muyo-side rendering scene representation. It owns stable id maps, the node
/// graph, the preprocessed mesh streams and persistent GPU buffers. Structural
/// data is uploaded once; `SetNodeLocal` marks a subtree and `FlushDirty` writes
/// only those node instance records into the staging buffer.
class RenderScene
{
public:
    RenderScene();
    ~RenderScene();
    RenderScene(const RenderScene&) = delete;
    RenderScene& operator=(const RenderScene&) = delete;

    void Build(const SceneDescription& description, Muyo::RenderGraph::IGraphResourceAllocator& allocator);

    /// Builds the scene from an exported stage package: every opaque draw is
    /// one node at the identity transform, materials and textures become GPU
    /// tables and sampled images. The node graph has a single root so a camera
    /// change never dirties geometry.
    void BuildFromPackage(const StagePackage& package, Muyo::VkRenderDevice& device,
                          Muyo::VkMemoryAllocator& memoryAllocator, Muyo::VkGraphResourceAllocator& allocator,
                          Muyo::DescriptorHeapService& heap);

    /// Set a node's local transform and dirty that node and all descendants.
    /// Returns false when the id is unknown. A changed node is updated once
    /// when `FlushDirty` runs, regardless of how many calls happened before it.
    bool SetNodeLocal(uint32_t nodeId, const glm::mat4& local);

    /// Recompute world transforms for the dirty subtree in parent-before-child
    /// order and prepare sparse GPU copy ranges. Returns true when anything was
    /// uploaded. Call after all updates for a frame and before building its graph.
    bool FlushDirty();

    /// Called by the host after a graph execution consumed the pending ranges.
    void ClearPendingUploads();
    /// The position writes `SetMeshPositions` queued, as (staging index, stream slot) pairs of
    /// contiguous runs; the staging buffer's contents.
    const std::vector<std::pair<uint32_t, uint32_t>>& PositionCopyRuns() const { return positionCopyRuns_; }
    const std::vector<std::pair<uint32_t, uint32_t>>& MeshletCopyRuns() const { return meshletCopyRuns_; }
    size_t PositionStagingSize() const { return positionStaging_.size(); }
    size_t MeshletStagingSize() const { return meshletStaging_.size(); }

    const RenderNode& Node(uint32_t nodeId) const;
    const MeshAssetInfo& Mesh(uint32_t meshId) const;
    /// The flags of material `index` (the GPU table's CPU copy).
    uint32_t MaterialFlags(uint32_t index) const { return materialFlags_.at(index); }
    uint32_t MaterialCount() const { return static_cast<uint32_t>(materialFlags_.size()); }
    /// The CPU copy of meshlet `index` (bounds for CPU-side cull checks).
    const MeshletGpuRecord& Meshlet(uint32_t index) const { return meshletsCpu_.at(index); }
    uint32_t MeshletCount() const { return static_cast<uint32_t>(meshletsCpu_.size()); }
    const std::vector<MeshAssetInfo>& Meshes() const { return meshes_; }
    const std::vector<RenderNode>& Nodes() const { return nodes_; }
    const std::vector<MeshletDrawData>& Candidates() const { return candidates_; }
    const std::vector<UploadRange>& PendingUploadRanges() const { return pendingUploadRanges_; }
    const std::vector<uint32_t>& LastUploadedNodeIds() const { return lastUploadedNodeIds_; }
    const std::vector<MeshletInstance>& StagingRecords() const { return stagingRecords_; }
    uint32_t CandidateCount() const { return static_cast<uint32_t>(candidates_.size()); }
    /// Candidates whose material is a sky material (`BuildFromPackage`).
    uint32_t SkyCandidateCount() const { return skyCandidateCount_; }

    /// The start camera's view-projection, already in Vulkan clip space.
    const glm::mat4& StartViewProjection() const { return startViewProjection_; }
    const glm::vec3& StartEye() const { return startEye_; }
    uint32_t Width() const { return width_; }
    uint32_t Height() const { return height_; }
    bool HasTextures() const { return !textures_.empty(); }

    /// Replaces mesh `meshId`'s vertex positions (`count` of xyz, the mesh's vertex count) in the
    /// position stream: every copy its meshlets made of each vertex, then those meshlets' bounding
    /// spheres from the new positions. The copies ride the graph's upload node before the next cull
    /// (`FlushDirty` collects them). Returns false when the id is unknown or `count` is not the mesh's
    /// vertex count. Topology is fixed: only positions move.
    bool SetMeshPositions(uint32_t meshId, const float* xyz, uint32_t count);

    // Persistent, GPU-resident inputs imported by the opaque frame pass.
    std::unique_ptr<Muyo::RenderGraph::IGraphBuffer> positionsBuffer;
    std::unique_ptr<Muyo::RenderGraph::IGraphBuffer> colorsBuffer;
    std::unique_ptr<Muyo::RenderGraph::IGraphBuffer> uv0Buffer;
    /// The second texture's coordinates, flattened like `uv0Buffer`.
    std::unique_ptr<Muyo::RenderGraph::IGraphBuffer> uv1Buffer;
    std::unique_ptr<Muyo::RenderGraph::IGraphBuffer> meshletTrianglesBuffer;
    std::unique_ptr<Muyo::RenderGraph::IGraphBuffer> meshletsBuffer;
    std::unique_ptr<Muyo::RenderGraph::IGraphBuffer> instancesBuffer;
    std::unique_ptr<Muyo::RenderGraph::IGraphBuffer> candidatesBuffer;
    std::unique_ptr<Muyo::RenderGraph::IGraphBuffer> stagingBuffer;
    /// Stage packages only: the material table and the texture-0 heap-index table.
    std::unique_ptr<Muyo::RenderGraph::IGraphBuffer> materialsBuffer;
    std::unique_ptr<Muyo::RenderGraph::IGraphBuffer> textureTableBuffer;
    /// The stage's light and haze: one `Atmosphere` record (a default in the test scene).
    std::unique_ptr<Muyo::RenderGraph::IGraphBuffer> atmosphereBuffer;
    /// Staging for per-frame geometry (`SetMeshPositions`): the position and meshlet-record copies
    /// the frame's upload node moves into the streams above.
    std::unique_ptr<Muyo::RenderGraph::IGraphBuffer> positionStagingBuffer;
    std::unique_ptr<Muyo::RenderGraph::IGraphBuffer> meshletStagingBuffer;
    /// The sampler heap index the resolve samples with (`HasTextures()`).
    uint32_t samplerIndex = 0;

private:
    std::vector<MeshAssetInfo> meshes_;
    std::vector<RenderNode> nodes_;
    std::vector<MeshletDrawData> candidates_;
    std::vector<MeshletInstance> stagingRecords_;
    std::vector<UploadRange> pendingUploadRanges_;
    std::vector<uint32_t> lastUploadedNodeIds_;
    std::vector<uint32_t> dirtySlots_;
    uint32_t skyCandidateCount_ = 0;
    std::vector<uint32_t> materialFlags_;
    std::vector<MeshletGpuRecord> meshletsCpu_;
    /// The position stream's CPU copy (xyz, 1) and each mesh's vertex copies, for `SetMeshPositions`.
    std::vector<glm::vec4> positionsCpu_;
    std::vector<MeshVertexMap> vertexMaps_;
    std::vector<glm::vec4> positionStaging_;
    std::vector<MeshletGpuRecord> meshletStaging_;
    /// (staging index, stream slot) of each contiguous run to copy; empty when nothing changed.
    std::vector<std::pair<uint32_t, uint32_t>> positionCopyRuns_;
    std::vector<std::pair<uint32_t, uint32_t>> meshletCopyRuns_;
    std::unordered_map<uint32_t, uint32_t> nodeById_;
    std::unordered_map<uint32_t, uint32_t> meshById_;
    std::vector<std::unique_ptr<SceneTexture>> textures_;
    glm::mat4 startViewProjection_{1.0F};
    glm::vec3 startEye_{0.0F};
    uint32_t width_ = 0;
    uint32_t height_ = 0;

    void MarkSubtreeDirty(uint32_t slot);
};

/// A small, deterministic renderable test scene: a 2-meshlet backdrop grid, a
/// cube, a pyramid, a two-level pivot/arm/cube hierarchy and an off-screen node.
SceneDescription MakeRenderableTestScene();
