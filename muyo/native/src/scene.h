#pragma once

#include <cstdint>
#include <glm/glm.hpp>
#include <memory>
#include <optional>
#include <unordered_map>
#include <vector>

#include "RenderGraph/RenderGraphResources.h"
#include "mesh_preprocess.h"
#include "shared/RenderGraph/Meshlets.h"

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
    void Build(const SceneDescription& description, Muyo::RenderGraph::IGraphResourceAllocator& allocator);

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

    const RenderNode& Node(uint32_t nodeId) const;
    const MeshAssetInfo& Mesh(uint32_t meshId) const;
    const std::vector<MeshAssetInfo>& Meshes() const { return meshes_; }
    const std::vector<RenderNode>& Nodes() const { return nodes_; }
    const std::vector<MeshletDrawData>& Candidates() const { return candidates_; }
    const std::vector<UploadRange>& PendingUploadRanges() const { return pendingUploadRanges_; }
    const std::vector<uint32_t>& LastUploadedNodeIds() const { return lastUploadedNodeIds_; }
    const std::vector<MeshletInstance>& StagingRecords() const { return stagingRecords_; }
    uint32_t CandidateCount() const { return static_cast<uint32_t>(candidates_.size()); }

    // Persistent, GPU-resident inputs imported by the opaque frame pass.
    std::unique_ptr<Muyo::RenderGraph::IGraphBuffer> positionsBuffer;
    std::unique_ptr<Muyo::RenderGraph::IGraphBuffer> meshletVertexIndicesBuffer;
    std::unique_ptr<Muyo::RenderGraph::IGraphBuffer> meshletTrianglesBuffer;
    std::unique_ptr<Muyo::RenderGraph::IGraphBuffer> meshletsBuffer;
    std::unique_ptr<Muyo::RenderGraph::IGraphBuffer> instancesBuffer;
    std::unique_ptr<Muyo::RenderGraph::IGraphBuffer> candidatesBuffer;
    std::unique_ptr<Muyo::RenderGraph::IGraphBuffer> stagingBuffer;

private:
    std::vector<MeshAssetInfo> meshes_;
    std::vector<RenderNode> nodes_;
    std::vector<MeshletDrawData> candidates_;
    std::vector<MeshletInstance> stagingRecords_;
    std::vector<UploadRange> pendingUploadRanges_;
    std::vector<uint32_t> lastUploadedNodeIds_;
    std::vector<uint32_t> dirtySlots_;
    std::unordered_map<uint32_t, uint32_t> nodeById_;
    std::unordered_map<uint32_t, uint32_t> meshById_;

    void MarkSubtreeDirty(uint32_t slot);
};

/// A small, deterministic renderable test scene: a 2-meshlet backdrop grid, a
/// cube, a pyramid, a two-level pivot/arm/cube hierarchy and an off-screen node.
SceneDescription MakeRenderableTestScene();
