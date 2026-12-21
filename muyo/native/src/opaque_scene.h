#pragma once

#include <cstdint>
#include <glm/glm.hpp>
#include <memory>
#include <vector>

#include "RenderGraph/RenderGraphResources.h"
#include "shared/RenderGraph/Meshlets.h"

/// CPU-side opaque meshlet scene and its GPU upload buffers. This is the
/// ReRBR-owned replacement for the reference slice's MeshletScene; it speaks
/// only to Muyo's graph resource interfaces.
class OpaqueScene
{
public:
    std::vector<glm::vec4> positions;
    std::vector<uint32_t> meshletVertexIndices;
    std::vector<uint32_t> meshletTriangles;
    std::vector<MeshletGpuRecord> meshlets;
    std::vector<MeshletInstance> instances;
    std::vector<MeshletDrawData> candidates;

    std::unique_ptr<Muyo::RenderGraph::IGraphBuffer> positionsBuffer;
    std::unique_ptr<Muyo::RenderGraph::IGraphBuffer> meshletVertexIndicesBuffer;
    std::unique_ptr<Muyo::RenderGraph::IGraphBuffer> meshletTrianglesBuffer;
    std::unique_ptr<Muyo::RenderGraph::IGraphBuffer> meshletsBuffer;
    std::unique_ptr<Muyo::RenderGraph::IGraphBuffer> instancesBuffer;
    std::unique_ptr<Muyo::RenderGraph::IGraphBuffer> candidatesBuffer;

    /// Add an opaque quad meshlet in the XY plane at `z`, using instance 0.
    /// All test geometry is double-sided; later slices add real material flags.
    uint32_t AddQuad(glm::vec2 center, float halfWidth, float halfHeight, float z, uint32_t flags);

    /// Upload all CPU streams through the graph allocator. Buffers become
    /// immutable inputs for the graph and stay owned by this scene.
    void Upload(Muyo::RenderGraph::IGraphResourceAllocator& allocator);
};

/// Three opaque meshlets: a backdrop, a foreground quad and one off-screen quad.
/// GPU culling must emit exactly the first two candidates.
OpaqueScene MakeTestOpaqueScene();
