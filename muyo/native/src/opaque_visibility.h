#pragma once

#include <glm/glm.hpp>
#include <vulkan/vulkan.h>

class RenderScene;

namespace Muyo
{
class VkRenderDevice;
namespace RenderGraph
{
class RenderGraphBuilder;
}
}  // namespace Muyo

namespace RerbrOpaqueVisibility
{
inline constexpr const char* kPositions = "RerbrOpaquePositions";
inline constexpr const char* kMeshletVertexIndices = "RerbrOpaqueMeshletVertexIndices";
inline constexpr const char* kMeshletTriangles = "RerbrOpaqueMeshletTriangles";
inline constexpr const char* kMeshlets = "RerbrOpaqueMeshlets";
inline constexpr const char* kInstances = "RerbrOpaqueInstances";
inline constexpr const char* kCandidates = "RerbrOpaqueCandidates";
inline constexpr const char* kStaging = "RerbrOpaqueInstanceStaging";
inline constexpr const char* kDrawCommands = "RerbrOpaqueDrawCommands";
inline constexpr const char* kDrawCount = "RerbrOpaqueDrawCount";
inline constexpr const char* kDrawData = "RerbrOpaqueDrawData";
inline constexpr const char* kVisibilityMeshlet = "RerbrOpaqueVisibilityMeshlet";
inline constexpr const char* kVisibilityTriangle = "RerbrOpaqueVisibilityTriangle";
inline constexpr const char* kVisibilityDepth = "RerbrOpaqueVisibilityDepth";
inline constexpr const char* kColor = "RerbrOpaqueColor";
inline constexpr const char* kUploadNode = "RerbrOpaqueSparseInstanceUpload";
inline constexpr const char* kCullNode = "RerbrOpaqueMeshletCull";
inline constexpr const char* kMeshNode = "RerbrOpaqueVisibility";
inline constexpr const char* kResolveNode = "RerbrOpaqueResolve";
}  // namespace RerbrOpaqueVisibility

/// Declare one opaque frame graph over the persistent scene buffers:
/// optional sparse instance COPY -> compute cull -> GPU-written indirect
/// mesh-task count -> mesh-shader visibility buffer -> compute colour resolve.
void AddOpaqueVisibilityPass(Muyo::RenderGraph::RenderGraphBuilder& builder, const Muyo::VkRenderDevice& device,
                             RenderScene& scene, VkExtent2D extent, const glm::mat4& viewProjection,
                             const glm::vec3& cameraPosition);
