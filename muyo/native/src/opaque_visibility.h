#pragma once

#include <glm/glm.hpp>
#include <vulkan/vulkan.h>

class OpaqueScene;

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
inline constexpr const char* kDrawCommands = "RerbrOpaqueDrawCommands";
inline constexpr const char* kDrawCount = "RerbrOpaqueDrawCount";
inline constexpr const char* kDrawData = "RerbrOpaqueDrawData";
inline constexpr const char* kVisibilityMeshlet = "RerbrOpaqueVisibilityMeshlet";
inline constexpr const char* kVisibilityTriangle = "RerbrOpaqueVisibilityTriangle";
inline constexpr const char* kVisibilityDepth = "RerbrOpaqueVisibilityDepth";
inline constexpr const char* kCullNode = "RerbrOpaqueMeshletCull";
inline constexpr const char* kMeshNode = "RerbrOpaqueVisibility";
}  // namespace RerbrOpaqueVisibility

/// Declare the opaque GPU-driven geometry graph: compute cull -> GPU-written
/// indirect mesh-task commands/count -> mesh shader -> visibility ID/depth.
void AddOpaqueVisibilityPass(Muyo::RenderGraph::RenderGraphBuilder& builder, const Muyo::VkRenderDevice& device,
                             OpaqueScene& scene, VkExtent2D extent, const glm::mat4& viewProjection,
                             const glm::vec3& cameraPosition);
