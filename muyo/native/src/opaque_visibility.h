#pragma once

#include <array>
#include <memory>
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
inline constexpr const char* kColors = "RerbrOpaqueColors";
inline constexpr const char* kUv0 = "RerbrOpaqueUv0";
inline constexpr const char* kUv1 = "RerbrOpaqueUv1";
inline constexpr const char* kMaterials = "RerbrOpaqueMaterials";
inline constexpr const char* kTextureTable = "RerbrOpaqueTextureTable";
inline constexpr const char* kAtmosphere = "RerbrOpaqueAtmosphere";
inline constexpr const char* kMeshletTriangles = "RerbrOpaqueMeshletTriangles";
inline constexpr const char* kMeshlets = "RerbrOpaqueMeshlets";
inline constexpr const char* kInstances = "RerbrOpaqueInstances";
inline constexpr const char* kCandidates = "RerbrOpaqueCandidates";
inline constexpr const char* kStaging = "RerbrOpaqueInstanceStaging";
inline constexpr const char* kPositionStaging = "RerbrOpaquePositionStaging";
inline constexpr const char* kMeshletStaging = "RerbrOpaqueMeshletStaging";
inline constexpr const char* kDrawCommands = "RerbrOpaqueDrawCommands";
inline constexpr const char* kDrawCount = "RerbrOpaqueDrawCount";
inline constexpr const char* kDrawData = "RerbrOpaqueDrawData";
inline constexpr const char* kSkyDrawCommands = "RerbrOpaqueSkyDrawCommands";
inline constexpr const char* kSkyDrawCount = "RerbrOpaqueSkyDrawCount";
inline constexpr const char* kSkyDrawData = "RerbrOpaqueSkyDrawData";
inline constexpr const char* kCutoutDrawCommands = "RerbrOpaqueCutoutDrawCommands";
inline constexpr const char* kCutoutDrawCount = "RerbrOpaqueCutoutDrawCount";
inline constexpr const char* kCutoutDrawData = "RerbrOpaqueCutoutDrawData";
inline constexpr const char* kVisibilityMeshlet = "RerbrOpaqueVisibilityMeshlet";
inline constexpr const char* kVisibilityTriangle = "RerbrOpaqueVisibilityTriangle";
inline constexpr const char* kVisibilityDepth = "RerbrOpaqueVisibilityDepth";
inline constexpr const char* kColor = "RerbrOpaqueColor";
inline constexpr const char* kUploadNode = "RerbrOpaqueSparseInstanceUpload";
inline constexpr const char* kCullNode = "RerbrOpaqueMeshletCull";
inline constexpr const char* kMeshNode = "RerbrOpaqueVisibility";
inline constexpr const char* kSkyMeshNode = "RerbrOpaqueVisibilitySky";
inline constexpr const char* kCutoutNode = "RerbrOpaqueVisibilityCutout";
inline constexpr const char* kResolveNode = "RerbrOpaqueResolve";
}  // namespace RerbrOpaqueVisibility

/// World-space inward frustum planes of a reversed-Z [0, 1] view-projection;
/// the opaque pass pushes the same planes to the cull shader.
std::array<glm::vec4, 6> ExtractReversedZFrustumPlanes(const glm::mat4& viewProjection);

/// The camera one execution of the frame graph sees. The nodes read it when
/// they execute, so a graph declared once renders every frame: the caller
/// updates it between executions and never rebuilds the graph.
struct FrameView
{
    glm::mat4 viewProjection{1.0F};
    glm::vec3 eye{0.0F};
};

/// Declare one opaque frame graph over the persistent scene buffers:
/// sparse instance COPY (the scene's pending ranges when the node executes)
/// -> compute cull -> GPU-written indirect mesh-task count -> mesh-shader
/// visibility buffer (opaque, sky, then alpha-tested cut-out) -> compute
/// colour resolve.
void AddOpaqueVisibilityPass(Muyo::RenderGraph::RenderGraphBuilder& builder, const Muyo::VkRenderDevice& device,
                             RenderScene& scene, VkExtent2D extent, const std::shared_ptr<FrameView>& view);
