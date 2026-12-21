#include "opaque_visibility.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <span>
#include <stdexcept>
#include <string>

#include <glm/gtc/matrix_access.hpp>

#include "RenderGraph/RenderGraphBuilder.h"
#include "RenderGraph/RenderGraphNodeContext.h"
#include "VkExtFuncsLoader.h"
#include "VkRenderDevice.h"
#include "scene.h"

using namespace Muyo;
using namespace Muyo::RenderGraph;

namespace
{
std::array<glm::vec4, 6> ExtractReversedZFrustumPlanes(const glm::mat4& viewProjection)
{
    const glm::vec4 row0 = glm::row(viewProjection, 0);
    const glm::vec4 row1 = glm::row(viewProjection, 1);
    const glm::vec4 row2 = glm::row(viewProjection, 2);
    const glm::vec4 row3 = glm::row(viewProjection, 3);
    std::array<glm::vec4, 6> planes = {
        row3 + row0, row3 - row0, row3 + row1, row3 - row1, row2, row3 - row2,
    };
    for (glm::vec4& plane : planes)
    {
        const float length = glm::length(glm::vec3(plane));
        if (length > 0.0F) plane /= length;
    }
    return planes;
}

[[noreturn]] void Fail(const std::string& message) { throw std::runtime_error("rerbr opaque visibility: " + message); }

uint32_t RequiredHeapIndex(RenderGraphNodeContext& context, const char* name, ResourceUsage usage)
{
    const std::optional<uint32_t> index = context.GetHeapIndex(name, usage);
    if (!index.has_value()) Fail(std::string("resource '") + name + "' has no descriptor-heap index");
    return *index;
}
}  // namespace

void AddOpaqueVisibilityPass(RenderGraphBuilder& builder, const VkRenderDevice& device, RenderScene& scene,
                             VkExtent2D extent, const glm::mat4& viewProjection, const glm::vec3& cameraPosition)
{
    if (extent.width == 0 || extent.height == 0) Fail("extent must be non-zero");
    if (!scene.positionsBuffer || !scene.meshletVertexIndicesBuffer || !scene.meshletTrianglesBuffer ||
        !scene.meshletsBuffer || !scene.instancesBuffer || !scene.candidatesBuffer || !scene.stagingBuffer)
    {
        Fail("scene buffers have not been built");
    }
    if (!device.IsMeshShaderEnabled())
    {
        Fail("VK_EXT_mesh_shader meshShader tier is not enabled on this device");
    }
    if (!device.IsDescriptorHeapEnabled())
    {
        Fail("descriptor heap is not enabled on this device");
    }
    const VkPhysicalDeviceMeshShaderPropertiesEXT& meshLimits = device.GetMeshShaderProperties();
    if (meshLimits.maxMeshOutputVertices < RERBR_MESHLET_MAX_VERTICES ||
        meshLimits.maxMeshOutputPrimitives < RERBR_MESHLET_MAX_TRIANGLES)
    {
        Fail("device mesh-shader limits cannot hold the 64v/126t opaque meshlet profile");
    }
    const VkPhysicalDeviceDescriptorHeapPropertiesEXT& heapLimits = device.GetDescriptorHeapProperties();
    if (heapLimits.maxPushDataSize < sizeof(MeshletCullPush) || heapLimits.maxPushDataSize < sizeof(MeshletMeshPush) ||
        heapLimits.maxPushDataSize < sizeof(OpaqueResolvePush))
    {
        Fail("device push-data limit cannot hold the opaque pass blocks");
    }
    if (VkExt::vkCmdDrawMeshTasksIndirectCountEXT == nullptr)
    {
        Fail("vkCmdDrawMeshTasksIndirectCountEXT is not loaded");
    }

    const uint32_t candidateCount = scene.CandidateCount();
    const uint32_t commandCapacity = std::max(1u, candidateCount);
    const std::vector<UploadRange> uploads = scene.PendingUploadRanges();

    builder.ImportResource(RerbrOpaqueVisibility::kPositions, scene.positionsBuffer.get());
    builder.ImportResource(RerbrOpaqueVisibility::kMeshletVertexIndices, scene.meshletVertexIndicesBuffer.get());
    builder.ImportResource(RerbrOpaqueVisibility::kMeshletTriangles, scene.meshletTrianglesBuffer.get());
    builder.ImportResource(RerbrOpaqueVisibility::kMeshlets, scene.meshletsBuffer.get());
    builder.ImportResource(RerbrOpaqueVisibility::kInstances, scene.instancesBuffer.get());
    builder.ImportResource(RerbrOpaqueVisibility::kCandidates, scene.candidatesBuffer.get());

    if (!uploads.empty())
    {
        builder.ImportResource(RerbrOpaqueVisibility::kStaging, scene.stagingBuffer.get());
        RenderGraphNodeCreateInfo upload{};
        upload.nodeName = RerbrOpaqueVisibility::kUploadNode;
        // The copy only moves instance records. Keep it on the graphics queue:
        // Muyo's current COPY-queue segment emits a descriptor-heap read barrier
        // that NVIDIA's validation rejects on a transfer-only queue (observed
        // with 39b83a9 on RTX 3060); the graph still orders it before the cull.
        upload.queueType = QueueType::GRAPHICS;
        upload.resourceUses = {
            {.handle = ResourceHandle(RerbrOpaqueVisibility::kStaging),
             .io = ResourceIOType::READ,
             .usage = ResourceUsage::TRANSFER_SOURCE,
             .kind = ResourceKind::BUFFER},
            {.handle = ResourceHandle(RerbrOpaqueVisibility::kInstances),
             .io = ResourceIOType::TRANSFER_WRITE,
             .usage = ResourceUsage::TRANSFER_DEST,
             .kind = ResourceKind::BUFFER},
        };
        upload.execute = [uploads](RenderGraphNodeContext& context)
        {
            const auto* staging = context.GetResource<IGraphBuffer>(RerbrOpaqueVisibility::kStaging);
            const auto* instances = context.GetResource<IGraphBuffer>(RerbrOpaqueVisibility::kInstances);
            if (staging == nullptr || instances == nullptr) Fail("sparse upload buffers did not resolve");
            for (const UploadRange& range : uploads)
            {
                VkBufferCopy copy{};
                copy.srcOffset = static_cast<VkDeviceSize>(range.sourceRecord) * sizeof(MeshletInstance);
                copy.dstOffset = static_cast<VkDeviceSize>(range.destinationNode) * sizeof(MeshletInstance);
                copy.size = sizeof(MeshletInstance);
                vkCmdCopyBuffer(context.commandBuffer, staging->buffer(), instances->buffer(), 1, &copy);
            }
        };
        builder.AddNode(upload);
    }

    builder.AddResource(RerbrOpaqueVisibility::kDrawCommands,
                        BufferResourceDesc{
                            .count = commandCapacity,
                            .stride = sizeof(MeshTaskCommand),
                            .usage = VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                     VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                            .memoryProperties = GraphMemoryUsage::GpuOnly,
                        });
    builder.AddResource(RerbrOpaqueVisibility::kDrawCount,
                        BufferResourceDesc{
                            .count = 1,
                            .stride = sizeof(uint32_t),
                            .usage = VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                     VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                                     VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                            .memoryProperties = GraphMemoryUsage::GpuOnly,
                        });
    builder.AddResource(RerbrOpaqueVisibility::kDrawData,
                        BufferResourceDesc{
                            .count = commandCapacity,
                            .stride = sizeof(MeshletDrawData),
                            .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                                     VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                            .memoryProperties = GraphMemoryUsage::GpuOnly,
                        });

    builder.AddResource(RerbrOpaqueVisibility::kVisibilityMeshlet,
                        ImageResourceDesc{
                            .format = VK_FORMAT_R32_UINT,
                            .extent = extent,
                            .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                                     VK_IMAGE_USAGE_STORAGE_BIT,
                        });
    builder.AddResource(RerbrOpaqueVisibility::kVisibilityTriangle,
                        ImageResourceDesc{
                            .format = VK_FORMAT_R32_UINT,
                            .extent = extent,
                            .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                                     VK_IMAGE_USAGE_STORAGE_BIT,
                        });
    builder.AddResource(RerbrOpaqueVisibility::kVisibilityDepth,
                        ImageResourceDesc{
                            .format = VK_FORMAT_D32_SFLOAT,
                            .extent = extent,
                            .usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                        });
    builder.AddResource(RerbrOpaqueVisibility::kColor,
                        ImageResourceDesc{
                            .format = VK_FORMAT_R32G32B32A32_SFLOAT,
                            .extent = extent,
                            .usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                        });

    const std::array<glm::vec4, 6> frustumPlanes = ExtractReversedZFrustumPlanes(viewProjection);
    const glm::vec4 camera(cameraPosition, 1.0F);

    RenderGraphNodeCreateInfo cull{};
    cull.nodeName = RerbrOpaqueVisibility::kCullNode;
    cull.queueType = QueueType::COMPUTE;
    cull.resourceUses = {
        {.handle = ResourceHandle(RerbrOpaqueVisibility::kCandidates),
         .io = ResourceIOType::READ,
         .usage = ResourceUsage::STORAGE_BUFFER,
         .kind = ResourceKind::BUFFER},
        {.handle = ResourceHandle(RerbrOpaqueVisibility::kInstances),
         .io = ResourceIOType::READ,
         .usage = ResourceUsage::STORAGE_BUFFER,
         .kind = ResourceKind::BUFFER},
        {.handle = ResourceHandle(RerbrOpaqueVisibility::kMeshlets),
         .io = ResourceIOType::READ,
         .usage = ResourceUsage::STORAGE_BUFFER,
         .kind = ResourceKind::BUFFER},
        {.handle = ResourceHandle(RerbrOpaqueVisibility::kDrawCommands),
         .io = ResourceIOType::WRITE,
         .usage = ResourceUsage::DRAW_COMMAND_BUFFER,
         .kind = ResourceKind::BUFFER},
        {.handle = ResourceHandle(RerbrOpaqueVisibility::kDrawCount),
         .io = ResourceIOType::READ_WRITE,
         .usage = ResourceUsage::DRAW_COMMAND_BUFFER,
         .kind = ResourceKind::BUFFER},
        {.handle = ResourceHandle(RerbrOpaqueVisibility::kDrawData),
         .io = ResourceIOType::WRITE,
         .usage = ResourceUsage::STORAGE_BUFFER,
         .kind = ResourceKind::BUFFER},
    };
    cull.shaderNames = {"rerbrOpaqueCull.comp.heap"};
    cull.execute = [frustumPlanes, camera, candidateCount, commandCapacity](RenderGraphNodeContext& context)
    {
        const auto* count = context.GetResource<IGraphBuffer>(RerbrOpaqueVisibility::kDrawCount);
        if (count == nullptr) Fail("draw-count resource does not resolve as a buffer");
        vkCmdFillBuffer(context.commandBuffer, count->buffer(), 0, sizeof(uint32_t), 0);
        VkMemoryBarrier2 fillBarrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
        fillBarrier.srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
        fillBarrier.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        fillBarrier.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
        fillBarrier.dstAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT;
        VkDependencyInfo dependency{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        dependency.memoryBarrierCount = 1;
        dependency.pMemoryBarriers = &fillBarrier;
        vkCmdPipelineBarrier2(context.commandBuffer, &dependency);

        MeshletCullPush push{};
        for (size_t plane = 0; plane < frustumPlanes.size(); ++plane) push.frustumPlanes[plane] = frustumPlanes[plane];
        push.cameraPosition = camera;
        push.candidates =
            glm::uvec2(RequiredHeapIndex(context, RerbrOpaqueVisibility::kCandidates, ResourceUsage::STORAGE_BUFFER), 0);
        push.instances =
            glm::uvec2(RequiredHeapIndex(context, RerbrOpaqueVisibility::kInstances, ResourceUsage::STORAGE_BUFFER), 0);
        push.meshlets =
            glm::uvec2(RequiredHeapIndex(context, RerbrOpaqueVisibility::kMeshlets, ResourceUsage::STORAGE_BUFFER), 0);
        push.commands = glm::uvec2(
            RequiredHeapIndex(context, RerbrOpaqueVisibility::kDrawCommands, ResourceUsage::DRAW_COMMAND_BUFFER), 0);
        push.count = glm::uvec2(
            RequiredHeapIndex(context, RerbrOpaqueVisibility::kDrawCount, ResourceUsage::DRAW_COMMAND_BUFFER), 0);
        push.drawData =
            glm::uvec2(RequiredHeapIndex(context, RerbrOpaqueVisibility::kDrawData, ResourceUsage::STORAGE_BUFFER), 0);
        push.candidateCount = candidateCount;
        push.maxCommands = commandCapacity;
        context.PushData(0, std::as_bytes(std::span{&push, 1}));
        if (candidateCount == 0) return;

        constexpr uint32_t kThreads = 256;
        const uint32_t groups = candidateCount / kThreads + (candidateCount % kThreads != 0 ? 1u : 0u);
        vkCmdDispatch(context.commandBuffer, groups, 1, 1);
    };

    RenderGraphNodeCreateInfo mesh{};
    mesh.nodeName = RerbrOpaqueVisibility::kMeshNode;
    mesh.queueType = QueueType::GRAPHICS;
    mesh.resourceUses = {
        {.handle = ResourceHandle(RerbrOpaqueVisibility::kPositions),
         .io = ResourceIOType::READ,
         .usage = ResourceUsage::STORAGE_BUFFER,
         .kind = ResourceKind::BUFFER},
        {.handle = ResourceHandle(RerbrOpaqueVisibility::kMeshletVertexIndices),
         .io = ResourceIOType::READ,
         .usage = ResourceUsage::STORAGE_BUFFER,
         .kind = ResourceKind::BUFFER},
        {.handle = ResourceHandle(RerbrOpaqueVisibility::kMeshletTriangles),
         .io = ResourceIOType::READ,
         .usage = ResourceUsage::STORAGE_BUFFER,
         .kind = ResourceKind::BUFFER},
        {.handle = ResourceHandle(RerbrOpaqueVisibility::kMeshlets),
         .io = ResourceIOType::READ,
         .usage = ResourceUsage::STORAGE_BUFFER,
         .kind = ResourceKind::BUFFER},
        {.handle = ResourceHandle(RerbrOpaqueVisibility::kInstances),
         .io = ResourceIOType::READ,
         .usage = ResourceUsage::STORAGE_BUFFER,
         .kind = ResourceKind::BUFFER},
        {.handle = ResourceHandle(RerbrOpaqueVisibility::kDrawData),
         .io = ResourceIOType::READ,
         .usage = ResourceUsage::STORAGE_BUFFER,
         .kind = ResourceKind::BUFFER},
        {.handle = ResourceHandle(RerbrOpaqueVisibility::kDrawCommands),
         .io = ResourceIOType::READ,
         .usage = ResourceUsage::INDIRECT_BUFFER,
         .kind = ResourceKind::BUFFER},
        {.handle = ResourceHandle(RerbrOpaqueVisibility::kDrawCount),
         .io = ResourceIOType::READ,
         .usage = ResourceUsage::INDIRECT_BUFFER,
         .kind = ResourceKind::BUFFER},
        {.handle = ResourceHandle(RerbrOpaqueVisibility::kVisibilityMeshlet),
         .io = ResourceIOType::WRITE,
         .usage = ResourceUsage::COLOR_ATTACHMENT,
         .kind = ResourceKind::IMAGE},
        {.handle = ResourceHandle(RerbrOpaqueVisibility::kVisibilityTriangle),
         .io = ResourceIOType::WRITE,
         .usage = ResourceUsage::COLOR_ATTACHMENT,
         .kind = ResourceKind::IMAGE},
        {.handle = ResourceHandle(RerbrOpaqueVisibility::kVisibilityDepth),
         .io = ResourceIOType::WRITE,
         .usage = ResourceUsage::DEPTH_STENCIL_ATTACHMENT,
         .kind = ResourceKind::IMAGE},
    };
    mesh.shaderNames = {"rerbrOpaqueVisibility.mesh.heap", "rerbrOpaqueVisibility.frag"};
    mesh.psoDesc = {
        .rasterState = {.cullMode = CullMode::NONE},
        .depthStencilState = {.depthTestEnable = true,
                              .depthWriteEnable = true,
                              .depthCompare = CompareOp::GREATER,
                              .stencilEnable = false},
        .blendState = {.attachmentCount = 2,
                       .attachments = {{{.blendEnable = false,
                                         .colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                                                           VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT},
                                        {.blendEnable = false,
                                         .colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                                                           VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT}}}},
    };
    VkClearValue idClear{};
    idClear.color.uint32[0] = RERBR_VISIBILITY_BACKGROUND;
    idClear.color.uint32[1] = RERBR_VISIBILITY_BACKGROUND;
    idClear.color.uint32[2] = RERBR_VISIBILITY_BACKGROUND;
    idClear.color.uint32[3] = RERBR_VISIBILITY_BACKGROUND;
    mesh.attachmentClearValues = {idClear, idClear};
    mesh.depthStencilClearValue = VkClearDepthStencilValue{.depth = 0.0F, .stencil = 0};
    mesh.execute = [viewProjection, candidateCount](RenderGraphNodeContext& context)
    {
        MeshletMeshPush push{};
        push.viewProj = viewProjection;
        push.drawData =
            glm::uvec2(RequiredHeapIndex(context, RerbrOpaqueVisibility::kDrawData, ResourceUsage::STORAGE_BUFFER), 0);
        push.instances =
            glm::uvec2(RequiredHeapIndex(context, RerbrOpaqueVisibility::kInstances, ResourceUsage::STORAGE_BUFFER), 0);
        push.meshlets =
            glm::uvec2(RequiredHeapIndex(context, RerbrOpaqueVisibility::kMeshlets, ResourceUsage::STORAGE_BUFFER), 0);
        push.meshletVertexIndices = glm::uvec2(
            RequiredHeapIndex(context, RerbrOpaqueVisibility::kMeshletVertexIndices, ResourceUsage::STORAGE_BUFFER), 0);
        push.meshletTriangles = glm::uvec2(
            RequiredHeapIndex(context, RerbrOpaqueVisibility::kMeshletTriangles, ResourceUsage::STORAGE_BUFFER), 0);
        push.positions =
            glm::uvec2(RequiredHeapIndex(context, RerbrOpaqueVisibility::kPositions, ResourceUsage::STORAGE_BUFFER), 0);
        context.PushData(0, std::as_bytes(std::span{&push, 1}));
        if (candidateCount == 0) return;

        const auto* commands = context.GetResource<IGraphBuffer>(RerbrOpaqueVisibility::kDrawCommands);
        const auto* count = context.GetResource<IGraphBuffer>(RerbrOpaqueVisibility::kDrawCount);
        if (commands == nullptr || count == nullptr) Fail("indirect mesh-task buffers do not resolve as buffers");
        VkExt::vkCmdDrawMeshTasksIndirectCountEXT(context.commandBuffer, commands->buffer(), 0, count->buffer(), 0,
                                                  candidateCount, sizeof(VkDrawMeshTasksIndirectCommandEXT));
    };

    RenderGraphNodeCreateInfo resolve{};
    resolve.nodeName = RerbrOpaqueVisibility::kResolveNode;
    resolve.queueType = QueueType::COMPUTE;
    resolve.resourceUses = {
        {.handle = ResourceHandle(RerbrOpaqueVisibility::kVisibilityMeshlet),
         .io = ResourceIOType::READ_WRITE,
         .usage = ResourceUsage::STORAGE_IMAGE,
         .kind = ResourceKind::IMAGE},
        {.handle = ResourceHandle(RerbrOpaqueVisibility::kVisibilityTriangle),
         .io = ResourceIOType::READ_WRITE,
         .usage = ResourceUsage::STORAGE_IMAGE,
         .kind = ResourceKind::IMAGE},
        {.handle = ResourceHandle(RerbrOpaqueVisibility::kMeshlets),
         .io = ResourceIOType::READ,
         .usage = ResourceUsage::STORAGE_BUFFER,
         .kind = ResourceKind::BUFFER},
        {.handle = ResourceHandle(RerbrOpaqueVisibility::kMeshletVertexIndices),
         .io = ResourceIOType::READ,
         .usage = ResourceUsage::STORAGE_BUFFER,
         .kind = ResourceKind::BUFFER},
        {.handle = ResourceHandle(RerbrOpaqueVisibility::kMeshletTriangles),
         .io = ResourceIOType::READ,
         .usage = ResourceUsage::STORAGE_BUFFER,
         .kind = ResourceKind::BUFFER},
        {.handle = ResourceHandle(RerbrOpaqueVisibility::kPositions),
         .io = ResourceIOType::READ,
         .usage = ResourceUsage::STORAGE_BUFFER,
         .kind = ResourceKind::BUFFER},
        {.handle = ResourceHandle(RerbrOpaqueVisibility::kInstances),
         .io = ResourceIOType::READ,
         .usage = ResourceUsage::STORAGE_BUFFER,
         .kind = ResourceKind::BUFFER},
        {.handle = ResourceHandle(RerbrOpaqueVisibility::kColor),
         .io = ResourceIOType::READ_WRITE,
         .usage = ResourceUsage::STORAGE_IMAGE,
         .kind = ResourceKind::IMAGE},
    };
    resolve.shaderNames = {"rerbrOpaqueResolve.comp.heap"};
    resolve.execute = [extent](RenderGraphNodeContext& context)
    {
        OpaqueResolvePush push{};
        push.visibilityMeshlet =
            glm::uvec2(RequiredHeapIndex(context, RerbrOpaqueVisibility::kVisibilityMeshlet, ResourceUsage::STORAGE_IMAGE), 0);
        push.visibilityTriangle = glm::uvec2(
            RequiredHeapIndex(context, RerbrOpaqueVisibility::kVisibilityTriangle, ResourceUsage::STORAGE_IMAGE), 0);
        push.meshlets =
            glm::uvec2(RequiredHeapIndex(context, RerbrOpaqueVisibility::kMeshlets, ResourceUsage::STORAGE_BUFFER), 0);
        push.meshletVertexIndices = glm::uvec2(
            RequiredHeapIndex(context, RerbrOpaqueVisibility::kMeshletVertexIndices, ResourceUsage::STORAGE_BUFFER), 0);
        push.meshletTriangles = glm::uvec2(
            RequiredHeapIndex(context, RerbrOpaqueVisibility::kMeshletTriangles, ResourceUsage::STORAGE_BUFFER), 0);
        push.positions =
            glm::uvec2(RequiredHeapIndex(context, RerbrOpaqueVisibility::kPositions, ResourceUsage::STORAGE_BUFFER), 0);
        push.instances =
            glm::uvec2(RequiredHeapIndex(context, RerbrOpaqueVisibility::kInstances, ResourceUsage::STORAGE_BUFFER), 0);
        push.color = glm::uvec2(RequiredHeapIndex(context, RerbrOpaqueVisibility::kColor, ResourceUsage::STORAGE_IMAGE), 0);
        push.width = extent.width;
        push.height = extent.height;
        context.PushData(0, std::as_bytes(std::span{&push, 1}));
        vkCmdDispatch(context.commandBuffer, (extent.width + 7) / 8, (extent.height + 7) / 8, 1);
    };

    builder.AddNode(cull);
    builder.AddNode(mesh);
    builder.AddNode(resolve);
    if (!uploads.empty()) builder.AddDependency(RerbrOpaqueVisibility::kUploadNode, RerbrOpaqueVisibility::kCullNode);
    builder.AddDependency(RerbrOpaqueVisibility::kCullNode, RerbrOpaqueVisibility::kMeshNode);
    builder.AddDependency(RerbrOpaqueVisibility::kMeshNode, RerbrOpaqueVisibility::kResolveNode);
}
