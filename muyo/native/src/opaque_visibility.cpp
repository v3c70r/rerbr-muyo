#include "opaque_visibility.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <iostream>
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

namespace
{
[[noreturn]] void Fail(const std::string& message) { throw std::runtime_error("rerbr opaque visibility: " + message); }

uint32_t RequiredHeapIndex(RenderGraphNodeContext& context, const char* name, ResourceUsage usage)
{
    const std::optional<uint32_t> index = context.GetHeapIndex(name, usage);
    if (!index.has_value()) Fail(std::string("resource '") + name + "' has no descriptor-heap index");
    return *index;
}

glm::uvec2 HeapIndex2(RenderGraphNodeContext& context, const char* name, ResourceUsage usage)
{
    return glm::uvec2(RequiredHeapIndex(context, name, usage), 0);
}

ResourceUse BufferUse(const char* handle, ResourceIOType io, ResourceUsage usage)
{
    return {.handle = ResourceHandle(handle), .io = io, .usage = usage, .kind = ResourceKind::BUFFER};
}
ResourceUse ImageUse(const char* handle, ResourceIOType io, ResourceUsage usage)
{
    return {.handle = ResourceHandle(handle), .io = io, .usage = usage, .kind = ResourceKind::IMAGE};
}
}  // namespace

void AddOpaqueVisibilityPass(RenderGraphBuilder& builder, const VkRenderDevice& device, RenderScene& scene,
                             VkExtent2D extent, const std::shared_ptr<FrameView>& view)
{
    if (extent.width == 0 || extent.height == 0) Fail("extent must be non-zero");
    if (!scene.positionsBuffer || !scene.meshletTrianglesBuffer || !scene.meshletsBuffer || !scene.instancesBuffer ||
        !scene.candidatesBuffer || !scene.stagingBuffer)
    {
        Fail("scene buffers have not been built");
    }
    if (!scene.colorsBuffer || !scene.uv0Buffer || !scene.uv1Buffer || !scene.materialsBuffer ||
        !scene.textureTableBuffer)
    {
        Fail("scene attribute or material buffers have not been built");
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
    // A cut-out mesh task covers one 64-triangle slice (the stage emits unshared vertices); a 126-triangle
    // meshlet takes two, so every candidate could take two.
    const uint32_t cutoutCapacity = std::max(1u, candidateCount * 2u);
    builder.ImportResource(RerbrOpaqueVisibility::kPositions, scene.positionsBuffer.get());
    builder.ImportResource(RerbrOpaqueVisibility::kPositionStaging, scene.positionStagingBuffer.get());
    builder.ImportResource(RerbrOpaqueVisibility::kMeshletStaging, scene.meshletStagingBuffer.get());
    builder.ImportResource(RerbrOpaqueVisibility::kMeshletTriangles, scene.meshletTrianglesBuffer.get());
    builder.ImportResource(RerbrOpaqueVisibility::kMeshlets, scene.meshletsBuffer.get());
    builder.ImportResource(RerbrOpaqueVisibility::kInstances, scene.instancesBuffer.get());
    builder.ImportResource(RerbrOpaqueVisibility::kCandidates, scene.candidatesBuffer.get());
    builder.ImportResource(RerbrOpaqueVisibility::kColors, scene.colorsBuffer.get());
    builder.ImportResource(RerbrOpaqueVisibility::kUv0, scene.uv0Buffer.get());
    builder.ImportResource(RerbrOpaqueVisibility::kUv1, scene.uv1Buffer.get());
    builder.ImportResource(RerbrOpaqueVisibility::kMaterials, scene.materialsBuffer.get());
    builder.ImportResource(RerbrOpaqueVisibility::kTextureTable, scene.textureTableBuffer.get());
    builder.ImportResource(RerbrOpaqueVisibility::kAtmosphere, scene.atmosphereBuffer.get());

    // The upload node is always declared: it copies whatever ranges are
    // pending when it executes (none in a frame that changed nothing).
    if (true)
    {
        builder.ImportResource(RerbrOpaqueVisibility::kStaging, scene.stagingBuffer.get());
        RenderGraphNodeCreateInfo upload{};
        upload.nodeName = RerbrOpaqueVisibility::kUploadNode;
        // The copies move instance records, and the per-frame geometry the host rewrote
        // (`RenderScene::SetMeshPositions`): position runs and the meshlet records whose bounds were
        // refreshed. Keep them on the graphics queue: Muyo's current COPY-queue segment emits a
        // descriptor-heap read barrier that NVIDIA's validation rejects on a transfer-only queue
        // (observed with 39b83a9 on RTX 3060); the graph still orders it before the cull.
        upload.queueType = QueueType::GRAPHICS;
        upload.resourceUses = {
            BufferUse(RerbrOpaqueVisibility::kStaging, ResourceIOType::READ, ResourceUsage::TRANSFER_SOURCE),
            BufferUse(RerbrOpaqueVisibility::kInstances, ResourceIOType::TRANSFER_WRITE, ResourceUsage::TRANSFER_DEST),
            BufferUse(RerbrOpaqueVisibility::kPositionStaging, ResourceIOType::READ, ResourceUsage::TRANSFER_SOURCE),
            BufferUse(RerbrOpaqueVisibility::kPositions, ResourceIOType::TRANSFER_WRITE, ResourceUsage::TRANSFER_DEST),
            BufferUse(RerbrOpaqueVisibility::kMeshletStaging, ResourceIOType::READ, ResourceUsage::TRANSFER_SOURCE),
            BufferUse(RerbrOpaqueVisibility::kMeshlets, ResourceIOType::TRANSFER_WRITE, ResourceUsage::TRANSFER_DEST),
        };
        upload.execute = [&scene](RenderGraphNodeContext& context)
        {
            const auto* staging = context.GetResource<IGraphBuffer>(RerbrOpaqueVisibility::kStaging);
            const auto* instances = context.GetResource<IGraphBuffer>(RerbrOpaqueVisibility::kInstances);
            if (staging == nullptr || instances == nullptr) Fail("sparse upload buffers did not resolve");
            const auto* positionStaging = context.GetResource<IGraphBuffer>(RerbrOpaqueVisibility::kPositionStaging);
            const auto* positions = context.GetResource<IGraphBuffer>(RerbrOpaqueVisibility::kPositions);
            const auto* meshletStaging = context.GetResource<IGraphBuffer>(RerbrOpaqueVisibility::kMeshletStaging);
            const auto* meshlets = context.GetResource<IGraphBuffer>(RerbrOpaqueVisibility::kMeshlets);
            if (positionStaging == nullptr || positions == nullptr || meshletStaging == nullptr || meshlets == nullptr)
            {
                Fail("geometry staging buffers did not resolve");
            }
            std::vector<VkBufferCopy> copies;
            for (const UploadRange& range : scene.PendingUploadRanges())
            {
                VkBufferCopy& copy = copies.emplace_back();
                copy.srcOffset = static_cast<VkDeviceSize>(range.sourceRecord) * sizeof(MeshletInstance);
                copy.dstOffset = static_cast<VkDeviceSize>(range.destinationNode) * sizeof(MeshletInstance);
                copy.size = sizeof(MeshletInstance);
            }
            if (!copies.empty())
            {
                vkCmdCopyBuffer(context.commandBuffer, staging->buffer(), instances->buffer(),
                                static_cast<uint32_t>(copies.size()), copies.data());
            }
            copies.clear();
            // Position runs: each run copies from its staging index to its stream slot; the length is
            // the gap to the next run's staging index (the runs are stored in staging order).
            const auto& positionRuns = scene.PositionCopyRuns();
            for (size_t index = 0; index < positionRuns.size(); ++index)
            {
                const uint32_t end = index + 1 < positionRuns.size() ? positionRuns[index + 1].first
                                                                     : static_cast<uint32_t>(scene.PositionStagingSize());
                VkBufferCopy& copy = copies.emplace_back();
                copy.srcOffset = static_cast<VkDeviceSize>(positionRuns[index].first) * sizeof(glm::vec4);
                copy.dstOffset = static_cast<VkDeviceSize>(positionRuns[index].second) * sizeof(glm::vec4);
                copy.size = static_cast<VkDeviceSize>(end - positionRuns[index].first) * sizeof(glm::vec4);
            }
            if (!copies.empty())
            {
                vkCmdCopyBuffer(context.commandBuffer, positionStaging->buffer(), positions->buffer(),
                                static_cast<uint32_t>(copies.size()), copies.data());
            }
            copies.clear();
            const auto& meshletRuns = scene.MeshletCopyRuns();
            for (size_t index = 0; index < meshletRuns.size(); ++index)
            {
                const uint32_t end = index + 1 < meshletRuns.size() ? meshletRuns[index + 1].first
                                                                    : static_cast<uint32_t>(scene.MeshletStagingSize());
                VkBufferCopy& copy = copies.emplace_back();
                copy.srcOffset = static_cast<VkDeviceSize>(meshletRuns[index].first) * sizeof(MeshletGpuRecord);
                copy.dstOffset = static_cast<VkDeviceSize>(meshletRuns[index].second) * sizeof(MeshletGpuRecord);
                copy.size = static_cast<VkDeviceSize>(end - meshletRuns[index].first) * sizeof(MeshletGpuRecord);
            }
            if (!copies.empty())
            {
                vkCmdCopyBuffer(context.commandBuffer, meshletStaging->buffer(), meshlets->buffer(),
                                static_cast<uint32_t>(copies.size()), copies.data());
            }
        };
        builder.AddNode(upload);
    }

    // Opaque and sky draws append into two halves of the same command/draw
    // streams, with two counters: [0, capacity) opaque, [capacity, 2*capacity)
    // sky. The count buffer holds both counters (8 bytes).
    builder.AddResource(RerbrOpaqueVisibility::kDrawCommands,
                        BufferResourceDesc{
                            .count = commandCapacity * 2,
                            .stride = sizeof(MeshTaskCommand),
                            .usage = VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                     VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                            .memoryProperties = GraphMemoryUsage::GpuOnly,
                        });
    builder.AddResource(RerbrOpaqueVisibility::kDrawCount,
                        BufferResourceDesc{
                            .count = 2,
                            .stride = sizeof(uint32_t),
                            .usage = VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                     VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                                     VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                            .memoryProperties = GraphMemoryUsage::GpuOnly,
                        });
    builder.AddResource(RerbrOpaqueVisibility::kDrawData,
                        BufferResourceDesc{
                            .count = commandCapacity * 2,
                            .stride = sizeof(MeshletDrawData),
                            .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                                     VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                            .memoryProperties = GraphMemoryUsage::GpuOnly,
                        });
    // The sky indirect stream: separate buffers, because a heap handle binds
    // a whole buffer and the shader's [slot] indexes from its start.
    builder.AddResource(RerbrOpaqueVisibility::kSkyDrawCommands,
                        BufferResourceDesc{
                            .count = commandCapacity,
                            .stride = sizeof(MeshTaskCommand),
                            .usage = VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                     VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                            .memoryProperties = GraphMemoryUsage::GpuOnly,
                        });
    builder.AddResource(RerbrOpaqueVisibility::kSkyDrawCount,
                        BufferResourceDesc{
                            .count = 1,
                            .stride = sizeof(uint32_t),
                            .usage = VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                     VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                                     VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                            .memoryProperties = GraphMemoryUsage::GpuOnly,
                        });
    builder.AddResource(RerbrOpaqueVisibility::kSkyDrawData,
                        BufferResourceDesc{
                            .count = commandCapacity,
                            .stride = sizeof(MeshletDrawData),
                            .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                                     VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                            .memoryProperties = GraphMemoryUsage::GpuOnly,
                        });

    // The cut-out stream: alpha-tested (non-sky) meshlets, one indirect command per 64-triangle slice,
    // with its own count buffer (a heap handle binds a whole buffer).
    builder.AddResource(RerbrOpaqueVisibility::kCutoutDrawCommands,
                        BufferResourceDesc{
                            .count = cutoutCapacity,
                            .stride = sizeof(MeshTaskCommand),
                            .usage = VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                     VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                            .memoryProperties = GraphMemoryUsage::GpuOnly,
                        });
    builder.AddResource(RerbrOpaqueVisibility::kCutoutDrawCount,
                        BufferResourceDesc{
                            .count = 1,
                            .stride = sizeof(uint32_t),
                            .usage = VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                     VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                                     VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                            .memoryProperties = GraphMemoryUsage::GpuOnly,
                        });
    builder.AddResource(RerbrOpaqueVisibility::kCutoutDrawData,
                        BufferResourceDesc{
                            .count = cutoutCapacity,
                            .stride = sizeof(MeshletCutoutDrawData),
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

    RenderGraphNodeCreateInfo cull{};
    cull.nodeName = RerbrOpaqueVisibility::kCullNode;
    cull.queueType = QueueType::COMPUTE;
    cull.resourceUses = {
        BufferUse(RerbrOpaqueVisibility::kCandidates, ResourceIOType::READ, ResourceUsage::STORAGE_BUFFER),
        BufferUse(RerbrOpaqueVisibility::kInstances, ResourceIOType::READ, ResourceUsage::STORAGE_BUFFER),
        BufferUse(RerbrOpaqueVisibility::kMeshlets, ResourceIOType::READ, ResourceUsage::STORAGE_BUFFER),
        BufferUse(RerbrOpaqueVisibility::kMaterials, ResourceIOType::READ, ResourceUsage::STORAGE_BUFFER),
        BufferUse(RerbrOpaqueVisibility::kDrawCommands, ResourceIOType::WRITE, ResourceUsage::DRAW_COMMAND_BUFFER),
        BufferUse(RerbrOpaqueVisibility::kDrawCount, ResourceIOType::READ_WRITE, ResourceUsage::DRAW_COMMAND_BUFFER),
        BufferUse(RerbrOpaqueVisibility::kDrawData, ResourceIOType::WRITE, ResourceUsage::STORAGE_BUFFER),
        BufferUse(RerbrOpaqueVisibility::kSkyDrawCommands, ResourceIOType::WRITE, ResourceUsage::DRAW_COMMAND_BUFFER),
        BufferUse(RerbrOpaqueVisibility::kSkyDrawCount, ResourceIOType::READ_WRITE, ResourceUsage::DRAW_COMMAND_BUFFER),
        BufferUse(RerbrOpaqueVisibility::kSkyDrawData, ResourceIOType::WRITE, ResourceUsage::STORAGE_BUFFER),
        BufferUse(RerbrOpaqueVisibility::kCutoutDrawCommands, ResourceIOType::WRITE, ResourceUsage::DRAW_COMMAND_BUFFER),
        BufferUse(RerbrOpaqueVisibility::kCutoutDrawCount, ResourceIOType::READ_WRITE,
                  ResourceUsage::DRAW_COMMAND_BUFFER),
        BufferUse(RerbrOpaqueVisibility::kCutoutDrawData, ResourceIOType::WRITE, ResourceUsage::STORAGE_BUFFER),
    };
    cull.shaderNames = {"rerbrOpaqueCull.comp.heap"};
    cull.execute = [view, candidateCount, commandCapacity, cutoutCapacity](RenderGraphNodeContext& context)
    {
        const std::array<glm::vec4, 6> frustumPlanes = ExtractReversedZFrustumPlanes(view->viewProjection);
        const glm::vec4 camera(view->eye, 1.0F);
        const auto* count = context.GetResource<IGraphBuffer>(RerbrOpaqueVisibility::kDrawCount);
        if (count == nullptr) Fail("draw-count resource does not resolve as a buffer");
        vkCmdFillBuffer(context.commandBuffer, count->buffer(), 0, sizeof(uint32_t), 0);
        const auto* skyCountBuffer = context.GetResource<IGraphBuffer>(RerbrOpaqueVisibility::kSkyDrawCount);
        if (skyCountBuffer == nullptr) Fail("sky draw-count resource does not resolve as a buffer");
        vkCmdFillBuffer(context.commandBuffer, skyCountBuffer->buffer(), 0, sizeof(uint32_t), 0);
        const auto* cutoutCountBuffer = context.GetResource<IGraphBuffer>(RerbrOpaqueVisibility::kCutoutDrawCount);
        if (cutoutCountBuffer == nullptr) Fail("cut-out draw-count resource does not resolve as a buffer");
        vkCmdFillBuffer(context.commandBuffer, cutoutCountBuffer->buffer(), 0, sizeof(uint32_t), 0);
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
        push.candidates = HeapIndex2(context, RerbrOpaqueVisibility::kCandidates, ResourceUsage::STORAGE_BUFFER);
        push.instances = HeapIndex2(context, RerbrOpaqueVisibility::kInstances, ResourceUsage::STORAGE_BUFFER);
        push.meshlets = HeapIndex2(context, RerbrOpaqueVisibility::kMeshlets, ResourceUsage::STORAGE_BUFFER);
        push.commands =
            HeapIndex2(context, RerbrOpaqueVisibility::kDrawCommands, ResourceUsage::DRAW_COMMAND_BUFFER);
        push.count = HeapIndex2(context, RerbrOpaqueVisibility::kDrawCount, ResourceUsage::DRAW_COMMAND_BUFFER);
        push.drawData = HeapIndex2(context, RerbrOpaqueVisibility::kDrawData, ResourceUsage::STORAGE_BUFFER);
        push.materials = HeapIndex2(context, RerbrOpaqueVisibility::kMaterials, ResourceUsage::STORAGE_BUFFER);
        push.skyCommands =
            HeapIndex2(context, RerbrOpaqueVisibility::kSkyDrawCommands, ResourceUsage::DRAW_COMMAND_BUFFER);
        push.skyCount = HeapIndex2(context, RerbrOpaqueVisibility::kSkyDrawCount, ResourceUsage::DRAW_COMMAND_BUFFER);
        push.skyDrawData = HeapIndex2(context, RerbrOpaqueVisibility::kSkyDrawData, ResourceUsage::STORAGE_BUFFER);
        push.cutoutCommands =
            HeapIndex2(context, RerbrOpaqueVisibility::kCutoutDrawCommands, ResourceUsage::DRAW_COMMAND_BUFFER);
        push.cutoutCount =
            HeapIndex2(context, RerbrOpaqueVisibility::kCutoutDrawCount, ResourceUsage::DRAW_COMMAND_BUFFER);
        push.cutoutDrawData = HeapIndex2(context, RerbrOpaqueVisibility::kCutoutDrawData, ResourceUsage::STORAGE_BUFFER);
        push.candidateCount = candidateCount;
        push.maxCommands = commandCapacity;
        push.cutoutMaxCommands = cutoutCapacity;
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
        BufferUse(RerbrOpaqueVisibility::kPositions, ResourceIOType::READ, ResourceUsage::STORAGE_BUFFER),
        BufferUse(RerbrOpaqueVisibility::kMeshletTriangles, ResourceIOType::READ, ResourceUsage::STORAGE_BUFFER),
        BufferUse(RerbrOpaqueVisibility::kMeshlets, ResourceIOType::READ, ResourceUsage::STORAGE_BUFFER),
        BufferUse(RerbrOpaqueVisibility::kInstances, ResourceIOType::READ, ResourceUsage::STORAGE_BUFFER),
        BufferUse(RerbrOpaqueVisibility::kDrawData, ResourceIOType::READ, ResourceUsage::STORAGE_BUFFER),
        BufferUse(RerbrOpaqueVisibility::kDrawCommands, ResourceIOType::READ, ResourceUsage::INDIRECT_BUFFER),
        BufferUse(RerbrOpaqueVisibility::kDrawCount, ResourceIOType::READ, ResourceUsage::INDIRECT_BUFFER),
        ImageUse(RerbrOpaqueVisibility::kVisibilityMeshlet, ResourceIOType::WRITE, ResourceUsage::COLOR_ATTACHMENT),
        ImageUse(RerbrOpaqueVisibility::kVisibilityTriangle, ResourceIOType::WRITE, ResourceUsage::COLOR_ATTACHMENT),
        ImageUse(RerbrOpaqueVisibility::kVisibilityDepth, ResourceIOType::WRITE, ResourceUsage::DEPTH_STENCIL_ATTACHMENT),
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
    mesh.execute = [view, candidateCount](RenderGraphNodeContext& context)
    {
        MeshletMeshPush push{};
        push.viewProj = view->viewProjection;
        push.drawData = HeapIndex2(context, RerbrOpaqueVisibility::kDrawData, ResourceUsage::STORAGE_BUFFER);
        push.instances = HeapIndex2(context, RerbrOpaqueVisibility::kInstances, ResourceUsage::STORAGE_BUFFER);
        push.meshlets = HeapIndex2(context, RerbrOpaqueVisibility::kMeshlets, ResourceUsage::STORAGE_BUFFER);
        push.meshletTriangles =
            HeapIndex2(context, RerbrOpaqueVisibility::kMeshletTriangles, ResourceUsage::STORAGE_BUFFER);
        push.positions = HeapIndex2(context, RerbrOpaqueVisibility::kPositions, ResourceUsage::STORAGE_BUFFER);
        context.PushData(0, std::as_bytes(std::span{&push, 1}));
        if (candidateCount == 0) return;

        const auto* commands = context.GetResource<IGraphBuffer>(RerbrOpaqueVisibility::kDrawCommands);
        const auto* count = context.GetResource<IGraphBuffer>(RerbrOpaqueVisibility::kDrawCount);
        if (commands == nullptr || count == nullptr) Fail("indirect mesh-task buffers do not resolve as buffers");
        VkExt::vkCmdDrawMeshTasksIndirectCountEXT(context.commandBuffer, commands->buffer(), 0, count->buffer(), 0,
                                                  candidateCount, sizeof(VkDrawMeshTasksIndirectCommandEXT));
    };

    // The sky mesh node draws the sky half of the indirect streams. The sky
    // buffers are separate resources (a heap handle binds a whole buffer), so
    // no offsets here.
    RenderGraphNodeCreateInfo skyMesh{};
    skyMesh.nodeName = RerbrOpaqueVisibility::kSkyMeshNode;
    skyMesh.queueType = QueueType::GRAPHICS;
    skyMesh.resourceUses = mesh.resourceUses;
    skyMesh.resourceUses.push_back(
        BufferUse(RerbrOpaqueVisibility::kSkyDrawData, ResourceIOType::READ, ResourceUsage::STORAGE_BUFFER));
    skyMesh.resourceUses.push_back(
        BufferUse(RerbrOpaqueVisibility::kSkyDrawCommands, ResourceIOType::READ, ResourceUsage::INDIRECT_BUFFER));
    skyMesh.resourceUses.push_back(
        BufferUse(RerbrOpaqueVisibility::kSkyDrawCount, ResourceIOType::READ, ResourceUsage::INDIRECT_BUFFER));
    skyMesh.shaderNames = mesh.shaderNames;
    skyMesh.psoDesc = mesh.psoDesc;
    skyMesh.attachmentClearValues = mesh.attachmentClearValues;
    skyMesh.depthStencilClearValue = mesh.depthStencilClearValue;
    skyMesh.execute = [view, candidateCount](RenderGraphNodeContext& context)
    {
        MeshletMeshPush push{};
        push.viewProj = view->viewProjection;
        push.drawData = HeapIndex2(context, RerbrOpaqueVisibility::kSkyDrawData, ResourceUsage::STORAGE_BUFFER);
        push.instances = HeapIndex2(context, RerbrOpaqueVisibility::kInstances, ResourceUsage::STORAGE_BUFFER);
        push.meshlets = HeapIndex2(context, RerbrOpaqueVisibility::kMeshlets, ResourceUsage::STORAGE_BUFFER);
        push.meshletTriangles =
            HeapIndex2(context, RerbrOpaqueVisibility::kMeshletTriangles, ResourceUsage::STORAGE_BUFFER);
        push.positions = HeapIndex2(context, RerbrOpaqueVisibility::kPositions, ResourceUsage::STORAGE_BUFFER);
        context.PushData(0, std::as_bytes(std::span{&push, 1}));
        if (candidateCount == 0) return;

        const auto* commands = context.GetResource<IGraphBuffer>(RerbrOpaqueVisibility::kSkyDrawCommands);
        const auto* count = context.GetResource<IGraphBuffer>(RerbrOpaqueVisibility::kSkyDrawCount);
        if (commands == nullptr || count == nullptr) Fail("indirect mesh-task buffers do not resolve as buffers");
        VkExt::vkCmdDrawMeshTasksIndirectCountEXT(context.commandBuffer, commands->buffer(), 0, count->buffer(), 0,
                                                  candidateCount, sizeof(VkDrawMeshTasksIndirectCommandEXT));
    };


    // The cut-out mesh node: the alpha-tested meshlets, after the opaque and sky passes, into the same
    // visibility targets and depth. Its fragment stage samples the texture (the material's texture 0)
    // and discards below the material's alpha reference before the depth test writes, so the nearest
    // *surviving* fragment is the one stored: a failed texel leaves the geometry behind it in place
    // instead of the sky. Depth is reversed-Z GREATER like the opaque pass, so a surviving cut-out
    // fragment wins only where it is nearer. The graph loads the targets the opaque node already wrote
    // (the same clear values as the sky node).
    RenderGraphNodeCreateInfo cutoutMesh{};
    cutoutMesh.nodeName = RerbrOpaqueVisibility::kCutoutNode;
    cutoutMesh.queueType = QueueType::GRAPHICS;
    cutoutMesh.resourceUses = {
        BufferUse(RerbrOpaqueVisibility::kPositions, ResourceIOType::READ, ResourceUsage::STORAGE_BUFFER),
        BufferUse(RerbrOpaqueVisibility::kUv0, ResourceIOType::READ, ResourceUsage::STORAGE_BUFFER),
        BufferUse(RerbrOpaqueVisibility::kMeshletTriangles, ResourceIOType::READ, ResourceUsage::STORAGE_BUFFER),
        BufferUse(RerbrOpaqueVisibility::kMeshlets, ResourceIOType::READ, ResourceUsage::STORAGE_BUFFER),
        BufferUse(RerbrOpaqueVisibility::kInstances, ResourceIOType::READ, ResourceUsage::STORAGE_BUFFER),
        BufferUse(RerbrOpaqueVisibility::kMaterials, ResourceIOType::READ, ResourceUsage::STORAGE_BUFFER),
        BufferUse(RerbrOpaqueVisibility::kTextureTable, ResourceIOType::READ, ResourceUsage::STORAGE_BUFFER),
        BufferUse(RerbrOpaqueVisibility::kCutoutDrawData, ResourceIOType::READ, ResourceUsage::STORAGE_BUFFER),
        BufferUse(RerbrOpaqueVisibility::kCutoutDrawCommands, ResourceIOType::READ, ResourceUsage::INDIRECT_BUFFER),
        BufferUse(RerbrOpaqueVisibility::kCutoutDrawCount, ResourceIOType::READ, ResourceUsage::INDIRECT_BUFFER),
        ImageUse(RerbrOpaqueVisibility::kVisibilityMeshlet, ResourceIOType::WRITE, ResourceUsage::COLOR_ATTACHMENT),
        ImageUse(RerbrOpaqueVisibility::kVisibilityTriangle, ResourceIOType::WRITE, ResourceUsage::COLOR_ATTACHMENT),
        ImageUse(RerbrOpaqueVisibility::kVisibilityDepth, ResourceIOType::WRITE, ResourceUsage::DEPTH_STENCIL_ATTACHMENT),
    };
    cutoutMesh.shaderNames = {"rerbrOpaqueCutout.mesh.heap", "rerbrOpaqueCutout.frag.heap"};
    cutoutMesh.psoDesc = mesh.psoDesc;
    cutoutMesh.attachmentClearValues = mesh.attachmentClearValues;
    cutoutMesh.depthStencilClearValue = mesh.depthStencilClearValue;
    cutoutMesh.execute = [view, cutoutCapacity, sampler = scene.samplerIndex](RenderGraphNodeContext& context)
    {
        MeshletCutoutPush push{};
        push.viewProj = view->viewProjection;
        push.drawData = HeapIndex2(context, RerbrOpaqueVisibility::kCutoutDrawData, ResourceUsage::STORAGE_BUFFER);
        push.instances = HeapIndex2(context, RerbrOpaqueVisibility::kInstances, ResourceUsage::STORAGE_BUFFER);
        push.meshlets = HeapIndex2(context, RerbrOpaqueVisibility::kMeshlets, ResourceUsage::STORAGE_BUFFER);
        push.meshletTriangles =
            HeapIndex2(context, RerbrOpaqueVisibility::kMeshletTriangles, ResourceUsage::STORAGE_BUFFER);
        push.positions = HeapIndex2(context, RerbrOpaqueVisibility::kPositions, ResourceUsage::STORAGE_BUFFER);
        push.uv0 = HeapIndex2(context, RerbrOpaqueVisibility::kUv0, ResourceUsage::STORAGE_BUFFER);
        push.textureTable = HeapIndex2(context, RerbrOpaqueVisibility::kTextureTable, ResourceUsage::STORAGE_BUFFER);
        push.materials = HeapIndex2(context, RerbrOpaqueVisibility::kMaterials, ResourceUsage::STORAGE_BUFFER);
        push.sampler = sampler;
        context.PushData(0, std::as_bytes(std::span{&push, 1}));

        const auto* commands = context.GetResource<IGraphBuffer>(RerbrOpaqueVisibility::kCutoutDrawCommands);
        const auto* count = context.GetResource<IGraphBuffer>(RerbrOpaqueVisibility::kCutoutDrawCount);
        if (commands == nullptr || count == nullptr) Fail("cut-out mesh-task buffers do not resolve as buffers");
        VkExt::vkCmdDrawMeshTasksIndirectCountEXT(context.commandBuffer, commands->buffer(), 0, count->buffer(), 0,
                                                  cutoutCapacity, sizeof(VkDrawMeshTasksIndirectCommandEXT));
    };

    RenderGraphNodeCreateInfo resolve{};
    resolve.nodeName = RerbrOpaqueVisibility::kResolveNode;
    resolve.queueType = QueueType::COMPUTE;
    resolve.resourceUses = {
        ImageUse(RerbrOpaqueVisibility::kVisibilityMeshlet, ResourceIOType::READ_WRITE, ResourceUsage::STORAGE_IMAGE),
        ImageUse(RerbrOpaqueVisibility::kVisibilityTriangle, ResourceIOType::READ_WRITE, ResourceUsage::STORAGE_IMAGE),
        BufferUse(RerbrOpaqueVisibility::kMeshlets, ResourceIOType::READ, ResourceUsage::STORAGE_BUFFER),
        BufferUse(RerbrOpaqueVisibility::kMeshletTriangles, ResourceIOType::READ, ResourceUsage::STORAGE_BUFFER),
        BufferUse(RerbrOpaqueVisibility::kPositions, ResourceIOType::READ, ResourceUsage::STORAGE_BUFFER),
        BufferUse(RerbrOpaqueVisibility::kInstances, ResourceIOType::READ, ResourceUsage::STORAGE_BUFFER),
        ImageUse(RerbrOpaqueVisibility::kColor, ResourceIOType::READ_WRITE, ResourceUsage::STORAGE_IMAGE),
    };
    resolve.resourceUses.push_back(
        BufferUse(RerbrOpaqueVisibility::kColors, ResourceIOType::READ, ResourceUsage::STORAGE_BUFFER));
    resolve.resourceUses.push_back(BufferUse(RerbrOpaqueVisibility::kUv0, ResourceIOType::READ, ResourceUsage::STORAGE_BUFFER));
    resolve.resourceUses.push_back(BufferUse(RerbrOpaqueVisibility::kUv1, ResourceIOType::READ, ResourceUsage::STORAGE_BUFFER));
    resolve.resourceUses.push_back(
        BufferUse(RerbrOpaqueVisibility::kMaterials, ResourceIOType::READ, ResourceUsage::STORAGE_BUFFER));
    resolve.resourceUses.push_back(
        BufferUse(RerbrOpaqueVisibility::kTextureTable, ResourceIOType::READ, ResourceUsage::STORAGE_BUFFER));
    resolve.resourceUses.push_back(
        BufferUse(RerbrOpaqueVisibility::kAtmosphere, ResourceIOType::READ, ResourceUsage::STORAGE_BUFFER));
    resolve.shaderNames = {"rerbrOpaqueResolve.comp.heap"};
    resolve.execute = [view, extent, sampler = scene.samplerIndex](RenderGraphNodeContext& context)
    {
        OpaqueResolvePush push{};
        push.viewProj = view->viewProjection;
        push.visibilityMeshlet =
            HeapIndex2(context, RerbrOpaqueVisibility::kVisibilityMeshlet, ResourceUsage::STORAGE_IMAGE);
        push.visibilityTriangle =
            HeapIndex2(context, RerbrOpaqueVisibility::kVisibilityTriangle, ResourceUsage::STORAGE_IMAGE);
        push.meshlets = HeapIndex2(context, RerbrOpaqueVisibility::kMeshlets, ResourceUsage::STORAGE_BUFFER);
        push.meshletTriangles =
            HeapIndex2(context, RerbrOpaqueVisibility::kMeshletTriangles, ResourceUsage::STORAGE_BUFFER);
        push.positions = HeapIndex2(context, RerbrOpaqueVisibility::kPositions, ResourceUsage::STORAGE_BUFFER);
        push.instances = HeapIndex2(context, RerbrOpaqueVisibility::kInstances, ResourceUsage::STORAGE_BUFFER);
        push.color = HeapIndex2(context, RerbrOpaqueVisibility::kColor, ResourceUsage::STORAGE_IMAGE);
        push.colors = HeapIndex2(context, RerbrOpaqueVisibility::kColors, ResourceUsage::STORAGE_BUFFER);
        push.uv0 = HeapIndex2(context, RerbrOpaqueVisibility::kUv0, ResourceUsage::STORAGE_BUFFER);
        push.uv1 = HeapIndex2(context, RerbrOpaqueVisibility::kUv1, ResourceUsage::STORAGE_BUFFER);
        push.materials = HeapIndex2(context, RerbrOpaqueVisibility::kMaterials, ResourceUsage::STORAGE_BUFFER);
        push.textureTable = HeapIndex2(context, RerbrOpaqueVisibility::kTextureTable, ResourceUsage::STORAGE_BUFFER);
        push.sampler = sampler;
        push.width = extent.width;
        push.height = extent.height;
        push.atmosphere = HeapIndex2(context, RerbrOpaqueVisibility::kAtmosphere, ResourceUsage::STORAGE_BUFFER);
        push.eye = glm::vec4(view->eye, 1.0F);
        // The sky's ray basis: the inverse view-projection maps the NDC point
        // (x, y) at any depth to a world direction (a homogeneous w of 0 gives
        // the direction itself), so three of its columns fix every pixel's.
        {
            const glm::mat4 inverse = glm::inverse(view->viewProjection);
            const glm::vec4 centre = inverse * glm::vec4(0.0F, 0.0F, 1.0F, 0.0F);
            const glm::vec4 across = inverse * glm::vec4(1.0F, 0.0F, 1.0F, 0.0F);
            const glm::vec4 down = inverse * glm::vec4(0.0F, 1.0F, 1.0F, 0.0F);
            push.rayC = centre;
            push.rayA = across - centre;
            push.rayB = down - centre;
        }
        context.PushData(0, std::as_bytes(std::span{&push, 1}));
        vkCmdDispatch(context.commandBuffer, (extent.width + 7) / 8, (extent.height + 7) / 8, 1);
    };

    builder.AddNode(cull);
    builder.AddNode(mesh);
    builder.AddNode(skyMesh);
    builder.AddNode(cutoutMesh);
    builder.AddNode(resolve);
    builder.AddDependency(RerbrOpaqueVisibility::kUploadNode, RerbrOpaqueVisibility::kCullNode);
    builder.AddDependency(RerbrOpaqueVisibility::kCullNode, RerbrOpaqueVisibility::kMeshNode);
    builder.AddDependency(RerbrOpaqueVisibility::kCullNode, RerbrOpaqueVisibility::kSkyMeshNode);
    builder.AddDependency(RerbrOpaqueVisibility::kCullNode, RerbrOpaqueVisibility::kCutoutNode);
    builder.AddDependency(RerbrOpaqueVisibility::kMeshNode, RerbrOpaqueVisibility::kCutoutNode);
    builder.AddDependency(RerbrOpaqueVisibility::kSkyMeshNode, RerbrOpaqueVisibility::kCutoutNode);
    builder.AddDependency(RerbrOpaqueVisibility::kMeshNode, RerbrOpaqueVisibility::kResolveNode);
    builder.AddDependency(RerbrOpaqueVisibility::kSkyMeshNode, RerbrOpaqueVisibility::kResolveNode);
    builder.AddDependency(RerbrOpaqueVisibility::kCutoutNode, RerbrOpaqueVisibility::kResolveNode);
}
