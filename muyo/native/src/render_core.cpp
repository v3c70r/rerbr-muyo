#include "render_core.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

// windows.h must precede vulkan.h for the Win32 surface; NOMINMAX keeps
// glm's min/max working.
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif
#include <vulkan/vulkan.h>

#include <glm/glm.hpp>
#include <glm/gtc/matrix_access.hpp>
#include <glm/gtc/matrix_transform.hpp>

#include "DescriptorHeapService.h"
#include "RenderGraph/RenderGraphBuilder.h"
#include "RenderGraph/RenderGraphResources.h"
#include "RenderGraph/ShaderSourceProvider.h"
#include "VkExtFuncsLoader.h"
#include "VkGraphResourceAllocator.h"
#include "VkMemoryAllocator.h"
#include "VkRenderDevice.h"

#include "opaque_visibility.h"
#include "present.h"
#include "scene.h"
#include "stage_package.h"
#include "shared/RenderGraph/Meshlets.h"

using namespace Muyo;
using namespace Muyo::RenderGraph;

namespace rerbr
{

glm::mat4 ReversedZProjection(float fovYRadians, float aspect, float nearPlane, float farPlane)
{
    const float f = 1.0F / std::tan(fovYRadians * 0.5F);
    glm::mat4 projection(0.0F);
    projection[0][0] = f / aspect;
    projection[1][1] = f;
    projection[2][2] = nearPlane / (farPlane - nearPlane);
    projection[3][2] = nearPlane * farPlane / (farPlane - nearPlane);
    projection[2][3] = -1.0F;
    return projection;
}

Camera MakeCamera()
{
    Camera camera;
    camera.view = glm::lookAt(camera.eye, glm::vec3(0.0F, 0.0F, 0.0F), glm::vec3(0.0F, 1.0F, 0.0F));
    camera.forward = glm::normalize(-glm::vec3(camera.view[2]));
    camera.viewProjection = ReversedZProjection(glm::radians(60.0F), 1.0F, 0.5F, 20.0F) * camera.view;
    return camera;
}

std::vector<float> ReadRgba32fImage(VkRenderDevice& device, IGraphResourceAllocator& allocator,
                                    const IGraphImage* image, uint32_t width, uint32_t height, const char* name)
{
    if (image == nullptr) throw std::runtime_error(std::string("readback: image '") + name + "' did not resolve");
    const size_t floats = static_cast<size_t>(width) * height * 4;
    const size_t bytes = floats * sizeof(float);
    auto readback = allocator.CreateBuffer(bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, GraphMemoryUsage::CpuToGpu,
                                           std::string("rerbr readback ") + name);
    device.ExecuteImmediateCommand(
        [&](VkCommandBuffer commandBuffer)
        {
            VkImageMemoryBarrier2 barrier{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
            barrier.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
            barrier.dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
            barrier.srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT;
            barrier.dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
            barrier.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
            barrier.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
            barrier.image = image->getImage();
            barrier.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            VkDependencyInfo dependency{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
            dependency.imageMemoryBarrierCount = 1;
            dependency.pImageMemoryBarriers = &barrier;
            vkCmdPipelineBarrier2(commandBuffer, &dependency);

            VkBufferImageCopy region{};
            region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            region.imageExtent = {width, height, 1};
            vkCmdCopyImageToBuffer(commandBuffer, image->getImage(), VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                   readback->buffer(), 1, &region);
            VkMemoryBarrier2 hostBarrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
            hostBarrier.srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
            hostBarrier.dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT;
            hostBarrier.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
            hostBarrier.dstAccessMask = VK_ACCESS_2_HOST_READ_BIT;
            VkDependencyInfo hostDependency{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
            hostDependency.memoryBarrierCount = 1;
            hostDependency.pMemoryBarriers = &hostBarrier;
            vkCmdPipelineBarrier2(commandBuffer, &hostDependency);
        });
    std::vector<float> result(floats);
    void* mapped = readback->Map();
    if (mapped == nullptr) throw std::runtime_error(std::string("readback: '") + name + "' is not host-mapped");
    std::memcpy(result.data(), mapped, bytes);
    readback->Unmap();
    return result;
}

uint8_t EncodeSrgb(float linear)
{
    // The resolve samples stage textures as UNORM (gamma-space values, as the
    // game's D3D9 fixed output did) and shades in that space; writing those
    // values straight keeps the reference look. Do NOT re-encode here: that
    // double-brightened every surface.
    linear = std::clamp(linear, 0.0F, 1.0F);
    return static_cast<uint8_t>(std::lround(linear * 255.0F));
}

std::vector<uint32_t> ReadR32Image(VkRenderDevice& device, IGraphResourceAllocator& allocator, const IGraphImage* image,
                                   uint32_t width, uint32_t height, const char* name)
{
    if (image == nullptr) throw std::runtime_error(std::string("readback: image '") + name + "' did not resolve");
    const size_t bytes = static_cast<size_t>(width) * height * sizeof(uint32_t);
    auto readback = allocator.CreateBuffer(bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, GraphMemoryUsage::CpuToGpu,
                                           std::string("rerbr readback ") + name, GraphBufferPool::Default);
    device.ExecuteImmediateCommand(
        [&](VkCommandBuffer commandBuffer)
        {
            VkImageMemoryBarrier2 barrier{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
            barrier.srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
            barrier.dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
            barrier.srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
            barrier.dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
            // The resolve's storage-image use leaves the visibility images in GENERAL.
            barrier.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
            barrier.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
            barrier.image = image->getImage();
            barrier.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            VkDependencyInfo dependency{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
            dependency.imageMemoryBarrierCount = 1;
            dependency.pImageMemoryBarriers = &barrier;
            vkCmdPipelineBarrier2(commandBuffer, &dependency);

            VkBufferImageCopy region{};
            region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            region.imageExtent = {width, height, 1};
            vkCmdCopyImageToBuffer(commandBuffer, image->getImage(), VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                   readback->buffer(), 1, &region);
            // Back to GENERAL, the layout the graph's next execution expects to
            // find its image in (the resolve reads and writes it there).
            barrier.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
            barrier.newLayout = VK_IMAGE_LAYOUT_GENERAL;
            barrier.srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
            barrier.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT |
                                   VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
            barrier.srcAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
            barrier.dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT |
                                    VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
            vkCmdPipelineBarrier2(commandBuffer, &dependency);
            VkMemoryBarrier2 hostBarrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
            hostBarrier.srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
            hostBarrier.dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT;
            hostBarrier.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
            hostBarrier.dstAccessMask = VK_ACCESS_2_HOST_READ_BIT;
            VkDependencyInfo hostDependency{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
            hostDependency.memoryBarrierCount = 1;
            hostDependency.pMemoryBarriers = &hostBarrier;
            vkCmdPipelineBarrier2(commandBuffer, &hostDependency);
        });
    std::vector<uint32_t> result(static_cast<size_t>(width) * height);
    void* mapped = readback->Map();
    if (mapped == nullptr) throw std::runtime_error(std::string("readback: '") + name + "' is not host-mapped");
    std::memcpy(result.data(), mapped, bytes);
    readback->Unmap();
    return result;
}

void WriteRgbaPpm(const std::filesystem::path& path, uint32_t width, uint32_t height,
                  const std::vector<float>& rgba)
{
    if (path.has_parent_path()) std::filesystem::create_directories(path.parent_path());
    std::ofstream out(path, std::ios::binary);
    if (!out) throw std::runtime_error("cannot write " + path.string());
    out << "P6\n" << width << " " << height << "\n255\n";
    for (uint32_t pixel = 0; pixel < width * height; ++pixel)
    {
        const char rgb[3] = {
            static_cast<char>(EncodeSrgb(rgba[pixel * 4 + 0])),
            static_cast<char>(EncodeSrgb(rgba[pixel * 4 + 1])),
            static_cast<char>(EncodeSrgb(rgba[pixel * 4 + 2])),
        };
        out.write(rgb, 3);
    }
}

std::filesystem::path FrameOutputPath(const std::filesystem::path& base, uint32_t frame)
{
    const std::string stem = base.stem().string();
    const std::string extension = base.extension().string().empty() ? ".ppm" : base.extension().string();
    return base.parent_path() / (stem + "-frame" + std::to_string(frame) + extension);
}

std::filesystem::path ExecutableDirectory(const char* argv0)
{
    return std::filesystem::absolute(std::filesystem::path(argv0)).parent_path();
}

uint64_t Checksum(const std::vector<float>& values)
{
    uint64_t hash = 1469598103934665603ULL;
    for (float value : values)
    {
        uint32_t bits = 0;
        std::memcpy(&bits, &value, sizeof(bits));
        hash ^= bits;
        hash *= 1099511628211ULL;
    }
    return hash;
}

float MaxAbsDifference(const glm::mat4& a, const glm::mat4& b)
{
    float difference = 0.0F;
    for (int column = 0; column < 4; ++column)
    {
        for (int row = 0; row < 4; ++row)
        {
            difference = std::max(difference, std::abs(a[column][row] - b[column][row]));
        }
    }
    return difference;
}



FrameResult RenderFrame(RenderScene& scene, VkRenderDevice& device, VkGraphResourceAllocator& graphAllocator,
                        DescriptorHeapService& heap, const FileShaderSourceProvider& shaderSource, const Camera& camera,
                        VkExtent2D extent, const std::filesystem::path& outputPath, bool debugVisibility,
                        PresentContext* present)
{
    RenderGraphBuilder builder(RenderGraphServices{
        .device = &device,
        .resourceAllocator = &graphAllocator,
        .descriptorHeap = &heap,
        .shaderSource = &shaderSource,
    });
    auto view = std::make_shared<FrameView>();
    view->viewProjection = camera.viewProjection;
    view->eye = camera.eye;
    AddOpaqueVisibilityPass(builder, device, scene, extent, view);
    builder.Build();
    builder.Execute();

    const auto* countResource =
        dynamic_cast<const IGraphBuffer*>(builder.ResolveResource(RerbrOpaqueVisibility::kDrawCount));
    const auto* drawDataResource =
        dynamic_cast<const IGraphBuffer*>(builder.ResolveResource(RerbrOpaqueVisibility::kDrawData));
    const auto* colorResource =
        dynamic_cast<const IGraphImage*>(builder.ResolveResource(RerbrOpaqueVisibility::kColor));
    const auto* instancesResource =
        dynamic_cast<const IGraphBuffer*>(builder.ResolveResource(RerbrOpaqueVisibility::kInstances));

    FrameResult result;
    const std::vector<uint32_t> count =
        ReadBuffer<uint32_t>(device, graphAllocator, countResource, 1, "opaque draw count");
    result.drawCount = count[0];
    {
        // The sky stream's count lives in its own buffer (a heap handle binds
        // a whole buffer).
        const auto* skyCountResource =
            dynamic_cast<const IGraphBuffer*>(builder.ResolveResource(RerbrOpaqueVisibility::kSkyDrawCount));
        const std::vector<uint32_t> skyCounts =
            ReadBuffer<uint32_t>(device, graphAllocator, skyCountResource, 1, "sky draw count");
        result.skyCount = skyCounts[0];
    }
    {
        // The cut-out stream's count lives in its own buffer too.
        const auto* cutoutCountResource =
            dynamic_cast<const IGraphBuffer*>(builder.ResolveResource(RerbrOpaqueVisibility::kCutoutDrawCount));
        const std::vector<uint32_t> cutoutCounts =
            ReadBuffer<uint32_t>(device, graphAllocator, cutoutCountResource, 1, "cut-out draw count");
        result.cutoutCount = cutoutCounts[0];
    }
    if (result.drawCount > scene.CandidateCount())
    {
        throw std::runtime_error("GPU emitted more mesh tasks than scene candidates");
    }
    result.draws =
        ReadBuffer<MeshletDrawData>(device, graphAllocator, drawDataResource, result.drawCount, "opaque draw data");
    result.color = ReadRgba32fImage(device, graphAllocator, colorResource, extent.width, extent.height,
                                    "opaque colour");
    const std::vector<MeshletInstance> gpuInstances = ReadBuffer<MeshletInstance>(
        device, graphAllocator, instancesResource, scene.Nodes().size(), "persistent node instances");
    result.gpuWorlds.reserve(gpuInstances.size());
    for (const MeshletInstance& instance : gpuInstances) result.gpuWorlds.push_back(instance.world);

    // Covered pixels: those the geometry pass wrote (the visibility buffer's
    // meshlet id), whatever their colour: the resolve now paints the sky where
    // no geometry is, so the colour no longer tells coverage apart.
    {
        const auto* meshletImage =
            dynamic_cast<const IGraphImage*>(builder.ResolveResource(RerbrOpaqueVisibility::kVisibilityMeshlet));
        const std::vector<uint32_t> meshletIds =
            ReadR32Image(device, graphAllocator, meshletImage, extent.width, extent.height, "coverage");
        for (uint32_t meshletId : meshletIds) result.litPixels += meshletId != RERBR_VISIBILITY_BACKGROUND;
    }
    result.checksum = Checksum(result.color);
    if (debugVisibility)
    {
        const auto* materialsResource =
            dynamic_cast<const IGraphBuffer*>(builder.ResolveResource(RerbrOpaqueVisibility::kMaterials));
        const std::vector<OpaqueMaterial> gpuMaterials =
            ReadBuffer<OpaqueMaterial>(device, graphAllocator, materialsResource, scene.MaterialCount(),
                                       "debug materials");
        uint32_t skyFlagged = 0;
        for (const OpaqueMaterial& material : gpuMaterials) skyFlagged += (material.flags & RERBR_MATERIAL_SKY) != 0;
        std::cout << "debug materials: " << gpuMaterials.size() << " entries, " << skyFlagged << " sky-flagged, flags:";
        for (size_t index = 0; index < gpuMaterials.size() && index < 8; ++index)
        {
            std::cout << " " << gpuMaterials[index].flags;
        }
        std::cout << "\n";
        const auto* meshletImage =
            dynamic_cast<const IGraphImage*>(builder.ResolveResource(RerbrOpaqueVisibility::kVisibilityMeshlet));
        const auto* topologyImage =
            dynamic_cast<const IGraphImage*>(builder.ResolveResource(RerbrOpaqueVisibility::kVisibilityTriangle));
        const std::vector<uint32_t> meshletIds =
            ReadR32Image(device, graphAllocator, meshletImage, extent.width, extent.height, "debug meshlet ids");
        const std::vector<uint32_t> topologyIds =
            ReadR32Image(device, graphAllocator, topologyImage, extent.width, extent.height, "debug topology ids");
        uint64_t background = 0;
        uint64_t valid = 0;
        uint64_t badTriangle = 0;
        std::unordered_map<uint32_t, uint64_t> perMeshlet;
        for (size_t pixel = 0; pixel < meshletIds.size(); ++pixel)
        {
            const uint32_t meshletId = meshletIds[pixel];
            if (meshletId == RERBR_VISIBILITY_BACKGROUND)
            {
                ++background;
                continue;
            }
            ++valid;
            ++perMeshlet[meshletId];
            const uint32_t triangleId = topologyIds[pixel] >> RERBR_TRIANGLE_ID_SHIFT;
            if (triangleId >= 126) ++badTriangle;
        }
        std::cout << "visibility: background=" << background << " valid=" << valid
                  << " badTriangle=" << badTriangle << " distinctMeshlets=" << perMeshlet.size() << "\n";
        // A coarse occupancy grid (16x9 cells): where do fragments land?
        for (uint32_t cellY = 0; cellY < 9; ++cellY)
        {
            std::string row;
            for (uint32_t cellX = 0; cellX < 16; ++cellX)
            {
                uint64_t hits = 0;
                const uint32_t x0 = cellX * extent.width / 16;
                const uint32_t x1 = (cellX + 1) * extent.width / 16;
                const uint32_t y0 = cellY * extent.height / 9;
                const uint32_t y1 = (cellY + 1) * extent.height / 9;
                for (uint32_t y = y0; y < y1; ++y)
                {
                    for (uint32_t x = x0; x < x1; ++x)
                    {
                        if (meshletIds[static_cast<size_t>(y) * extent.width + x] != RERBR_VISIBILITY_BACKGROUND) ++hits;
                    }
                }
                row += hits == 0 ? '.' : (hits > (static_cast<uint64_t>(x1 - x0) * (y1 - y0)) / 2 ? '#' : '+');
            }
            std::cout << "  " << row << "\n";
        }
        // Where do the drawn meshlets actually sit? Print the drawn ones' sphere bounds.
        const auto* meshletRecords =
            dynamic_cast<const IGraphBuffer*>(builder.ResolveResource(RerbrOpaqueVisibility::kMeshlets));
        std::vector<MeshletGpuRecord> records;
        if (scene.MeshletCount() != 0)
        {
            records = ReadBuffer<MeshletGpuRecord>(device, graphAllocator, meshletRecords, scene.MeshletCount(),
                                                   "debug meshlet records");
        }
        if (!records.empty())
        {
            glm::vec3 minimum(std::numeric_limits<float>::max());
            glm::vec3 maximum(std::numeric_limits<float>::lowest());
            uint32_t farMeshlets = 0;
            for (const MeshletDrawData& draw : result.draws)
            {
                const glm::vec3 center(records[draw.meshletIndex].sphere);
                minimum = glm::min(minimum, center);
                maximum = glm::max(maximum, center);
                const float distance = glm::length(center - camera.eye);
                if (distance > 600.0F) ++farMeshlets;
            }
            std::cout << "drawn meshlet centres: min=" << minimum.x << "," << minimum.y << "," << minimum.z
                      << " max=" << maximum.x << "," << maximum.y << "," << maximum.z
                      << " beyond600m=" << farMeshlets << " of " << result.draws.size() << "\n";
            // Distance histogram of drawn meshlets: is anything near the camera at all?
            {
                uint32_t within50 = 0;
                uint32_t within100 = 0;
                uint32_t within200 = 0;
                uint32_t within331 = 0;
                for (const MeshletDrawData& draw : result.draws)
                {
                    const float distance = glm::length(glm::vec3(records[draw.meshletIndex].sphere) - camera.eye);
                    within50 += distance < 50.0F;
                    within100 += distance < 100.0F;
                    within200 += distance < 200.0F;
                    within331 += distance < 331.0F;
                }
                std::cout << "drawn within 50/100/200/331 m: " << within50 << "/" << within100 << "/" << within200
                          << "/" << within331 << "\n";
            }
            // And the candidates: is there NEAR geometry in the scene at all?
            {
                const auto* candidatesResource =
                    dynamic_cast<const IGraphBuffer*>(builder.ResolveResource(RerbrOpaqueVisibility::kCandidates));
                const std::vector<MeshletDrawData> allCandidates =
                    ReadBuffer<MeshletDrawData>(device, graphAllocator, candidatesResource, scene.CandidateCount(),
                                                "debug candidates");
                uint32_t within50 = 0;
                uint32_t within100 = 0;
                uint32_t within331 = 0;
                float nearestDistance = std::numeric_limits<float>::max();
                uint32_t nearestIndex = UINT32_MAX;
                for (uint32_t index = 0; index < allCandidates.size(); ++index)
                {
                    const float distance =
                        glm::length(glm::vec3(records[allCandidates[index].meshletIndex].sphere) - camera.eye);
                    within50 += distance < 50.0F;
                    within100 += distance < 100.0F;
                    within331 += distance < 331.0F;
                    if (distance < nearestDistance)
                    {
                        nearestDistance = distance;
                        nearestIndex = index;
                    }
                }
                std::cout << "candidates within 50/100/331 m: " << within50 << "/" << within100 << "/" << within331
                          << " of " << allCandidates.size() << "; nearest at " << nearestDistance << " m (candidate "
                          << nearestIndex << ", meshlet " << allCandidates[nearestIndex].meshletIndex << ", centre "
                          << glm::vec3(records[allCandidates[nearestIndex].meshletIndex].sphere).x << ","
                          << glm::vec3(records[allCandidates[nearestIndex].meshletIndex].sphere).y << ","
                          << glm::vec3(records[allCandidates[nearestIndex].meshletIndex].sphere).z << ")\n";
                // CPU-evaluate the cull test for the nearest candidate with the host's own plane extraction.
                const MeshletGpuRecord& nearestRecord = records[allCandidates[nearestIndex].meshletIndex];
                const glm::vec3 centre(nearestRecord.sphere);
                const float radius = nearestRecord.sphere.w;
                std::cout << std::fixed << std::setprecision(3);
                std::cout << "  eye=" << camera.eye.x << "," << camera.eye.y << "," << camera.eye.z
                          << " fwd=" << camera.forward.x << "," << camera.forward.y << "," << camera.forward.z
                          << "\n";
                for (int row = 0; row < 4; ++row)
                {
                    const glm::vec4 r = glm::row(camera.viewProjection, row);
                    std::cout << "  VP row " << row << ": " << r.x << ", " << r.y << ", " << r.z << ", " << r.w
                              << "\n";
                }
                const std::array<glm::vec4, 6> hostPlanes = ExtractReversedZFrustumPlanes(camera.viewProjection);
                for (uint32_t planeIndex = 0; planeIndex < 6; ++planeIndex)
                {
                    const glm::vec4 plane = hostPlanes[planeIndex];
                    const float signedDistance = glm::dot(glm::vec3(plane), centre) + plane.w;
                    std::cout << "  plane " << planeIndex << ": n=(" << plane.x << "," << plane.y << "," << plane.z
                              << ") w=" << plane.w << " sd=" << signedDistance << " vs -r=" << -radius
                              << (signedDistance < -radius ? " REJECT" : " pass") << "\n";
                }
                // How many of the near candidates pass the CPU cull at all?
                {
                    uint32_t pass = 0;
                    for (const MeshletDrawData& candidate : allCandidates)
                    {
                        const glm::vec3 candidateCentre(glm::vec3(records[candidate.meshletIndex].sphere));
                        const float candidateRadius = records[candidate.meshletIndex].sphere.w;
                        if (glm::length(candidateCentre - camera.eye) > 60.0F) continue;
                        bool visible = true;
                        for (const glm::vec4& plane : hostPlanes)
                        {
                            if (glm::dot(glm::vec3(plane), candidateCentre) + plane.w < -candidateRadius)
                            {
                                visible = false;
                                break;
                            }
                        }
                        pass += visible;
                    }
                    std::cout << "  near candidates passing CPU cull: " << pass << "\n";
                }
                std::cout.unsetf(std::ios::fixed);
                std::cout.precision(6);
            }
            // Project the nearest drawn meshlet's first triangle on the CPU: is its NDC sane?
            const MeshletDrawData* nearest = nullptr;
            float nearestDistance = std::numeric_limits<float>::max();
            for (const MeshletDrawData& draw : result.draws)
            {
                const float distance = glm::length(glm::vec3(records[draw.meshletIndex].sphere) - camera.eye);
                if (distance < nearestDistance)
                {
                    nearestDistance = distance;
                    nearest = &draw;
                }
            }
            if (nearest != nullptr)
            {
                const auto* positionsResource =
                    dynamic_cast<const IGraphBuffer*>(builder.ResolveResource(RerbrOpaqueVisibility::kPositions));
                const auto* trianglesResource =
                    dynamic_cast<const IGraphBuffer*>(builder.ResolveResource(RerbrOpaqueVisibility::kMeshletTriangles));
                const MeshletGpuRecord& record = records[nearest->meshletIndex];
                const std::vector<uint32_t> triangles =
                    ReadBuffer<uint32_t>(device, graphAllocator, trianglesResource, record.range.w, "debug triangles");
                const std::vector<glm::vec4> positions = ReadBuffer<glm::vec4>(
                    device, graphAllocator, positionsResource,
                    [&]
                    {
                        uint32_t maxVertex = 0;
                        const uint32_t packed = triangles[0];
                        for (uint32_t local : {packed & 0xFFu, (packed >> 8) & 0xFFu, (packed >> 16) & 0xFFu})
                        {
                            maxVertex = std::max(maxVertex, record.range.x + local + 1);
                        }
                        return maxVertex;
                    }(), "debug positions");
                std::cout << "nearest drawn meshlet " << nearest->meshletIndex << " at "
                          << glm::vec3(record.sphere).x << "," << glm::vec3(record.sphere).y << ","
                          << glm::vec3(record.sphere).z << " (d=" << nearestDistance << ") verts="
                          << record.range.z << " tris=" << record.range.w << "\n";
                const uint32_t packed = triangles[0];
                const uint32_t local[3] = {packed & 0xFFu, (packed >> 8) & 0xFFu, (packed >> 16) & 0xFFu};
                for (uint32_t corner = 0; corner < 3; ++corner)
                {
                    const glm::vec4 world = positions[record.range.x + local[corner]];
                    const glm::vec4 clip = camera.viewProjection * world;
                    std::cout << "  v" << corner << ": world=" << world.x << "," << world.y << "," << world.z
                              << " clip=" << clip.x << "," << clip.y << "," << clip.z << "," << clip.w << " ndc="
                              << (clip.w != 0.0F ? clip.x / clip.w : 0.0F) << ","
                              << (clip.w != 0.0F ? clip.y / clip.w : 0.0F) << ","
                              << (clip.w != 0.0F ? clip.z / clip.w : 0.0F) << "\n";
                }
            }
        }
    }
    if (present != nullptr) PresentColourImage(*present, device, colorResource, extent);
    // An empty output path means the caller consumes result.color itself (the
    // C ABI's RGBA8 readback, the viewer's screenshot path).
    if (!outputPath.empty()) WriteRgbaPpm(outputPath, extent.width, extent.height, result.color);
    return result;
}

/// Blits the resolved colour image (already in TRANSFER_SRC_OPTIMAL after its
/// readback) into the acquired swapchain image, presents, and keeps the
/// window alive with repeat presents for a couple of seconds. The FIFO queue
/// paces the loop at vsync.
void PresentColourImage(PresentContext& present, VkRenderDevice& device, const IGraphImage* color, VkExtent2D extent,
                        VkImageLayout colorLayout)
{
    const auto blitAndFinish = [&](uint32_t imageIndex)
    {
        // The acquire semaphore must be waited on by the submission that
        // touches the presentable image, so this records its own one-shot
        // submit instead of ExecuteImmediateCommand (which takes no
        // semaphores). The CPU waits for completion, so the present needs no
        // wait semaphore of its own.
        VkCommandBuffer commandBuffer = device.AllocateImmediateCommandBuffer();
        VkCommandBufferBeginInfo beginInfo{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vkBeginCommandBuffer(commandBuffer, &beginInfo);
        const bool fromGeneral = colorLayout == VK_IMAGE_LAYOUT_GENERAL;
        if (fromGeneral)
        {
            // Straight after the resolve the colour image is a GENERAL storage
            // write; the blit reads it as a transfer source.
            const auto colourBarrier = [&](VkImageLayout oldLayout, VkImageLayout newLayout,
                                            VkPipelineStageFlags2 srcStage, VkAccessFlags2 srcAccess,
                                            VkPipelineStageFlags2 dstStage, VkAccessFlags2 dstAccess)
            {
                VkImageMemoryBarrier2 barrier{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
                barrier.srcStageMask = srcStage;
                barrier.dstStageMask = dstStage;
                barrier.srcAccessMask = srcAccess;
                barrier.dstAccessMask = dstAccess;
                barrier.oldLayout = oldLayout;
                barrier.newLayout = newLayout;
                barrier.image = color->getImage();
                barrier.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
                VkDependencyInfo dependency{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
                dependency.imageMemoryBarrierCount = 1;
                dependency.pImageMemoryBarriers = &barrier;
                vkCmdPipelineBarrier2(commandBuffer, &dependency);
            };
            colourBarrier(VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                          VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_WRITE_BIT,
                          VK_PIPELINE_STAGE_2_BLIT_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
        }
            {
                VkImageMemoryBarrier2 destinationBarrier{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
                destinationBarrier.srcStageMask = VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT;
                destinationBarrier.dstStageMask = VK_PIPELINE_STAGE_2_BLIT_BIT;
                destinationBarrier.srcAccessMask = VK_ACCESS_2_NONE;
                destinationBarrier.dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
                destinationBarrier.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
                destinationBarrier.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                destinationBarrier.image = present.GetImage(imageIndex);
                destinationBarrier.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
                VkDependencyInfo destinationDependency{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
                destinationDependency.imageMemoryBarrierCount = 1;
                destinationDependency.pImageMemoryBarriers = &destinationBarrier;
                vkCmdPipelineBarrier2(commandBuffer, &destinationDependency);

                const VkOffset3D origin{0, 0, 0};
                const VkOffset3D sourceEnd{static_cast<int32_t>(extent.width), static_cast<int32_t>(extent.height), 1};
                VkImageBlit region{};
                region.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                region.srcOffsets[0] = origin;
                region.srcOffsets[1] = sourceEnd;
                region.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                region.dstOffsets[0] = origin;
                region.dstOffsets[1] = sourceEnd;
                vkCmdBlitImage(commandBuffer, color->getImage(), VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                               present.GetImage(imageIndex), VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region,
                               VK_FILTER_LINEAR);

                VkImageMemoryBarrier2 presentBarrier{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
                presentBarrier.srcStageMask = VK_PIPELINE_STAGE_2_BLIT_BIT;
                presentBarrier.dstStageMask = VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT;
                presentBarrier.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
                presentBarrier.dstAccessMask = VK_ACCESS_2_NONE;
                presentBarrier.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                presentBarrier.newLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
                presentBarrier.image = present.GetImage(imageIndex);
                presentBarrier.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
                VkDependencyInfo presentDependency{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
                presentDependency.imageMemoryBarrierCount = 1;
                presentDependency.pImageMemoryBarriers = &presentBarrier;
                vkCmdPipelineBarrier2(commandBuffer, &presentDependency);
        }
        if (fromGeneral)
        {
            // Back to the layout the graph's resolve left, for the next execution.
            VkImageMemoryBarrier2 restore{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
            restore.srcStageMask = VK_PIPELINE_STAGE_2_BLIT_BIT;
            restore.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
            restore.srcAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
            restore.dstAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_SHADER_READ_BIT;
            restore.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
            restore.newLayout = VK_IMAGE_LAYOUT_GENERAL;
            restore.image = color->getImage();
            restore.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            VkDependencyInfo restoreDependency{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
            restoreDependency.imageMemoryBarrierCount = 1;
            restoreDependency.pImageMemoryBarriers = &restore;
            vkCmdPipelineBarrier2(commandBuffer, &restoreDependency);
        }
        vkEndCommandBuffer(commandBuffer);

        VkSemaphoreSubmitInfo waitSemaphoreInfo{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO};
        waitSemaphoreInfo.semaphore = present.GetAcquireSemaphore();
        waitSemaphoreInfo.stageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
        VkCommandBufferSubmitInfo commandBufferInfo{VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO};
        commandBufferInfo.commandBuffer = commandBuffer;
        VkSubmitInfo2 submitInfo{VK_STRUCTURE_TYPE_SUBMIT_INFO_2};
        submitInfo.waitSemaphoreInfoCount = 1;
        submitInfo.pWaitSemaphoreInfos = &waitSemaphoreInfo;
        submitInfo.commandBufferInfoCount = 1;
        submitInfo.pCommandBufferInfos = &commandBufferInfo;
        vkQueueSubmit2(device.GetImmediateQueue(), 1, &submitInfo, VK_NULL_HANDLE);
        vkQueueWaitIdle(device.GetImmediateQueue());
        device.FreeImmediateCommandBuffer(commandBuffer);

        present.Present(device);
    };

    if (const uint32_t imageIndex = present.Acquire(device); imageIndex != UINT32_MAX) blitAndFinish(imageIndex);
    present.PumpMessages();
}

}  // namespace rerbr
