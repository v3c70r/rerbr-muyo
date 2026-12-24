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

namespace
{
/// Thrown by the stage path after its PASS prints: unwinding destroys the
/// scene/heap locals before the inner catch tears the device down, which the
/// early return could not order correctly.
struct StageSuccess {};

constexpr uint32_t kExtent = 256;

struct Camera
{
    glm::vec3 eye{0.0F, 0.0F, 4.0F};
    glm::vec3 forward{0.0F, 0.0F, 1.0F};
    glm::mat4 view{1.0F};
    glm::mat4 viewProjection{1.0F};
};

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

template <typename T>
std::vector<T> ReadBuffer(VkRenderDevice& device, IGraphResourceAllocator& allocator, const IGraphBuffer* source,
                          size_t count, const char* name)
{
    if (source == nullptr) throw std::runtime_error(std::string("readback: resource '") + name + "' did not resolve");
    std::vector<T> result(count);
    if (count == 0) return result;
    const size_t bytes = count * sizeof(T);
    auto readback = allocator.CreateBuffer(bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, GraphMemoryUsage::CpuToGpu,
                                           std::string("rerbr readback ") + name);
    device.ExecuteImmediateCommand(
        [&](VkCommandBuffer commandBuffer)
        {
            // Shader writes (compute atomics, shader stores) must be made
            // visible to the transfer read: without this the copy can read
            // the buffer's filled-but-unincremented state.
            VkMemoryBarrier2 shaderBarrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
            shaderBarrier.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
            shaderBarrier.dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
            shaderBarrier.srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT;
            shaderBarrier.dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
            VkDependencyInfo shaderDependency{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
            shaderDependency.memoryBarrierCount = 1;
            shaderDependency.pMemoryBarriers = &shaderBarrier;
            vkCmdPipelineBarrier2(commandBuffer, &shaderDependency);

            VkBufferCopy region{};
            region.size = bytes;
            vkCmdCopyBuffer(commandBuffer, source->buffer(), readback->buffer(), 1, &region);
            VkMemoryBarrier2 barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
            barrier.srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
            barrier.dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT;
            barrier.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
            barrier.dstAccessMask = VK_ACCESS_2_HOST_READ_BIT;
            VkDependencyInfo dependency{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
            dependency.memoryBarrierCount = 1;
            dependency.pMemoryBarriers = &barrier;
            vkCmdPipelineBarrier2(commandBuffer, &dependency);
        });
    void* mapped = readback->Map();
    if (mapped == nullptr) throw std::runtime_error(std::string("readback: '") + name + "' is not host-mapped");
    std::memcpy(result.data(), mapped, bytes);
    readback->Unmap();
    return result;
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

struct FrameResult
{
    uint32_t skyCount = 0;
    uint32_t drawCount = 0;
    std::vector<MeshletDrawData> draws;
    std::vector<float> color;
    std::vector<glm::mat4> gpuWorlds;
    uint64_t checksum = 0;
    uint32_t litPixels = 0;
};

void PresentColourImage(PresentContext& present, VkRenderDevice& device, const IGraphImage* color, VkExtent2D extent);

FrameResult RenderFrame(RenderScene& scene, VkRenderDevice& device, VkGraphResourceAllocator& graphAllocator,
                        DescriptorHeapService& heap, const FileShaderSourceProvider& shaderSource, const Camera& camera,
                        VkExtent2D extent, const std::filesystem::path& outputPath, bool debugVisibility = false,
                        PresentContext* present = nullptr)
{
    RenderGraphBuilder builder(RenderGraphServices{
        .device = &device,
        .resourceAllocator = &graphAllocator,
        .descriptorHeap = &heap,
        .shaderSource = &shaderSource,
    });
    AddOpaqueVisibilityPass(builder, device, scene, extent, camera.viewProjection, camera.eye);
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

    for (uint32_t pixel = 0; pixel < extent.width * extent.height; ++pixel)
    {
        const float r = result.color[pixel * 4 + 0];
        const float g = result.color[pixel * 4 + 1];
        const float b = result.color[pixel * 4 + 2];
        if (std::abs(r - 0.015F) > 0.002F || std::abs(g - 0.02F) > 0.002F || std::abs(b - 0.035F) > 0.002F)
        {
            ++result.litPixels;
        }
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
        const std::vector<MeshletGpuRecord> records = ReadBuffer<MeshletGpuRecord>(
            device, graphAllocator, meshletRecords, result.draws.empty() ? 0 : [&]
            {
                uint32_t maxIndex = 0;
                for (const MeshletDrawData& draw : result.draws) maxIndex = std::max(maxIndex, draw.meshletIndex);
                return maxIndex + 1;
            }(), "debug meshlet records");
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
    WriteRgbaPpm(outputPath, extent.width, extent.height, result.color);
    return result;
}

void VerifyGpuWorlds(const FrameResult& frame, const RenderScene& scene, const char* label)
{
    if (frame.gpuWorlds.size() != scene.Nodes().size())
    {
        throw std::runtime_error(std::string(label) + ": GPU instance count differs from scene nodes");
    }
    for (uint32_t slot = 0; slot < scene.Nodes().size(); ++slot)
    {
        if (MaxAbsDifference(frame.gpuWorlds[slot], scene.Nodes()[slot].world) > 1e-4F)
        {
            throw std::runtime_error(std::string(label) + ": GPU world matrix differs from scene node " +
                                     std::to_string(scene.Nodes()[slot].id));
        }
    }
}

std::string NodeIdsToString(const std::vector<uint32_t>& ids)
{
    std::ostringstream text;
    text << "[";
    for (size_t i = 0; i < ids.size(); ++i)
    {
        if (i != 0) text << ", ";
        text << ids[i];
    }
    text << "]";
    return text.str();
}

uint32_t OffscreenNodeSlot(const RenderScene& scene)
{
    for (uint32_t slot = 0; slot < scene.Nodes().size(); ++slot)
    {
        if (scene.Nodes()[slot].id == 300) return slot;
    }
    throw std::runtime_error("offscreen test node 300 is missing");
}

/// Blits the resolved colour image (already in TRANSFER_SRC_OPTIMAL after its
/// readback) into the acquired swapchain image, presents, and keeps the
/// window alive with repeat presents for a couple of seconds. The FIFO queue
/// paces the loop at vsync.
void PresentColourImage(PresentContext& present, VkRenderDevice& device, const IGraphImage* color, VkExtent2D extent)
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
}  // namespace

int main(int argc, char** argv)
{
    try
    {
        std::filesystem::path output = "render.ppm";
        std::filesystem::path stagePackage;
        bool presentMode = false;
        bool validation = true;
        for (int i = 1; i < argc; ++i)
        {
            const std::string arg = argv[i];
            if (arg == "--stage" && i + 1 < argc)
            {
                stagePackage = argv[++i];
            }
            else if (arg == "--present")
            {
                presentMode = true;
            }
            else if (arg == "--no-validation")
            {
                // Nsight capture injects its own layers, and its acquire
                // handling trips this app's fail-fast validation callback;
                // captures run with the app's layers off.
                validation = false;
            }
            else if (arg == "--out" && i + 1 < argc)
            {
                output = argv[++i];
            }
            else if (arg == "--help")
            {
                std::cout << "usage: rerbr-muyo-spike [--stage FILE.rerbrscene] [--present] [--out PATH]\n"
                             "  --present: render into a window (also makes the frames Nsight-capturable)\n"
                             "  without --stage: the procedural three-frame dirty-graph test\n";
                return 0;
            }
            else
            {
                throw std::runtime_error("unknown argument: " + arg);
            }
        }

        VkRenderDevice device;
        std::vector<const char*> instanceExtensions = {VK_EXT_DEBUG_UTILS_EXTENSION_NAME};
        std::vector<const char*> validationLayers;
        if (validation) validationLayers.push_back("VK_LAYER_KHRONOS_validation");
        if (presentMode) instanceExtensions.push_back(VK_KHR_SURFACE_EXTENSION_NAME);
#ifdef _WIN32
        if (presentMode) instanceExtensions.push_back(VK_KHR_WIN32_SURFACE_EXTENSION_NAME);
#endif
        device.Initialize(instanceExtensions, validationLayers);
        if (validation) device.InitializeDebugMessenger();
        VkExt::LoadInstanceFunctions(device.GetInstance());

        std::cout << "rerbr-muyo-spike: device " << device.GetPhysicalDeviceName() << "\n";

        std::vector<const char*> deviceExtensions = {
            VK_EXT_DESCRIPTOR_HEAP_EXTENSION_NAME,
            VK_KHR_SHADER_UNTYPED_POINTERS_EXTENSION_NAME,
            VK_EXT_MESH_SHADER_EXTENSION_NAME,
        };
        // The surface goes in before device creation so a present queue is
        // selected; the offscreen default keeps passing nullptr.
        PresentContext present;
        VkSurfaceKHR surface = VK_NULL_HANDLE;
        if (presentMode && !stagePackage.empty())
        {
            deviceExtensions.push_back(VK_KHR_SWAPCHAIN_EXTENSION_NAME);
#ifdef _WIN32
            present.Initialize(GetModuleHandleW(nullptr), nullptr, device, 1280, 720);
            surface = present.GetSurface();
#endif
        }
        const VkSurfaceKHR* surfaceParameter = surface != VK_NULL_HANDLE ? &surface : nullptr;
        device.CreateDevice(deviceExtensions, {}, surfaceParameter, {});
        std::cout << "rerbr-muyo-spike: descriptorHeap="
                  << (device.IsDescriptorHeapSupported() ? "supported" : "unsupported")
                  << ", untypedPointers=" << (device.IsShaderUntypedPointersSupported() ? "supported" : "unsupported")
                  << ", meshShader=" << (device.IsMeshShaderSupported() ? "supported" : "unsupported") << "\n";
        if (!device.IsDescriptorHeapEnabled() || !device.IsShaderUntypedPointersEnabled() || !device.IsMeshShaderEnabled())
        {
            throw std::runtime_error("required Vulkan features were not enabled");
        }
        const VkPhysicalDeviceMeshShaderPropertiesEXT& meshLimits = device.GetMeshShaderProperties();
        if (meshLimits.maxMeshOutputVertices < RERBR_MESHLET_MAX_VERTICES ||
            meshLimits.maxMeshOutputPrimitives < RERBR_MESHLET_MAX_TRIANGLES)
        {
            throw std::runtime_error("device mesh-shader limits are below the 64v/126t profile");
        }
        std::cout << "rerbr-muyo-spike: mesh limits " << meshLimits.maxMeshOutputVertices << " vertices, "
                  << meshLimits.maxMeshOutputPrimitives << " primitives\n";

        device.CreateCommandPools();
        VkMemoryAllocator memoryAllocator;
        memoryAllocator.Initalize(&device);

        try
        {
            DescriptorHeapService heap;
            // A stage package holds one static texture per texture slot; the rings cover a frame's uses.
            heap.Initialize(&device, DescriptorHeapService::Config{.ringSlots = 64, .inFlightCount = 1});
            VkGraphResourceAllocator graphAllocator(device, memoryAllocator);
            RenderScene scene;

            if (!stagePackage.empty())
            {
                const StagePackage package = LoadStagePackage(stagePackage.string());
                std::cout << "rerbr-muyo-spike: stage " << stagePackage.filename().string() << ": "
                          << package.meshes.size() << " opaque meshes (" << package.blendedMeshes
                          << " blended skipped), " << package.materials.size() << " materials, "
                          << package.textures.size() << " textures, " << package.width << "x" << package.height << "\n";
                scene.BuildFromPackage(package, device, memoryAllocator, graphAllocator, heap);
                if (presentMode)
                {
                    present.SetClientSize(package.width, package.height);
                    present.CreateSwapchain(device);
                }
                std::cout << "rerbr-muyo-spike: preprocessed " << scene.Meshes().size() << " meshes into "
                          << scene.CandidateCount() << " meshlets (" << scene.SkyCandidateCount()
                          << " sky candidates)\n";
                {
                    const MeshletGpuRecord& m0 = scene.Meshlet(0);
                    const MeshletGpuRecord& m1 = scene.Meshlet(1);
                    std::cout << "meshlet 0: range=" << m0.range[0] << "," << m0.range[1] << "," << m0.range[2] << ","
                              << m0.range[3] << " info=" << m0.info[0] << "," << m0.info[1] << "," << m0.info[2] << ","
                              << m0.info[3] << " sphere=" << m0.sphere[3] << "\n";
                    std::cout << "meshlet 1: range=" << m1.range[0] << "," << m1.range[1] << "," << m1.range[2] << ","
                              << m1.range[3] << " info=" << m1.info[0] << "," << m1.info[1] << "," << m1.info[2] << ","
                              << m1.info[3] << " sphere=" << m1.sphere[3] << "\n";
                }
                const FileShaderSourceProvider shaderSource(ExecutableDirectory(argv[0]) / "shaders");
                const VkExtent2D extent{package.width, package.height};

                Camera camera;
                camera.eye = package.eye;
                camera.viewProjection = package.viewProjection;
                camera.forward = package.forward;
                // How many sky candidates pass the CPU frustum test? Same math
                // as the cull shader.
                uint32_t skyVisible = 0;
                {
                    const std::array<glm::vec4, 6> planes = ExtractReversedZFrustumPlanes(camera.viewProjection);
                    for (uint32_t index = 0; index < scene.CandidateCount(); ++index)
                    {
                        const MeshletDrawData& candidate = scene.Candidates()[index];
                        if (!(scene.MaterialFlags(candidate.materialIndex) & RERBR_MATERIAL_SKY)) continue;
                        const MeshletGpuRecord meshlet = scene.Meshlet(candidate.meshletIndex);
                        const glm::vec3 center = glm::vec3(scene.Nodes()[candidate.instanceIndex].world *
                                                           glm::vec4(glm::vec3(meshlet.sphere), 1.0F));
                        const float radius = meshlet.sphere.w;
                        bool inFrustum = true;
                        for (const glm::vec4& plane : planes)
                        {
                            if (glm::dot(glm::vec3(plane), center) + plane.w < -radius)
                            {
                                inFrustum = false;
                                break;
                            }
                        }
                        skyVisible += inFrustum;
                    }
                }
                const FrameResult start = RenderFrame(scene, device, graphAllocator, heap, shaderSource, camera, extent,
                                                      FrameOutputPath(output, 0), /*debugVisibility=*/true,
                                                      presentMode ? &present : nullptr);
                // A second full render of the same view: Nsight's --capture-frame
                // trigger only accepts frames past the first, and frame 1 here
                // is the pipeline warm-up (shader/heap first use).
                const FrameResult startCaptured = presentMode
                    ? RenderFrame(scene, device, graphAllocator, heap, shaderSource, camera, extent,
                                  FrameOutputPath(output, 0), false, &present)
                    : start;
                std::cout << "start view: drawCount=" << start.drawCount << " skyCount=" << start.skyCount << " of "
                          << scene.CandidateCount() << " (" << scene.SkyCandidateCount()
                          << " sky candidates, " << skyVisible << " passing CPU frustum)"
                          << " meshlets, litPixels=" << start.litPixels << " of " << extent.width * extent.height
                          << " checksum=0x" << std::hex << start.checksum << std::dec << "\n";
                if (start.drawCount == 0 || start.litPixels < extent.width * extent.height / 20)
                {
                    throw std::runtime_error("the stage's start view drew nothing");
                }

                // A second camera along the start heading with the same (static) geometry: only the push
                // constants change, so no sparse upload is expected and the cull count is free to differ.
                Camera ahead = camera;
                ahead.eye = package.eye + package.forward * 25.0F;
                ahead.viewProjection = package.projection * StageViewMatrix(ahead.eye, package.forward);
                const FrameResult moved = RenderFrame(scene, device, graphAllocator, heap, shaderSource, ahead, extent,
                                                      FrameOutputPath(output, 1), /*debugVisibility=*/false,
                                                      presentMode ? &present : nullptr);
                if (scene.PendingUploadRanges().size() != 0)
                {
                    throw std::runtime_error("a camera-only change scheduled a sparse upload");
                }
                if (moved.litPixels < extent.width * extent.height / 20)
                {
                    throw std::runtime_error("the moved view drew nothing");
                }
                std::cout << "moved view: drawCount=" << moved.drawCount << " of " << scene.CandidateCount()
                          << " meshlets, litPixels=" << moved.litPixels << " checksum=0x" << std::hex
                          << moved.checksum << std::dec << "\n";
                std::cout << "rerbr-muyo-spike: PASS real stage rendered through GPU-driven mesh shaders\n";
                std::cout << "rerbr-muyo-spike: wrote " << output.parent_path().string() << "/*-frame*.ppm\n";
                // Torn down while the device is alive, before StageSuccess
                // unwinds the scene: the present window wants an explicit,
                // ordered shutdown.
                if (presentMode)
                {
                    // The last vkQueuePresentKHR may still be in flight; the
                    // queue must drain before the swapchain dies.
                    vkQueueWaitIdle(device.GetPresentQueue());
                    present.DestroySwapchain(device);
                    present.DestroyWindowAndSurface(device);
                }
                throw StageSuccess{};
            }

            const SceneDescription description = MakeRenderableTestScene();
            scene.Build(description, graphAllocator);
            const FileShaderSourceProvider shaderSource(ExecutableDirectory(argv[0]) / "shaders");
            const Camera camera = MakeCamera();
            const VkExtent2D extent{kExtent, kExtent};

            std::cout << "rerbr-muyo-spike: preprocessed " << scene.Meshes().size() << " meshes, "
                      << scene.Candidates().size() << " node-meshlet candidates\n";
            for (const MeshAssetInfo& mesh : scene.Meshes())
            {
                std::cout << "  mesh " << mesh.id << ": " << mesh.triangleCount << " triangles -> "
                          << mesh.meshletCount << " meshlets (material " << mesh.materialId << ")\n";
            }

            const uint32_t offscreenSlot = OffscreenNodeSlot(scene);
            const uint32_t expectedDrawCount = scene.CandidateCount() - 1;
            if (expectedDrawCount == 0 || scene.CandidateCount() < 2)
            {
                throw std::runtime_error("renderable scene has too few candidates");
            }

            const FrameResult frame0 = RenderFrame(scene, device, graphAllocator, heap, shaderSource, camera, extent,
                                                   FrameOutputPath(output, 0));
            if (frame0.drawCount != expectedDrawCount)
            {
                throw std::runtime_error("frame 0 culling count differs from expected (all but the off-screen node)");
            }
            for (const MeshletDrawData& draw : frame0.draws)
            {
                if (draw.instanceIndex == offscreenSlot)
                {
                    throw std::runtime_error("frame 0 GPU culling failed to reject the off-screen node");
                }
            }
            if (frame0.litPixels < 1024)
            {
                throw std::runtime_error("frame 0 colour resolve is mostly background");
            }
            VerifyGpuWorlds(frame0, scene, "frame 0");
            std::cout << "frame 0: drawCount=" << frame0.drawCount << " litPixels=" << frame0.litPixels
                      << " checksum=0x" << std::hex << frame0.checksum << std::dec << "\n";
            scene.ClearPendingUploads();

            const glm::mat4 immutableInstance = frame0.gpuWorlds[0];
            const glm::mat4 pivotLocal =
                glm::rotate(glm::mat4(1.0F), glm::radians(22.0F), glm::vec3(0.0F, 0.0F, 1.0F));
            if (!scene.SetNodeLocal(200, pivotLocal)) throw std::runtime_error("pivot node 200 was not found");
            if (!scene.FlushDirty()) throw std::runtime_error("pivot update did not produce a sparse upload");
            const std::vector<uint32_t> expectedPivotDirty = {200, 210, 220, 230};
            if (scene.LastUploadedNodeIds() != expectedPivotDirty)
            {
                throw std::runtime_error("pivot dirty set did not propagate to its descendants: " +
                                         NodeIdsToString(scene.LastUploadedNodeIds()));
            }

            const FrameResult frame1 = RenderFrame(scene, device, graphAllocator, heap, shaderSource, camera, extent,
                                                   FrameOutputPath(output, 1));
            if (frame1.drawCount != expectedDrawCount)
            {
                throw std::runtime_error("frame 1 draw count changed after the sparse pivot update");
            }
            VerifyGpuWorlds(frame1, scene, "frame 1");
            if (MaxAbsDifference(frame1.gpuWorlds[0], immutableInstance) > 1e-6F)
            {
                throw std::runtime_error("frame 1 touched an unrelated static node GPU record");
            }
            if (frame1.checksum == frame0.checksum)
            {
                throw std::runtime_error("frame 1 colour output did not change after the pivot update");
            }
            std::cout << "frame 1: sparse upload " << NodeIdsToString(scene.LastUploadedNodeIds())
                      << ", drawCount=" << frame1.drawCount << ", checksum=0x" << std::hex << frame1.checksum
                      << std::dec << "\n";
            scene.ClearPendingUploads();

            const glm::mat4 armLocal =
                glm::rotate(glm::mat4(1.0F), glm::radians(-28.0F), glm::vec3(0.0F, 0.0F, 1.0F));
            if (!scene.SetNodeLocal(220, armLocal)) throw std::runtime_error("arm node 220 was not found");
            if (!scene.FlushDirty()) throw std::runtime_error("arm update did not produce a sparse upload");
            const std::vector<uint32_t> expectedArmDirty = {220, 230};
            if (scene.LastUploadedNodeIds() != expectedArmDirty)
            {
                throw std::runtime_error("arm dirty set did not contain exactly the arm and its child: " +
                                         NodeIdsToString(scene.LastUploadedNodeIds()));
            }
            const FrameResult frame2 = RenderFrame(scene, device, graphAllocator, heap, shaderSource, camera, extent,
                                                   FrameOutputPath(output, 2));
            if (frame2.drawCount != expectedDrawCount)
            {
                throw std::runtime_error("frame 2 draw count changed after the sparse arm update");
            }
            VerifyGpuWorlds(frame2, scene, "frame 2");
            if (MaxAbsDifference(frame2.gpuWorlds[0], immutableInstance) > 1e-6F)
            {
                throw std::runtime_error("frame 2 touched an unrelated static node GPU record");
            }
            if (frame2.checksum == frame1.checksum)
            {
                throw std::runtime_error("frame 2 colour output did not change after the arm update");
            }
            std::cout << "frame 2: sparse upload " << NodeIdsToString(scene.LastUploadedNodeIds())
                      << ", drawCount=" << frame2.drawCount << ", checksum=0x" << std::hex << frame2.checksum
                      << std::dec << "\n";
            scene.ClearPendingUploads();

            std::cout << "rerbr-muyo-spike: PASS renderable scene, graph dirty propagation, sparse GPU uploads\n";
            std::cout << "rerbr-muyo-spike: wrote " << output.parent_path().string() << "/*-frame*.ppm\n";
        }
        catch (...)
        {
            memoryAllocator.Unintialize();
            device.DestroyCommandPools();
            device.DestroyDevice();
            device.Unintialize();
            throw;
        }

        memoryAllocator.Unintialize();
        device.DestroyCommandPools();
        device.DestroyDevice();
        device.Unintialize();
        return 0;
    }
    catch (const StageSuccess&)
    {
        return 0;
    }
    catch (const std::exception& error)
    {
        std::cerr << "rerbr-muyo-spike: " << error.what() << "\n";
        return 1;
    }
}
