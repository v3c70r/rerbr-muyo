#include <vulkan/vulkan.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>

#include "DescriptorHeapService.h"
#include "RenderGraph/RenderGraphBuilder.h"
#include "RenderGraph/RenderGraphResources.h"
#include "RenderGraph/ShaderSourceProvider.h"
#include "VkExtFuncsLoader.h"
#include "VkGraphResourceAllocator.h"
#include "VkMemoryAllocator.h"
#include "VkRenderDevice.h"

#include "opaque_scene.h"
#include "opaque_visibility.h"
#include "shared/RenderGraph/Meshlets.h"

using namespace Muyo;
using namespace Muyo::RenderGraph;

namespace
{
constexpr uint32_t kExtent = 64;

struct Camera
{
    glm::vec3 eye{0.0F, 0.0F, 4.0F};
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

std::vector<uint32_t> ReadR32Image(VkRenderDevice& device, IGraphResourceAllocator& allocator,
                                   const IGraphImage* image, uint32_t width, uint32_t height, const char* name)
{
    if (image == nullptr) throw std::runtime_error(std::string("readback: image '") + name + "' did not resolve");
    const size_t bytes = static_cast<size_t>(width) * height * sizeof(uint32_t);
    auto readback = allocator.CreateBuffer(bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, GraphMemoryUsage::CpuToGpu,
                                           std::string("rerbr readback ") + name);
    device.ExecuteImmediateCommand(
        [&](VkCommandBuffer commandBuffer)
        {
            VkImageMemoryBarrier2 barrier{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
            barrier.srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
            barrier.dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
            barrier.srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
            barrier.dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
            barrier.oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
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

std::vector<float> ReadDepthImage(VkRenderDevice& device, IGraphResourceAllocator& allocator, const IGraphImage* image,
                                  uint32_t width, uint32_t height)
{
    if (image == nullptr) throw std::runtime_error("readback: depth image did not resolve");
    const size_t bytes = static_cast<size_t>(width) * height * sizeof(float);
    auto readback = allocator.CreateBuffer(bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, GraphMemoryUsage::CpuToGpu,
                                           "rerbr readback depth");
    device.ExecuteImmediateCommand(
        [&](VkCommandBuffer commandBuffer)
        {
            VkImageMemoryBarrier2 barrier{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
            barrier.srcStageMask =
                VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;
            barrier.dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
            barrier.srcAccessMask = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
            barrier.dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
            barrier.oldLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
            barrier.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
            barrier.image = image->getImage();
            barrier.subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1};
            VkDependencyInfo dependency{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
            dependency.imageMemoryBarrierCount = 1;
            dependency.pImageMemoryBarriers = &barrier;
            vkCmdPipelineBarrier2(commandBuffer, &dependency);

            VkBufferImageCopy region{};
            region.imageSubresource = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 0, 1};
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
    std::vector<float> result(static_cast<size_t>(width) * height);
    void* mapped = readback->Map();
    if (mapped == nullptr) throw std::runtime_error("readback: depth buffer is not host-mapped");
    std::memcpy(result.data(), mapped, bytes);
    readback->Unmap();
    return result;
}

void WriteVisibilityPpm(const std::filesystem::path& path, uint32_t width, uint32_t height,
                        const std::vector<uint32_t>& meshletIds)
{
    if (path.has_parent_path()) std::filesystem::create_directories(path.parent_path());
    std::ofstream out(path, std::ios::binary);
    if (!out) throw std::runtime_error("cannot write " + path.string());
    out << "P6\n" << width << " " << height << "\n255\n";
    for (uint32_t id : meshletIds)
    {
        uint8_t r = 8;
        uint8_t g = 10;
        uint8_t b = 16;
        if (id != RERBR_VISIBILITY_BACKGROUND)
        {
            if (id == 0)
            {
                r = 45;
                g = 120;
                b = 235;
            }
            else if (id == 1)
            {
                r = 245;
                g = 110;
                b = 35;
            }
            else
            {
                r = static_cast<uint8_t>(80 + (id * 53u) % 160u);
                g = static_cast<uint8_t>(70 + (id * 97u) % 160u);
                b = static_cast<uint8_t>(90 + (id * 31u) % 160u);
            }
        }
        const char rgb[3] = {static_cast<char>(r), static_cast<char>(g), static_cast<char>(b)};
        out.write(rgb, 3);
    }
}

std::filesystem::path ExecutableDirectory(const char* argv0)
{
    return std::filesystem::absolute(std::filesystem::path(argv0)).parent_path();
}
}  // namespace

int main(int argc, char** argv)
{
    try
    {
        std::filesystem::path output = "visibility.ppm";
        for (int i = 1; i < argc; ++i)
        {
            const std::string arg = argv[i];
            if (arg == "--out" && i + 1 < argc)
            {
                output = argv[++i];
            }
            else if (arg == "--help")
            {
                std::cout << "usage: rerbr-muyo-spike [--out PATH]\n";
                return 0;
            }
            else
            {
                throw std::runtime_error("unknown argument: " + arg);
            }
        }

        VkRenderDevice device;
        const std::vector<const char*> instanceExtensions = {VK_EXT_DEBUG_UTILS_EXTENSION_NAME};
        const std::vector<const char*> validationLayers = {"VK_LAYER_KHRONOS_validation"};
        device.Initialize(instanceExtensions, validationLayers);
        device.InitializeDebugMessenger();
        VkExt::LoadInstanceFunctions(device.GetInstance());

        std::cout << "rerbr-muyo-spike: device " << device.GetPhysicalDeviceName() << "\n";

        const std::vector<const char*> deviceExtensions = {
            VK_EXT_DESCRIPTOR_HEAP_EXTENSION_NAME,
            VK_KHR_SHADER_UNTYPED_POINTERS_EXTENSION_NAME,
            VK_EXT_MESH_SHADER_EXTENSION_NAME,
        };
        device.CreateDevice(deviceExtensions, {}, nullptr, {});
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
            heap.Initialize(&device, DescriptorHeapService::Config{.inFlightCount = 1});
            VkGraphResourceAllocator graphAllocator(device, memoryAllocator);

            OpaqueScene scene = MakeTestOpaqueScene();
            scene.Upload(graphAllocator);

            const FileShaderSourceProvider shaderSource(ExecutableDirectory(argv[0]) / "shaders");
            const Camera camera = MakeCamera();
            const VkExtent2D extent{kExtent, kExtent};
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
            const auto* meshletResource =
                dynamic_cast<const IGraphImage*>(builder.ResolveResource(RerbrOpaqueVisibility::kVisibilityMeshlet));
            const auto* triangleResource =
                dynamic_cast<const IGraphImage*>(builder.ResolveResource(RerbrOpaqueVisibility::kVisibilityTriangle));
            const auto* depthResource =
                dynamic_cast<const IGraphImage*>(builder.ResolveResource(RerbrOpaqueVisibility::kVisibilityDepth));

            const std::vector<uint32_t> counts = ReadBuffer<uint32_t>(device, graphAllocator, countResource, 1, "count");
            const uint32_t drawCount = counts[0];
            if (drawCount > scene.candidates.size())
            {
                throw std::runtime_error("GPU emitted more mesh tasks than candidates");
            }
            const std::vector<MeshletDrawData> draws =
                ReadBuffer<MeshletDrawData>(device, graphAllocator, drawDataResource, drawCount, "draw data");
            const std::vector<uint32_t> meshletIds =
                ReadR32Image(device, graphAllocator, meshletResource, kExtent, kExtent, "visibility meshlet");
            const std::vector<uint32_t> topologies =
                ReadR32Image(device, graphAllocator, triangleResource, kExtent, kExtent, "visibility topology");
            const std::vector<float> depths =
                ReadDepthImage(device, graphAllocator, depthResource, kExtent, kExtent);

            std::vector<uint32_t> visibleMeshlets;
            for (const MeshletDrawData& draw : draws) visibleMeshlets.push_back(draw.meshletIndex);
            std::sort(visibleMeshlets.begin(), visibleMeshlets.end());
            std::cout << "rerbr-muyo-spike: GPU-visible candidates " << drawCount;
            for (uint32_t id : visibleMeshlets) std::cout << " " << id;
            std::cout << "\n";

            WriteVisibilityPpm(output, kExtent, kExtent, meshletIds);

            bool sawBackdrop = false;
            bool sawForeground = false;
            bool sawCulled = false;
            for (uint32_t id : meshletIds)
            {
                if (id == 0) sawBackdrop = true;
                if (id == 1) sawForeground = true;
                if (id == 2) sawCulled = true;
            }
            const size_t center = static_cast<size_t>(kExtent / 2) * kExtent + kExtent / 2;
            const glm::vec4 clip = camera.viewProjection * glm::vec4(0.25F, 0.0F, 0.0F, 1.0F);
            const float expectedDepth = clip.z / clip.w;
            std::cout << "rerbr-muyo-spike: centre id=" << meshletIds[center] << ", topology=0x" << std::hex
                      << topologies[center] << std::dec << ", depth=" << depths[center]
                      << " (expected " << expectedDepth << ")\n";

            if (drawCount != 2 || visibleMeshlets != std::vector<uint32_t>{0, 1})
            {
                throw std::runtime_error("GPU culling did not emit exactly meshlets 0 and 1");
            }
            if (!sawBackdrop || !sawForeground || sawCulled)
            {
                throw std::runtime_error("visibility buffer coverage mismatch");
            }
            if (meshletIds[center] != 1 || (topologies[center] & RERBR_INSTANCE_ID_MASK) != 0 ||
                (topologies[center] >> RERBR_TRIANGLE_ID_SHIFT) > 1)
            {
                throw std::runtime_error("visibility centre is not the foreground meshlet");
            }
            if (std::abs(depths[center] - expectedDepth) > 1e-4F)
            {
                throw std::runtime_error("reversed-Z depth does not match the CPU projection");
            }

            std::cout << "rerbr-muyo-spike: wrote " << output.string() << "\n";
            std::cout << "rerbr-muyo-spike: PASS opaque GPU-driven visibility\n";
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
    catch (const std::exception& error)
    {
        std::cerr << "rerbr-muyo-spike: " << error.what() << "\n";
        return 1;
    }
}
