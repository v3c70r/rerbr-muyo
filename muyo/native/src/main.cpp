#include <vulkan/vulkan.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>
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

#include "opaque_visibility.h"
#include "scene.h"
#include "shared/RenderGraph/Meshlets.h"

using namespace Muyo;
using namespace Muyo::RenderGraph;

namespace
{
constexpr uint32_t kExtent = 256;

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
    linear = std::clamp(linear, 0.0F, 1.0F);
    const float srgb =
        linear <= 0.0031308F ? 12.92F * linear : 1.055F * std::pow(linear, 1.0F / 2.4F) - 0.055F;
    return static_cast<uint8_t>(std::lround(srgb * 255.0F));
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
    uint32_t drawCount = 0;
    std::vector<MeshletDrawData> draws;
    std::vector<float> color;
    std::vector<glm::mat4> gpuWorlds;
    uint64_t checksum = 0;
    uint32_t litPixels = 0;
};

FrameResult RenderFrame(RenderScene& scene, VkRenderDevice& device, VkGraphResourceAllocator& graphAllocator,
                        DescriptorHeapService& heap, const FileShaderSourceProvider& shaderSource, const Camera& camera,
                        VkExtent2D extent, const std::filesystem::path& outputPath)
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
}  // namespace

int main(int argc, char** argv)
{
    try
    {
        std::filesystem::path output = "render.ppm";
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
            RenderScene scene;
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
    catch (const std::exception& error)
    {
        std::cerr << "rerbr-muyo-spike: " << error.what() << "\n";
        return 1;
    }
}
