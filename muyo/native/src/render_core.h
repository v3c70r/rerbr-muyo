#pragma once

#include <array>
#include <memory>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif
#include <vulkan/vulkan.h>

#include <glm/glm.hpp>

#include "DescriptorHeapService.h"
#include "RenderGraph/RenderGraphBuilder.h"
#include "RenderGraph/RenderGraphResources.h"
#include "RenderGraph/ShaderSourceProvider.h"
#include "VkGraphResourceAllocator.h"
#include "VkRenderDevice.h"

#include "opaque_visibility.h"
#include "present.h"
#include "scene.h"
#include "stage_package.h"
#include "shared/RenderGraph/Meshlets.h"

using namespace Muyo;
using namespace Muyo::RenderGraph;

/// The renderer's shared core: the frame graph submission, the readbacks the
/// spike's tests and the viewer's screenshot path use, and the present blit.
/// Included by the spike executable and by the C ABI library's entry points.
namespace rerbr
{
struct Camera
{
    glm::vec3 eye{0.0F, 0.0F, 4.0F};
    glm::vec3 forward{0.0F, 0.0F, 1.0F};
    glm::mat4 view{1.0F};
    glm::mat4 viewProjection{1.0F};
};

glm::mat4 ReversedZProjection(float fovYRadians, float aspect, float nearPlane, float farPlane);
Camera MakeCamera();

template <typename T>
std::vector<T> ReadBuffer(VkRenderDevice& device, IGraphResourceAllocator& allocator, const IGraphBuffer* source,
                          size_t count, const char* name);

std::vector<float> ReadRgba32fImage(VkRenderDevice& device, IGraphResourceAllocator& allocator,
                                    const IGraphImage* image, uint32_t width, uint32_t height, const char* name);
std::vector<uint32_t> ReadR32Image(VkRenderDevice& device, IGraphResourceAllocator& allocator, const IGraphImage* image,
                                   uint32_t width, uint32_t height, const char* name);

uint8_t EncodeSrgb(float linear);
void WriteRgbaPpm(const std::filesystem::path& path, uint32_t width, uint32_t height,
                  const std::vector<float>& rgba);
std::filesystem::path FrameOutputPath(const std::filesystem::path& base, uint32_t frame);
std::filesystem::path ExecutableDirectory(const char* argv0);
uint64_t Checksum(const std::vector<float>& values);
float MaxAbsDifference(const glm::mat4& a, const glm::mat4& b);

struct FrameResult
{
    uint32_t skyCount = 0;
    uint32_t drawCount = 0;
    /// Cut-out mesh tasks (alpha-tested meshlets; one per 64-triangle slice).
    uint32_t cutoutCount = 0;
    std::vector<MeshletDrawData> draws;
    std::vector<float> color;
    std::vector<glm::mat4> gpuWorlds;
    uint64_t checksum = 0;
    /// Pixels the geometry pass covered (the visibility buffer's), not a colour test.
    uint32_t litPixels = 0;
};

/// Blits the resolved colour into the acquired swapchain image and presents.
/// `colorLayout` is the colour image's current layout: TRANSFER_SRC_OPTIMAL
/// after a readback, GENERAL straight after the resolve; in the latter case
/// the image is barriered to TRANSFER_SRC for the blit and back to GENERAL
/// afterwards, so the graph finds the layout it left it in.
void PresentColourImage(PresentContext& present, VkRenderDevice& device, const IGraphImage* color, VkExtent2D extent,
                        VkImageLayout colorLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);

FrameResult RenderFrame(RenderScene& scene, VkRenderDevice& device, VkGraphResourceAllocator& graphAllocator,
                        DescriptorHeapService& heap, const FileShaderSourceProvider& shaderSource, const Camera& camera,
                        VkExtent2D extent, const std::filesystem::path& outputPath, bool debugVisibility = false,
                        PresentContext* present = nullptr);

/// A frame graph declared once and executed per frame: the session's render
/// path. Every frame updates the camera and executes; nothing is read back, so
/// the GPU's draw counts stay on the GPU (Muyo reuses the compiled pipelines
/// and the transient arenas across executions of one builder). The readbacks
/// below are for screenshots and explicit debug counters only.
class FrameRenderer
{
public:
    FrameRenderer(RenderScene& scene, VkRenderDevice& device, VkGraphResourceAllocator& graphAllocator,
                  DescriptorHeapService& heap, const FileShaderSourceProvider& shaderSource, VkExtent2D extent);
    ~FrameRenderer();
    FrameRenderer(const FrameRenderer&) = delete;
    FrameRenderer& operator=(const FrameRenderer&) = delete;

    /// Executes one frame from `camera` and, with a present context, blits it
    /// to the swapchain and presents. Returns once the frame is on screen.
    void Render(const Camera& camera, PresentContext* present = nullptr);
    /// Waits for every execution to finish (before a readback).
    void WaitIdle();
    /// The GPU cull's counts of the last executed frame (a readback).
    void ReadDrawCounts(uint32_t& opaque, uint32_t& sky, uint32_t& cutout);
    /// The last executed frame's colour as RGBA8 (`width * height * 4`; a readback).
    /// With `coverage`, also how many pixels the geometry pass covered.
    std::vector<uint8_t> ReadColorRgba8(uint32_t* coverage = nullptr);
    uint32_t Width() const { return extent_.width; }
    uint32_t Height() const { return extent_.height; }

private:
    VkExtent2D extent_{};
    VkRenderDevice& device_;
    VkGraphResourceAllocator& allocator_;
    RenderScene& scene_;
    std::shared_ptr<FrameView> view_;
    std::unique_ptr<RenderGraphBuilder> builder_;
    const IGraphImage* ColorImage() const;
    void TransitionColor(VkImageLayout oldLayout, VkImageLayout newLayout, VkPipelineStageFlags2 srcStage,
                         VkAccessFlags2 srcAccess, VkPipelineStageFlags2 dstStage, VkAccessFlags2 dstAccess);
};

// The template body lives in the header so callers in both binaries can
// instantiate it; the non-template functions are in render_core.cpp.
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

}  // namespace rerbr
