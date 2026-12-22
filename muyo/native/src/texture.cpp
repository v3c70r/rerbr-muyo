#include "texture.h"

#include <cstring>
#include <stdexcept>

#include "VkMemoryAllocator.h"
#include "VkRenderDevice.h"

using namespace Muyo;
using namespace Muyo::RenderGraph;

namespace
{
void Transition(VkCommandBuffer commandBuffer, VkImage image, VkImageLayout oldLayout, VkImageLayout newLayout,
                VkAccessFlags2 srcAccess, VkAccessFlags2 dstAccess, VkPipelineStageFlags2 srcStage,
                VkPipelineStageFlags2 dstStage)
{
    VkImageMemoryBarrier2 barrier{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
    barrier.srcStageMask = srcStage;
    barrier.dstStageMask = dstStage;
    barrier.srcAccessMask = srcAccess;
    barrier.dstAccessMask = dstAccess;
    barrier.oldLayout = oldLayout;
    barrier.newLayout = newLayout;
    barrier.image = image;
    barrier.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    VkDependencyInfo dependency{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    dependency.imageMemoryBarrierCount = 1;
    dependency.pImageMemoryBarriers = &barrier;
    vkCmdPipelineBarrier2(commandBuffer, &dependency);
}
}  // namespace

SceneTexture::SceneTexture(VkRenderDevice& device, VkMemoryAllocator& allocator, uint32_t width, uint32_t height,
                           const uint8_t* rgba, const std::string& name)
    : device_(device), allocator_(allocator)
{
    extent_ = VkExtent2D{width, height};
    const size_t bytes = static_cast<size_t>(width) * height * 4;

    VkImageCreateInfo imageInfo{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    imageInfo.imageType = VK_IMAGE_TYPE_2D;
    imageInfo.format = VK_FORMAT_R8G8B8A8_UNORM;
    imageInfo.extent = {width, height, 1};
    imageInfo.mipLevels = 1;
    imageInfo.arrayLayers = 1;
    imageInfo.samples = VK_SAMPLE_COUNT_1_BIT;
    imageInfo.tiling = VK_IMAGE_TILING_OPTIMAL;
    imageInfo.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    imageInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    imageInfo.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    allocator_.AllocateImage(&imageInfo, VMA_MEMORY_USAGE_GPU_ONLY, image_, allocation_);

    viewInfo_.image = image_;
    viewInfo_.viewType = VK_IMAGE_VIEW_TYPE_2D;
    viewInfo_.format = VK_FORMAT_R8G8B8A8_UNORM;
    viewInfo_.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    if (vkCreateImageView(device_.GetDevice(), &viewInfo_, nullptr, &view_) != VK_SUCCESS)
    {
        throw std::runtime_error("scene texture: view creation failed");
    }
    SetDebugName(name);

    VkBuffer staging = VK_NULL_HANDLE;
    VmaAllocation stagingAllocation = VK_NULL_HANDLE;
    allocator_.AllocateBuffer(bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VMA_MEMORY_USAGE_CPU_TO_GPU, staging,
                              stagingAllocation);
    void* mapped = nullptr;
    allocator_.MapBuffer(stagingAllocation, &mapped);
    std::memcpy(mapped, rgba, bytes);
    allocator_.UnmapBuffer(stagingAllocation);

    device_.ExecuteImmediateCommand(
        [&](VkCommandBuffer commandBuffer)
        {
            Transition(commandBuffer, image_, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 0,
                       VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
                       VK_PIPELINE_STAGE_2_TRANSFER_BIT);
            VkBufferImageCopy region{};
            region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            region.imageExtent = {width, height, 1};
            vkCmdCopyBufferToImage(commandBuffer, staging, image_, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
            Transition(commandBuffer, image_, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                       VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                       VK_ACCESS_2_SHADER_READ_BIT, VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                       VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT);
        });
    allocator_.FreeBuffer(staging, stagingAllocation);
}

SceneTexture::~SceneTexture()
{
    if (view_ != VK_NULL_HANDLE) vkDestroyImageView(device_.GetDevice(), view_, nullptr);
    if (image_ != VK_NULL_HANDLE || allocation_ != VK_NULL_HANDLE) allocator_.FreeImage(image_, allocation_);
}

void SceneTexture::SetDebugName(const std::string& name) const
{
    if (!device_.IsValidationLayerEnabled()) return;
    VkDebugUtilsObjectNameInfoEXT info{VK_STRUCTURE_TYPE_DEBUG_UTILS_OBJECT_NAME_INFO_EXT};
    info.objectType = VK_OBJECT_TYPE_IMAGE;
    info.objectHandle = reinterpret_cast<uint64_t>(image_);
    info.pObjectName = name.c_str();
    auto set = reinterpret_cast<PFN_vkSetDebugUtilsObjectNameEXT>(
        vkGetInstanceProcAddr(device_.GetInstance(), "vkSetDebugUtilsObjectNameEXT"));
    if (set != nullptr) set(device_.GetDevice(), &info);
}
