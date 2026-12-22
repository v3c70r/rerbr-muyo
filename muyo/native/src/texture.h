#pragma once

#include <cstdint>
#include <string>
#include <vulkan/vulkan.h>
#include <vk_mem_alloc.h>

#include "RenderGraph/RenderGraphResources.h"

namespace Muyo
{
class VkRenderDevice;
class VkMemoryAllocator;
}  // namespace Muyo

/// A GPU-resident RGBA8 texture the shaders sample through a static heap slot.
/// It implements `IGraphImage` so the descriptor heap can write its view; the
/// pixels are uploaded once through a staging copy and the image is left in
/// `SHADER_READ_ONLY_OPTIMAL`.
class SceneTexture final : public Muyo::RenderGraph::IGraphImage
{
public:
    SceneTexture(Muyo::VkRenderDevice& device, Muyo::VkMemoryAllocator& allocator, uint32_t width, uint32_t height,
                 const uint8_t* rgba, const std::string& name);
    ~SceneTexture() override;
    SceneTexture(const SceneTexture&) = delete;
    SceneTexture& operator=(const SceneTexture&) = delete;

    Muyo::RenderGraph::ResourceKind GetResourceKind() const override
    {
        return Muyo::RenderGraph::ResourceKind::IMAGE;
    }
    VkObjectType GetVkObjectType() const override { return VK_OBJECT_TYPE_IMAGE; }
    void SetDebugName(const std::string& name) const override;
    VkImage getImage() const override { return image_; }
    VkImageView getView() const override { return view_; }
    const VkImageViewCreateInfo& GetImageViewCreateInfo() const override { return viewInfo_; }
    VkFormat GetImageFormat() const override { return VK_FORMAT_R8G8B8A8_UNORM; }
    VkExtent2D GetImageExtent() const override { return extent_; }
    VkImageUsageFlags GetImageUsage() const override
    {
        return VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    }
    uint32_t GetImageMipCount() const override { return 1; }
    uint32_t GetImageLayerCount() const override { return 1; }
    VkSampleCountFlagBits GetImageSampleCount() const override { return VK_SAMPLE_COUNT_1_BIT; }

private:
    Muyo::VkRenderDevice& device_;
    Muyo::VkMemoryAllocator& allocator_;
    VkImage image_ = VK_NULL_HANDLE;
    VmaAllocation allocation_ = VK_NULL_HANDLE;
    VkImageView view_ = VK_NULL_HANDLE;
    VkImageViewCreateInfo viewInfo_{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    VkExtent2D extent_{};
};
