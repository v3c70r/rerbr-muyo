#include "render_core.h"

#include <stdexcept>
#include <vector>

#include "VkExtFuncsLoader.h"

namespace rerbr
{
FrameRenderer::FrameRenderer(RenderScene& scene, VkRenderDevice& device, VkGraphResourceAllocator& graphAllocator,
                             DescriptorHeapService& heap, const FileShaderSourceProvider& shaderSource,
                             VkExtent2D extent)
    : extent_(extent), device_(device), allocator_(graphAllocator), scene_(scene), view_(std::make_shared<FrameView>())
{
    builder_ = std::make_unique<RenderGraphBuilder>(RenderGraphServices{
        .device = &device,
        .resourceAllocator = &graphAllocator,
        .descriptorHeap = &heap,
        .shaderSource = &shaderSource,
    });
    AddOpaqueVisibilityPass(*builder_, device, scene, extent, view_);
    builder_->Build();
}

FrameRenderer::~FrameRenderer() = default;

const IGraphImage* FrameRenderer::ColorImage() const
{
    const auto* color = dynamic_cast<const IGraphImage*>(builder_->ResolveResource(RerbrOpaqueVisibility::kColor));
    if (color == nullptr) throw std::runtime_error("frame renderer: the colour image did not resolve");
    return color;
}

void FrameRenderer::TransitionColor(VkImageLayout oldLayout, VkImageLayout newLayout, VkPipelineStageFlags2 srcStage,
                                    VkAccessFlags2 srcAccess, VkPipelineStageFlags2 dstStage, VkAccessFlags2 dstAccess)
{
    const IGraphImage* color = ColorImage();
    device_.ExecuteImmediateCommand(
        [&](VkCommandBuffer commandBuffer)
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
        });
}

void FrameRenderer::Render(const Camera& camera, PresentContext* present)
{
    view_->viewProjection = camera.viewProjection;
    view_->eye = camera.eye;
    // The geometry the host rewrote since the last frame (`SetMeshPositions`, node transforms): staged
    // now, copied by the graph's upload node, forgotten once the frame consumed them.
    scene_.FlushDirty();
    builder_->Execute();
    scene_.ClearPendingUploads();
    if (present != nullptr)
    {
        // PresentColourImage moves the image GENERAL -> TRANSFER_SRC -> GENERAL
        // itself, so the graph finds the layout its resolve left.
        PresentColourImage(*present, device_, ColorImage(), extent_, VK_IMAGE_LAYOUT_GENERAL);
    }
}

void FrameRenderer::WaitIdle()
{
    builder_->WaitIdle();
}

void FrameRenderer::ReadDrawCounts(uint32_t& opaque, uint32_t& sky, uint32_t& cutout)
{
    WaitIdle();
    const auto* count = dynamic_cast<const IGraphBuffer*>(builder_->ResolveResource(RerbrOpaqueVisibility::kDrawCount));
    const auto* skyCount =
        dynamic_cast<const IGraphBuffer*>(builder_->ResolveResource(RerbrOpaqueVisibility::kSkyDrawCount));
    const auto* cutoutCount =
        dynamic_cast<const IGraphBuffer*>(builder_->ResolveResource(RerbrOpaqueVisibility::kCutoutDrawCount));
    if (count == nullptr || skyCount == nullptr || cutoutCount == nullptr)
    {
        throw std::runtime_error("frame renderer: the count buffers did not resolve");
    }
    opaque = ReadBuffer<uint32_t>(device_, allocator_, count, 1, "opaque draw count")[0];
    sky = ReadBuffer<uint32_t>(device_, allocator_, skyCount, 1, "sky draw count")[0];
    cutout = ReadBuffer<uint32_t>(device_, allocator_, cutoutCount, 1, "cut-out draw count")[0];
}

std::vector<uint8_t> FrameRenderer::ReadColorRgba8(uint32_t* coverage)
{
    WaitIdle();
    const IGraphImage* color = ColorImage();
    if (coverage != nullptr)
    {
        const auto* meshletImage = dynamic_cast<const IGraphImage*>(
            builder_->ResolveResource(RerbrOpaqueVisibility::kVisibilityMeshlet));
        if (meshletImage == nullptr) throw std::runtime_error("frame renderer: the visibility image did not resolve");
        const std::vector<uint32_t> meshletIds =
            ReadR32Image(device_, allocator_, meshletImage, extent_.width, extent_.height, "coverage");
        *coverage = 0;
        for (uint32_t meshletId : meshletIds) *coverage += meshletId != RERBR_VISIBILITY_BACKGROUND;
    }
    const std::vector<float> floats =
        ReadRgba32fImage(device_, allocator_, color, extent_.width, extent_.height, "colour");
    // The readback leaves the image in TRANSFER_SRC_OPTIMAL; back to GENERAL,
    // the layout the graph's resolve expects, for the next execution.
    TransitionColor(VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                    VK_ACCESS_2_TRANSFER_READ_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                    VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_SHADER_READ_BIT);
    std::vector<uint8_t> rgba(floats.size());
    for (size_t pixel = 0; pixel < floats.size() / 4; ++pixel)
    {
        rgba[pixel * 4 + 0] = EncodeSrgb(floats[pixel * 4 + 0]);
        rgba[pixel * 4 + 1] = EncodeSrgb(floats[pixel * 4 + 1]);
        rgba[pixel * 4 + 2] = EncodeSrgb(floats[pixel * 4 + 2]);
        rgba[pixel * 4 + 3] = 255;
    }
    return rgba;
}
}  // namespace rerbr
