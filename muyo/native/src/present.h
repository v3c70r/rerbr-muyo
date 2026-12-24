#pragma once

#include <cstdint>
#include <vector>
#include <vulkan/vulkan.h>

namespace Muyo
{
class VkRenderDevice;
}

/// A minimal Win32 window, Vulkan surface and swapchain for the spike's
/// present mode. Frame boundaries from vkQueuePresentKHR are what Nsight
/// Graphics capture (and the user's screen) need; the offscreen mode has
/// neither. The swapchain is fixed-size: the window is created at the render
/// size and never resized.
class PresentContext
{
public:
    /// Creates the window (size = `width` x `height` client pixels) and the
    /// Vulkan surface. Call before `VkRenderDevice::CreateDevice` so the
    /// device can select a present queue; `GetSurface()` then goes into
    /// `CreateDevice`'s surface parameter.
    bool Initialize(void* hinstance, void* hwndParent, Muyo::VkRenderDevice& device, uint32_t width, uint32_t height);
    /// Resizes the window so its client area is `width` x `height`. Call
    /// before `CreateSwapchain` when the render size is known late.
    void SetClientSize(uint32_t width, uint32_t height);
    /// Creates the swapchain and its image views. Call after `CreateDevice`.
    bool CreateSwapchain(Muyo::VkRenderDevice& device);
    void DestroyWindowAndSurface(Muyo::VkRenderDevice& device);
    void DestroySwapchain(Muyo::VkRenderDevice& device);

    /// Acquires the next swapchain image. Returns its index, or UINT32_MAX
    /// when the window was closed. The image is in UNDEFINED layout.
    uint32_t Acquire(Muyo::VkRenderDevice& device);
    /// Presents the image acquired last. Call after the blit into it has
    /// completed (the spike waits on the GPU before presenting).
    void Present(Muyo::VkRenderDevice& device);
    /// Pumps the window's message queue. Returns false when the user closed
    /// the window (close button or Escape).
    bool PumpMessages();
    /// Sets the window title (UTF-8).
    void SetTitle(const char* utf8);
    /// The Win32 window handle (nullptr off Windows) for input queries.
    void* GetWindow() const { return hwnd_; }

    VkSurfaceKHR GetSurface() const { return surface_; }
    /// The semaphore the last `Acquire` waits/signals on; a submission that
    /// touches the acquired image must wait on it.
    VkSemaphore GetAcquireSemaphore() const { return acquireSemaphore_; }
    VkImage GetImage(uint32_t index) const { return images_[index]; }
    uint32_t ImageCount() const { return static_cast<uint32_t>(images_.size()); }
    VkExtent2D GetExtent() const { return extent_; }

private:
    void* hinstance_ = nullptr;
    void* hwnd_ = nullptr;
    VkSurfaceKHR surface_ = VK_NULL_HANDLE;
    VkSwapchainKHR swapchain_ = VK_NULL_HANDLE;
    VkExtent2D extent_{};
    std::vector<VkImage> images_;
    std::vector<VkImageView> views_;
    VkSemaphore acquireSemaphore_ = VK_NULL_HANDLE;
    uint32_t acquired_ = UINT32_MAX;
    bool quit_ = false;
};
