#include "present.h"

#include <stdexcept>
#include <string>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

#include "VkRenderDevice.h"

namespace
{
constexpr wchar_t kWindowClassName[] = L"rerbr-muyo-spike-window";

#ifdef _WIN32
LRESULT CALLBACK WindowProc(HWND window, UINT message, WPARAM wParam, LPARAM lParam)
{
    if (message == WM_CLOSE || message == WM_DESTROY)
    {
        // The owner pumps messages and stops when WM_QUIT arrives; the window
        // itself is destroyed in DestroyWindowAndSurface.
        PostQuitMessage(0);
        return 0;
    }
    return DefWindowProcW(window, message, wParam, lParam);
}
#endif

[[noreturn]] void Fail(const std::string& message) { throw std::runtime_error("present: " + message); }
}  // namespace

bool PresentContext::Initialize(void* hinstance, void* hwndParent, Muyo::VkRenderDevice& device, uint32_t width,
                                uint32_t height)
{
#ifdef _WIN32
    hinstance_ = hinstance;
    static bool classRegistered = false;
    if (!classRegistered)
    {
        WNDCLASSEXW windowClass{sizeof(WNDCLASSEXW)};
        windowClass.style = CS_HREDRAW | CS_VREDRAW;
        windowClass.lpfnWndProc = WindowProc;
        windowClass.hInstance = static_cast<HINSTANCE>(hinstance);
        windowClass.hCursor = LoadCursorW(nullptr, IDC_ARROW);
        windowClass.lpszClassName = kWindowClassName;
        if (RegisterClassExW(&windowClass) == 0) Fail("RegisterClassExW failed");
        classRegistered = true;
    }
    RECT rectangle{0, 0, static_cast<LONG>(width), static_cast<LONG>(height)};
    AdjustWindowRect(&rectangle, WS_OVERLAPPEDWINDOW, FALSE);
    hwnd_ = CreateWindowExW(0, kWindowClassName, L"ReRBR Muyo opaque visibility", WS_OVERLAPPEDWINDOW,
                            CW_USEDEFAULT, CW_USEDEFAULT, rectangle.right - rectangle.left,
                            rectangle.bottom - rectangle.top, static_cast<HWND>(hwndParent), nullptr,
                            static_cast<HINSTANCE>(hinstance), nullptr);
    if (hwnd_ == nullptr) Fail("CreateWindowExW failed");
    ShowWindow(static_cast<HWND>(hwnd_), SW_SHOWNORMAL);

    VkWin32SurfaceCreateInfoKHR surfaceInfo{VK_STRUCTURE_TYPE_WIN32_SURFACE_CREATE_INFO_KHR};
    surfaceInfo.hinstance = static_cast<HINSTANCE>(hinstance);
    surfaceInfo.hwnd = static_cast<HWND>(hwnd_);
    if (vkCreateWin32SurfaceKHR(device.GetInstance(), &surfaceInfo, nullptr, &surface_) != VK_SUCCESS)
    {
        Fail("vkCreateWin32SurfaceKHR failed");
    }
    return true;
#else
    (void)hinstance; (void)hwndParent; (void)device; (void)width; (void)height;
    Fail("present mode is Windows-only in this spike");
#endif
}

bool PresentContext::CreateSwapchain(Muyo::VkRenderDevice& device)
{
    VkSurfaceCapabilitiesKHR capabilities{};
    vkGetPhysicalDeviceSurfaceCapabilitiesKHR(device.GetPhysicalDevice(), surface_, &capabilities);
    extent_ = capabilities.currentExtent;
    if (extent_.width == UINT32_MAX)
    {
        extent_ = VkExtent2D{static_cast<uint32_t>(0), static_cast<uint32_t>(0)};
        Fail("the window reports an undefined extent");
    }
    uint32_t formatCount = 0;
    vkGetPhysicalDeviceSurfaceFormatsKHR(device.GetPhysicalDevice(), surface_, &formatCount, nullptr);
    std::vector<VkSurfaceFormatKHR> formats(formatCount);
    vkGetPhysicalDeviceSurfaceFormatsKHR(device.GetPhysicalDevice(), surface_, &formatCount, formats.data());
    VkSurfaceFormatKHR format = formats[0];
    for (const VkSurfaceFormatKHR& candidate : formats)
    {
        if (candidate.format == VK_FORMAT_B8G8R8A8_UNORM &&
            candidate.colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR)
        {
            format = candidate;
            break;
        }
    }
    const uint32_t imageCount = capabilities.minImageCount < 2 ? 2 : capabilities.minImageCount;
    VkSwapchainCreateInfoKHR info{VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR};
    info.surface = surface_;
    info.minImageCount = imageCount;
    info.imageFormat = format.format;
    info.imageColorSpace = format.colorSpace;
    info.imageExtent = extent_;
    info.imageArrayLayers = 1;
    info.imageUsage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    info.imageSharingMode = VK_SHARING_MODE_EXCLUSIVE;
    info.preTransform = capabilities.currentTransform;
    info.compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
    info.presentMode = VK_PRESENT_MODE_FIFO_KHR;
    info.clipped = VK_TRUE;
    if (vkCreateSwapchainKHR(device.GetDevice(), &info, nullptr, &swapchain_) != VK_SUCCESS)
    {
        Fail("vkCreateSwapchainKHR failed");
    }

    uint32_t count = 0;
    vkGetSwapchainImagesKHR(device.GetDevice(), swapchain_, &count, nullptr);
    images_.resize(count);
    vkGetSwapchainImagesKHR(device.GetDevice(), swapchain_, &count, images_.data());
    views_.resize(count);
    for (uint32_t index = 0; index < count; ++index)
    {
        VkImageViewCreateInfo viewInfo{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        viewInfo.image = images_[index];
        viewInfo.viewType = VK_IMAGE_VIEW_TYPE_2D;
        viewInfo.format = format.format;
        viewInfo.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        if (vkCreateImageView(device.GetDevice(), &viewInfo, nullptr, &views_[index]) != VK_SUCCESS)
        {
            Fail("vkCreateImageView failed for a swapchain image");
        }
    }
    VkSemaphoreCreateInfo semaphoreInfo{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
    if (vkCreateSemaphore(device.GetDevice(), &semaphoreInfo, nullptr, &acquireSemaphore_) != VK_SUCCESS)
    {
        Fail("vkCreateSemaphore failed");
    }
    return true;
}

void PresentContext::SetClientSize(uint32_t width, uint32_t height)
{
#ifdef _WIN32
    RECT rectangle{0, 0, static_cast<LONG>(width), static_cast<LONG>(height)};
    AdjustWindowRect(&rectangle, WS_OVERLAPPEDWINDOW, FALSE);
    SetWindowPos(static_cast<HWND>(hwnd_), nullptr, 0, 0, rectangle.right - rectangle.left,
                 rectangle.bottom - rectangle.top, SWP_NOMOVE | SWP_NOZORDER);
#else
    (void)width;
    (void)height;
#endif
}

uint32_t PresentContext::Acquire(Muyo::VkRenderDevice& device)
{
    uint32_t index = UINT32_MAX;
    const VkResult result = vkAcquireNextImageKHR(device.GetDevice(), swapchain_, UINT64_MAX, acquireSemaphore_,
                                                  VK_NULL_HANDLE, &index);
    if (result != VK_SUCCESS && result != VK_SUBOPTIMAL_KHR) return UINT32_MAX;
    acquired_ = index;
    return index;
}

void PresentContext::Present(Muyo::VkRenderDevice& device)
{
    VkPresentInfoKHR info{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR};
    info.swapchainCount = 1;
    info.pSwapchains = &swapchain_;
    info.pImageIndices = &acquired_;
    vkQueuePresentKHR(device.GetPresentQueue(), &info);
    acquired_ = UINT32_MAX;
}

void PresentContext::SetTitle(const char* utf8)
{
#ifdef _WIN32
    if (hwnd_ == nullptr || utf8 == nullptr) return;
    const int wide = MultiByteToWideChar(CP_UTF8, 0, utf8, -1, nullptr, 0);
    if (wide <= 0) return;
    std::wstring title(static_cast<size_t>(wide - 1), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, utf8, -1, title.data(), wide);
    SetWindowTextW(static_cast<HWND>(hwnd_), title.c_str());
#else
    (void)utf8;
#endif
}

bool PresentContext::PumpMessages()
{
#ifdef _WIN32
    MSG message{};
    while (PeekMessageW(&message, static_cast<HWND>(hwnd_), 0, 0, PM_REMOVE))
    {
        if (message.message == WM_KEYDOWN && message.wParam == VK_ESCAPE) quit_ = true;
        TranslateMessage(&message);
        DispatchMessageW(&message);
        if (message.message == WM_QUIT) quit_ = true;
    }
#endif
    return !quit_;
}

void PresentContext::DestroySwapchain(Muyo::VkRenderDevice& device)
{
    if (acquireSemaphore_ != VK_NULL_HANDLE)
    {
        vkDestroySemaphore(device.GetDevice(), acquireSemaphore_, nullptr);
        acquireSemaphore_ = VK_NULL_HANDLE;
    }
    for (VkImageView view : views_) vkDestroyImageView(device.GetDevice(), view, nullptr);
    views_.clear();
    images_.clear();
    if (swapchain_ != VK_NULL_HANDLE)
    {
        vkDestroySwapchainKHR(device.GetDevice(), swapchain_, nullptr);
        swapchain_ = VK_NULL_HANDLE;
    }
}

void PresentContext::DestroyWindowAndSurface(Muyo::VkRenderDevice& device)
{
    if (surface_ != VK_NULL_HANDLE)
    {
        vkDestroySurfaceKHR(device.GetInstance(), surface_, nullptr);
        surface_ = VK_NULL_HANDLE;
    }
#ifdef _WIN32
    if (hwnd_ != nullptr)
    {
        DestroyWindow(static_cast<HWND>(hwnd_));
        hwnd_ = nullptr;
    }
#endif
}
