// The C ABI the Rust viewer loads (`rerbr_muyo.dll`): see include/rerbr_muyo.h.
// One session owns one Vulkan device, a render graph allocator, the static
// descriptor heap and the loaded stage package. Everything the viewer needs
// from the native side goes through here; C++ exceptions are caught at every
// entry point and reported as a message in the caller's buffer.

#ifndef RERBR_MUYO_BUILDING_DLL
#define RERBR_MUYO_BUILDING_DLL
#endif
#include "rerbr_muyo.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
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

#include "DescriptorHeapService.h"
#include "RenderGraph/ShaderSourceProvider.h"
#include "VkExtFuncsLoader.h"
#include "VkGraphResourceAllocator.h"
#include "VkMemoryAllocator.h"
#include "VkRenderDevice.h"

#include "opaque_visibility.h"
#include "present.h"
#include "render_core.h"
#include "scene.h"
#include "stage_package.h"

using namespace Muyo;
using namespace Muyo::RenderGraph;

namespace
{
void WriteError(char* error, uint32_t capacity, const std::string& message)
{
    if (error == nullptr || capacity == 0) return;
    const size_t count = std::min<size_t>(message.size(), capacity - 1);
    std::memcpy(error, message.data(), count);
    error[count] = '\0';
}

template <typename Fn>
int Guarded(char* error, uint32_t errorCapacity, Fn&& fn)
{
    try
    {
        fn();
        return RERBR_MUYO_OK;
    }
    catch (const std::exception& exception)
    {
        WriteError(error, errorCapacity, exception.what());
        return RERBR_MUYO_ERROR;
    }
    catch (...)
    {
        WriteError(error, errorCapacity, "unknown C++ exception");
        return RERBR_MUYO_ERROR;
    }
}

// The viewer's own mouse sensitivity (radians per pixel), as its free-fly
// camera uses; walk speed and the Shift multiplier are the same order.
constexpr float kMouseSensitivity = 0.0025F;
constexpr float kMoveSpeed = 10.0F;
constexpr float kFastMultiplier = 4.0F;
constexpr float kPitchLimit = 1.5F;

glm::vec3 ForwardOf(float yaw, float pitch)
{
    const float sinYaw = std::sin(yaw);
    const float cosYaw = std::cos(yaw);
    const float sinPitch = std::sin(pitch);
    const float cosPitch = std::cos(pitch);
    return glm::vec3(sinYaw * cosPitch, sinPitch, cosYaw * cosPitch);
}

float YawOf(const glm::vec3& forward)
{
    const glm::vec3 f = glm::normalize(forward);
    return std::atan2(f.x, f.z);
}

float PitchOf(const glm::vec3& forward)
{
    const glm::vec3 f = glm::normalize(forward);
    return std::asin(glm::clamp(f.y, -1.0F, 1.0F));
}
}  // namespace

struct RerbrMuyo
{
    bool instanceReady = false;
    bool validation = false;
    bool windowed = false;
    uint32_t width = 0;
    uint32_t height = 0;
    VkExtent2D extent{};
    VkRenderDevice device;
    VkMemoryAllocator memoryAllocator;
    std::optional<DescriptorHeapService> heap;
    std::unique_ptr<VkGraphResourceAllocator> graphAllocator;
    std::unique_ptr<FileShaderSourceProvider> shaderSource;
    std::unique_ptr<RenderScene> scene;
    // Declared once per loaded package and executed per frame. Destroyed
    // first: it borrows the allocator, heap and shader source below it.
    std::unique_ptr<rerbr::FrameRenderer> frame;
    std::unique_ptr<PresentContext> present;
    bool deviceReady = false;
    bool poolsReady = false;
    bool allocatorReady = false;
    bool heapReady = false;
    bool packageLoaded = false;

    rerbr::Camera camera;
    glm::mat4 projection{1.0F};

    // Windowed fly camera state.
    float yaw = 0.0F;
    float pitch = 0.0F;
    bool flyInitialised = false;
    float lastMouseX = 0.0F;
    float lastMouseY = 0.0F;
    bool mouseTracked = false;
    std::chrono::steady_clock::time_point lastTime{};

    RerbrMuyoFrameStats stats{};

    ~RerbrMuyo();
};

RerbrMuyo::~RerbrMuyo()
{
    try
    {
        if (present != nullptr && deviceReady)
        {
            // The last vkQueuePresentKHR may still be in flight; the queue
            // must drain before the swapchain dies.
            if (device.GetPresentQueue() != VK_NULL_HANDLE) vkQueueWaitIdle(device.GetPresentQueue());
            present->DestroySwapchain(device);
            present->DestroyWindowAndSurface(device);
        }
        present.reset();
        frame.reset();
        scene.reset();
        shaderSource.reset();
        graphAllocator.reset();
        heap.reset();
        if (allocatorReady) memoryAllocator.Unintialize();
        if (poolsReady) device.DestroyCommandPools();
        if (deviceReady) device.DestroyDevice();
        if (instanceReady) device.Unintialize();
    }
    catch (...)
    {
        // A destructor must not throw.
    }
}

extern "C"
{
    uint32_t rerbr_muyo_abi_version(void) { return RERBR_MUYO_ABI_VERSION; }

    uint32_t rerbr_muyo_probe(void)
    {
        try
        {
            VkRenderDevice device;
            std::vector<const char*> instanceExtensions = {VK_EXT_DEBUG_UTILS_EXTENSION_NAME};
            device.Initialize(instanceExtensions, {});
            VkExt::LoadInstanceFunctions(device.GetInstance());
            std::vector<const char*> deviceExtensions = {
                VK_EXT_DESCRIPTOR_HEAP_EXTENSION_NAME,
                VK_KHR_SHADER_UNTYPED_POINTERS_EXTENSION_NAME,
                VK_EXT_MESH_SHADER_EXTENSION_NAME,
            };
            device.CreateDevice(deviceExtensions, {}, nullptr, {});
            uint32_t caps = 0;
            if (device.IsDescriptorHeapEnabled()) caps |= RERBR_MUYO_CAP_DESCRIPTOR_HEAP;
            if (device.IsShaderUntypedPointersEnabled()) caps |= RERBR_MUYO_CAP_UNTYPED_POINTERS;
            if (device.IsMeshShaderEnabled())
            {
                const VkPhysicalDeviceMeshShaderPropertiesEXT& limits = device.GetMeshShaderProperties();
                if (limits.maxMeshOutputVertices >= RERBR_MESHLET_MAX_VERTICES &&
                    limits.maxMeshOutputPrimitives >= RERBR_MESHLET_MAX_TRIANGLES)
                {
                    caps |= RERBR_MUYO_CAP_MESH_SHADER;
                }
            }
#ifdef _WIN32
            caps |= RERBR_MUYO_CAP_PRESENT;
#endif
            device.DestroyDevice();
            device.Unintialize();
            return caps;
        }
        catch (...)
        {
            return 0;
        }
    }

    RerbrMuyo* rerbr_muyo_create(const RerbrMuyoConfig* config, char* error, uint32_t errorCapacity)
    {
        if (config == nullptr)
        {
            WriteError(error, errorCapacity, "config is null");
            return nullptr;
        }
        auto session = std::make_unique<RerbrMuyo>();
        try
        {
            session->validation = config->validation != 0;
            session->windowed = config->windowed != 0;
            session->width = config->width;
            session->height = config->height;
            session->extent = VkExtent2D{config->width, config->height};
            if (config->width == 0 || config->height == 0) throw std::runtime_error("zero output size");
            if (config->shader_dir == nullptr || config->shader_dir[0] == '\0')
            {
                throw std::runtime_error("shader_dir is required");
            }

            std::vector<const char*> instanceExtensions = {VK_EXT_DEBUG_UTILS_EXTENSION_NAME};
            std::vector<const char*> validationLayers;
            if (session->validation) validationLayers.push_back("VK_LAYER_KHRONOS_validation");
            if (session->windowed)
            {
#ifdef _WIN32
                instanceExtensions.push_back(VK_KHR_SURFACE_EXTENSION_NAME);
                instanceExtensions.push_back(VK_KHR_WIN32_SURFACE_EXTENSION_NAME);
#else
                throw std::runtime_error("windowed sessions are Windows-only");
#endif
            }
            session->device.Initialize(instanceExtensions, validationLayers);
            session->instanceReady = true;
            if (session->validation) session->device.InitializeDebugMessenger();
            VkExt::LoadInstanceFunctions(session->device.GetInstance());

            std::vector<const char*> deviceExtensions = {
                VK_EXT_DESCRIPTOR_HEAP_EXTENSION_NAME,
                VK_KHR_SHADER_UNTYPED_POINTERS_EXTENSION_NAME,
                VK_EXT_MESH_SHADER_EXTENSION_NAME,
            };
            VkSurfaceKHR surface = VK_NULL_HANDLE;
            if (session->windowed)
            {
#ifdef _WIN32
                deviceExtensions.push_back(VK_KHR_SWAPCHAIN_EXTENSION_NAME);
                session->present = std::make_unique<PresentContext>();
                session->present->Initialize(GetModuleHandleW(nullptr), nullptr, session->device, config->width,
                                             config->height);
                if (config->window_title != nullptr && config->window_title[0] != '\0')
                {
                    session->present->SetTitle(config->window_title);
                }
                surface = session->present->GetSurface();
#endif
            }
            const VkSurfaceKHR* surfaceParameter = surface != VK_NULL_HANDLE ? &surface : nullptr;
            session->device.CreateDevice(deviceExtensions, {}, surfaceParameter, {});
            session->deviceReady = true;
            if (!session->device.IsDescriptorHeapEnabled() || !session->device.IsShaderUntypedPointersEnabled() ||
                !session->device.IsMeshShaderEnabled())
            {
                throw std::runtime_error("required Vulkan features are not enabled (descriptor heap, shader untyped "
                                         "pointers, mesh shader)");
            }
            const VkPhysicalDeviceMeshShaderPropertiesEXT& meshLimits = session->device.GetMeshShaderProperties();
            if (meshLimits.maxMeshOutputVertices < RERBR_MESHLET_MAX_VERTICES ||
                meshLimits.maxMeshOutputPrimitives < RERBR_MESHLET_MAX_TRIANGLES)
            {
                throw std::runtime_error("device mesh-shader limits are below the 64v/126t profile");
            }
            session->device.CreateCommandPools();
            session->poolsReady = true;
            session->memoryAllocator.Initalize(&session->device);
            session->allocatorReady = true;
            session->heap.emplace();
            session->heap->Initialize(&session->device, DescriptorHeapService::Config{.ringSlots = 64, .inFlightCount = 1});
            session->heapReady = true;
            session->graphAllocator = std::make_unique<VkGraphResourceAllocator>(session->device, session->memoryAllocator);
            session->shaderSource = std::make_unique<FileShaderSourceProvider>(std::filesystem::path(config->shader_dir));
            return session.release();
        }
        catch (const std::exception& exception)
        {
            WriteError(error, errorCapacity, exception.what());
            return nullptr;
        }
        catch (...)
        {
            WriteError(error, errorCapacity, "unknown C++ exception");
            return nullptr;
        }
    }

    void rerbr_muyo_destroy(RerbrMuyo* handle)
    {
        delete handle;
    }

    int rerbr_muyo_load_package(RerbrMuyo* handle, const char* path, char* error, uint32_t errorCapacity)
    {
        return Guarded(error, errorCapacity,
                       [&]
                       {
                           if (handle == nullptr) throw std::runtime_error("handle is null");
                           if (path == nullptr) throw std::runtime_error("path is null");
                           if (!handle->deviceReady) throw std::runtime_error("session has no device");
                           const StagePackage package = LoadStagePackage(path);
                           if (package.width != handle->width || package.height != handle->height)
                           {
                               throw std::runtime_error("package is " + std::to_string(package.width) + "x" +
                                                        std::to_string(package.height) + " but the session is " +
                                                        std::to_string(handle->width) + "x" + std::to_string(handle->height));
                           }
                           handle->frame.reset();
                           handle->scene.reset();
                           handle->scene = std::make_unique<RenderScene>();
                           handle->scene->BuildFromPackage(package, handle->device, handle->memoryAllocator,
                                                           *handle->graphAllocator, *handle->heap);
                           if (handle->windowed && handle->present != nullptr)
                           {
                               handle->present->SetClientSize(package.width, package.height);
                               handle->present->CreateSwapchain(handle->device);
                           }
                           handle->frame = std::make_unique<rerbr::FrameRenderer>(
                               *handle->scene, handle->device, *handle->graphAllocator, *handle->heap,
                               *handle->shaderSource, handle->extent);
                           handle->camera.eye = package.eye;
                           handle->camera.forward = glm::normalize(package.forward);
                           handle->camera.viewProjection = package.viewProjection;
                           handle->projection = package.projection;
                           handle->flyInitialised = false;
                           handle->mouseTracked = false;
                           handle->packageLoaded = true;
                           handle->stats = {};
                       });
    }

    int rerbr_muyo_set_mesh_positions(RerbrMuyo* handle, uint32_t meshId, const float* xyz, uint32_t count,
                                      char* error, uint32_t errorCapacity)
    {
        return Guarded(error, errorCapacity,
                       [&]
                       {
                           if (handle == nullptr) throw std::runtime_error("handle is null");
                           if (xyz == nullptr) throw std::runtime_error("set_mesh_positions: null positions");
                           if (!handle->scene->SetMeshPositions(meshId, xyz, count))
                           {
                               throw std::runtime_error("set_mesh_positions: unknown mesh id " + std::to_string(meshId) +
                                                        " or wrong vertex count");
                           }
                       });
    }

    int rerbr_muyo_set_view(RerbrMuyo* handle, const float* viewProjection, const float* projection, const float* eye,
                            const float* forward, char* error, uint32_t errorCapacity)
    {
        return Guarded(error, errorCapacity,
                       [&]
                       {
                           if (handle == nullptr) throw std::runtime_error("handle is null");
                           if (viewProjection == nullptr || projection == nullptr || eye == nullptr ||
                               forward == nullptr)
                           {
                               throw std::runtime_error("set_view: null matrix or vector");
                           }
                           std::memcpy(&handle->camera.viewProjection, viewProjection, 16 * sizeof(float));
                           std::memcpy(&handle->projection, projection, 16 * sizeof(float));
                           handle->camera.eye = glm::vec3(eye[0], eye[1], eye[2]);
                           handle->camera.forward = glm::normalize(glm::vec3(forward[0], forward[1], forward[2]));
                           if (handle->windowed)
                           {
                               handle->yaw = YawOf(handle->camera.forward);
                               handle->pitch = glm::clamp(PitchOf(handle->camera.forward), -kPitchLimit, kPitchLimit);
                               handle->flyInitialised = true;
                               handle->mouseTracked = false;
                               handle->lastTime = std::chrono::steady_clock::now();
                           }
                       });
    }

    int rerbr_muyo_render_rgba(RerbrMuyo* handle, uint8_t* out, size_t outCapacity, char* error,
                               uint32_t errorCapacity)
    {
        return Guarded(error, errorCapacity,
                       [&]
                       {
                           if (handle == nullptr) throw std::runtime_error("handle is null");
                           if (!handle->packageLoaded || handle->scene == nullptr)
                           {
                               throw std::runtime_error("no package loaded");
                           }
                           if (out == nullptr) throw std::runtime_error("out is null");
                           const size_t needed = static_cast<size_t>(handle->width) * handle->height * 4;
                           if (outCapacity < needed)
                           {
                               throw std::runtime_error("out buffer is smaller than width*height*4");
                           }
                           // The frame path: execute, then read the colour back for the
                           // caller (a screenshot, never a presented frame).
                           handle->frame->Render(handle->camera);
                           const std::vector<uint8_t> rgba =
                               handle->frame->ReadColorRgba8(&handle->stats.covered_pixels);
                           std::memcpy(out, rgba.data(), rgba.size());
                           handle->frame->ReadDrawCounts(handle->stats.opaque_draw_count, handle->stats.sky_draw_count,
                                       handle->stats.cutout_draw_count);
                           handle->stats.candidate_count = handle->scene->CandidateCount();
                           handle->stats.coverage_valid = 1;
                           handle->stats.width = handle->width;
                           handle->stats.height = handle->height;
                       });
    }

    int rerbr_muyo_present_frame(RerbrMuyo* handle, char* error, uint32_t errorCapacity)
    {
        try
        {
            if (handle == nullptr) throw std::runtime_error("handle is null");
            if (!handle->windowed || handle->present == nullptr)
            {
                throw std::runtime_error("rerbr_muyo_present_frame needs a windowed session");
            }
            if (!handle->packageLoaded || handle->scene == nullptr)
            {
                throw std::runtime_error("no package loaded");
            }
            if (!handle->present->PumpMessages()) return 0;

            // The fly camera: W/A/S/D move, Space/C up/down, Shift fast, left
            // mouse drag looks. Only while the window is the foreground one,
            // so keystrokes meant for another application do not move it.
#ifdef _WIN32
            const HWND window = static_cast<HWND>(handle->present->GetWindow());
            const bool focused = window != nullptr && GetForegroundWindow() == window;
            const auto now = std::chrono::steady_clock::now();
            const float dt =
                std::clamp(std::chrono::duration<float>(now - handle->lastTime).count(), 0.0F, 0.1F);
            handle->lastTime = now;
            if (!handle->flyInitialised)
            {
                handle->yaw = YawOf(handle->camera.forward);
                handle->pitch = glm::clamp(PitchOf(handle->camera.forward), -kPitchLimit, kPitchLimit);
                handle->flyInitialised = true;
            }
            if (focused)
            {
                if ((GetAsyncKeyState(VK_LBUTTON) & 0x8000) != 0)
                {
                    POINT point{};
                    GetCursorPos(&point);
                    if (handle->mouseTracked)
                    {
                        const float dx = static_cast<float>(point.x) - handle->lastMouseX;
                        const float dy = static_cast<float>(point.y) - handle->lastMouseY;
                        handle->yaw += dx * kMouseSensitivity;
                        handle->pitch = glm::clamp(handle->pitch - dy * kMouseSensitivity, -kPitchLimit, kPitchLimit);
                    }
                    handle->lastMouseX = static_cast<float>(point.x);
                    handle->lastMouseY = static_cast<float>(point.y);
                    handle->mouseTracked = true;
                }
                else
                {
                    handle->mouseTracked = false;
                }
                const auto down = [](int key) { return (GetAsyncKeyState(key) & 0x8000) != 0; };
                const glm::vec3 forward = ForwardOf(handle->yaw, handle->pitch);
                const glm::vec3 right(std::cos(handle->yaw), 0.0F, -std::sin(handle->yaw));
                glm::vec3 move(0.0F);
                if (down('W')) move += forward;
                if (down('S')) move -= forward;
                if (down('D')) move += right;
                if (down('A')) move -= right;
                if (down(VK_SPACE)) move.y += 1.0F;
                if (down('C')) move.y -= 1.0F;
                const float speed = down(VK_SHIFT) ? kMoveSpeed * kFastMultiplier : kMoveSpeed;
                const float length = glm::length(move);
                if (length > 0.0F) handle->camera.eye += (move / length) * (speed * dt);
            }
            handle->camera.forward = ForwardOf(handle->yaw, handle->pitch);
            handle->camera.viewProjection = handle->projection * StageViewMatrix(handle->camera.eye, handle->camera.forward);
#endif
            // The presented frame: execute and blit to the swapchain. No readback, so
            // the GPU's counts stay on the GPU (rerbr_muyo_last_frame_stats reads them
            // on request).
            handle->frame->Render(handle->camera, handle->present.get());
            return 1;
        }
        catch (const std::exception& exception)
        {
            WriteError(error, errorCapacity, exception.what());
            return RERBR_MUYO_ERROR;
        }
        catch (...)
        {
            WriteError(error, errorCapacity, "unknown C++ exception");
            return RERBR_MUYO_ERROR;
        }
    }

    int rerbr_muyo_readback_rgba(RerbrMuyo* handle, uint8_t* out, size_t out_capacity, char* error,
                                 uint32_t error_capacity)
    {
        return Guarded(error, error_capacity,
                       [&]
                       {
                           if (handle == nullptr) throw std::runtime_error("handle is null");
                           if (handle->frame == nullptr) throw std::runtime_error("no package loaded");
                           if (out == nullptr) throw std::runtime_error("out is null");
                           const size_t needed = static_cast<size_t>(handle->width) * handle->height * 4;
                           if (out_capacity < needed) throw std::runtime_error("out buffer is smaller than width*height*4");
                           handle->frame->WaitIdle();
                           const std::vector<uint8_t> rgba =
                               handle->frame->ReadColorRgba8(&handle->stats.covered_pixels);
                           std::memcpy(out, rgba.data(), rgba.size());
                           handle->stats.coverage_valid = 1;
                       });
    }

    int rerbr_muyo_last_frame_stats(RerbrMuyo* handle, RerbrMuyoFrameStats* stats)
    {
        if (handle == nullptr || stats == nullptr) return RERBR_MUYO_ERROR;
        // An explicit debug readback of the last frame's GPU cull counts.
        if (handle->frame != nullptr)
        {
            try
            {
                handle->frame->ReadDrawCounts(handle->stats.opaque_draw_count, handle->stats.sky_draw_count,
                                       handle->stats.cutout_draw_count);
                handle->stats.candidate_count = handle->scene == nullptr ? 0 : handle->scene->CandidateCount();
            }
            catch (...)
            {
                return RERBR_MUYO_ERROR;
            }
        }
        *stats = handle->stats;
        return RERBR_MUYO_OK;
    }
}  // extern "C"
