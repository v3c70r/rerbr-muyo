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
#include "render_core.h"
#include "present.h"
#include "scene.h"
#include "stage_package.h"
#include "shared/RenderGraph/Meshlets.h"

using namespace Muyo;
using namespace Muyo::RenderGraph;

namespace
{
using namespace rerbr;

/// Thrown by the stage path after its PASS prints: unwinding destroys the
/// scene/heap locals before the inner catch tears the device down, which the
/// early return could not order correctly.
struct StageSuccess {};

constexpr uint32_t kExtent = 256;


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
                std::cout << "start view: drawCount=" << start.drawCount << " cutoutCount=" << start.cutoutCount << " skyCount=" << start.skyCount << " of "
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
                std::cout << "moved view: drawCount=" << moved.drawCount << " cutoutCount=" << moved.cutoutCount << " of "
                              << scene.CandidateCount()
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
