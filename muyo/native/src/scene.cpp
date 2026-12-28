#include "scene.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

#include <glm/gtc/matrix_transform.hpp>

#include "DescriptorHeapService.h"
#include "texture.h"
#include "VkGraphResourceAllocator.h"
#include "VkMemoryAllocator.h"
#include "VkRenderDevice.h"

using namespace Muyo::RenderGraph;

namespace
{
template <typename T>
std::unique_ptr<IGraphBuffer> UploadStorage(IGraphResourceAllocator& allocator, const std::vector<T>& values,
                                            const char* name)
{
    if (values.empty()) throw std::runtime_error(std::string("render scene: empty upload stream ") + name);
    const size_t bytes = values.size() * sizeof(T);
    auto buffer = allocator.CreateBuffer(bytes,
                                         VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                                             VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                                             VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                                         GraphMemoryUsage::GpuOnly, name);
    buffer->SetData(values.data(), bytes);
    return buffer;
}

MeshAsset MakeBackdrop()
{
    MeshAsset mesh;
    mesh.id = 1;
    mesh.materialId = 0;
    constexpr uint32_t cells = 8;
    constexpr float halfWidth = 4.0F;
    constexpr float halfHeight = 3.0F;
    for (uint32_t y = 0; y <= cells; ++y)
    {
        for (uint32_t x = 0; x <= cells; ++x)
        {
            const float px = -halfWidth + 2.0F * halfWidth * static_cast<float>(x) / static_cast<float>(cells);
            const float py = -halfHeight + 2.0F * halfHeight * static_cast<float>(y) / static_cast<float>(cells);
            mesh.positions.emplace_back(px, py, 0.0F);
        }
    }
    for (uint32_t y = 0; y < cells; ++y)
    {
        for (uint32_t x = 0; x < cells; ++x)
        {
            const uint32_t a = y * (cells + 1) + x;
            const uint32_t b = a + 1;
            const uint32_t c = a + cells + 1;
            const uint32_t d = c + 1;
            mesh.indices.insert(mesh.indices.end(), {a, b, c, b, d, c});
        }
    }
    return mesh;
}

MeshAsset MakeCube()
{
    MeshAsset mesh;
    mesh.id = 2;
    mesh.materialId = 1;
    mesh.positions = {
        {-0.5F, -0.5F, -0.5F}, {0.5F, -0.5F, -0.5F}, {0.5F, 0.5F, -0.5F}, {-0.5F, 0.5F, -0.5F},
        {-0.5F, -0.5F, 0.5F},  {0.5F, -0.5F, 0.5F},  {0.5F, 0.5F, 0.5F},  {-0.5F, 0.5F, 0.5F},
    };
    mesh.indices = {
        0, 2, 1, 0, 3, 2,  // -Z face
        4, 5, 6, 4, 6, 7,  // +Z face
        0, 1, 5, 0, 5, 4,  // -Y face
        3, 6, 2, 3, 7, 6,  // +Y face
        0, 4, 7, 0, 7, 3,  // -X face
        1, 2, 6, 1, 6, 5,  // +X face
    };
    return mesh;
}

MeshAsset MakePyramid()
{
    MeshAsset mesh;
    mesh.id = 3;
    mesh.materialId = 2;
    mesh.positions = {
        {-0.55F, -0.55F, 0.55F},
        {0.55F, -0.55F, 0.55F},
        {0.55F, 0.55F, 0.55F},
        {-0.55F, 0.55F, 0.55F},
        {0.0F, 0.0F, -0.65F},
    };
    mesh.indices = {
        0, 1, 4, 1, 2, 4, 2, 3, 4, 3, 0, 4,  // sides
        0, 2, 1, 0, 3, 2,                     // base
    };
    return mesh;
}

glm::mat4 Model(const glm::vec3& translation, const glm::vec3& scale, float rotationZDegrees = 0.0F)
{
    glm::mat4 result = glm::translate(glm::mat4(1.0F), translation);
    if (rotationZDegrees != 0.0F)
    {
        result = glm::rotate(result, glm::radians(rotationZDegrees), glm::vec3(0.0F, 0.0F, 1.0F));
    }
    return glm::scale(result, scale);
}
}  // namespace

void RenderScene::Build(const SceneDescription& description, IGraphResourceAllocator& allocator)
{
    meshes_.clear();
    nodes_.clear();
    candidates_.clear();
    stagingRecords_.clear();
    pendingUploadRanges_.clear();
    lastUploadedNodeIds_.clear();
    dirtySlots_.clear();
    nodeById_.clear();
    meshById_.clear();
    positionsBuffer.reset();
    positionStagingBuffer.reset();
    meshletStagingBuffer.reset();
    meshletTrianglesBuffer.reset();
    meshletsBuffer.reset();
    instancesBuffer.reset();
    candidatesBuffer.reset();
    stagingBuffer.reset();

    MeshStreams streams = PreprocessMeshes(description.meshes);
    meshletsCpu_ = streams.meshlets;
    meshes_ = streams.meshes;
    vertexMaps_ = std::move(streams.vertexMaps);
    positionsCpu_ = streams.positions;
    positionStaging_.clear();
    meshletStaging_.clear();
    positionCopyRuns_.clear();
    meshletCopyRuns_.clear();
    for (uint32_t slot = 0; slot < meshes_.size(); ++slot)
    {
        if (!meshById_.emplace(meshes_[slot].id, slot).second)
        {
            throw std::runtime_error("render scene: duplicate preprocessed mesh id");
        }
    }

    nodes_.resize(description.nodes.size());
    for (uint32_t slot = 0; slot < description.nodes.size(); ++slot)
    {
        const NodeDesc& source = description.nodes[slot];
        if (!nodeById_.emplace(source.id, slot).second)
        {
            throw std::runtime_error("render scene: duplicate node id " + std::to_string(source.id));
        }
        RenderNode& node = nodes_[slot];
        node.id = source.id;
        node.local = source.local;
    }
    for (uint32_t slot = 0; slot < description.nodes.size(); ++slot)
    {
        const NodeDesc& source = description.nodes[slot];
        RenderNode& node = nodes_[slot];
        if (source.parentId.has_value())
        {
            const auto parent = nodeById_.find(*source.parentId);
            if (parent == nodeById_.end()) throw std::runtime_error("render scene: node parent does not exist");
            if (parent->second == slot) throw std::runtime_error("render scene: node cannot parent itself");
            node.parent = parent->second;
            nodes_[parent->second].children.push_back(slot);
        }
        if (source.meshId.has_value())
        {
            const auto mesh = meshById_.find(*source.meshId);
            if (mesh == meshById_.end()) throw std::runtime_error("render scene: node mesh does not exist");
            node.hasMesh = true;
            node.meshSlot = mesh->second;
        }
        uint32_t depth = 0;
        uint32_t cursor = slot;
        while (nodes_[cursor].parent != UINT32_MAX)
        {
            cursor = nodes_[cursor].parent;
            if (++depth > nodes_.size())
            {
                throw std::runtime_error("render scene: node graph contains a cycle");
            }
        }
        node.depth = depth;
    }

    std::vector<uint32_t> buildOrder(nodes_.size());
    for (uint32_t slot = 0; slot < buildOrder.size(); ++slot) buildOrder[slot] = slot;
    std::stable_sort(buildOrder.begin(), buildOrder.end(),
                     [&](uint32_t a, uint32_t b) { return nodes_[a].depth < nodes_[b].depth; });
    for (uint32_t slot : buildOrder)
    {
        RenderNode& node = nodes_[slot];
        node.world = node.parent == UINT32_MAX ? node.local : nodes_[node.parent].world * node.local;
    }

    for (uint32_t slot = 0; slot < nodes_.size(); ++slot)
    {
        const RenderNode& node = nodes_[slot];
        if (!node.hasMesh) continue;
        const MeshAssetInfo& mesh = meshes_[node.meshSlot];
        for (uint32_t local = 0; local < mesh.meshletCount; ++local)
        {
            candidates_.push_back(MeshletDrawData{mesh.meshletOffset + local, slot, mesh.meshIndex, mesh.materialId});
        }
    }

    std::vector<MeshletInstance> instances;
    instances.reserve(nodes_.size());
    for (const RenderNode& node : nodes_) instances.push_back(MeshletInstance{node.world});

    positionsBuffer = UploadStorage(allocator, streams.positions, "rerbr scene positions");
    // Staging for per-frame geometry: a frame may rewrite the whole position stream and every meshlet
    // record; the upload node copies only the runs that changed.
    positionStagingBuffer = allocator.CreateBuffer(
        std::max<size_t>(64, streams.positions.size() * sizeof(glm::vec4)),
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
        GraphMemoryUsage::GpuOnly, "rerbr scene position staging", GraphBufferPool::Default);
    meshletStagingBuffer = allocator.CreateBuffer(
        std::max<size_t>(64, meshletsCpu_.size() * sizeof(MeshletGpuRecord)),
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
        GraphMemoryUsage::GpuOnly, "rerbr scene meshlet staging", GraphBufferPool::Default);
    // The attribute streams are parallel to the positions (white, uv 0 where a mesh has none).
    colorsBuffer = UploadStorage(allocator, streams.colors, "rerbr scene colours");
    uv0Buffer = UploadStorage(allocator, streams.uv0, "rerbr scene uvs");
    uv1Buffer = UploadStorage(allocator, streams.uv1, "rerbr scene second uvs");
    uv1Buffer = UploadStorage(allocator, streams.uv1, "rerbr scene second uvs");
    meshletTrianglesBuffer =
        UploadStorage(allocator, streams.meshletTriangles, "rerbr scene meshlet triangles");
    meshletsBuffer = UploadStorage(allocator, streams.meshlets, "rerbr scene meshlets");
    instancesBuffer = UploadStorage(allocator, instances, "rerbr scene instances");
    candidatesBuffer = UploadStorage(allocator, candidates_, "rerbr scene candidates");

    const size_t stagingBytes = std::max<size_t>(1, nodes_.size()) * sizeof(MeshletInstance);
    stagingBuffer = allocator.CreateBuffer(stagingBytes,
                                           VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                                               VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                                           GraphMemoryUsage::GpuOnly, "rerbr scene instance staging",
                                           GraphBufferPool::Default);

    // Every meshlet's material id indexes this table. A procedural scene gets a debug palette; a
    // stage package replaces it (`BuildFromPackage`).
    uint32_t materialCount = 0;
    for (const MeshAssetInfo& mesh : meshes_) materialCount = std::max(materialCount, mesh.materialId + 1);
    materialCount = std::max(materialCount, 1u);
    std::vector<OpaqueMaterial> materials(materialCount);
    for (uint32_t index = 0; index < materialCount; ++index)
    {
        materials[index].texture0 = RERBR_NO_TEXTURE;
        materials[index].texture1 = RERBR_NO_TEXTURE;
        materials[index].alphaRef = RERBR_NO_TEXTURE;
        materials[index].flags = 0;
    }
    materialsBuffer = UploadStorage(allocator, materials, "rerbr scene materials");
    std::vector<uint32_t> emptyTable(1, RERBR_NO_TEXTURE);
    textureTableBuffer = UploadStorage(allocator, emptyTable, "rerbr scene texture table");
    // The test scene's light: a clear midday.
    std::vector<Atmosphere> defaultAtmosphere(1);
    defaultAtmosphere[0].sun = glm::vec4(0.42F, -0.82F, 0.38F, 0.0F);
    defaultAtmosphere[0].fog = glm::vec4(0.49F, 0.62F, 0.79F, 0.0F);
    defaultAtmosphere[0].zenith = glm::vec4(0.30F, 0.46F, 0.74F, 0.0F);
    defaultAtmosphere[0].ambient = glm::vec4(0.5F, 0.5F, 0.5F, 0.0F);
    defaultAtmosphere[0].diffuse = glm::vec4(0.5F, 0.5F, 0.5F, 0.0F);
    defaultAtmosphere[0].params = glm::vec4(259.0F, 975.0F, 0.0F, 0.0F);
    atmosphereBuffer = UploadStorage(allocator, defaultAtmosphere, "rerbr scene atmosphere");
}

RenderScene::RenderScene() = default;

// Defined here, where `SceneTexture` is complete for the vector's destructor.
RenderScene::~RenderScene() = default;

void RenderScene::BuildFromPackage(const StagePackage& package, Muyo::VkRenderDevice& device,
                                   Muyo::VkMemoryAllocator& memoryAllocator, Muyo::VkGraphResourceAllocator& allocator,
                                   Muyo::DescriptorHeapService& heap)
{
    textures_.clear();
    materialsBuffer.reset();
    textureTableBuffer.reset();
    colorsBuffer.reset();
    uv0Buffer.reset();
    uv1Buffer.reset();
    uv1Buffer.reset();

    SceneDescription description;
    description.meshes = package.meshes;
    description.nodes.reserve(package.meshes.size());
    for (uint32_t index = 0; index < package.meshes.size(); ++index)
    {
        // Every exported draw is a root node at the identity transform.
        description.nodes.push_back(NodeDesc{index + 1, std::nullopt, package.meshes[index].id, glm::mat4(1.0F)});
    }
    Build(description, allocator);

    const auto upload = [&](const auto& values, const char* name) -> std::unique_ptr<IGraphBuffer>
    {
        const size_t bytes = values.size() * sizeof(values[0]);
        auto buffer = allocator.CreateBuffer(
            bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                       VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
            GraphMemoryUsage::GpuOnly, name, GraphBufferPool::Default);
        buffer->SetData(values.data(), bytes);
        return buffer;
    };
    std::vector<OpaqueMaterial> materials;
    materials.reserve(package.materials.size());
    for (const ExportedMaterial& source : package.materials)
    {
        OpaqueMaterial material{};
        material.texture0 = source.texture0;
        material.texture1 = source.texture1;
        material.alphaRef = source.alphaRef;
        material.flags = (source.blend ? RERBR_MATERIAL_BLEND : 0u) |
                         (source.cullBack ? RERBR_MATERIAL_CULL_BACK : 0u) |
                         (source.sky ? RERBR_MATERIAL_SKY : 0u);
        materials.push_back(material);
    }
    materialsBuffer = upload(materials, "rerbr scene materials");
    materialFlags_.clear();
    for (const OpaqueMaterial& material : materials) materialFlags_.push_back(material.flags);

    // How many candidates reference a sky material: the cull sends those to
    // the sky stream.
    skyCandidateCount_ = 0;
    for (const MeshletDrawData& candidate : candidates_)
    {
        if (materials[candidate.materialIndex].flags & RERBR_MATERIAL_SKY) ++skyCandidateCount_;
    }

    std::vector<uint32_t> textureTable(package.textures.size(), RERBR_NO_TEXTURE);
    for (uint32_t index = 0; index < package.textures.size(); ++index)
    {
        const ExportedTexture& source = package.textures[index];
        auto texture = std::make_unique<SceneTexture>(device, memoryAllocator, source.width, source.height,
                                                      source.rgba.data(), "rerbr stage texture");
        // A static sampled-image slot; the graph never barriers these read-only images.
        const Muyo::DescriptorSlot slot =
            heap.AcquireImage(texture->GetImageViewCreateInfo(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                              VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, /*bRing=*/false);
        // Pack the slot, log2 of the larger dimension (for the resolve's
        // analytic LOD) and the mip count into the table entry: the shader's
        // SampleLevel needs an explicit LOD, and it derives that LOD from
        // these two numbers.
        const uint32_t texLog2 =
            static_cast<uint32_t>(std::floor(std::log2(static_cast<double>(std::max(source.width, source.height)))));
        const uint32_t mipCount = texLog2 + 1;
        textureTable[index] = slot.index | (texLog2 << 16) | (mipCount << 24);
        textures_.push_back(std::move(texture));
    }
    textureTableBuffer = upload(textureTable, "rerbr scene texture table");
    std::vector<Atmosphere> atmosphere{package.atmosphere};
    atmosphereBuffer = upload(atmosphere, "rerbr scene atmosphere");

    VkSamplerCreateInfo samplerInfo{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    samplerInfo.magFilter = VK_FILTER_LINEAR;
    samplerInfo.minFilter = VK_FILTER_LINEAR;
    // Trilinear: the resolve samples an explicit fractional LOD and the
    // sampler blends the two adjacent levels.
    samplerInfo.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
    samplerInfo.addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    samplerInfo.addressModeV = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    samplerInfo.addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    samplerInfo.maxLod = VK_LOD_CLAMP_NONE;
    samplerIndex = heap.AcquireSampler(samplerInfo).index;

    startViewProjection_ = package.viewProjection;
    startEye_ = package.eye;
    width_ = package.width;
    height_ = package.height;
}

void RenderScene::MarkSubtreeDirty(uint32_t slot)
{
    std::vector<uint32_t> stack{slot};
    while (!stack.empty())
    {
        const uint32_t current = stack.back();
        stack.pop_back();
        RenderNode& node = nodes_[current];
        if (node.dirty) continue;
        node.dirty = true;
        dirtySlots_.push_back(current);
        for (uint32_t child : node.children) stack.push_back(child);
    }
}

bool RenderScene::SetNodeLocal(uint32_t nodeId, const glm::mat4& local)
{
    const auto found = nodeById_.find(nodeId);
    if (found == nodeById_.end()) return false;
    nodes_[found->second].local = local;
    MarkSubtreeDirty(found->second);
    return true;
}

bool RenderScene::FlushDirty()
{
    // One staging write per stream for everything the host rewrote since the last frame.
    if (!positionCopyRuns_.empty())
    {
        positionStagingBuffer->SetData(positionStaging_.data(), positionStaging_.size() * sizeof(glm::vec4));
    }
    if (!meshletCopyRuns_.empty())
    {
        meshletStagingBuffer->SetData(meshletStaging_.data(), meshletStaging_.size() * sizeof(MeshletGpuRecord));
    }
    if (dirtySlots_.empty())
    {
        pendingUploadRanges_.clear();
        lastUploadedNodeIds_.clear();
        return !positionCopyRuns_.empty() || !meshletCopyRuns_.empty();
    }

    std::sort(dirtySlots_.begin(), dirtySlots_.end(),
              [&](uint32_t a, uint32_t b)
              {
                  if (nodes_[a].depth != nodes_[b].depth) return nodes_[a].depth < nodes_[b].depth;
                  return a < b;
              });

    stagingRecords_.resize(dirtySlots_.size());
    pendingUploadRanges_.clear();
    lastUploadedNodeIds_.clear();
    pendingUploadRanges_.reserve(dirtySlots_.size());
    lastUploadedNodeIds_.reserve(dirtySlots_.size());
    for (uint32_t index = 0; index < dirtySlots_.size(); ++index)
    {
        const uint32_t slot = dirtySlots_[index];
        RenderNode& node = nodes_[slot];
        node.world = node.parent == UINT32_MAX ? node.local : nodes_[node.parent].world * node.local;
        stagingRecords_[index] = MeshletInstance{node.world};
        pendingUploadRanges_.push_back(UploadRange{index, slot});
        lastUploadedNodeIds_.push_back(node.id);
    }
    for (uint32_t slot : dirtySlots_) nodes_[slot].dirty = false;
    dirtySlots_.clear();

    stagingBuffer->SetData(stagingRecords_.data(), stagingRecords_.size() * sizeof(MeshletInstance));
    return true;
}

void RenderScene::ClearPendingUploads()
{
    pendingUploadRanges_.clear();
    positionCopyRuns_.clear();
    meshletCopyRuns_.clear();
    positionStaging_.clear();
    meshletStaging_.clear();
}

namespace
{
/// The bounding sphere of a meshlet's stream vertices.
glm::vec4 SphereOf(const std::vector<glm::vec4>& positions, const MeshletGpuRecord& record)
{
    glm::vec3 minimum(std::numeric_limits<float>::max());
    glm::vec3 maximum(std::numeric_limits<float>::lowest());
    for (uint32_t vertex = 0; vertex < record.range.z; ++vertex)
    {
        const glm::vec3 position(positions[record.range.x + vertex]);
        minimum = glm::min(minimum, position);
        maximum = glm::max(maximum, position);
    }
    const glm::vec3 centre = (minimum + maximum) * 0.5F;
    float radius = 0.0F;
    for (uint32_t vertex = 0; vertex < record.range.z; ++vertex)
    {
        radius = std::max(radius, glm::length(glm::vec3(positions[record.range.x + vertex]) - centre));
    }
    return glm::vec4(centre, radius);
}
}  // namespace

bool RenderScene::SetMeshPositions(uint32_t meshId, const float* xyz, uint32_t count)
{
    const auto found = meshById_.find(meshId);
    if (found == meshById_.end() || xyz == nullptr) return false;
    const uint32_t meshSlot = found->second;
    const MeshVertexMap& map = vertexMaps_[meshSlot];
    if (count + 1 != map.offsets.size()) return false;

    // Every copy of every vertex, sorted by stream slot so the copies coalesce into runs.
    std::vector<uint32_t> touched;
    touched.reserve(map.slots.size());
    for (uint32_t vertex = 0; vertex < count; ++vertex)
    {
        const glm::vec3 position(xyz[vertex * 3], xyz[vertex * 3 + 1], xyz[vertex * 3 + 2]);
        for (uint32_t at = map.offsets[vertex]; at < map.offsets[vertex + 1]; ++at)
        {
            const uint32_t slot = map.slots[at];
            positionsCpu_[slot] = glm::vec4(position, 1.0F);
            touched.push_back(slot);
        }
    }
    std::sort(touched.begin(), touched.end());
    touched.erase(std::unique(touched.begin(), touched.end()), touched.end());

    // The runs, staged after whatever earlier calls staged this frame.
    for (size_t index = 0; index < touched.size();)
    {
        const uint32_t first = touched[index];
        uint32_t run = 1;
        while (index + run < touched.size() && touched[index + run] == first + run) ++run;
        const uint32_t stagingIndex = static_cast<uint32_t>(positionStaging_.size());
        for (uint32_t k = 0; k < run; ++k) positionStaging_.push_back(positionsCpu_[first + k]);
        positionCopyRuns_.emplace_back(stagingIndex, first);
        index += run;
    }
    // The mesh's meshlets: their spheres from the new positions, staged as one contiguous run.
    const MeshAssetInfo& info = meshes_[meshSlot];
    for (uint32_t local = 0; local < info.meshletCount; ++local)
    {
        const uint32_t meshletIndex = info.meshletOffset + local;
        meshletsCpu_[meshletIndex].sphere = SphereOf(positionsCpu_, meshletsCpu_[meshletIndex]);
    }
    if (info.meshletCount != 0)
    {
        const uint32_t stagingIndex = static_cast<uint32_t>(meshletStaging_.size());
        meshletStaging_.insert(meshletStaging_.end(), meshletsCpu_.begin() + info.meshletOffset,
                               meshletsCpu_.begin() + info.meshletOffset + info.meshletCount);
        meshletCopyRuns_.emplace_back(stagingIndex, info.meshletOffset);
    }
    return true;
}

const RenderNode& RenderScene::Node(uint32_t nodeId) const { return nodes_[nodeById_.at(nodeId)]; }

const MeshAssetInfo& RenderScene::Mesh(uint32_t meshId) const { return meshes_[meshById_.at(meshId)]; }

SceneDescription MakeRenderableTestScene()
{
    SceneDescription description;
    description.meshes = {MakeBackdrop(), MakeCube(), MakePyramid()};
    description.nodes = {
        NodeDesc{100, std::nullopt, 1, Model({0.0F, 0.0F, -1.6F}, {1.0F, 1.0F, 1.0F})},
        NodeDesc{110, std::nullopt, 2, Model({-1.3F, -0.1F, 0.0F}, {0.85F, 0.85F, 0.85F}, 18.0F)},
        NodeDesc{120, std::nullopt, 3, Model({1.25F, 0.0F, 0.05F}, {0.8F, 0.8F, 0.8F}, -15.0F)},
        NodeDesc{200, std::nullopt, std::nullopt, glm::mat4(1.0F)},
        NodeDesc{210, 200, 2, Model({0.15F, 0.3F, 0.45F}, {0.42F, 0.42F, 0.42F}, 10.0F)},
        NodeDesc{220, 200, std::nullopt, glm::mat4(1.0F)},
        NodeDesc{230, 220, 2, Model({0.85F, 0.0F, 0.25F}, {0.3F, 0.3F, 0.3F}, 25.0F)},
        NodeDesc{300, std::nullopt, 2, Model({20.0F, 0.0F, 0.0F}, {0.4F, 0.4F, 0.4F})},
    };
    return description;
}
