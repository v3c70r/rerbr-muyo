#pragma once

#include <cstdint>
#include <glm/glm.hpp>
#include <string>
#include <vector>

#include "mesh_preprocess.h"

/// One texture of an exported stage, decoded to RGBA8 by the exporter.
struct ExportedTexture
{
    uint32_t width = 0;
    uint32_t height = 0;
    std::vector<uint8_t> rgba;
};

/// One material as the exporter writes it (`OpaqueMaterial` on the GPU).
struct ExportedMaterial
{
    /// Index into `StagePackage::textures`, or `NO_TEXTURE`.
    uint32_t texture0 = NO_TEXTURE;
    uint32_t texture1 = NO_TEXTURE;
    uint32_t alphaRef = NO_TEXTURE;
    bool blend = false;
    bool cullBack = false;
    /// Layer::Sky geometry: the resolve skips the sun term.
    bool sky = false;

    static constexpr uint32_t NO_TEXTURE = 0xFFFFFFFFu;
};

/// A whole exported stage: every exported draw as one mesh with a flat vertex
/// stream (position, RGBA colour, uv0, uv1, uv1-present), its materials and
/// textures, and the start camera's Vulkan-clip view-projection.
struct StagePackage
{
    std::vector<MeshAsset> meshes;
    std::vector<ExportedMaterial> materials;
    std::vector<ExportedTexture> textures;
    glm::mat4 viewProjection{1.0F};
    /// The projection with Vulkan's clip-y flip applied: `viewProjection = projection * view`.
    glm::mat4 projection{1.0F};
    glm::vec3 eye{0.0F};
    glm::vec3 forward{0.0F, 0.0F, 1.0F};
    /// The stage's light and haze (the weather row): the sky, the fog and the sun.
    Atmosphere atmosphere{};
    uint32_t width = 0;
    uint32_t height = 0;
    /// Meshes whose draws blend (layer 2); the opaque pass skips them.
    size_t blendedMeshes = 0;
};

/// Reads a `.rerbrscene` package (`muyo-export`). Throws with a named message
/// on a bad magic, version or truncated stream.
StagePackage LoadStagePackage(const std::string& path);

/// The left-handed, y-up view matrix of a camera at `eye` looking along
/// `forward` (the stage's convention, `rbr_render::coords::view_matrix`).
glm::mat4 StageViewMatrix(const glm::vec3& eye, const glm::vec3& forward);
