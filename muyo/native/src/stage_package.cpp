#include "stage_package.h"

#include <cstring>
#include <fstream>
#include <stdexcept>

namespace
{
constexpr char kMagic[8] = {'R', 'E', 'R', 'B', 'R', 'S', 'C', 'N'};
constexpr uint32_t kVersion = 4;

struct Reader
{
    const uint8_t* cursor;
    const uint8_t* end;

    template <typename T>
    const T& Pod()
    {
        if (cursor + sizeof(T) > end) throw std::runtime_error("stage package: truncated");
        const T& value = *reinterpret_cast<const T*>(cursor);
        cursor += sizeof(T);
        return value;
    }
    uint32_t U32() { return Pod<uint32_t>(); }
    float F32() { return Pod<float>(); }
};

[[noreturn]] void Fail(const std::string& message) { throw std::runtime_error("stage package: " + message); }
}  // namespace

StagePackage LoadStagePackage(const std::string& path)
{
    std::ifstream file(path, std::ios::binary);
    if (!file) Fail("cannot open " + path);
    std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
    if (bytes.size() < 8 + 4 * 6) Fail("short file");
    if (std::memcmp(bytes.data(), kMagic, 8) != 0) Fail("bad magic");
    Reader reader{bytes.data() + 8, bytes.data() + bytes.size()};
    if (reader.U32() != kVersion) Fail("unsupported version");

    StagePackage package;
    package.width = reader.U32();
    package.height = reader.U32();
    const uint32_t meshCount = reader.U32();
    const uint32_t materialCount = reader.U32();
    const uint32_t textureCount = reader.U32();
    if (package.width == 0 || package.height == 0) Fail("zero output size");

    for (int column = 0; column < 4; ++column)
    {
        for (int row = 0; row < 4; ++row) package.viewProjection[column][row] = reader.F32();
    }
    for (int column = 0; column < 4; ++column)
    {
        for (int row = 0; row < 4; ++row) package.projection[column][row] = reader.F32();
    }
    // Read scalars into locals first: argument evaluation order is unspecified
    // in C++, and a vec3(F32(), F32(), F32()) constructor would reverse the
    // sequential reads under MSVC.
    const float ex = reader.F32();
    const float ey = reader.F32();
    const float ez = reader.F32();
    package.eye = glm::vec3(ex, ey, ez);
    const float fx = reader.F32();
    const float fy = reader.F32();
    const float fz = reader.F32();
    package.forward = glm::vec3(fx, fy, fz);
    // The atmosphere: six float4 rows, read into an array first (row order is the
    // file's; argument evaluation order is not).
    glm::vec4 rows[6];
    for (glm::vec4& row : rows)
    {
        const float x = reader.F32();
        const float y = reader.F32();
        const float z = reader.F32();
        const float w = reader.F32();
        row = glm::vec4(x, y, z, w);
    }
    package.atmosphere.sun = rows[0];
    package.atmosphere.fog = rows[1];
    package.atmosphere.zenith = rows[2];
    package.atmosphere.ambient = rows[3];
    package.atmosphere.diffuse = rows[4];
    package.atmosphere.params = rows[5];
    for (uint32_t index = 0; index < textureCount; ++index)
    {
        ExportedTexture texture;
        texture.width = reader.U32();
        texture.height = reader.U32();
        const size_t texels = static_cast<size_t>(texture.width) * texture.height * 4;
        if (texture.width == 0 || texture.height == 0) Fail("texture with a zero dimension");
        if (reader.cursor + texels > reader.end) Fail("truncated texture");
        texture.rgba.assign(reader.cursor, reader.cursor + texels);
        reader.cursor += texels;
        package.textures.push_back(std::move(texture));
    }

    for (uint32_t index = 0; index < materialCount; ++index)
    {
        ExportedMaterial material;
        material.texture0 = reader.U32();
        material.texture1 = reader.U32();
        material.alphaRef = reader.U32();
        material.blend = reader.U32() != 0;
        material.cullBack = reader.U32() != 0;
        material.sky = reader.U32() != 0;
        if ((material.texture0 != ExportedMaterial::NO_TEXTURE && material.texture0 >= textureCount) ||
            (material.texture1 != ExportedMaterial::NO_TEXTURE && material.texture1 >= textureCount))
        {
            Fail("material names a texture outside the table");
        }
        package.materials.push_back(material);
    }

    for (uint32_t index = 0; index < meshCount; ++index)
    {
        const uint32_t layer = reader.U32();
        const uint32_t materialIndex = reader.U32();
        const uint32_t lod = reader.U32();
        const uint32_t vertexCount = reader.U32();
        const uint32_t indexCount = reader.U32();
        if (materialIndex >= materialCount) Fail("mesh names a material outside the table");
        if (indexCount % 3 != 0) Fail("mesh index count is not a triangle list");
        if (reader.cursor + static_cast<size_t>(vertexCount) * 12 * sizeof(float) > reader.end) Fail("truncated vertices");

        MeshAsset mesh;
        mesh.id = index + 1;
        mesh.materialId = materialIndex;
        mesh.lod = lod;
        mesh.positions.resize(vertexCount);
        mesh.colors.resize(vertexCount);
        mesh.uv0.resize(vertexCount);
        mesh.uv1.resize(vertexCount);
        for (uint32_t vertex = 0; vertex < vertexCount; ++vertex)
        {
            // Read scalars into locals: argument evaluation order is
            // unspecified in C++, and a glm::vecN(F32(), ...) constructor
            // reverses a sequential read under MSVC.
            const float px = reader.F32();
            const float py = reader.F32();
            const float pz = reader.F32();
            mesh.positions[vertex] = glm::vec3(px, py, pz);
            const float cr = reader.F32();
            const float cg = reader.F32();
            const float cb = reader.F32();
            const float ca = reader.F32();
            mesh.colors[vertex] = glm::vec4(cr, cg, cb, ca);
            const float u = reader.F32();
            const float v = reader.F32();
            mesh.uv0[vertex] = glm::vec2(u, v);
            const float u1 = reader.F32();
            const float v1 = reader.F32();  // uv1
            mesh.uv1[vertex] = glm::vec2(u1, v1);
            reader.F32();  // uv1 present
        }
        mesh.indices.resize(indexCount);
        if (reader.cursor + static_cast<size_t>(indexCount) * sizeof(uint32_t) > reader.end) Fail("truncated indices");
        for (uint32_t& indice : mesh.indices) indice = reader.U32();
        for (uint32_t indice : mesh.indices)
        {
            if (indice >= vertexCount) Fail("mesh index outside its vertices");
        }
        if (layer == 2)
        {
            ++package.blendedMeshes;
            continue;
        }
        package.meshes.push_back(std::move(mesh));
    }
    return package;
}

glm::mat4 StageViewMatrix(const glm::vec3& eye, const glm::vec3& forward)
{
    // Left-handed look-to: +z is forward, x = up x forward (right), y = forward x right.
    const glm::vec3 f = glm::normalize(forward);
    const glm::vec3 r = glm::normalize(glm::cross(glm::vec3(0.0F, 1.0F, 0.0F), f));
    const glm::vec3 u = glm::cross(f, r);
    return glm::mat4(
        glm::vec4(r.x, u.x, f.x, 0.0F),
        glm::vec4(r.y, u.y, f.y, 0.0F),
        glm::vec4(r.z, u.z, f.z, 0.0F),
        glm::vec4(-glm::dot(r, eye), -glm::dot(u, eye), -glm::dot(f, eye), 1.0F));
}
