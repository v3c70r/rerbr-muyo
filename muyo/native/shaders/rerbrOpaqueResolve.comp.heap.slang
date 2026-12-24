// ReRBR opaque visibility resolve. The geometry pass stops at IDs; this compute
// pass reconstructs the triangle's vertex attributes, samples the draw's
// texture through the material table, applies the stage's alpha test, and
// lights the surface by the sky light baked into the vertex colour plus a
// simple sun term along the face normal.

#include "shared/RenderGraph/Meshlets.h"

[[vk::push_constant]]
ConstantBuffer<OpaqueResolvePush> push;

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 dispatchThreadId : SV_DispatchThreadID)
{
    if (dispatchThreadId.x >= push.width || dispatchThreadId.y >= push.height) return;
    const uint2 pixel = dispatchThreadId.xy;

    RWTexture2D<uint> visibilityMeshlet = RWTexture2D<uint>.Handle(push.visibilityMeshlet);
    RWTexture2D<uint> visibilityTriangle = RWTexture2D<uint>.Handle(push.visibilityTriangle);
    RWTexture2D<float4> color = RWTexture2D<float4>.Handle(push.color);

    const uint meshletId = visibilityMeshlet[pixel];
    const uint topology = visibilityTriangle[pixel];
    if (meshletId == RERBR_VISIBILITY_BACKGROUND)
    {
        color[pixel] = float4(0.015, 0.02, 0.035, 1.0);
        return;
    }

    const uint instanceIndex = topology & RERBR_INSTANCE_ID_MASK;
    const uint triangleId = topology >> RERBR_TRIANGLE_ID_SHIFT;

    StructuredBuffer<MeshletGpuRecord> meshlets = StructuredBuffer<MeshletGpuRecord>.Handle(push.meshlets);
    StructuredBuffer<uint> meshletTriangles = StructuredBuffer<uint>.Handle(push.meshletTriangles);
    StructuredBuffer<float4> positions = StructuredBuffer<float4>.Handle(push.positions);
    StructuredBuffer<float4> colors = StructuredBuffer<float4>.Handle(push.colors);
    StructuredBuffer<float2> uv0 = StructuredBuffer<float2>.Handle(push.uv0);
    StructuredBuffer<MeshletInstance> instances = StructuredBuffer<MeshletInstance>.Handle(push.instances);
    StructuredBuffer<OpaqueMaterial> materials = StructuredBuffer<OpaqueMaterial>.Handle(push.materials);
    StructuredBuffer<uint> textureTable = StructuredBuffer<uint>.Handle(push.textureTable);

    const MeshletGpuRecord meshlet = meshlets[meshletId];
    if (triangleId >= meshlet.range.w)
    {
        color[pixel] = float4(1.0, 0.0, 1.0, 1.0);
        return;
    }

    const uint packed = meshletTriangles[meshlet.range.y + triangleId];
    const uint local0 = packed & 0xFFu;
    const uint local1 = (packed >> 8) & 0xFFu;
    const uint local2 = (packed >> 16) & 0xFFu;
    const MeshletInstance instance = instances[instanceIndex];

    // The resolve has no varyings, so the pixel's barycentrics come from the
    // clip positions of the triangle's three vertices, projected again here.
    const float4 clip0 = mul(push.viewProj, mul(instance.world, positions[meshlet.range.x + local0]));
    const float4 clip1 = mul(push.viewProj, mul(instance.world, positions[meshlet.range.x + local1]));
    const float4 clip2 = mul(push.viewProj, mul(instance.world, positions[meshlet.range.x + local2]));
    const float2 screen0 = clip0.xy / clip0.w;
    const float2 screen1 = clip1.xy / clip1.w;
    const float2 screen2 = clip2.xy / clip2.w;
    // The exported view-projection carries Vulkan's clip-y flip, so NDC +y is
    // the top of the image: map the pixel centre accordingly.
    const float2 point = float2((float(pixel.x) + 0.5) / float(push.width) * 2.0 - 1.0,
                                1.0 - (float(pixel.y) + 0.5) / float(push.height) * 2.0);
    const float area = (screen1.x - screen0.x) * (screen2.y - screen0.y) -
                      (screen2.x - screen0.x) * (screen1.y - screen0.y);
    float3 barycentric = float3(1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0);
    if (abs(area) > 1e-9)
    {
        const float w0 = ((screen1.x - point.x) * (screen2.y - point.y) -
                          (screen2.x - point.x) * (screen1.y - point.y)) / area;
        const float w1 = ((screen2.x - point.x) * (screen0.y - point.y) -
                          (screen0.x - point.x) * (screen2.y - point.y)) / area;
        barycentric = float3(w0, w1, 1.0 - w0 - w1);
    }

    const float4 vertexColor = colors[meshlet.range.x + local0] * barycentric.x +
                               colors[meshlet.range.x + local1] * barycentric.y +
                               colors[meshlet.range.x + local2] * barycentric.z;
    const float2 uv = uv0[meshlet.range.x + local0] * barycentric.x +
                      uv0[meshlet.range.x + local1] * barycentric.y +
                      uv0[meshlet.range.x + local2] * barycentric.z;

    const OpaqueMaterial material = materials[meshlet.info.y];
    float3 albedoRgb = vertexColor.rgb;
    float testAlpha = vertexColor.a;
    if (material.texture0 != RERBR_NO_TEXTURE)
    {
        const uint textureIndex = textureTable[material.texture0];
        // A compute shader has no derivatives: sample mip 0 explicitly (this slice uploads one level).
        const float4 texel = Sampler2D.Handle(uint2(textureIndex, push.sampler)).SampleLevel(uv, 0.0);
        albedoRgb *= texel.rgb;
        // The stage's alpha test reads the texture's alpha only: opaque ground
        // vertices carry D3DCOLOR alpha 0, which the game's opaque shaders ignore.
        testAlpha = texel.a;
    }
    if (material.alphaRef != RERBR_NO_TEXTURE && (material.flags & RERBR_MATERIAL_SKY) == 0 &&
        testAlpha * 255.0 <= float(material.alphaRef))
    {
        // Texels at or below the reference are dropped, as the stage's object
        // items are. Sky materials keep every texel: the panorama strips'
        // alpha is not an object cutout.
        color[pixel] = float4(0.015, 0.02, 0.035, 1.0);
        return;
    }

    const float3 normal = normalize(cross(mul(instance.world, positions[meshlet.range.x + local1]).xyz -
                                              mul(instance.world, positions[meshlet.range.x + local0]).xyz,
                                          mul(instance.world, positions[meshlet.range.x + local2]).xyz -
                                              mul(instance.world, positions[meshlet.range.x + local0]).xyz));
    const float3 lightDirection = normalize(float3(0.42, 0.38, 0.82));
    // Sky geometry carries its light baked into the vertex colours (the game's
    // sky shader is texture x colour): no sun term.
    const float lighting = (material.flags & RERBR_MATERIAL_SKY) != 0 ? 1.0
                                                                     : 0.6 + 0.4 * abs(dot(normal, lightDirection));

    color[pixel] = float4(albedoRgb * lighting, 1.0);
}
