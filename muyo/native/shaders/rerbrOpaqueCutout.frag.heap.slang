// ReRBR cut-out fragment stage. The alpha test is the point of the node: a texel at or below the
// material's alpha reference is discarded before the depth test writes, so the pixel keeps the opaque or
// cut-out geometry behind it instead of falling back to the sky. The targets are the opaque node's:
// target 0 is the global meshlet index, target 1 packs the meshlet-local triangle id (top 8 bits) and
// the instance index (low 24 bits), exactly as rerbrOpaqueVisibility.frag writes them.
//
// The alpha is sampled at the same LOD the resolve will sample the colour at (the uv footprint over the
// texture's mip levels): the test and the shading must look at the same texels, or a distance-mip texel
// would pass the raster test and then fail the resolve's (now removed for cut-out materials).

#include "shared/RenderGraph/Meshlets.h"

[[vk::push_constant]]
ConstantBuffer<MeshletCutoutPush> push;

struct CutoutFragmentIn
{
    float4 position : SV_Position;
    [[vk::location(0)]] nointerpolation uint meshletId : TEXCOORD0;
    [[vk::location(1)]] nointerpolation uint instanceId : TEXCOORD1;
    [[vk::location(2)]] nointerpolation uint triangleId : TEXCOORD2;
    [[vk::location(3)]] nointerpolation uint materialId : TEXCOORD3;
    [[vk::location(4)]] float2 uv : TEXCOORD4;
};

struct CutoutFragmentOut
{
    uint meshletId : SV_Target0;
    uint topology : SV_Target1;
};

[shader("fragment")]
CutoutFragmentOut main(CutoutFragmentIn input)
{
    StructuredBuffer<uint> textureTable = StructuredBuffer<uint>.Handle(push.textureTable);
    StructuredBuffer<OpaqueMaterial> materials = StructuredBuffer<OpaqueMaterial>.Handle(push.materials);
    const OpaqueMaterial material = materials[input.materialId];
    const uint packedEntry = textureTable[material.texture0];
    const uint textureIndex = packedEntry & 0xFFFFu;
    const uint texLog2 = (packedEntry >> 16) & 0xFFu;
    const uint mipCount = (packedEntry >> 24) & 0xFFu;

    // The resolve's analytic LOD, from the derivative of uv: the same texel footprint, the same
    // trilinear blend between two levels.
    const float scale = exp2(float(texLog2));
    const float footprint = max(length(ddx(input.uv)), length(ddy(input.uv))) * scale;
    const float lod = clamp(log2(max(footprint, 1.0)), 0.0, float(mipCount - 1u));
    const float lodFloor = floor(lod);
    const float lodFraction = lod - lodFloor;
    const float4 low = Sampler2D.Handle(uint2(textureIndex, push.sampler)).SampleLevel(input.uv, lodFloor);
    const float4 high = Sampler2D.Handle(uint2(textureIndex, push.sampler))
                            .SampleLevel(input.uv, min(lodFloor + 1.0, float(mipCount - 1u)));
    const float alpha = lerp(low.a, high.a, lodFraction);
    // The stage's alpha test: at or below the reference is cut away, texture alpha only (the vertex
    // alpha of opaque objects is not part of it).
    if (alpha * 255.0 <= float(material.alphaRef))
    {
        discard;
    }

    CutoutFragmentOut output;
    output.meshletId = input.meshletId;
    output.topology = (input.triangleId << RERBR_TRIANGLE_ID_SHIFT) | (input.instanceId & RERBR_INSTANCE_ID_MASK);
    return output;
}
