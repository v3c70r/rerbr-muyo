// ReRBR cut-out mesh stage. Alpha-tested meshlets (materials with an alpha reference and a texture, not
// sky) rasterise after the opaque pass into the same visibility targets and depth. The fragment stage
// samples the texture and discards below the alpha reference before the depth test writes, so a failed
// texel leaves the opaque or cut-out geometry behind it in place (one pass, no layer limit).
//
// The fragment half is Slang so it can sample a heap descriptor. PerPrimitiveEXT is not emitted by the
// toolchain (slang #7019), so the triangle id and material travel as flat vertex attributes instead:
// every triangle emits its own three vertices, one thread per triangle.

#include "shared/RenderGraph/Meshlets.h"

[[vk::push_constant]]
ConstantBuffer<MeshletCutoutPush> push;

struct CutoutVertexOut
{
    float4 position : SV_Position;
    [[vk::location(0)]] nointerpolation uint meshletId : TEXCOORD0;
    [[vk::location(1)]] nointerpolation uint instanceId : TEXCOORD1;
    [[vk::location(2)]] nointerpolation uint triangleId : TEXCOORD2;
    [[vk::location(3)]] nointerpolation uint materialId : TEXCOORD3;
    [[vk::location(4)]] float2 uv : TEXCOORD4;
};

[shader("mesh")]
[outputtopology("triangle")]
[numthreads(RERBR_CUTOUT_MAX_TRIANGLES, 1, 1)]
void main(uint3 groupThreadId : SV_GroupThreadID, uint drawIndex : SV_DrawIndex,
          OutputVertices<CutoutVertexOut, RERBR_CUTOUT_MAX_VERTICES> vertices,
          OutputIndices<uint3, RERBR_CUTOUT_MAX_TRIANGLES> triangles)
{
    StructuredBuffer<MeshletCutoutDrawData> drawData = StructuredBuffer<MeshletCutoutDrawData>.Handle(push.drawData);
    StructuredBuffer<MeshletInstance> instances = StructuredBuffer<MeshletInstance>.Handle(push.instances);
    StructuredBuffer<MeshletGpuRecord> meshlets = StructuredBuffer<MeshletGpuRecord>.Handle(push.meshlets);
    StructuredBuffer<uint> meshletTriangles = StructuredBuffer<uint>.Handle(push.meshletTriangles);
    StructuredBuffer<float4> positions = StructuredBuffer<float4>.Handle(push.positions);
    StructuredBuffer<float2> uv0 = StructuredBuffer<float2>.Handle(push.uv0);

    const MeshletCutoutDrawData draw = drawData[drawIndex];
    const MeshletGpuRecord meshlet = meshlets[draw.meshletIndex];
    const MeshletInstance instance = instances[draw.instanceIndex];

    // One slice of the meshlet; the cull emitted one command per slice and the last one may be short.
    const uint triangleCount = min(RERBR_CUTOUT_MAX_TRIANGLES, meshlet.range.w - draw.triangleBase);
    SetMeshOutputCounts(triangleCount * 3u, triangleCount);

    const uint triangle = groupThreadId.x;
    if (triangle >= triangleCount) return;

    const uint packed = meshletTriangles[meshlet.range.y + draw.triangleBase + triangle];
    const uint3 local = uint3(packed & 0xFFu, (packed >> 8) & 0xFFu, (packed >> 16) & 0xFFu);
    for (uint corner = 0; corner < 3; ++corner)
    {
        const uint localVertex = corner == 0u ? local.x : (corner == 1u ? local.y : local.z);
        const uint streamVertex = meshlet.range.x + localVertex;
        const float4 localPosition = positions[streamVertex];
        const float4 worldPosition = mul(instance.world, float4(localPosition.xyz, 1.0));
        CutoutVertexOut output;
        output.position = mul(push.viewProj, worldPosition);
        output.meshletId = draw.meshletIndex;
        output.instanceId = draw.instanceIndex;
        output.triangleId = draw.triangleBase + triangle;
        output.materialId = draw.materialIndex;
        output.uv = uv0[streamVertex];
        vertices[triangle * 3u + corner] = output;
    }
    triangles[triangle] = uint3(triangle * 3u, triangle * 3u + 1u, triangle * 3u + 2u);
}
