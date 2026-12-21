// ReRBR opaque visibility resolve. The geometry pass stops at IDs; this compute
// pass reconstructs the triangle, reads its material id and writes a diagnostic
// colour so the scene is visually renderable before the full PBR resolve lands.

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
    if (meshletId == RERBR_VISIBILITY_BACKGROUND)
    {
        color[pixel] = float4(0.015, 0.02, 0.035, 1.0);
        return;
    }

    const uint topology = visibilityTriangle[pixel];
    const uint instanceIndex = topology & RERBR_INSTANCE_ID_MASK;
    const uint triangleId = topology >> RERBR_TRIANGLE_ID_SHIFT;

    StructuredBuffer<MeshletGpuRecord> meshlets = StructuredBuffer<MeshletGpuRecord>.Handle(push.meshlets);
    StructuredBuffer<uint> meshletVertexIndices = StructuredBuffer<uint>.Handle(push.meshletVertexIndices);
    StructuredBuffer<uint> meshletTriangles = StructuredBuffer<uint>.Handle(push.meshletTriangles);
    StructuredBuffer<float4> positions = StructuredBuffer<float4>.Handle(push.positions);
    StructuredBuffer<MeshletInstance> instances = StructuredBuffer<MeshletInstance>.Handle(push.instances);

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
    const float4 localPosition0 = positions[meshletVertexIndices[meshlet.range.x + local0]];
    const float4 localPosition1 = positions[meshletVertexIndices[meshlet.range.x + local1]];
    const float4 localPosition2 = positions[meshletVertexIndices[meshlet.range.x + local2]];
    const float4 worldPosition0 = mul(instances[instanceIndex].world, localPosition0);
    const float4 worldPosition1 = mul(instances[instanceIndex].world, localPosition1);
    const float4 worldPosition2 = mul(instances[instanceIndex].world, localPosition2);

    const float3 normal = normalize(cross(worldPosition1.xyz - worldPosition0.xyz,
                                          worldPosition2.xyz - worldPosition0.xyz));
    const float3 lightDirection = normalize(float3(0.42, 0.38, 0.82));
    const float lighting = 0.28 + 0.72 * abs(dot(normal, lightDirection));

    float3 baseColor;
    const uint materialId = meshlet.info.y;
    if (materialId == 0)
    {
        baseColor = float3(0.20, 0.34, 0.24);
    }
    else if (materialId == 1)
    {
        baseColor = float3(0.32, 0.56, 0.94);
    }
    else if (materialId == 2)
    {
        baseColor = float3(0.94, 0.42, 0.18);
    }
    else
    {
        baseColor = float3(0.72, 0.42, 0.86);
    }

    color[pixel] = float4(baseColor * lighting, 1.0);
}
