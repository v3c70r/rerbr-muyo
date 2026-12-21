// ReRBR opaque visibility geometry pass. One workgroup emits one fixed-LOD
// meshlet. The fragment stage only writes IDs; material shading is a later
// compute pass over the visibility buffer.

#include "shared/RenderGraph/Meshlets.h"

[[vk::push_constant]]
ConstantBuffer<MeshletMeshPush> push;

struct VisibilityVertexOut
{
    float4 position : SV_Position;
    [[vk::location(0)]] nointerpolation uint meshletId : TEXCOORD0;
    [[vk::location(1)]] nointerpolation uint instanceId : TEXCOORD1;
};

struct VisibilityPrimitiveOut
{
    [[vk::location(0)]] nointerpolation uint triangleId : TEXCOORD2;
};

[shader("mesh")]
[outputtopology("triangle")]
[numthreads(RERBR_MESHLET_WORKGROUP_SIZE, 1, 1)]
void main(uint3 groupThreadId : SV_GroupThreadID, uint drawIndex : SV_DrawIndex,
          OutputVertices<VisibilityVertexOut, RERBR_MESHLET_MAX_VERTICES> vertices,
          OutputIndices<uint3, RERBR_MESHLET_MAX_TRIANGLES> triangles,
          OutputPrimitives<VisibilityPrimitiveOut, RERBR_MESHLET_MAX_TRIANGLES> primitives)
{
    StructuredBuffer<MeshletDrawData> drawData = StructuredBuffer<MeshletDrawData>.Handle(push.drawData);
    StructuredBuffer<MeshletInstance> instances = StructuredBuffer<MeshletInstance>.Handle(push.instances);
    StructuredBuffer<MeshletGpuRecord> meshlets = StructuredBuffer<MeshletGpuRecord>.Handle(push.meshlets);
    StructuredBuffer<uint> meshletVertexIndices = StructuredBuffer<uint>.Handle(push.meshletVertexIndices);
    StructuredBuffer<uint> meshletTriangles = StructuredBuffer<uint>.Handle(push.meshletTriangles);
    StructuredBuffer<float4> positions = StructuredBuffer<float4>.Handle(push.positions);

    const MeshletDrawData draw = drawData[drawIndex];
    const MeshletGpuRecord meshlet = meshlets[draw.meshletIndex];
    const MeshletInstance instance = instances[draw.instanceIndex];

    SetMeshOutputCounts(meshlet.range.z, meshlet.range.w);

    for (uint vertex = groupThreadId.x; vertex < meshlet.range.z; vertex += RERBR_MESHLET_WORKGROUP_SIZE)
    {
        const uint globalVertex = meshletVertexIndices[meshlet.range.x + vertex];
        const float4 localPosition = positions[globalVertex];
        const float4 worldPosition = mul(instance.world, float4(localPosition.xyz, 1.0));
        VisibilityVertexOut output;
        output.position = mul(push.viewProj, worldPosition);
        output.meshletId = draw.meshletIndex;
        output.instanceId = draw.instanceIndex;
        vertices[vertex] = output;
    }

    for (uint triangle = groupThreadId.x; triangle < meshlet.range.w; triangle += RERBR_MESHLET_WORKGROUP_SIZE)
    {
        const uint packed = meshletTriangles[meshlet.range.y + triangle];
        triangles[triangle] = uint3(packed & 0xFFu, (packed >> 8) & 0xFFu, (packed >> 16) & 0xFFu);
        VisibilityPrimitiveOut output;
        output.triangleId = triangle;
        primitives[triangle] = output;
    }
}
