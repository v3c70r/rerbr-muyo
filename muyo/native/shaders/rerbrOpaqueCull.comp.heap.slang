// ReRBR opaque meshlet culling: one invocation per (meshlet, instance) candidate.
// The cull result is consumed only on the GPU: indirect mesh-task commands, a
// count and a parallel draw-data stream.

#include "shared/RenderGraph/Meshlets.h"

[[vk::push_constant]]
ConstantBuffer<MeshletCullPush> push;

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 dispatchThreadId : SV_DispatchThreadID)
{
    const uint candidateIndex = dispatchThreadId.x;
    if (candidateIndex >= push.candidateCount) return;

    StructuredBuffer<MeshletDrawData> candidates = StructuredBuffer<MeshletDrawData>.Handle(push.candidates);
    StructuredBuffer<MeshletInstance> instances = StructuredBuffer<MeshletInstance>.Handle(push.instances);
    StructuredBuffer<MeshletGpuRecord> meshlets = StructuredBuffer<MeshletGpuRecord>.Handle(push.meshlets);
    StructuredBuffer<OpaqueMaterial> materials = StructuredBuffer<OpaqueMaterial>.Handle(push.materials);
    RWStructuredBuffer<MeshletDrawData> drawData = RWStructuredBuffer<MeshletDrawData>.Handle(push.drawData);
    RWStructuredBuffer<MeshTaskCommand> commands = RWStructuredBuffer<MeshTaskCommand>.Handle(push.commands);
    RWStructuredBuffer<uint> drawCount = RWStructuredBuffer<uint>.Handle(push.count);
    RWStructuredBuffer<MeshletDrawData> skyDrawData = RWStructuredBuffer<MeshletDrawData>.Handle(push.skyDrawData);
    RWStructuredBuffer<MeshTaskCommand> skyCommands = RWStructuredBuffer<MeshTaskCommand>.Handle(push.skyCommands);
    RWStructuredBuffer<uint> skyCount = RWStructuredBuffer<uint>.Handle(push.skyCount);
    RWStructuredBuffer<MeshletCutoutDrawData> cutoutDrawData =
        RWStructuredBuffer<MeshletCutoutDrawData>.Handle(push.cutoutDrawData);
    RWStructuredBuffer<MeshTaskCommand> cutoutCommands =
        RWStructuredBuffer<MeshTaskCommand>.Handle(push.cutoutCommands);
    RWStructuredBuffer<uint> cutoutCount = RWStructuredBuffer<uint>.Handle(push.cutoutCount);

    const MeshletDrawData candidate = candidates[candidateIndex];
    const MeshletGpuRecord meshlet = meshlets[candidate.meshletIndex];
    const MeshletInstance instance = instances[candidate.instanceIndex];

    const float3 worldCenter = mul(instance.world, float4(meshlet.sphere.xyz, 1.0)).xyz;
    const float3 column0 = mul(instance.world, float4(1.0, 0.0, 0.0, 0.0)).xyz;
    const float3 column1 = mul(instance.world, float4(0.0, 1.0, 0.0, 0.0)).xyz;
    const float3 column2 = mul(instance.world, float4(0.0, 0.0, 1.0, 0.0)).xyz;
    const float length0 = length(column0);
    const float length1 = length(column1);
    const float length2 = length(column2);
    const float tolerance = 1e-4;
    const bool orthogonal = abs(dot(column0, column1)) <= tolerance * length0 * length1 &&
                            abs(dot(column0, column2)) <= tolerance * length0 * length2 &&
                            abs(dot(column1, column2)) <= tolerance * length1 * length2;
    const float maxLength = max(length0, max(length1, length2));
    const float radiusScale =
        orthogonal ? maxLength : sqrt(length0 * length0 + length1 * length1 + length2 * length2);
    const float worldRadius = meshlet.sphere.w * radiusScale;

    bool visible = true;
    for (uint planeIndex = 0; planeIndex < 6; ++planeIndex)
    {
        const float4 plane = push.frustumPlanes[planeIndex];
        if (dot(plane.xyz, worldCenter) + plane.w < -worldRadius)
        {
            visible = false;
            break;
        }
    }

    // The normal-cone bound is valid for a similarity transform. Non-uniform
    // scale and shear skip the cone test and stay conservative.
    const bool similarity = orthogonal && length0 > 0.0 &&
                            abs(length0 - length1) <= tolerance * maxLength &&
                            abs(length0 - length2) <= tolerance * maxLength;
    if (visible && (meshlet.info.z & RERBR_MESHLET_FLAG_DOUBLE_SIDED) == 0 && similarity)
    {
        const float3 localAxis = meshlet.coneAxis.xyz;
        float3 worldAxis = cross(column1, column2) * localAxis.x + cross(column2, column0) * localAxis.y +
                           cross(column0, column1) * localAxis.z;
        const float axisLength = length(worldAxis);
        if (axisLength > 0.0)
        {
            worldAxis /= axisLength;
            const float3 worldApex = mul(instance.world, float4(meshlet.coneApex.xyz, 1.0)).xyz;
            float3 toApex = worldApex - push.cameraPosition.xyz;
            const float apexDistance = length(toApex);
            if (apexDistance > 0.0)
            {
                toApex /= apexDistance;
                if (dot(toApex, worldAxis) >= meshlet.coneApex.w) visible = false;
            }
        }
    }

    if (!visible) return;

    // Sky geometry appends into its own indirect stream behind the opaque
    // one; the sky mesh node consumes that stream. The sky is always drawn
    // (its baked-light faces sit far from the camera, outside every LOD
    // gate), so the sky check comes before the LOD gates.
    const OpaqueMaterial material = materials[candidate.materialIndex];
    const bool sky = (material.flags & RERBR_MATERIAL_SKY) != 0;
    // Alpha-tested (cut-out) geometry: a material with an alpha reference and a texture to test, not the
    // sky (whose panorama alpha is not an object cutout). These meshlets go to the cut-out stream: one
    // mesh task per slice, because that stage emits unshared vertices and tests the alpha in its fragment
    // shader before the depth test writes.
    const bool cutout = !sky && material.alphaRef != RERBR_NO_TEXTURE && material.texture0 != RERBR_NO_TEXTURE;

    // The game's per-block LOD gates, applied on the view distance to the
    // transformed bound centre: near shows below the distance, far above
    // distance minus band, both inside the band.
    const uint lod = meshlet.info.w;
    const float viewDistance = distance(worldCenter, push.cameraPosition.xyz);
    if (!sky)
    {
        if (lod == RERBR_LOD_NEAR && viewDistance >= RERBR_LOD_DISTANCE) return;
        if (lod == RERBR_LOD_FAR && viewDistance <= RERBR_LOD_DISTANCE - RERBR_LOD_BAND) return;
    }

    uint slot = 0;
    MeshTaskCommand command;
    command.groupCountX = 1;
    command.groupCountY = 1;
    command.groupCountZ = 1;
    if (sky)
    {
        InterlockedAdd(skyCount[0], 1, slot);
        if (slot >= push.maxCommands) return;
        skyCommands[slot] = command;
        skyDrawData[slot] = candidate;
    }
    else if (cutout)
    {
        const uint sliceCount = (meshlet.range.w + RERBR_CUTOUT_MAX_TRIANGLES - 1u) / RERBR_CUTOUT_MAX_TRIANGLES;
        InterlockedAdd(cutoutCount[0], sliceCount, slot);
        if (slot + sliceCount > push.cutoutMaxCommands) return;
        for (uint slice = 0; slice < sliceCount; ++slice)
        {
            MeshletCutoutDrawData data;
            data.meshletIndex = candidate.meshletIndex;
            data.instanceIndex = candidate.instanceIndex;
            data.triangleBase = slice * RERBR_CUTOUT_MAX_TRIANGLES;
            data.materialIndex = candidate.materialIndex;
            cutoutCommands[slot + slice] = command;
            cutoutDrawData[slot + slice] = data;
        }
    }
    else
    {
        InterlockedAdd(drawCount[0], 1, slot);
        if (slot >= push.maxCommands) return;
        commands[slot] = command;
        drawData[slot] = candidate;
    }
}
