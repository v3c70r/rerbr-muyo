#version 460
#extension GL_EXT_mesh_shader : require

// The fragment stage only writes visibility IDs. Target 0 is the global meshlet
// index; target 1 packs the meshlet-local triangle index above a 24-bit
// instance index. The background clear is 0xFFFFFFFF in both targets.
layout(location = 0) in flat uint meshletId;
layout(location = 1) in flat uint instanceId;
layout(location = 2) flat perprimitiveEXT in uint triangleId;

layout(location = 0) out uint outMeshletId;
layout(location = 1) out uint outTopology;

void main()
{
    outMeshletId = meshletId;
    outTopology = (triangleId << 24) | (instanceId & 0x00FFFFFFu);
}
