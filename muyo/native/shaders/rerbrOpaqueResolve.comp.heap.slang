// ReRBR opaque visibility resolve. The geometry pass stops at IDs; this compute
// pass reconstructs the triangle's vertex attributes, samples the draw's
// texture through the material table, applies the stage's alpha test, and
// shades a stage draw in display space: the weather row's light on the face
// (its Ambient and Diffuse colours about its sun), tinted by the hue of the
// light baked into the vertex colour, times the textures; fading with
// distance into the weather's haze. A pixel no geometry covers shows the sky:
// a gradient from the haze's colour at the horizon to the zenith's, with the
// sun's glow. (The wgpu renderer's own physical light, `own_light` in
// `shader.wgsl`, replaces the bake's luminance by computed sun, sky and bounce
// light: a later slice of this backend.)

#include "shared/RenderGraph/Meshlets.h"

[[vk::push_constant]]
ConstantBuffer<OpaqueResolvePush> push;

// The perspective-correct barycentrics of NDC point `at` in the triangle
// (c0, c1, c2): the lambda that are linear in clip space, i.e. with
// sum(lambda) = 1 and sum(lambda_i * clip_i.xy) = at * sum(lambda_i * clip_i.w),
// so sum(lambda_i * d_i) = 0 for d_i = clip_i.xy - at * clip_i.w, solved on the
// two independent edges. `det` is the system's determinant (0: degenerate, and
// the centroid is returned). The screen-space barycentrics of the projected
// points are affine instead: across a triangle whose vertices differ in depth
// they bent the uv far off the texels the rasteriser meant (tree crowns read as
// black cut-out), and a vertex behind the camera broke them outright.
float3 SolveBarycentric(float2 at, float4 c0, float4 c1, float4 c2, out float det)
{
    const float2 d0 = c0.xy - at * c0.w;
    const float2 d1 = c1.xy - at * c1.w;
    const float2 d2 = c2.xy - at * c2.w;
    const float2 e0 = d0 - d2;
    const float2 e1 = d1 - d2;
    det = e0.x * e1.y - e1.x * e0.y;
    if (abs(det) <= 1e-18) return float3(1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0);
    // e0 * lambda0 + e1 * lambda1 = -d2
    const float lambda0 = (e1.x * d2.y - d2.x * e1.y) / det;
    const float lambda1 = (d2.x * e0.y - e0.x * d2.y) / det;
    return float3(lambda0, lambda1, 1.0 - lambda0 - lambda1);
}

// The sky along `dir` (world space, unit): the haze's colour at and below the
// horizon, the zenith's overhead, in display space like the stage; the sun's
// disc and glow added by day. The sun is `sun`'s opposite: that row is the way
// the light travels.
float3 SkyColour(float3 dir, Atmosphere atmo)
{
    const float up = clamp(dir.y, 0.0, 1.0);
    float3 sky = lerp(atmo.fog.rgb, atmo.zenith.rgb, sqrt(up));
    if (atmo.params.w < 0.5)
    {
        const float mu = max(dot(dir, -atmo.sun.xyz), 0.0);
        const float3 sunColour = float3(1.0, 0.96, 0.88);
        sky += sunColour * (4.0 * pow(mu, 900.0) + 0.10 * pow(mu, 10.0));
    }
    return sky;
}

// The light on a stage face (display space): the weather row's Ambient and
// Diffuse colours, the diffuse by how much the face looks at the sun (the
// opposite of `sun`, the way the light travels). By night the sun is down:
// the ambient alone.
float3 SectionLight(float3 normal, Atmosphere atmo)
{
    float3 light = atmo.ambient.rgb;
    if (atmo.params.w < 0.5)
    {
        light += atmo.diffuse.rgb * max(dot(normal, -atmo.sun.xyz), 0.0);
    }
    return light;
}

// The bake's hue of vertex colour `c`, as the wgpu renderer's `own_light`
// takes it: the colour over its brightest channel (a tint never brightens
// the texture), white where the bake is black.
float3 BakedHue(float3 c)
{
    const float most = max(c.r, max(c.g, c.b));
    return lerp(float3(1.0, 1.0, 1.0), c / max(most, 1e-3), smoothstep(0.02, 0.08, most));
}

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 dispatchThreadId : SV_DispatchThreadID)
{
    if (dispatchThreadId.x >= push.width || dispatchThreadId.y >= push.height) return;
    const uint2 pixel = dispatchThreadId.xy;

    RWTexture2D<uint> visibilityMeshlet = RWTexture2D<uint>.Handle(push.visibilityMeshlet);
    RWTexture2D<uint> visibilityTriangle = RWTexture2D<uint>.Handle(push.visibilityTriangle);
    RWTexture2D<float4> color = RWTexture2D<float4>.Handle(push.color);

    StructuredBuffer<Atmosphere> atmospheres = StructuredBuffer<Atmosphere>.Handle(push.atmosphere);
    const Atmosphere atmo = atmospheres[0];

    // The pixel centre in NDC, as the rasteriser's viewport maps it (Vulkan: x_fb
    // = (x + 1) / 2 * width, y_fb = (y + 1) / 2 * height, so NDC +y is the bottom
    // of the image). The exported view-projection's own clip-y flip is already in
    // the clip positions; the pixel must be read back the same way, or every
    // triangle's attributes are taken from its vertically mirrored point.
    const float2 point = float2((float(pixel.x) + 0.5) / float(push.width) * 2.0 - 1.0,
                                (float(pixel.y) + 0.5) / float(push.height) * 2.0 - 1.0);

    const uint meshletId = visibilityMeshlet[pixel];
    const uint topology = visibilityTriangle[pixel];
    if (meshletId == RERBR_VISIBILITY_BACKGROUND)
    {
        // No geometry: the sky along this pixel's view ray.
        const float3 direction = normalize(push.rayC.xyz + point.x * push.rayA.xyz + point.y * push.rayB.xyz);
        color[pixel] = float4(SkyColour(direction, atmo), 1.0);
        return;
    }

    const uint instanceIndex = topology & RERBR_INSTANCE_ID_MASK;
    const uint triangleId = topology >> RERBR_TRIANGLE_ID_SHIFT;

    StructuredBuffer<MeshletGpuRecord> meshlets = StructuredBuffer<MeshletGpuRecord>.Handle(push.meshlets);
    StructuredBuffer<uint> meshletTriangles = StructuredBuffer<uint>.Handle(push.meshletTriangles);
    StructuredBuffer<float4> positions = StructuredBuffer<float4>.Handle(push.positions);
    StructuredBuffer<float4> colors = StructuredBuffer<float4>.Handle(push.colors);
    StructuredBuffer<float2> uv0 = StructuredBuffer<float2>.Handle(push.uv0);
    StructuredBuffer<float2> uv1 = StructuredBuffer<float2>.Handle(push.uv1);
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

    // The resolve has no varyings, so the pixel's barycentrics are solved again
    // here from the triangle's three clip positions.
    const float4 world0 = mul(instance.world, float4(positions[meshlet.range.x + local0].xyz, 1.0));
    const float4 world1 = mul(instance.world, float4(positions[meshlet.range.x + local1].xyz, 1.0));
    const float4 world2 = mul(instance.world, float4(positions[meshlet.range.x + local2].xyz, 1.0));
    const float4 clip0 = mul(push.viewProj, world0);
    const float4 clip1 = mul(push.viewProj, world1);
    const float4 clip2 = mul(push.viewProj, world2);
    float det = 0.0;
    const float3 barycentric = SolveBarycentric(point, clip0, clip1, clip2, det);

    // The face's normal, turned to the eye (stage faces are drawn double-sided).
    float3 normal = cross(world1.xyz - world0.xyz, world2.xyz - world0.xyz);
    const float faceArea = length(normal);
    if (faceArea > 1e-9)
    {
        normal /= faceArea;
        if (dot(normal, push.eye.xyz - (world0.xyz + world1.xyz + world2.xyz) / 3.0) < 0.0) normal = -normal;
    }
    // How steep the face is, 0 flat to 1 past about 50 degrees (`terrain_steep`).
    const float steep =
        faceArea > 1e-9 ? 1.0 - smoothstep(0.6, 0.85, abs(normal.y)) : 0.0;

    const float4 vertexColor = colors[meshlet.range.x + local0] * barycentric.x +
                               colors[meshlet.range.x + local1] * barycentric.y +
                               colors[meshlet.range.x + local2] * barycentric.z;
    const float2 cornerUv0 = uv0[meshlet.range.x + local0];
    const float2 cornerUv1 = uv0[meshlet.range.x + local1];
    const float2 cornerUv2 = uv0[meshlet.range.x + local2];
    const float2 uv = cornerUv0 * barycentric.x + cornerUv1 * barycentric.y + cornerUv2 * barycentric.z;
    const float2 secondUv = uv1[meshlet.range.x + local0] * barycentric.x +
                            uv1[meshlet.range.x + local1] * barycentric.y +
                            uv1[meshlet.range.x + local2] * barycentric.z;

    const OpaqueMaterial material = materials[meshlet.info.y];
    const bool skyFace = (material.flags & RERBR_MATERIAL_SKY) != 0;
    // Alpha-tested (cut-out) materials were already tested at raster time by the cut-out mesh node's
    // fragment stage (which discards before the depth test writes, so the nearest *surviving* fragment is
    // the one in the visibility buffer). The resolve must not test them again: its trilinear sample can
    // differ from the raster stage's at a mip edge, and a failure here would write the sky back.
    const bool cutoutFace = !skyFace && material.alphaRef != RERBR_NO_TEXTURE && material.texture0 != RERBR_NO_TEXTURE;
    // The stage's look (`shade_stage` without our light in `shader.wgsl`): the
    // light is baked into the vertex colour, the textures give the surface. A
    // draw with a second texture blends it in by its alpha and the vertex alpha
    // (`RLDoubleTexture`): the ground's snow and the backdrop's detail come from
    // it over the first texture's atlas window.
    // The bake is the light the stage was authored with (a luminance of about
    // 0.4 on open ground); only its hue is kept, the light is computed.
    float3 albedoRgb = skyFace ? vertexColor.rgb : BakedHue(vertexColor.rgb);
    float testAlpha = vertexColor.a;
    if (material.texture0 != RERBR_NO_TEXTURE)
    {
        // The table entry packs the heap slot, log2 of the larger texture
        // dimension (for the analytic LOD below) and the mip count.
        const uint packedEntry = textureTable[material.texture0];
        const uint textureIndex = packedEntry & 0xFFFF;
        const uint texLog2 = (packedEntry >> 16) & 0xFF;
        const uint mipCount = (packedEntry >> 24) & 0xFF;
        const bool hasSecond = material.texture1 != RERBR_NO_TEXTURE;
        const uint secondEntry = hasSecond ? textureTable[material.texture1] : 0u;

        // Analytic LOD: a compute shader has no derivatives, so the uv change
        // per pixel is the same solve one pixel to the right and one down (a
        // difference beats a closed form that differentiates both sides of the
        // system).
        float lod = 0.0;
        if (mipCount > 1 && det != 0.0)
        {
            float detX = 0.0;
            float detY = 0.0;
            const float2 stepX = float2(2.0 / float(push.width), 0.0);
            const float2 stepY = float2(0.0, 2.0 / float(push.height));
            const float3 baryX = SolveBarycentric(point + stepX, clip0, clip1, clip2, detX);
            const float3 baryY = SolveBarycentric(point + stepY, clip0, clip1, clip2, detY);
            const float2 uvX = cornerUv0 * baryX.x + cornerUv1 * baryX.y + cornerUv2 * baryX.z - uv;
            const float2 uvY = cornerUv0 * baryY.x + cornerUv1 * baryY.y + cornerUv2 * baryY.z - uv;
            const float scale = exp2(float(texLog2));
            const float texelDensity = max(length(uvX), length(uvY)) * scale;
            lod = clamp(log2(max(texelDensity, 1.0)), 0.0, float(mipCount - 1));
            // The ground's atlases were painted by a projection from above, so on a
            // steep face the texture holds streaks down the slope: there it is read
            // one level blurrier, an even colour (the wgpu renderer's `terrain_even`,
            // `TERRAIN_EVEN`; its triplanar banks and synthetic detail are not here).
            if (!skyFace && material.alphaRef == RERBR_NO_TEXTURE)
            {
                lod = min(lod + steep, float(mipCount - 1));
            }
        }

        // Trilinear: blend the two adjacent levels at the fractional LOD. The
        // second texture takes the first's LOD (it maps the same face).
        const float lodFloor = floor(lod);
        const float lodFraction = lod - lodFloor;
        const float4 texelLow = Sampler2D.Handle(uint2(textureIndex, push.sampler)).SampleLevel(uv, lodFloor);
        const float4 texelHigh = Sampler2D.Handle(uint2(textureIndex, push.sampler))
                                      .SampleLevel(uv, min(lodFloor + 1.0, float(mipCount - 1)));
        const float4 texel = lerp(texelLow, texelHigh, lodFraction);
        float3 surface = texel.rgb;
        if (hasSecond)
        {
            const uint secondIndex = secondEntry & 0xFFFF;
            const float secondTop = float(max((secondEntry >> 24) & 0xFF, 1u) - 1u);
            const float secondLod = min(lod, secondTop);
            const float4 secondLow = Sampler2D.Handle(uint2(secondIndex, push.sampler))
                                         .SampleLevel(secondUv, floor(secondLod));
            const float4 secondHigh = Sampler2D.Handle(uint2(secondIndex, push.sampler))
                                          .SampleLevel(secondUv, min(floor(secondLod) + 1.0, secondTop));
            const float4 second = lerp(secondLow, secondHigh, secondLod - floor(secondLod));
            surface = lerp(surface, second.rgb, second.a * vertexColor.a);
        }
        albedoRgb *= surface;
        // The stage's alpha test reads the texture's alpha only: opaque ground
        // vertices carry D3DCOLOR alpha 0, which the game's opaque shaders ignore.
        testAlpha = texel.a;
    }
    if (material.alphaRef != RERBR_NO_TEXTURE && !skyFace && !cutoutFace &&
        testAlpha * 255.0 <= float(material.alphaRef))
    {
        // Texels at or below the reference are dropped, as the stage's object
        // items are. Sky materials keep every texel: the panorama strips' alpha
        // is not an object cutout.
        // (The geometry pass already wrote this pixel's depth, so the sky behind
        // a cut-out texel shows the sky, not what the depth test then rejects:
        // the alpha-masked bucket of a later slice keeps cut-outs out of the
        // depth until they pass.)
        const float3 direction = normalize(push.rayC.xyz + point.x * push.rayA.xyz + point.y * push.rayB.xyz);
        color[pixel] = float4(SkyColour(direction, atmo), 1.0);
        return;
    }

    // The weather's haze: the section's linear fog, the land fading into the
    // colour the sky has at the horizon. The game's own sky faces are paintings
    // at their stated depth and take none.
    float3 colour = albedoRgb;
    if (!skyFace)
    {
        const float3 world = world0.xyz * barycentric.x + world1.xyz * barycentric.y + world2.xyz * barycentric.z;
        if (faceArea > 1e-9) colour *= SectionLight(normal, atmo);
        const float distance = length(world - push.eye.xyz);
        const float range = max(atmo.params.y - atmo.params.x, 1.0);
        const float fog = clamp((distance - atmo.params.x) / range, 0.0, 1.0);
        colour = lerp(colour, atmo.fog.rgb, fog);
    }

    color[pixel] = float4(colour, 1.0);
}
