//! The `.rerbrscene` stage package: the interchange between Rust's stage
//! loader and the native Muyo backend (`muyo/native`, `notes/muyo-renderer.md`).
//!
//! `muyo-export` writes it from the command line; the viewer's `--backend muyo`
//! path builds the same package in-process and hands it to `rerbr_muyo.dll`
//! (`crate::muyo`). The stage is loaded and its textures decoded by the same
//! code the wgpu renderer uses (`stage`); nothing here interprets a game file
//! itself.
//!
//! The package is a development interchange format, versioned by its magic
//! and a version word. Every draw becomes one mesh whose vertices carry
//! position, vertex colour and the draw's texture coordinates, so the backend
//! needs no knowledge of the `.lbs` vertex slots. Textures are decoded to
//! RGBA8. The view-projection is written resolved for Vulkan's clip space:
//! stage space is left-handed and y up like D3D's clip space, which wgpu
//! shares, while Vulkan's clip y points down, so the exported matrix includes
//! that flip. Depth is the renderer's infinite reversed-Z (`coords::reversed`).

use crate::coords;
use crate::stage::{self, Image, Layer, Lod, StageTexture, TextureRef};
use std::collections::BTreeMap;
use std::io::Write;
use std::path::Path;

pub const MAGIC: &[u8; 8] = b"RERBRSCN";
pub const VERSION: u32 = 4;

/// One mesh as the backend consumes it: a flat vertex stream with everything its shader reads.
struct ExportMesh {
    layer: u32,
    material: u32,
    /// The game's LOD list: 0 always, 1 near (<600 m), 3 far (>550 m).
    lod: u32,
    /// Position (3), colour (4), uv0 (2), uv1 (2), uv1 present (1).
    vertices: Vec<f32>,
    indices: Vec<u32>,
}

struct ExportMaterial {
    texture: Option<u32>,
    texture2: Option<u32>,
    alpha_ref: Option<u8>,
    blend: bool,
    cull_back: bool,
    /// Layer::Sky geometry: the resolve skips the sun term (the vertex
    /// colours carry the baked sky light).
    sky: bool,
}

struct ExportTexture {
    width: u32,
    height: u32,
    rgba: Vec<u8>,
}

struct Package {
    meshes: Vec<ExportMesh>,
    materials: Vec<ExportMaterial>,
    textures: Vec<ExportTexture>,
    /// The start camera's world-to-clip matrix, column-major as the backend's `glm::mat4` columns.
    view_projection: [[f32; 4]; 4],
    /// The projection with Vulkan's clip-y flip applied, so the backend recomposes any camera as
    /// `projection * view`.
    projection: [[f32; 4]; 4],
    eye: [f32; 3],
    forward: [f32; 3],
    /// The stage's light and haze: five rows (sun, fog, zenith, ambient, diffuse) and
    /// the fog's range and flags, as [`atmosphere_rows`] lays them out.
    atmosphere: [[f32; 4]; 6],
    width: u32,
    height: u32,
    /// (draws exported, draws skipped, alpha-tested draws)
    draw_stats: (usize, usize, usize),
}

/// What a written package holds (the CLI's summary and the viewer's log).
#[derive(Debug, Clone, Copy)]
pub struct PackageInfo {
    pub meshes: usize,
    pub materials: usize,
    pub textures: usize,
    pub triangles: usize,
    pub draws: usize,
    pub skipped_draws: usize,
    pub alpha_tested_draws: usize,
    pub eye: [f32; 3],
    pub forward: [f32; 3],
    pub width: u32,
    pub height: u32,
}

/// Builds the package for a loaded stage and writes it to `out`. `width` and
/// `height` fix the package's size and the aspect its start projection uses.
pub fn export_stage(
    stage: &stage::Stage,
    textures: &BTreeMap<TextureRef, StageTexture>,
    out: &Path,
    width: u32,
    height: u32,
) -> Result<PackageInfo, String> {
    Ok(export_stage_with_dynamic(stage, textures, out, width, height, &[])?.0)
}

/// A stage mesh exported so its vertices can be replaced per frame
/// ([`crate::muyo::Session::set_mesh_positions`]): its vertex order is the stage mesh's (no
/// per-triangle expansion), one draw, so `positions` of `vertex_count` xyz in stage order is the update.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DynamicMesh {
    /// The package's mesh id (`rerbr_muyo_set_mesh_positions`).
    pub id: u32,
    /// The stage mesh it came from.
    pub stage_slot: usize,
    pub vertex_count: u32,
}

/// [`export_stage`], with the stage meshes at `dynamic_slots` exported as [`DynamicMesh`]es: returned
/// with the package info, in `dynamic_slots` order.
pub fn export_stage_with_dynamic(
    stage: &stage::Stage,
    textures: &BTreeMap<TextureRef, StageTexture>,
    out: &Path,
    width: u32,
    height: u32,
    dynamic_slots: &[usize],
) -> Result<(PackageInfo, Vec<DynamicMesh>), String> {
    let (package, dynamic) = build_package(stage, textures, width, height, dynamic_slots)?;
    write_package(out, &package)?;
    Ok((
        PackageInfo {
            meshes: package.meshes.len(),
            materials: package.materials.len(),
            textures: package.textures.len(),
            triangles: package.meshes.iter().map(|m| m.indices.len() / 3).sum(),
            draws: package.draw_stats.0,
            skipped_draws: package.draw_stats.1,
            alpha_tested_draws: package.draw_stats.2,
            eye: package.eye,
            forward: package.forward,
            width: package.width,
            height: package.height,
        },
        dynamic,
    ))
}

/// The free-fly camera's eye height above the start location, metres (`viewer`'s `EYE_HEIGHT`).
pub const EYE_HEIGHT: f32 = 1.2;

/// A matrix in the package's layout: `[[f32; 4]; 4]` with the outer index a column
/// (`glm::mat4`'s memory order).
fn to_columns(matrix: glam::Mat4) -> [[f32; 4]; 4] {
    let columns = matrix.to_cols_array();
    [
        [columns[0], columns[1], columns[2], columns[3]],
        [columns[4], columns[5], columns[6], columns[7]],
        [columns[8], columns[9], columns[10], columns[11]],
        [columns[12], columns[13], columns[14], columns[15]],
    ]
}

/// The view-projection and projection for a camera: stage space y up becomes
/// Vulkan clip space y down (the flip reverses every triangle's winding, which
/// the backend's `CullMode::NONE` geometry pass tolerates), depth is infinite
/// reversed-Z. `fov` is the horizontal field of view in radians.
pub fn camera_matrices(eye: [f32; 3], forward: [f32; 3], fov: f32, aspect: f32) -> ([[f32; 4]; 4], [[f32; 4]; 4]) {
    use glam::{Mat4, Vec3, Vec4};
    let eye = Vec3::from_array(eye);
    let forward = Vec3::from_array(forward).normalize_or_zero();
    let stage_space = coords::projection(fov, aspect) * coords::view_matrix(eye, forward);
    let flip = Mat4::from_cols(Vec4::X, -Vec4::Y, Vec4::Z, Vec4::W);
    let flipped_projection = flip * coords::projection(fov, aspect);
    (to_columns(flip * stage_space), to_columns(flipped_projection))
}

/// The view-projection of the camera at the car's start, as the backend's shader multiplies it
/// (`push.viewProj * float4(position, 1)`), already corrected for Vulkan's clip axes: the
/// view-projection, the flipped projection, the eye and the forward direction.
type StartView = ([[f32; 4]; 4], [[f32; 4]; 4], [f32; 3], [f32; 3]);

/// The stage's light and haze for the backend's sky, haze and sun, six float4 rows as the
/// native `Atmosphere` buffer lays them out: the direction the sunlight travels (pointing
/// down), the fog's colour, the sky's colour overhead, the section's ambient and diffuse
/// light, the fog's start and end distances (metres from the eye), and in the last row's x
/// and y whether the weather's fog is in use and whether it is night (`rbr_render::atmosphere`).
pub fn atmosphere_rows(atmosphere: &crate::atmosphere::Atmosphere) -> [[f32; 4]; 6] {
    let unit = |v: glam::Vec3| {
        let v = v.normalize_or_zero();
        [v.x, v.y, v.z, 0.0]
    };
    let colour = |v: glam::Vec3| [v.x, v.y, v.z, 0.0];
    [
        unit(atmosphere.sun_direction),
        colour(atmosphere.fog_color),
        colour(atmosphere.zenith()),
        colour(atmosphere.ambient),
        colour(atmosphere.diffuse),
        [atmosphere.fog_start, atmosphere.fog_end, atmosphere.use_fog as u32 as f32, atmosphere.night as u32 as f32],
    ]
}

fn start_view_projection(stage: &stage::Stage, width: u32, height: u32) -> StartView {
    use glam::Vec3;
    let (eye, forward) = match stage.start {
        Some(pose) => (pose.position + Vec3::Y * EYE_HEIGHT, pose.forward),
        None => (Vec3::ZERO, Vec3::Z),
    };
    let forward = forward.normalize_or_zero();
    let (view_projection, projection) = camera_matrices(
        eye.to_array(),
        forward.to_array(),
        coords::FOV_DEGREES.to_radians(),
        width as f32 / height as f32,
    );
    (view_projection, projection, eye.to_array(), forward.to_array())
}

fn build_package(
    stage: &stage::Stage,
    textures: &BTreeMap<TextureRef, StageTexture>,
    width: u32,
    height: u32,
    dynamic_slots: &[usize],
) -> Result<(Package, Vec<DynamicMesh>), String> {
    let mut dynamic: Vec<DynamicMesh> = Vec::new();
    // The package's mesh id of the next exported mesh (`index + 1` in the file).
    let mut next_mesh_id: u32 = 1;
    // Every texture the solid draws use, decoded once and indexed by its `TextureRef`.
    let mut export_textures: Vec<ExportTexture> = Vec::new();
    let mut texture_index: BTreeMap<TextureRef, u32> = BTreeMap::new();
    let mut decode = |reference: TextureRef| -> Result<Option<u32>, String> {
        if let Some(&index) = texture_index.get(&reference) {
            return Ok(Some(index));
        }
        let Some(texture) = textures.get(&reference) else {
            return Ok(None);
        };
        let image = match &texture.image {
            Some(image) => image,
            None => return Ok(None),
        };
        let (parsed_width, parsed_height, rgba) = match image {
            Image::Dds(bytes) => {
                // Every DDS layout the stages use, to RGBA8 (mip level 0: the backend samples without a
                // mip chain in this slice).
                rbr_image::decode(bytes).ok_or_else(|| format!("{}: not a decodable image", texture.request))?
            }
            Image::Solid(rgba) => (1, 1, rgba.to_vec()),
            Image::Dial { .. } => return Ok(None),
        };
        let index = export_textures.len() as u32;
        export_textures.push(ExportTexture { width: parsed_width, height: parsed_height, rgba });
        texture_index.insert(reference, index);
        Ok(Some(index))
    };

    let mut materials: Vec<ExportMaterial> = Vec::new();
    // (texture, texture2, alpha reference, blend, cull back, sky)
    type MaterialKey = (Option<u32>, Option<u32>, Option<u8>, bool, bool, bool);
    let mut material_index: BTreeMap<MaterialKey, u32> = BTreeMap::new();
    let mut meshes: Vec<ExportMesh> = Vec::new();
    let mut stats = (0usize, 0usize, 0usize); // (draws, skipped draws, alpha-tested draws)

    // One draw's triangles as the backend reads them: an unshared stream of position, colour, uv0, uv1
    // and the uv1 flag (a draw's vertices carry its own texture coordinates and colour, so sharing across
    // draws would be wrong; the meshlet builder re-indexes within each meshlet anyway). The material is
    // interned by its state. `placement` moves an interactive object's local vertices into the world.
    let mut push_draw = |mesh_vertices: &[stage::Vertex],
                         mesh_indices: &[u32],
                         draw: &stage::Draw,
                         sky: bool,
                         placement: Option<glam::Mat4>,
                         whole: bool,
                         next_mesh_id: &mut u32|
     -> Result<(), String> {
        if !matches!(draw.lod, Lod::Always | Lod::Near | Lod::Far) {
            stats.1 += 1;
            return Ok(());
        }
        let state = &draw.state;
        let texture = match state.textures[0] {
            Some(reference) => decode(reference)?,
            None => None,
        };
        let texture2 = match state.textures[1] {
            // The second blends in by its alpha and the vertex alpha wherever one is set (`double`).
            Some(reference) => decode(reference)?,
            _ => None,
        };
        let key = (texture, texture2, state.alpha_ref, state.blend, state.cull_back, sky);
        let material = *material_index.entry(key).or_insert_with(|| {
            let index = materials.len() as u32;
            materials.push(ExportMaterial {
                texture,
                texture2,
                alpha_ref: state.alpha_ref,
                blend: state.blend,
                cull_back: state.cull_back,
                sky,
            });
            index
        });
        stats.0 += 1;
        if state.alpha_ref.is_some() {
            stats.2 += 1;
        }

        // `whole`: the mesh's vertices in their own order (a dynamic mesh); else each triangle's
        // corners, unshared.
        let order: Vec<u32> = if whole {
            (0..mesh_vertices.len() as u32).collect()
        } else {
            Vec::from(&mesh_indices[draw.indices.clone()])
        };
        let mut vertices = Vec::with_capacity(order.len() * 12);
        for index in &order {
            let vertex = &mesh_vertices[*index as usize];
            let color = coords::rgba_from_d3dcolor(vertex.color);
            let [r, g, b, a] =
                [color[0] as f32 / 255.0, color[1] as f32 / 255.0, color[2] as f32 / 255.0, color[3] as f32 / 255.0];
            let uv0 = if state.textures[0].is_some() { [vertex.uv0[0], vertex.uv0[1]] } else { [0.0; 2] };
            let uv1 = if state.textures[1].is_some() { [vertex.uv1[0], vertex.uv1[1]] } else { [0.0; 2] };
            let position = match placement {
                Some(matrix) => matrix.transform_point3(glam::Vec3::from_array(vertex.position)).to_array(),
                None => vertex.position,
            };
            vertices.extend_from_slice(&position);
            vertices.extend_from_slice(&[r, g, b, a]);
            vertices.extend_from_slice(&uv0);
            vertices.extend_from_slice(&uv1);
            vertices.push(if state.textures[1].is_some() { 1.0 } else { 0.0 });
        }
        // A whole mesh keeps its own index list (its vertices are the stage mesh's); a per-triangle
        // export numbers the corners it emitted.
        let indices: Vec<u32> = if whole { Vec::from(mesh_indices) } else { (0..draw.indices.len() as u32).collect() };
        let layer = if state.blend { 2u32 } else { 1u32 };
        // The game's per-block LOD rule: list 1 (near) shows below 600 m,
        // list 3 (far) above 550 m, list 2 always. The backend's cull
        // applies the same gates per meshlet.
        let lod = if sky {
            // The game draws the sky faces unconditionally, at any
            // distance; the LOD lists only gate the ground's two copies.
            0u32
        } else {
            match draw.lod {
                Lod::Near => 1u32,
                Lod::Far => 3u32,
                _ => 0u32,
            }
        };
        meshes.push(ExportMesh { layer, material, lod, vertices, indices });
        *next_mesh_id += 1;
        Ok(())
    };

    // Sky first (drawn behind everything), then solid: the exported mesh
    // order is the candidate order, and the sky material's flag keeps the
    // resolve from applying the sun term to the sky's baked vertex colours.
    for (stage_slot, mesh) in
        stage.meshes.iter().enumerate().filter(|(_, m)| matches!(m.layer, Layer::Sky | Layer::Solid))
    {
        // A dynamic mesh keeps its vertex order (no per-triangle copies), so a per-frame update is its
        // vertex positions as they are.
        if dynamic_slots.contains(&stage_slot) {
            // One draw whose indices cover the mesh's vertices (a skinned character mesh: its index
            // list references every vertex once); the vertices keep their order, the indices are its own.
            if mesh.draws.len() != 1 || mesh.indices.iter().max() != Some(&(mesh.vertices.len() as u32 - 1)) {
                return Err(format!("dynamic stage mesh {stage_slot} is not one draw over its vertices"));
            }
            dynamic.push(DynamicMesh { id: next_mesh_id, stage_slot, vertex_count: mesh.vertices.len() as u32 });
            push_draw(&mesh.vertices, &mesh.indices, &mesh.draws[0], false, None, true, &mut next_mesh_id)?;
            continue;
        }
        for draw in &mesh.draws {
            push_draw(&mesh.vertices, &mesh.indices, draw, mesh.layer == Layer::Sky, None, false, &mut next_mesh_id)?;
        }
    }
    // The stage's `(1,6)` interactive objects — the trackside signs and banners, the start board — live
    // outside `stage.meshes`: a local mesh per object placed by a 4x4 matrix (`InteractiveInstance`). The
    // placement is applied here so the backend draws them as ordinary alpha-tested solid meshes. Their
    // draw state is the object lanes': texture 0 and the alpha test, no blend, no second texture. The
    // start clock's digits are wgpu's dynamic face texture (`start_board`), not geometry: the package
    // carries the placeholder texels.
    for instance in &stage.interactive {
        let placement = glam::Mat4::from_cols_array(&instance.placement);
        let mesh = instance.mesh.as_ref();
        for draw in &mesh.draws {
            push_draw(&mesh.vertices, &mesh.indices, draw, false, Some(placement), false, &mut next_mesh_id)?;
        }
    }
    let (view_projection, projection, eye, forward) = start_view_projection(stage, width, height);
    let package = Package {
        meshes,
        materials,
        textures: export_textures,
        view_projection,
        projection,
        eye,
        forward,
        width,
        height,
        draw_stats: stats,
        atmosphere: atmosphere_rows(&stage.atmosphere),
    };
    Ok((package, dynamic))
}

fn write_u32(out: &mut impl Write, value: u32) -> std::io::Result<()> {
    out.write_all(&value.to_le_bytes())
}

fn write_package(path: &std::path::Path, package: &Package) -> Result<(), String> {
    let mut file =
        std::io::BufWriter::new(std::fs::File::create(path).map_err(|e| format!("{}: {e}", path.display()))?);
    let io = |e: std::io::Error| format!("{}: {e}", path.display());
    file.write_all(MAGIC).map_err(io)?;
    write_u32(&mut file, VERSION).map_err(io)?;
    write_u32(&mut file, package.width).map_err(io)?;
    write_u32(&mut file, package.height).map_err(io)?;
    write_u32(&mut file, package.meshes.len() as u32).map_err(io)?;
    write_u32(&mut file, package.materials.len() as u32).map_err(io)?;
    write_u32(&mut file, package.textures.len() as u32).map_err(io)?;
    for column in package.view_projection {
        for value in column {
            file.write_all(&value.to_le_bytes()).map_err(io)?;
        }
    }
    for column in package.projection {
        for value in column {
            file.write_all(&value.to_le_bytes()).map_err(io)?;
        }
    }
    file.write_all(bytemuck::bytes_of(&package.eye)).map_err(io)?;
    file.write_all(bytemuck::bytes_of(&package.forward)).map_err(io)?;
    for row in &package.atmosphere {
        file.write_all(bytemuck::bytes_of(row)).map_err(io)?;
    }

    for texture in &package.textures {
        write_u32(&mut file, texture.width).map_err(io)?;
        write_u32(&mut file, texture.height).map_err(io)?;
        file.write_all(&texture.rgba).map_err(io)?;
    }
    for material in &package.materials {
        write_u32(&mut file, material.texture.unwrap_or(u32::MAX)).map_err(io)?;
        write_u32(&mut file, material.texture2.unwrap_or(u32::MAX)).map_err(io)?;
        write_u32(&mut file, material.alpha_ref.map_or(u32::MAX, u32::from)).map_err(io)?;
        write_u32(&mut file, material.blend as u32).map_err(io)?;
        write_u32(&mut file, material.cull_back as u32).map_err(io)?;
        write_u32(&mut file, material.sky as u32).map_err(io)?;
    }
    for mesh in &package.meshes {
        write_u32(&mut file, mesh.layer).map_err(io)?;
        write_u32(&mut file, mesh.material).map_err(io)?;
        write_u32(&mut file, mesh.lod).map_err(io)?;
        write_u32(&mut file, (mesh.vertices.len() / 12) as u32).map_err(io)?;
        write_u32(&mut file, mesh.indices.len() as u32).map_err(io)?;
        for value in &mesh.vertices {
            file.write_all(&value.to_le_bytes()).map_err(io)?;
        }
        for index in &mesh.indices {
            write_u32(&mut file, *index).map_err(io)?;
        }
    }
    file.flush().map_err(io)?;
    Ok(())
}
