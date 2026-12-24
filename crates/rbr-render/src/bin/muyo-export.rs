//! `muyo-export`: writes a loaded stage as the self-describing package the native Muyo backend reads
//! (`muyo/native`, `notes/muyo-renderer.md`). The stage is loaded and its textures decoded by the same
//! code the wgpu renderer uses (`rbr_render::stage`); nothing here interprets a game file itself.
//!
//! ```text
//! RBR_DATA=<install> target/release/muyo-export [STAGE] --out FILE.rerbrscene [--width W --height H]
//! ```
//!
//! The package is a development interchange format, versioned by its magic and a version word. Every draw
//! becomes one mesh whose vertices carry position, vertex colour and the draw's texture coordinates, so
//! the backend needs no knowledge of the `.lbs` vertex slots. Textures are decoded to RGBA8 (mip level 0).
//! The view-projection is written resolved for Vulkan's clip space: stage space is left-handed and y up
//! like D3D's clip space, which wgpu shares, while Vulkan's clip y points down, so the exported matrix
//! includes that flip. Depth is the renderer's infinite reversed-Z (`coords::reversed`).

use rbr_formats::data::Data;
use rbr_render::coords;
use rbr_render::stage::{self, Image, Layer, Lod, StageTexture, TextureRef};
use std::collections::BTreeMap;
use std::io::Write;
use std::path::PathBuf;
use std::process::ExitCode;

const MAGIC: &[u8; 8] = b"RERBRSCN";
const VERSION: u32 = 3;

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
    /// The start camera's world-to-clip matrix, row-major as the backend's `glm::mat4` columns.
    view_projection: [[f32; 4]; 4],
    /// The projection with Vulkan's clip-y flip applied, so the backend recomposes any camera as
    /// `projection * view`.
    projection: [[f32; 4]; 4],
    eye: [f32; 3],
    forward: [f32; 3],
    width: u32,
    height: u32,
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("muyo-export: {message}");
            ExitCode::FAILURE
        }
    }
}

fn run() -> Result<(), String> {
    let mut stage_name: Option<String> = None;
    let mut out = PathBuf::from("stage.rerbrscene");
    let mut width = 1280u32;
    let mut height = 720u32;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--out" => out = PathBuf::from(args.next().ok_or("--out needs a file")?),
            "--width" => width = args.next().ok_or("--width needs a number")?.parse().map_err(|e| format!("width: {e}"))?,
            "--height" => height = args.next().ok_or("--height needs a number")?.parse().map_err(|e| format!("height: {e}"))?,
            "--help" => {
                println!("usage: muyo-export [STAGE] --out FILE.rerbrscene [--width W --height H]");
                return Ok(());
            }
            other if other.starts_with('-') => return Err(format!("unknown option {other}")),
            other => stage_name = Some(other.to_owned()),
        }
    }
    let stage_name = stage_name.unwrap_or_else(|| stage::DEFAULT_STAGE.to_owned());
    let maps = Data::from_env().ok_or("RBR_DATA is not set")?.install().join("Maps");

    eprintln!("muyo-export: loading {stage_name} from {}", maps.display());
    let selection = stage::Selection::default();
    let mut stage = stage::load(&maps, &stage_name, selection).map_err(|e| format!("{stage_name}: {e}"))?;
    eprintln!(
        "muyo-export: start pose {:?}",
        stage.start.as_ref().map(|p| (p.position, p.forward))
    );
    {
        let mut near = 0usize;
        let mut total = 0usize;
        for mesh in &stage.meshes {
            if mesh.layer != Layer::Solid {
                continue;
            }
            for draw in &mesh.draws {
                if !matches!(draw.lod, Lod::Always | Lod::Near) {
                    continue;
                }
                for index in &mesh.indices[draw.indices.clone()] {
                    let vertex = &mesh.vertices[*index as usize];
                    total += 1;
                    if let Some(pose) = &stage.start {
                        let distance = glam::Vec3::from_array(vertex.position).distance(pose.position);
                        near += (distance < 100.0) as usize;
                    }
                }
            }
        }
        eprintln!("muyo-export: {near} of {total} exported-draw vertices within 100 m of the start pose");
    }
    eprintln!("muyo-export: {} meshes, {} draws, {} triangles", stage.meshes.len(), stage.draw_count(), stage.triangle_count());
    stage.load_textures(&maps).map_err(|e| format!("textures: {e}"))?;
    eprintln!(
        "muyo-export: {} textures ({} missing)",
        stage.textures.len(),
        stage.report.missing_textures.len()
    );

    let package = build_package(&stage, &stage.textures, width, height)?;
    write_package(&out, &package)?;
    eprintln!(
        "muyo-export: wrote {} ({} meshes, {} materials, {} textures, {} triangles)",
        out.display(),
        package.meshes.len(),
        package.materials.len(),
        package.textures.len(),
        package.meshes.iter().map(|m| m.indices.len() / 3).sum::<usize>()
    );
    Ok(())
}

/// The view-projection of the camera at the car's start, as the backend's shader multiplies it
/// (`push.viewProj * float4(position, 1)`), already corrected for Vulkan's clip axes.
fn start_view_projection(
    stage: &stage::Stage,
    width: u32,
    height: u32,
) -> ([[f32; 4]; 4], [[f32; 4]; 4], [f32; 3], [f32; 3]) {
    use glam::{Mat4, Vec3, Vec4};
    let (eye, forward) = match stage.start {
        Some(pose) => (pose.position + Vec3::Y * EYE_HEIGHT, pose.forward),
        None => (Vec3::ZERO, Vec3::Z),
    };
    let aspect = width as f32 / height as f32;
    let stage_space = coords::projection(coords::FOV_DEGREES.to_radians(), aspect) * coords::view_matrix(eye, forward);
    // Vulkan's clip space has y pointing down and z in 0..1 like D3D. Stage space is y up, so flip y; a flip
    // reverses every triangle's winding, which the backend's `CullMode::NONE` geometry pass tolerates.
    let flip = Mat4::from_cols(Vec4::X, -Vec4::Y, Vec4::Z, Vec4::W);
    let matrix = flip * stage_space;
    let flipped_projection = flip * coords::projection(coords::FOV_DEGREES.to_radians(), aspect);
    let columns_to_rows = |matrix: Mat4| -> [[f32; 4]; 4] {
        let columns: [f32; 16] = matrix.to_cols_array();
        let mut rows = [[0.0f32; 4]; 4];
        for column in 0..4 {
            for row in 0..4 {
                rows[column][row] = columns[column * 4 + row];
            }
        }
        rows
    };
    // `to_cols_array` is column-major; the backend reads 16 floats into a `glm::mat4`, which is
    // column-major too, so they are copied straight across.
    (columns_to_rows(matrix), columns_to_rows(flipped_projection), eye.to_array(), forward.normalize_or_zero().to_array())
}

/// The free-fly camera's eye height above the start location, metres (`viewer`'s `EYE_HEIGHT`).
const EYE_HEIGHT: f32 = 1.2;

fn build_package(stage: &stage::Stage, textures: &BTreeMap<TextureRef, StageTexture>, width: u32, height: u32) -> Result<Package, String> {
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
    let mut material_index: BTreeMap<(Option<u32>, Option<u32>, Option<u8>, bool, bool, bool), u32> =
        BTreeMap::new();
    let mut meshes: Vec<ExportMesh> = Vec::new();
    let mut stats = (0usize, 0usize, 0usize); // (draws, skipped draws, alpha-tested draws)

    // Sky first (drawn behind everything), then solid: the exported mesh
    // order is the candidate order, and the sky material's flag keeps the
    // resolve from applying the sun term to the sky's baked vertex colours.
    for mesh in stage
        .meshes
        .iter()
        .filter(|m| matches!(m.layer, Layer::Sky | Layer::Solid))
    {
        for draw in &mesh.draws {
            if !matches!(draw.lod, Lod::Always | Lod::Near | Lod::Far) {
                stats.1 += 1;
                continue;
            }
            let state = &draw.state;
            let texture = match state.textures[0] {
                Some(reference) => decode(reference)?,
                None => None,
            };
            let texture2 = match state.textures[1] {
                Some(reference) if state.second_texture => decode(reference)?,
                _ => None,
            };
            let sky = mesh.layer == Layer::Sky;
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
            let alpha_tested = state.alpha_ref.is_some();
            stats.0 += 1;
            if alpha_tested { stats.2 += 1; }

            let mut vertices = Vec::with_capacity(draw.indices.len() * 12);
            // Each draw's triangles are emitted with unshared vertices: a draw's vertices carry the draw's
            // own texture coordinates and colour, so sharing across draws would be wrong, and the
            // meshlet builder re-indexes within each meshlet anyway.
            for index in &mesh.indices[draw.indices.clone()] {
                let vertex = &mesh.vertices[*index as usize];
                let color = rbr_render::coords::rgba_from_d3dcolor(vertex.color);
                let [r, g, b, a] = [color[0] as f32 / 255.0, color[1] as f32 / 255.0, color[2] as f32 / 255.0, color[3] as f32 / 255.0];
                let uv0 = if state.textures[0].is_some() { [vertex.uv0[0], vertex.uv0[1]] } else { [0.0; 2] };
                let uv1 = if state.textures[1].is_some() { [vertex.uv1[0], vertex.uv1[1]] } else { [0.0; 2] };
                vertices.extend_from_slice(&vertex.position);
                vertices.extend_from_slice(&[r, g, b, a]);
                vertices.extend_from_slice(&uv0);
                vertices.extend_from_slice(&uv1);
                vertices.push(if state.textures[1].is_some() { 1.0 } else { 0.0 });
            }
            let indices: Vec<u32> = (0..draw.indices.len() as u32).collect();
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
        }
    }
    eprintln!(
        "muyo-export: {} draws exported, {} far/conditional draws skipped, {} alpha-tested",
        stats.0, stats.1, stats.2
    );

    let (view_projection, projection, eye, forward) = start_view_projection(stage, width, height);
    eprintln!("muyo-export: eye={:?} forward={:?}", eye, forward);
    Ok(Package { meshes, materials, textures: export_textures, view_projection, projection, eye, forward, width, height })
}

fn write_u32(out: &mut impl Write, value: u32) -> std::io::Result<()> {
    out.write_all(&value.to_le_bytes())
}

fn write_package(path: &std::path::Path, package: &Package) -> Result<(), String> {
    let mut file = std::io::BufWriter::new(std::fs::File::create(path).map_err(|e| format!("{}: {e}", path.display()))?);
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
