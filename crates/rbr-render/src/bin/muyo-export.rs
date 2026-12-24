//! `muyo-export`: writes a loaded stage as the self-describing package the native Muyo backend reads
//! (`muyo/native`, `notes/muyo-renderer.md`). The stage is loaded and its textures decoded by the same
//! code the wgpu renderer uses (`rbr_render::stage`); nothing here interprets a game file itself.
//!
//! ```text
//! RBR_DATA=<install> target/release/muyo-export [STAGE] --out FILE.rerbrscene [--width W --height H]
//! ```
//!
//! The package format lives in `rbr_render::muyo_package` (the viewer's `--backend muyo` path builds the
//! same package in-process).

use rbr_formats::data::Data;
use rbr_render::muyo_package;
use rbr_render::stage::{self, Layer, Lod};
use std::path::PathBuf;
use std::process::ExitCode;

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
            "--width" => {
                width = args.next().ok_or("--width needs a number")?.parse().map_err(|e| format!("width: {e}"))?
            }
            "--height" => {
                height = args.next().ok_or("--height needs a number")?.parse().map_err(|e| format!("height: {e}"))?
            }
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
    eprintln!("muyo-export: start pose {:?}", stage.start.as_ref().map(|p| (p.position, p.forward)));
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
    eprintln!(
        "muyo-export: {} meshes, {} draws, {} triangles",
        stage.meshes.len(),
        stage.draw_count(),
        stage.triangle_count()
    );
    stage.load_textures(&maps).map_err(|e| format!("textures: {e}"))?;
    eprintln!("muyo-export: {} textures ({} missing)", stage.textures.len(), stage.report.missing_textures.len());

    let info = muyo_package::export_stage(&stage, &stage.textures, &out, width, height)?;
    eprintln!(
        "muyo-export: {} draws exported, {} far/conditional draws skipped, {} alpha-tested",
        info.draws, info.skipped_draws, info.alpha_tested_draws
    );
    eprintln!("muyo-export: eye={:?} forward={:?}", info.eye, info.forward);
    eprintln!(
        "muyo-export: wrote {} ({} meshes, {} materials, {} textures, {} triangles)",
        out.display(),
        info.meshes,
        info.materials,
        info.textures,
        info.triangles
    );
    Ok(())
}
