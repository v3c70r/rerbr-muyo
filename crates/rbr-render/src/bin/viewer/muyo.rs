//! `--backend muyo`: the Muyo backend (`muyo/native`, the GPU-driven mesh-shader visibility buffer) drawing the
//! stage from its own Vulkan device and swapchain.
//!
//! Stage-only in this slice: no car, HUD, weather or drive. `--screenshot FILE` renders one off-screen frame
//! through the C ABI (`rerbr_muyo.dll`) and writes a PNG; without `--screenshot` the Muyo window opens with a
//! fly camera (W/A/S/D move, Space/C up/down, Shift fast, left mouse drag looks, Escape closes; `--quit-after S`
//! closes it after S seconds). `--camera` and `--size` and `--fov` apply as they do to wgpu screenshots. The
//! wgpu backend remains the default and the shipping renderer.

use crate::args::Args;
use rbr_formats::data::Data;
use rbr_render::muyo;
use rbr_render::muyo_package;
use rbr_render::stage;
use std::time::Instant;

/// Runs the Muyo backend for this session.
pub fn run(args: &Args, data: &Data) -> Result<(), String> {
    // The Muyo slice draws the stage only; a session with a car, a drive or a video would silently drop most of
    // the viewer's job, so those are refused rather than ignored.
    if args.car.is_some()
        || args.live.is_some()
        || args.drive.is_some()
        || args.replay.is_some()
        || args.video.is_some()
        || args.save_replay.is_some()
        || args.flyby.is_some()
    {
        return Err("--backend muyo is stage-only in this slice: it takes no --car, --live, --drive, --replay, \
                    --video or --flyby"
            .to_owned());
    }
    if args.screenshot.is_none() && !cfg!(windows) {
        return Err("--backend muyo's window path is Win32 only; pass --screenshot".to_owned());
    }

    let (width, height) = args.size.unwrap_or((1280, 720));
    let stage_name = args.stage.clone().unwrap_or_else(|| stage::DEFAULT_STAGE.to_owned());
    let maps = data.install().join("Maps");
    eprintln!("viewer: muyo: loading {stage_name} from {}", maps.display());
    let mut stage = stage::load(&maps, &stage_name, stage::Selection::default())
        .map_err(|error| format!("{stage_name}: {error}"))?;
    stage.load_textures(&maps).map_err(|error| format!("textures: {error}"))?;

    // The camera: `--camera` as given, else the stage's start pose (eye raised as the viewer's free-fly does);
    // `--fov` is the horizontal field of view in both cases (its default is `coords::FOV_DEGREES`).
    let (eye, forward, fov) = match args.camera {
        Some(camera) => (camera.position.to_array(), camera.forward().to_array(), args.fov),
        None => match stage.start {
            Some(pose) => (
                (pose.position + glam::Vec3::Y * muyo_package::EYE_HEIGHT).to_array(),
                pose.forward.normalize_or_zero().to_array(),
                args.fov,
            ),
            None => ([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], args.fov),
        },
    };
    let aspect = width as f32 / height as f32;
    let (view_projection, projection) = muyo_package::camera_matrices(eye, forward, fov, aspect);

    // Characters: our crowd figures and the retail characters, loaded as the wgpu backend loads them and skinned
    // for the start view into their stage meshes. In the window their meshes are re-skinned every frame and
    // sent to the backend (`rerbr_muyo_set_mesh_positions`); the hidden and other-LOD character slots are
    // left out of the package.
    let authored = stage.meshes.len();
    // The character selection (cells, near/far LOD, eye distance) is the wgpu backend's: it takes the
    // stage-space view-projection, not the Vulkan clip-flipped one the Muyo backend renders with.
    let selection_view = rbr_render::coords::projection(fov, aspect)
        * rbr_render::coords::view_matrix(
            glam::Vec3::from_array(eye),
            glam::Vec3::from_array(forward).normalize_or_zero(),
        );
    let probe = rbr_render::stage_probe::StageProbe::load(data, &stage_name).map(std::sync::Arc::new);
    let winter = args.stage_place.3 || stage.snow_ground;
    let options = rbr_render::characters::load::Options { birdstrike: args.birdstrike, seed: args.seed, winter };
    let mut characters =
        match rbr_render::characters::Characters::load_with(data, &stage_name, &mut stage, options, probe) {
            Ok(characters) => {
                let mut characters = characters;
                characters.locate(&stage);
                let chosen = characters.skin_stage(&mut stage, &[selection_view]);
                for slot in authored..stage.meshes.len() {
                    if !chosen.contains(&slot) {
                        stage.meshes[slot].draws.clear();
                    }
                }
                eprintln!("viewer: muyo: characters: {} meshes skinned for the start view", chosen.len());
                Some((characters, chosen))
            }
            Err(error) => {
                eprintln!("viewer: muyo: characters not loaded: {error}");
                None
            }
        };
    // The character meshes the package can update per frame: their stage slots.
    let dynamic_slots: Vec<usize> = characters.as_ref().map_or_else(Vec::new, |(_, chosen)| chosen.clone());

    // The package the native backend reads: `muyo-export`'s format, built in-process for this session's size.
    let package = package_path(args, &stage_name);
    let (info, dynamic_meshes) =
        muyo_package::export_stage_with_dynamic(&stage, &stage.textures, &package, width, height, &dynamic_slots)?;
    eprintln!(
        "viewer: muyo: package {}x{}: {} draws ({} skipped), {} materials, {} textures, {} triangles",
        info.width, info.height, info.draws, info.skipped_draws, info.materials, info.textures, info.triangles
    );

    let library = std::sync::Arc::new(muyo::MuyoLibrary::load(&muyo::find_library()?)?);
    let caps = library.probe();
    if caps & muyo::REQUIRED_CAPS != muyo::REQUIRED_CAPS {
        return Err(format!(
            "muyo: this Vulkan device lacks the features the backend needs (capabilities 0x{caps:x}; \
             mesh shader + descriptor heap + untyped pointers are required)"
        ));
    }
    eprintln!(
        "viewer: muyo: backend {} (capabilities 0x{caps:x}: mesh-shader visibility buffer)",
        library.path().display()
    );

    let windowed = args.screenshot.is_none();
    let validation = std::env::var_os("RERBR_MUYO_VALIDATION").is_some();
    let title = format!("ReRBR — {stage_name} — Muyo backend");
    let session = muyo::Session::create(library, width, height, validation, windowed, Some(&title))?;
    session.load_package(&package)?;
    let _ = std::fs::remove_file(&package);
    session.set_view(&flatten(&view_projection), &flatten(&projection), eye, forward)?;

    if let Some(path) = &args.screenshot {
        let mut rgba = vec![0u8; width as usize * height as usize * 4];
        session.render_rgba(&mut rgba)?;
        rbr_render::upscale::write_png(path, width, height, &rgba)
            .map_err(|error| format!("{}: {error}", path.display()))?;
        let stats = session.stats();
        eprintln!(
            "viewer: muyo: wrote {} ({}x{}): {} opaque + {} cutout + {} sky mesh tasks, {} candidate meshlets, {} pixels covered",
            path.display(),
            stats.width,
            stats.height,
            stats.opaque_draw_count,
            stats.cutout_draw_count,
            stats.sky_draw_count,
            stats.candidate_count,
            stats.covered_pixels
        );
        return Ok(());
    }

    // Windowed: present frames until the window closes (Escape or its close button) or `--quit-after S` elapses.
    // The characters step with viewer time and are re-skinned each frame (the selection view is the
    // camera's; the window's fly camera moves, so the near/far choice follows it).
    let opened = Instant::now();
    let deadline = args.quit_after.map(|(seconds, _)| seconds);
    let mut frames = 0u64;
    let mut skinned_frames = 0u64;
    loop {
        if let Some(seconds) = deadline {
            if opened.elapsed().as_secs_f32() >= seconds {
                break;
            }
        }
        if let Some((characters, _)) = characters.as_mut() {
            let seconds = opened.elapsed().as_secs_f64();
            characters.step(seconds, None);
            let chosen = characters.skin_stage(&mut stage, &[selection_view]);
            for mesh in &dynamic_meshes {
                if !chosen.contains(&mesh.stage_slot) {
                    continue;
                }
                let vertices = &stage.meshes[mesh.stage_slot].vertices;
                let mut xyz = Vec::with_capacity(vertices.len() * 3);
                for vertex in vertices {
                    xyz.extend_from_slice(&vertex.position);
                }
                session.set_mesh_positions(mesh.id, &xyz)?;
            }
            skinned_frames += 1;
        }
        if !session.present_frame()? {
            break;
        }
        frames += 1;
    }
    // One readback of the last presented frame, for the closing report (the
    // frame path itself reads nothing back).
    let mut last = vec![0u8; width as usize * height as usize * 4];
    session.readback_rgba(&mut last)?;
    let stats = session.stats();
    eprintln!(
        "viewer: muyo: window closed after {:.1}s and {frames} frames ({:.0} frames/s): {} opaque + {} cutout + {} \
         sky mesh tasks, {} candidate meshlets, {} pixels covered",
        opened.elapsed().as_secs_f32(),
        frames as f32 / opened.elapsed().as_secs_f32().max(0.001),
        stats.opaque_draw_count,
        stats.cutout_draw_count,
        stats.sky_draw_count,
        stats.candidate_count,
        stats.covered_pixels
    );
    Ok(())
}

/// Where the session's temporary `.rerbrscene` package goes: `RERBR_MUYO_PACKAGE_DIR` when set,
/// else the first writable of the temp directory, the current directory, the screenshot's directory
/// and the executable's directory. (The package is ~80 MB for a retail stage; it is removed once the
/// native library has loaded it.)
fn package_path(args: &Args, stage_name: &str) -> std::path::PathBuf {
    let file = format!(
        "rerbr-muyo-{}-{}.rerbrscene",
        std::process::id(),
        stage_name.chars().map(|c| if c.is_ascii_alphanumeric() { c } else { '_' }).collect::<String>()
    );
    let mut directories: Vec<std::path::PathBuf> = Vec::new();
    if let Some(dir) = std::env::var_os("RERBR_MUYO_PACKAGE_DIR") {
        directories.push(dir.into());
    }
    directories.push(std::env::temp_dir());
    if let Ok(current) = std::env::current_dir() {
        directories.push(current);
    }
    if let Some(parent) = args.screenshot.as_ref().and_then(|path| path.parent()) {
        if !parent.as_os_str().is_empty() {
            directories.push(parent.to_owned());
        }
    }
    if let Ok(executable) = std::env::current_exe() {
        if let Some(parent) = executable.parent() {
            directories.push(parent.to_owned());
        }
    }
    for directory in &directories {
        let probe = directory.join(format!(".rerbr-muyo-probe-{}", std::process::id()));
        if std::fs::write(&probe, b"").is_ok() {
            let _ = std::fs::remove_file(&probe);
            return directory.join(&file);
        }
    }
    directories.first().cloned().unwrap_or_default().join(file)
}

/// A column-major `[[f32; 4]; 4]` as the 16 floats the C ABI takes (each inner array is one column).
fn flatten(columns: &[[f32; 4]; 4]) -> [f32; 16] {
    [
        columns[0][0],
        columns[0][1],
        columns[0][2],
        columns[0][3],
        columns[1][0],
        columns[1][1],
        columns[1][2],
        columns[1][3],
        columns[2][0],
        columns[2][1],
        columns[2][2],
        columns[2][3],
        columns[3][0],
        columns[3][1],
        columns[3][2],
        columns[3][3],
    ]
}
