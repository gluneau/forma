//! forma: Unix-composable headless 3D modeling CLI for LLM agents.
//!
//! Usage:
//!   forma eval [--dialect pipe|compact] [--unit m|cm|mm|um|in|ft] [--strict] [--json] [--out FILE] [SCRIPT_FILE | -]
//!   forma spec [--dialect pipe|compact]
//!   forma version

use forma_core::{Scene, Unit};
use forma_lang::{eval_script, spec_topic, Dialect, SPEC_COMPACT, SPEC_PIPE, SPEC_PIPE_GBNF};
use std::io::{self, Read};
use std::path::PathBuf;
use std::process::{self, Command};

fn print_help() {
    println!(
        "forma {} — ultra-fast, headless, watertight, LLM-native 3D modeling engine\n\
         \n\
         USAGE:\n\
           forma eval [--dialect pipe|compact] [--unit m|cm|mm|um|in|ft] [--strict|--no-strict] [--json] [--scene] [--out path.(glb|obj|stl|3mf|step|blend)] [--render preview.png] [--view quad|front|back|right|left|top|iso] [--draw blueprint.svg] [file|-]\n\
           forma render [--size 512] [--view quad|front|back|right|left|top|iso] --out preview.png [file|-]\n\
           \n\
         VIEW RENDER (any of these flags switches --render from the 4-view sheet to one camera):\n\
           --camera ortho|persp  --yaw 45  --pitch 55  --size 768  --fit 1.1 | --ortho-scale S  --fov 35\n\
           --target x,y,z  --sun camera-left|x,y,z  --sun-color r,g,b  --sun-strength 4.5  --sun-angle 5\n\
           --sky r,g,b  --sky-strength 0.9  --ground r,g,b  --ground-z Z  --no-shadows  --ss 2  --exposure 0\n\
           --parts a,b,c (render these parts together; default: the exported part)\n\
           --turntable out.mp4|frames_dir  --frames 120  --fps 30 (360 deg orbit; camera and sun turn together)\n\
           \n\
         RIGGED PARTS (skinned / animated glTF):\n\
           --clip-list  print each rigged part's clips and durations\n\
           --clip NAME  play this clip (exact or case-insensitive substring; default the first clip)\n\
           --time T     pose a --render still at T seconds into the clip\n\
           --anim out.mp4|frames_dir  --loops 1  --fps 30  render the clip in place with fixed framing\n\
           --in-place   cancel the hips' ground motion (root motion) during playback\n\
           forma draw --out blueprint.svg [file|-]\n\
           forma spec [--dialect pipe|compact] [--topic TOPIC] [--gbnf]\n\
           forma --help\n\
         \n\
         Reads modeling commands from file or stdin, runs automatic topological invariant checks,\n\
         emits compact spatial/topological diagnostics to stdout, and exports deterministically.",
        env!("CARGO_PKG_VERSION")
    );
}

fn parse_num(flag: &str, val: &str) -> f64 {
    val.trim().parse::<f64>().ok().filter(|x| x.is_finite()).unwrap_or_else(|| {
        eprintln!("ERR: {flag} expects a number, got '{val}'");
        process::exit(2);
    })
}

/// Animation playback options for `render_views`.
#[derive(Default)]
struct AnimOpts {
    clip: Option<String>,
    time: Option<f64>,
    out: Option<PathBuf>,
    loops: usize,
    in_place: bool,
}

/// Streams rendered frames to ffmpeg (H.264) or, for a directory or without ffmpeg, to PNG files.
struct FrameSink {
    ffmpeg: Option<std::process::Child>,
    dir: PathBuf,
    n: usize,
}

impl FrameSink {
    fn is_video(out: &std::path::Path) -> bool {
        matches!(out.extension().and_then(|e| e.to_str()), Some("mp4" | "mov" | "mkv" | "webm"))
    }

    fn open(out: &std::path::Path, w: u32, h: u32, fps: u32) -> Result<Self, String> {
        let mut dir = out.to_path_buf();
        let ffmpeg = if Self::is_video(out) {
            let bin = std::env::var("FFMPEG_BIN").unwrap_or_else(|_| "ffmpeg".into());
            Command::new(&bin)
                .args(["-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24"])
                .args(["-s", &format!("{w}x{h}"), "-r", &fps.to_string(), "-i", "-"])
                .args(["-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-movflags", "+faststart"])
                .arg(out)
                .stdin(std::process::Stdio::piped())
                .spawn()
                .map_err(|e| {
                    dir = out.with_extension("frames");
                    eprintln!("WARN: cannot start {bin} ({e}); writing PNG frames to {} instead", dir.display());
                })
                .ok()
        } else {
            None
        };
        if ffmpeg.is_none() {
            std::fs::create_dir_all(&dir).map_err(|e| format!("create {}: {e}", dir.display()))?;
        }
        Ok(Self { ffmpeg, dir, n: 0 })
    }

    fn push(&mut self, img: &forma_core::texture::Rgba) -> Result<(), String> {
        match self.ffmpeg.as_mut() {
            Some(child) => {
                let rgb: Vec<u8> = img.px.chunks_exact(4).flat_map(|p| [p[0], p[1], p[2]]).collect();
                use std::io::Write;
                child.stdin.as_mut().unwrap().write_all(&rgb).map_err(|e| format!("ffmpeg pipe: {e}"))?;
            }
            None => {
                let f = self.dir.join(format!("{:04}.png", self.n));
                std::fs::write(&f, forma_core::view::png_bytes(img)).map_err(|e| format!("write {}: {e}", f.display()))?;
            }
        }
        self.n += 1;
        Ok(())
    }

    fn finish(mut self) -> Result<(), String> {
        if let Some(mut child) = self.ffmpeg.take() {
            drop(child.stdin.take());
            let status = child.wait().map_err(|e| format!("ffmpeg: {e}"))?;
            if !status.success() {
                return Err(format!("ffmpeg exited with {status}"));
            }
        }
        Ok(())
    }
}

/// Print each rigged part's animation clips.
fn print_clips(scene: &Scene) {
    let mut any = false;
    for name in scene.part_names() {
        let Ok(m) = scene.get_part(&name) else { continue };
        let Some(skin) = m.skin.as_ref() else { continue };
        any = true;
        let joints: std::collections::BTreeSet<usize> = skin.rig.joints.iter().map(|j| j.0).collect();
        println!("clips: {name}: {} joints, {} clips", joints.len(), skin.rig.clips.len());
        for c in &skin.rig.clips {
            println!("  - {} {:.2}s ({} channels)", c.name, c.duration, c.channels.len());
        }
    }
    if !any {
        println!("clips: no rigged or animated parts");
    }
}

/// Single-camera render, 360 degree turntable and/or clip playback of the chosen parts.
#[allow(clippy::too_many_arguments)]
fn render_views(
    scene: &Scene,
    parts: Option<&[String]>,
    opts: &forma_core::view::ViewOpts,
    png: Option<&PathBuf>,
    turntable: Option<&PathBuf>,
    frames: usize,
    fps: u32,
    anim: &AnimOpts,
) -> Result<(), String> {
    use forma_core::math::Vec3;
    use forma_core::view::{orbit_framing, png_bytes, render_view};
    use forma_core::PolyMesh;
    let owned: Vec<std::sync::Arc<PolyMesh>> = match parts {
        Some(names) => names
            .iter()
            .map(|n| scene.get_part(n).map(std::sync::Arc::clone).map_err(|e| e.to_string()))
            .collect::<Result<_, _>>()?,
        None => vec![std::sync::Arc::new(scene.merged_mesh(None).map_err(|e| e.to_string())?)],
    };
    // The clip each part plays: the named one, else its first clip when playback was asked for.
    let animate = anim.clip.is_some() || anim.time.is_some() || anim.out.is_some();
    let clips: Vec<Option<usize>> = owned
        .iter()
        .map(|m| {
            let rig = &m.skin.as_ref()?.rig;
            match &anim.clip {
                Some(n) => rig.clip_index(n),
                None if animate && !rig.clips.is_empty() => Some(0),
                None => None,
            }
        })
        .collect();
    let duration = owned
        .iter()
        .zip(&clips)
        .filter_map(|(m, c)| Some(m.skin.as_ref()?.rig.clips[(*c)?].duration))
        .fold(None, |a: Option<f64>, d| Some(a.map_or(d, |a| a.max(d))));
    if animate && duration.is_none() {
        return Err(match &anim.clip {
            Some(n) => format!("no rendered part has a clip matching '{n}' (see --clip-list)"),
            None => "no rendered part has an animation clip (see --clip-list)".into(),
        });
    }
    let pose_at = |t: f64| -> Result<Vec<PolyMesh>, String> {
        owned.iter().zip(&clips).map(|(m, c)| forma_core::skin::posed(m, *c, t, anim.in_place)).collect()
    };
    // One loop of the clip at the frame rate (the last key equals the first in a looping clip).
    let per_loop = duration.map_or(1, |d| ((d * fps as f64).round() as usize).max(1));
    let loop_frames: Vec<Vec<PolyMesh>> = if duration.is_some() {
        (0..per_loop).map(|k| pose_at(k as f64 / fps as f64)).collect::<Result<_, _>>()?
    } else {
        vec![owned.iter().map(|m| (**m).clone()).collect()]
    };
    // A fixed ground and framing over the whole clip, so nothing bobs or zooms between frames.
    let (mut lo, mut hi) = (Vec3::new(f64::INFINITY, f64::INFINITY, f64::INFINITY), Vec3::new(f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY));
    for m in loop_frames.iter().flatten() {
        for &v in &m.verts {
            lo = lo.min(v);
            hi = hi.max(v);
        }
    }
    let mut base = opts.clone();
    if duration.is_some() && base.ground_z.is_none() && lo.z.is_finite() {
        base.ground_z = Some(lo.z);
    }
    let mut warned = false;
    let mut report = |w: &[String]| {
        if !warned {
            for line in w {
                eprintln!("WARN: {line}");
            }
            warned = true;
        }
    };

    if let Some(path) = png {
        let still: Vec<PolyMesh> = if duration.is_some() { pose_at(anim.time.unwrap_or(0.0))? } else { loop_frames[0].clone() };
        let meshes: Vec<&PolyMesh> = still.iter().collect();
        let (img, w) = render_view(&meshes, &base)?;
        report(&w);
        std::fs::write(path, png_bytes(&img)).map_err(|e| format!("write {}: {e}", path.display()))?;
    }

    if let Some(out) = &anim.out {
        let mut v = base.clone();
        if v.ortho_scale.is_none() && v.target.is_none() && lo.x.is_finite() {
            v.bounds = Some((lo, hi));
        }
        if FrameSink::is_video(out) {
            v.width += v.width % 2;
            v.height += v.height % 2;
        }
        let mut sink = FrameSink::open(out, v.width, v.height, fps)?;
        for i in 0..per_loop * anim.loops.clamp(1, 1000) {
            let meshes: Vec<&PolyMesh> = loop_frames[i % per_loop].iter().collect();
            let (img, w) = render_view(&meshes, &v)?;
            report(&w);
            sink.push(&img)?;
        }
        sink.finish()?;
    }

    let Some(out) = turntable else { return Ok(()) };
    let frames = frames.clamp(1, 3600);
    let all: Vec<&PolyMesh> = loop_frames.iter().flatten().collect();
    let mut tt = orbit_framing(&all, &base);
    if FrameSink::is_video(out) {
        // yuv420p needs even dimensions.
        tt.width += tt.width % 2;
        tt.height += tt.height % 2;
    }
    let mut sink = FrameSink::open(out, tt.width, tt.height, fps)?;
    for i in 0..frames {
        let mut v = tt.clone();
        let turn = 360.0 * i as f64 / frames as f64;
        v.yaw_deg = tt.yaw_deg + turn;
        // An explicit sun turns with the camera too (camera-left already follows the yaw).
        // Yaw turns the camera clockwise seen from above, so rotate the sun by -turn about Z.
        if let Some(d) = tt.sun_dir {
            let (s, c) = (-turn.to_radians()).sin_cos();
            v.sun_dir = Some(Vec3::new(d.x * c - d.y * s, d.x * s + d.y * c, d.z));
        }
        // A clip keeps looping under the orbit.
        let meshes: Vec<&PolyMesh> = loop_frames[i % loop_frames.len()].iter().collect();
        let (img, w) = render_view(&meshes, &v)?;
        report(&w);
        sink.push(&img)?;
    }
    sink.finish()
}

fn export_with_blend_bridge(scene: &Scene, out: &PathBuf) -> Result<(), String> {
    let ext = out
        .extension()
        .and_then(|s| s.to_str())
        .map(|s| s.to_lowercase())
        .unwrap_or_default();
    if ext == "blend" {
        let tmp_glb = out.with_extension("tmp_forma.glb");
        scene.export(&tmp_glb, None).map_err(|e| e.to_string())?;
        let blender = std::env::var("BLENDER_BIN")
            .unwrap_or_else(|_| "/Applications/Blender.app/Contents/MacOS/Blender".into());
        let py = format!(
            "import bpy; bpy.ops.wm.read_factory_settings(use_empty=True); \
             bpy.ops.import_scene.gltf(filepath={:?}); \
             bpy.ops.wm.save_as_mainfile(filepath={:?})",
            tmp_glb.to_string_lossy(),
            out.to_string_lossy()
        );
        let status = Command::new(&blender)
            .args(["--background", "--factory-startup", "--python-expr", &py])
            .output()
            .map_err(|e| format!("failed to invoke blender bridge ({blender}): {e}"))?;
        let _ = std::fs::remove_file(&tmp_glb);
        if !status.status.success() {
            return Err(format!(
                "blender .blend bridge failed: {}",
                String::from_utf8_lossy(&status.stderr)
            ));
        }
        Ok(())
    } else {
        scene.export(out, None).map(|_| ()).map_err(|e| e.to_string())
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() || args[0] == "-h" || args[0] == "--help" || args[0] == "help" {
        print_help();
        return;
    }

    match args[0].as_str() {
        "version" | "--version" | "-V" => {
            println!("forma {}", env!("CARGO_PKG_VERSION"));
            return;
        }
        "spec" => {
            let mut dialect = Dialect::Pipe;
            let mut gbnf = false;
            let mut topic: Option<String> = None;
            let mut i = 1;
            while i < args.len() {
                if (args[i] == "--dialect" || args[i] == "-d") && i + 1 < args.len() {
                    dialect = Dialect::parse_name(&args[i + 1]).unwrap_or_else(|e| {
                        eprintln!("ERR: {e}");
                        process::exit(2);
                    });
                    i += 2;
                } else if (args[i] == "--topic" || args[i] == "-t") && i + 1 < args.len() {
                    topic = Some(args[i + 1].clone());
                    i += 2;
                } else if args[i] == "--gbnf" {
                    gbnf = true;
                    i += 1;
                } else if !args[i].starts_with('-') && topic.is_none() {
                    topic = Some(args[i].clone());
                    i += 1;
                } else {
                    i += 1;
                }
            }
            if let Some(t) = topic {
                match spec_topic(&t) {
                    Ok(s) => println!("{s}"),
                    Err(e) => {
                        eprintln!("ERR: {e}");
                        process::exit(2);
                    }
                }
            } else if gbnf {
                println!("{SPEC_PIPE_GBNF}");
            } else {
                println!(
                    "{}",
                    match dialect {
                        Dialect::Pipe => SPEC_PIPE,
                        Dialect::Compact => SPEC_COMPACT,
                    }
                );
            }
            return;
        }
        "eval" | "render" | "draw" => {}
        other => {
            eprintln!("ERR: unknown subcommand '{other}'. Run `forma --help`.");
            process::exit(2);
        }
    }

    let is_render_cmd = args[0] == "render";
    let is_draw_cmd = args[0] == "draw";
    let mut dialect = Dialect::Pipe;
    let mut unit: Option<Unit> = None;
    let mut strict = true;
    let mut as_json = false;
    let mut export_scene = false;
    let mut out_path: Option<PathBuf> = None;
    let mut render_path: Option<PathBuf> = None;
    let mut draw_path: Option<PathBuf> = None;
    let mut render_size: Option<usize> = None;
    let mut render_view: String = "quad".into();
    let mut view: Option<forma_core::view::ViewOpts> = None;
    let mut parts: Option<Vec<String>> = None;
    let mut turntable: Option<PathBuf> = None;
    let mut frames: usize = 120;
    let mut fps: u32 = 30;
    let mut anim = AnimOpts { loops: 1, ..Default::default() };
    let mut clip_list = false;
    let mut in_file: Option<String> = None;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--dialect" | "-d" => {
                if i + 1 >= args.len() {
                    eprintln!("ERR: --dialect requires value (pipe|compact)");
                    process::exit(2);
                }
                dialect = Dialect::parse_name(&args[i + 1]).unwrap_or_else(|e| {
                    eprintln!("ERR: {e}");
                    process::exit(2);
                });
                i += 2;
            }
            "--unit" | "-u" => {
                if i + 1 >= args.len() {
                    eprintln!("ERR: --unit requires value (m|cm|mm|um|in|ft)");
                    process::exit(2);
                }
                unit = Some(Unit::parse(&args[i + 1]).unwrap_or_else(|e| {
                    eprintln!("ERR: {e}");
                    process::exit(2);
                }));
                i += 2;
            }
            "--out" | "-o" => {
                if i + 1 >= args.len() {
                    eprintln!("ERR: --out requires path");
                    process::exit(2);
                }
                if is_render_cmd {
                    render_path = Some(PathBuf::from(&args[i + 1]));
                } else if is_draw_cmd {
                    draw_path = Some(PathBuf::from(&args[i + 1]));
                } else {
                    out_path = Some(PathBuf::from(&args[i + 1]));
                }
                i += 2;
            }
            "--render" => {
                if i + 1 >= args.len() {
                    eprintln!("ERR: --render requires PNG path");
                    process::exit(2);
                }
                render_path = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--draw" => {
                if i + 1 >= args.len() {
                    eprintln!("ERR: --draw requires SVG path");
                    process::exit(2);
                }
                draw_path = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--size" => {
                if i + 1 >= args.len() {
                    eprintln!("ERR: --size requires pixel integer");
                    process::exit(2);
                }
                render_size = Some(args[i + 1].parse().unwrap_or_else(|_| {
                    eprintln!("ERR: invalid --size '{}': expected positive integer", args[i + 1]);
                    process::exit(2);
                }));
                i += 2;
            }
            "--view" => {
                if i + 1 >= args.len() {
                    eprintln!("ERR: --view requires value (quad|front|back|right|left|top|iso)");
                    process::exit(2);
                }
                render_view = args[i + 1].clone();
                i += 2;
            }
            "--parts" if i + 1 < args.len() => {
                parts = Some(args[i + 1].split(',').map(|p| p.trim().to_string()).filter(|p| !p.is_empty()).collect());
                i += 2;
            }
            "--turntable" if i + 1 < args.len() => {
                turntable = Some(PathBuf::from(&args[i + 1]));
                view.get_or_insert_with(Default::default);
                i += 2;
            }
            "--frames" if i + 1 < args.len() => {
                frames = parse_num(&args[i], &args[i + 1]) as usize;
                i += 2;
            }
            "--fps" if i + 1 < args.len() => {
                fps = parse_num(&args[i], &args[i + 1]).max(1.0) as u32;
                i += 2;
            }
            "--clip" if i + 1 < args.len() => {
                anim.clip = Some(args[i + 1].clone());
                view.get_or_insert_with(Default::default);
                i += 2;
            }
            "--time" if i + 1 < args.len() => {
                anim.time = Some(parse_num(&args[i], &args[i + 1]));
                view.get_or_insert_with(Default::default);
                i += 2;
            }
            "--anim" if i + 1 < args.len() => {
                anim.out = Some(PathBuf::from(&args[i + 1]));
                view.get_or_insert_with(Default::default);
                i += 2;
            }
            "--loops" if i + 1 < args.len() => {
                anim.loops = parse_num(&args[i], &args[i + 1]).max(1.0) as usize;
                i += 2;
            }
            "--in-place" => {
                anim.in_place = true;
                i += 1;
            }
            "--clip-list" => {
                clip_list = true;
                i += 1;
            }
            "--no-shadows" => {
                view.get_or_insert_with(Default::default).shadows = false;
                i += 1;
            }
            flag @ ("--camera" | "--yaw" | "--pitch" | "--fit" | "--ortho-scale" | "--fov" | "--target" | "--sun"
            | "--sun-color" | "--sun-strength" | "--sun-angle" | "--sky" | "--sky-strength" | "--ground"
            | "--ground-z" | "--ss" | "--exposure" | "--width" | "--height") => {
                if i + 1 >= args.len() {
                    eprintln!("ERR: {flag} requires a value");
                    process::exit(2);
                }
                let (v, val) = (view.get_or_insert_with(Default::default), args[i + 1].as_str());
                if let Err(e) = v.set_opt(flag.trim_start_matches("--"), val) {
                    eprintln!("ERR: --{e}");
                    process::exit(2);
                }
                i += 2;
            }
            "--strict" => {
                strict = true;
                i += 1;
            }
            "--no-strict" => {
                strict = false;
                i += 1;
            }
            "--json" => {
                as_json = true;
                i += 1;
            }
            "--scene" => {
                export_scene = true;
                i += 1;
            }
            arg if arg.starts_with('-') && arg != "-" => {
                let hint = if arg.contains(char::is_whitespace) { " (several flags joined into one argument? check your shell quoting)" } else { "" };
                eprintln!("ERR: unknown or malformed flag '{arg}'{hint}; see forma --help");
                process::exit(2);
            }
            arg => {
                if let Some(prev) = &in_file {
                    eprintln!("ERR: more than one input file ('{prev}' and '{arg}')");
                    process::exit(2);
                }
                in_file = Some(arg.to_string());
                i += 1;
            }
        }
    }

    let src = match in_file.as_deref() {
        None | Some("-") => {
            let mut buf = String::new();
            if let Err(e) = io::stdin().read_to_string(&mut buf) {
                eprintln!("ERR: stdin read failed: {e}");
                process::exit(1);
            }
            buf
        }
        Some(path) => match std::fs::read_to_string(path) {
            Ok(s) => s,
            Err(e) => {
                eprintln!("ERR: cannot read '{path}': {e}");
                process::exit(1);
            }
        },
    };

    let mut scene = Scene::new();
    scene.strict_manifold = strict;
    if let Some(u) = unit {
        scene.unit = u;
    }

    match eval_script(&mut scene, dialect, &src) {
        Ok(obs) => {
            if let Some(ref out) = out_path {
                if export_scene {
                    match scene.export_scene_glb_bytes(true) {
                        Ok(bytes) => {
                            if let Err(e) = std::fs::write(out, bytes) {
                                eprintln!("ERR: scene export failed: {e}");
                                process::exit(1);
                            }
                        }
                        Err(e) => {
                            eprintln!("ERR: scene export failed: {e}");
                            process::exit(1);
                        }
                    }
                } else if let Err(e) = export_with_blend_bridge(&scene, out) {
                    eprintln!("ERR: export failed: {e}");
                    process::exit(1);
                }
            }
            if let Some(mut v) = view.take() {
                if let Some(sz) = render_size {
                    v.width = sz as u32;
                    v.height = sz as u32;
                }
                if let Err(e) = render_views(&scene, parts.as_deref(), &v, render_path.as_ref(), turntable.as_ref(), frames, fps, &anim) {
                    eprintln!("ERR: render failed: {e}");
                    process::exit(1);
                }
            } else if let Some(ref png) = render_path {
                if let Err(e) = scene.render_preview_view(png, None, render_size.unwrap_or(512), &render_view) {
                    eprintln!("ERR: render failed: {e}");
                    process::exit(1);
                }
            }
            if let Some(ref svg) = draw_path {
                if let Err(e) = scene.export_blueprint_svg(svg, None) {
                    eprintln!("ERR: draw failed: {e}");
                    process::exit(1);
                }
            }
            if as_json {
                println!("{}", serde_json::to_string(&obs).unwrap());
            } else {
                println!("{}", obs.text);
            }
            if clip_list {
                print_clips(&scene);
            }
            if strict && !obs.ok {
                process::exit(3);
            }
        }
        Err(e) => {
            if as_json {
                println!("{}", serde_json::json!({ "ok": false, "error": e }));
            } else {
                eprintln!("ERR: {e}");
            }
            process::exit(1);
        }
    }
}
