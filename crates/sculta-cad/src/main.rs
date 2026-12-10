//! sculta-cad: CLI and opt-in stdio MCP binary for STEP AP203/AP214/AP242 import & inspection,
//! NURBS surfacing, CNC machinability DFM, ISO 286 fits, metric hardware tables,
//! parametric slider schemas, and spatial surface probing.

use sculta_cad::{
    audit_cnc_mesh, audit_cnc_scene, compute_iso_fit, diff_params, eval_with_params,
    export_scene_to_path, extract_params, import_step_bytes, inspect_step_bytes,
    list_metric_fasteners, load_cad_path, lookup_metric_fastener, mcp, probe_mesh_surface,
    probe_scene_surface, CadError, CncCheckStatus, CncMachine, CncMaterial, CncOptions,
    LoadedCadInput, ProbedSurfaceKind,
};
use serde_json::json;
use std::collections::BTreeMap;
use std::path::Path;
use std::process;

enum ExitCode {
    Ok = 0,
    RuntimeErr = 1,
    UsageErr = 2,
    DfmFail = 3,
}

struct CliErr {
    code: ExitCode,
    message: String,
}

impl CliErr {
    fn usage(msg: impl Into<String>) -> Self {
        Self {
            code: ExitCode::UsageErr,
            message: msg.into(),
        }
    }

    fn runtime(msg: impl Into<String>) -> Self {
        Self {
            code: ExitCode::RuntimeErr,
            message: msg.into(),
        }
    }
}

impl From<CadError> for CliErr {
    fn from(err: CadError) -> Self {
        let code = match &err {
            CadError::InvalidOption(_) | CadError::InvalidFit(_) => ExitCode::UsageErr,
            _ => ExitCode::RuntimeErr,
        };
        Self {
            code,
            message: err.to_string(),
        }
    }
}

fn print_help() {
    println!(
        "sculta-cad {} — pure-Rust STEP/NURBS import, CNC DFM, ISO 286 fits, parametric schemas & spatial probing\n\
         \n\
         USAGE:\n\
           sculta-cad inspect-step <file.step> [--json]\n\
           sculta-cad import-step <file.step> [--out <path.(glb|step|3mf|stl|obj|svg|png)>] [--view quad|iso|front|top] [--size <px>] [--json]\n\
           sculta-cad cnc-check <file.(sculta|step|glb|obj|stl)> [--machine 3axis|5axis|lathe] [--material alu6061|steel304|brass360|delrin] [--min-endmill-r <mm>] [--scale <f64>] [--json]\n\
           sculta-cad fit <nominal_mm> <hole_band> <shaft_band> [--json]\n\
           sculta-cad hardware [<M2..M12>] [--json]\n\
           sculta-cad params <script.sculta> [--set <name>=<val>]... [--no-bounds] [--out <path>] [--view <v>] [--size <px>] [--json]\n\
           sculta-cad probe <file.(sculta|step|glb|obj|stl)> --point <x,y,z> [--part <name>] [--json]\n\
           sculta-cad --mcp [--root DIR]...   (or SCULTA_MCP_ROOT=DIR[:DIR]) limit MCP file access to DIR\n\
           sculta-cad --version\n\
           sculta-cad --help",
        env!("CARGO_PKG_VERSION")
    );
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() || matches!(args[0].as_str(), "-h" | "--help" | "help") {
        print_help();
        return;
    }
    if matches!(args[0].as_str(), "-V" | "--version") {
        println!("sculta-cad {}", env!("CARGO_PKG_VERSION"));
        return;
    }
    if args[0] == "--mcp" {
        let roots = match sculta_core::fs_roots::parse_mcp_root_args(
            &args[1..],
            std::env::var(sculta_core::fs_roots::ROOT_ENV).ok(),
        ) {
            Ok(r) => r,
            Err(e) => {
                eprintln!("error: {e}");
                process::exit(ExitCode::UsageErr as i32);
            }
        };
        if let Err(e) = mcp::run_stdio_server_with_roots(&roots) {
            eprintln!("error: MCP stdio I/O failed: {e}");
            process::exit(ExitCode::RuntimeErr as i32);
        }
        return;
    }

    let result = match args[0].as_str() {
        "inspect-step" => cmd_inspect_step(&args[1..]),
        "import-step" => cmd_import_step(&args[1..]),
        "cnc-check" => cmd_cnc_check(&args[1..]),
        "fit" => cmd_fit(&args[1..]),
        "hardware" => cmd_hardware(&args[1..]),
        "params" => cmd_params(&args[1..]),
        "probe" => cmd_probe(&args[1..]),
        other => Err(CliErr::usage(format!(
            "unknown subcommand '{other}' (run `sculta-cad --help`)"
        ))),
    };

    match result {
        Ok(code) => process::exit(code as i32),
        Err(err) => {
            eprintln!("error: {}", err.message);
            process::exit(err.code as i32);
        }
    }
}

fn cmd_inspect_step(args: &[String]) -> std::result::Result<ExitCode, CliErr> {
    let mut input: Option<String> = None;
    let mut json_out = false;
    for a in args {
        if a == "--json" {
            json_out = true;
        } else if a.starts_with('-') {
            return Err(CliErr::usage(format!("unknown flag '{a}'")));
        } else if input.is_none() {
            input = Some(a.clone());
        } else {
            return Err(CliErr::usage(format!("unexpected argument '{a}'")));
        }
    }
    let path = input.ok_or_else(|| CliErr::usage("missing <file.step>"))?;
    let bytes = std::fs::read(&path).map_err(|e| CliErr::runtime(format!("read '{path}': {e}")))?;
    let summary = inspect_step_bytes(&bytes)?;
    if json_out {
        println!(
            "{}",
            serde_json::to_string_pretty(&summary).unwrap_or_else(|_| "{}".into())
        );
    } else {
        println!(
            "STEP {}  unit={}  entities={}  solids={}  assembly_links={}  colors={}",
            summary.schema,
            summary.unit,
            summary.entity_count,
            summary.solids.len(),
            summary.assembly.len(),
            summary.colors.len()
        );
        for s in &summary.solids {
            let surfs: Vec<String> = s
                .surfaces
                .iter()
                .map(|(k, v)| format!("{k}={v}"))
                .collect();
            let col = s
                .color
                .as_ref()
                .map(|c| {
                    format!(
                        " color=({:.2},{:.2},{:.2})",
                        c.rgb[0], c.rgb[1], c.rgb[2]
                    )
                })
                .unwrap_or_default();
            println!(
                "  - {} (faces={}{}): {}",
                s.name,
                s.face_count,
                col,
                surfs.join(", ")
            );
        }
    }
    Ok(ExitCode::Ok)
}

fn cmd_import_step(args: &[String]) -> std::result::Result<ExitCode, CliErr> {
    let mut input: Option<String> = None;
    let mut out: Option<String> = None;
    let mut view = "iso".to_string();
    let mut size: usize = 512;
    let mut json_out = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--json" => json_out = true,
            "--out" => {
                i += 1;
                out = Some(
                    args.get(i)
                        .ok_or_else(|| CliErr::usage("--out requires a path"))?
                        .clone(),
                );
            }
            "--view" => {
                i += 1;
                view = args
                    .get(i)
                    .ok_or_else(|| CliErr::usage("--view requires a value"))?
                    .clone();
            }
            "--size" => {
                i += 1;
                let s = args
                    .get(i)
                    .ok_or_else(|| CliErr::usage("--size requires a pixel integer"))?;
                size = s
                    .parse::<usize>()
                    .map_err(|_| CliErr::usage(format!("invalid --size '{s}'")))?;
            }
            a if a.starts_with('-') => return Err(CliErr::usage(format!("unknown flag '{a}'"))),
            a => {
                if input.is_none() {
                    input = Some(a.to_string());
                } else {
                    return Err(CliErr::usage(format!("unexpected argument '{a}'")));
                }
            }
        }
        i += 1;
    }

    let path = input.ok_or_else(|| CliErr::usage("missing <file.step>"))?;
    let bytes = std::fs::read(&path).map_err(|e| CliErr::runtime(format!("read '{path}': {e}")))?;
    let imported = import_step_bytes(&bytes)?;
    let part_names: Vec<String> = imported.scene.part_names();

    let exported = if let Some(ref out_path) = out {
        let written = export_scene_to_path(&imported.scene, Path::new(out_path), &view, size)?;
        Some((out_path.clone(), written))
    } else {
        None
    };

    if json_out {
        let payload = json!({
            "summary": imported.summary,
            "parts": part_names,
            "exported": exported.as_ref().map(|(p, b)| json!({ "out": p, "bytes": b }))
        });
        println!(
            "{}",
            serde_json::to_string_pretty(&payload).unwrap_or_else(|_| "{}".into())
        );
    } else {
        println!(
            "Imported {} part(s) from '{}' (unit={}): {}",
            part_names.len(),
            path,
            imported.summary.unit,
            part_names.join(", ")
        );
        if let Some((out_p, written)) = exported {
            println!("Wrote {out_p} ({written} bytes)");
        }
    }
    Ok(ExitCode::Ok)
}

fn cmd_cnc_check(args: &[String]) -> std::result::Result<ExitCode, CliErr> {
    let mut input: Option<String> = None;
    let mut opts = CncOptions::default();
    let mut json_out = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--json" => json_out = true,
            "--machine" => {
                i += 1;
                let s = args
                    .get(i)
                    .ok_or_else(|| CliErr::usage("--machine requires a value"))?;
                opts.machine = CncMachine::parse(s)?;
            }
            "--material" => {
                i += 1;
                let s = args
                    .get(i)
                    .ok_or_else(|| CliErr::usage("--material requires a value"))?;
                opts.material = CncMaterial::parse(s)?;
            }
            "--min-endmill-r" => {
                i += 1;
                let s = args
                    .get(i)
                    .ok_or_else(|| CliErr::usage("--min-endmill-r requires mm"))?;
                opts.min_endmill_radius_mm = s
                    .parse::<f64>()
                    .map_err(|_| CliErr::usage(format!("invalid --min-endmill-r '{s}'")))?;
            }
            "--scale" => {
                i += 1;
                let s = args
                    .get(i)
                    .ok_or_else(|| CliErr::usage("--scale requires a number"))?;
                opts.scale_to_mm = s
                    .parse::<f64>()
                    .map_err(|_| CliErr::usage(format!("invalid --scale '{s}'")))?;
            }
            a if a.starts_with('-') => return Err(CliErr::usage(format!("unknown flag '{a}'"))),
            a => {
                if input.is_none() {
                    input = Some(a.to_string());
                } else {
                    return Err(CliErr::usage(format!("unexpected argument '{a}'")));
                }
            }
        }
        i += 1;
    }

    let path = input.ok_or_else(|| CliErr::usage("missing <file>"))?;
    let loaded = load_cad_path(Path::new(&path))?;
    let reports = match loaded {
        LoadedCadInput::Mesh(mesh) => vec![audit_cnc_mesh("part", &mesh, opts)?],
        LoadedCadInput::Scene(scene) => audit_cnc_scene(&scene, opts)?,
    };
    let all_machinable = reports.iter().all(|r| r.overall != CncCheckStatus::Fail);

    if json_out {
        println!(
            "{}",
            serde_json::to_string_pretty(&json!({
                "machinable": all_machinable,
                "parts": reports
            }))
            .unwrap_or_else(|_| "{}".into())
        );
    } else {
        for report in &reports {
            println!(
                "CNC DFM [{} | {} / {:?}]  overall={:?}  setups={}  size=[{:.1} x {:.1} x {:.1} mm]",
                report.part_name,
                report.machine.label(),
                report.material,
                report.overall,
                report.estimated_setups,
                report.size_mm[0],
                report.size_mm[1],
                report.size_mm[2]
            );
            for c in &report.checks {
                let badge = match c.status {
                    CncCheckStatus::Pass => "PASS",
                    CncCheckStatus::Warn => "WARN",
                    CncCheckStatus::Fail => "FAIL",
                };
                println!("  [{badge}] {}: {}", c.id, c.summary);
                if let Some(h) = &c.hint {
                    println!("         hint: {h}");
                }
            }
        }
    }

    Ok(if all_machinable {
        ExitCode::Ok
    } else {
        ExitCode::DfmFail
    })
}

fn cmd_fit(args: &[String]) -> std::result::Result<ExitCode, CliErr> {
    let mut pos = Vec::new();
    let mut json_out = false;
    for a in args {
        if a == "--json" {
            json_out = true;
        } else if a.starts_with('-') {
            return Err(CliErr::usage(format!("unknown flag '{a}'")));
        } else {
            pos.push(a.as_str());
        }
    }
    if pos.len() != 3 {
        return Err(CliErr::usage(
            "usage: sculta-cad fit <nominal_mm> <hole_band> <shaft_band> [--json]",
        ));
    }
    let nominal = pos[0]
        .parse::<f64>()
        .map_err(|_| CliErr::usage(format!("invalid nominal diameter '{}'", pos[0])))?;
    let fit = compute_iso_fit(nominal, pos[1], pos[2])?;
    if json_out {
        println!(
            "{}",
            serde_json::to_string_pretty(&fit).unwrap_or_else(|_| "{}".into())
        );
    } else {
        println!(
            "ISO 286 {} ({:.3} mm): {:?}",
            fit.fit_designation, fit.nominal_mm, fit.fit_class
        );
        println!(
            "  Hole  {}: {:+.1} .. {:+.1} um ({:.4} .. {:.4} mm)",
            fit.hole.symbol,
            fit.hole.lower_um,
            fit.hole.upper_um,
            fit.hole.min_mm,
            fit.hole.max_mm
        );
        println!(
            "  Shaft {}: {:+.1} .. {:+.1} um ({:.4} .. {:.4} mm)",
            fit.shaft.symbol,
            fit.shaft.lower_um,
            fit.shaft.upper_um,
            fit.shaft.min_mm,
            fit.shaft.max_mm
        );
        println!(
            "  Clearance: min {:+.1} um .. max {:+.1} um",
            fit.min_clearance_um, fit.max_clearance_um
        );
    }
    Ok(ExitCode::Ok)
}

fn cmd_hardware(args: &[String]) -> std::result::Result<ExitCode, CliErr> {
    let mut size: Option<String> = None;
    let mut json_out = false;
    for a in args {
        if a == "--json" {
            json_out = true;
        } else if a.starts_with('-') {
            return Err(CliErr::usage(format!("unknown flag '{a}'")));
        } else if size.is_none() {
            size = Some(a.clone());
        } else {
            return Err(CliErr::usage(format!("unexpected argument '{a}'")));
        }
    }
    if let Some(sz) = size {
        let spec = lookup_metric_fastener(&sz)?;
        if json_out {
            println!(
                "{}",
                serde_json::to_string_pretty(spec).unwrap_or_else(|_| "{}".into())
            );
        } else {
            println!(
                "{} (pitch {:.2} mm): tap={:.2} mm, clearance(close/norm/loose)={:.1}/{:.1}/{:.1} mm, SHCS cbore=O{:.1}x{:.1} mm, hex nut AF={:.1}x{:.1} mm",
                spec.size,
                spec.pitch_mm,
                spec.tap_drill_mm,
                spec.clearance_close_mm,
                spec.clearance_normal_mm,
                spec.clearance_loose_mm,
                spec.shcs_counterbore_dia_mm,
                spec.shcs_counterbore_depth_mm,
                spec.hex_nut_across_flats_mm,
                spec.hex_nut_thickness_mm
            );
        }
    } else {
        let all = list_metric_fasteners();
        if json_out {
            println!(
                "{}",
                serde_json::to_string_pretty(all).unwrap_or_else(|_| "[]".into())
            );
        } else {
            for spec in all {
                println!(
                    "{:<4} tap={:>4.2}  clear={:.1}/{:.1}/{:.1}  cbore=O{:.1}x{:.1}  nut_AF={:.1}",
                    spec.size,
                    spec.tap_drill_mm,
                    spec.clearance_close_mm,
                    spec.clearance_normal_mm,
                    spec.clearance_loose_mm,
                    spec.shcs_counterbore_dia_mm,
                    spec.shcs_counterbore_depth_mm,
                    spec.hex_nut_across_flats_mm
                );
            }
        }
    }
    Ok(ExitCode::Ok)
}

fn cmd_params(args: &[String]) -> std::result::Result<ExitCode, CliErr> {
    let mut input: Option<String> = None;
    let mut overrides = BTreeMap::new();
    let mut enforce_bounds = true;
    let mut out: Option<String> = None;
    let mut view = "iso".to_string();
    let mut size: usize = 512;
    let mut json_out = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--json" => json_out = true,
            "--no-bounds" => enforce_bounds = false,
            "--set" => {
                i += 1;
                let kv = args
                    .get(i)
                    .ok_or_else(|| CliErr::usage("--set requires <name>=<value>"))?;
                let (k, v) = kv
                    .split_once('=')
                    .ok_or_else(|| CliErr::usage(format!("invalid --set '{kv}' (use name=val)")))?;
                let val = v
                    .parse::<f64>()
                    .map_err(|_| CliErr::usage(format!("invalid number '{v}' for '{k}'")))?;
                overrides.insert(k.trim().to_string(), val);
            }
            "--out" => {
                i += 1;
                out = Some(
                    args.get(i)
                        .ok_or_else(|| CliErr::usage("--out requires a path"))?
                        .clone(),
                );
            }
            "--view" => {
                i += 1;
                view = args
                    .get(i)
                    .ok_or_else(|| CliErr::usage("--view requires a value"))?
                    .clone();
            }
            "--size" => {
                i += 1;
                let s = args
                    .get(i)
                    .ok_or_else(|| CliErr::usage("--size requires a pixel integer"))?;
                size = s
                    .parse::<usize>()
                    .map_err(|_| CliErr::usage(format!("invalid --size '{s}'")))?;
            }
            a if a.starts_with('-') => return Err(CliErr::usage(format!("unknown flag '{a}'"))),
            a => {
                if input.is_none() {
                    input = Some(a.to_string());
                } else {
                    return Err(CliErr::usage(format!("unexpected argument '{a}'")));
                }
            }
        }
        i += 1;
    }

    let path = input.ok_or_else(|| CliErr::usage("missing <script.sculta>"))?;
    let script =
        std::fs::read_to_string(&path).map_err(|e| CliErr::runtime(format!("read '{path}': {e}")))?;
    let baseline = extract_params(&script);
    let deltas = diff_params(&baseline, &overrides);

    if overrides.is_empty() && out.is_none() {
        if json_out {
            println!(
                "{}",
                serde_json::to_string_pretty(&baseline).unwrap_or_else(|_| "{}".into())
            );
        } else {
            for p in &baseline.params {
                println!(
                    "  {:<16} = {:<8} [{:?}..{:?}] {}",
                    p.name,
                    p.value,
                    p.min.unwrap_or(0.0),
                    p.max.unwrap_or(0.0),
                    p.unit.as_deref().unwrap_or("")
                );
            }
        }
        return Ok(ExitCode::Ok);
    }

    let eval_res = eval_with_params(&script, &overrides, enforce_bounds, false)?;
    let exported = if let Some(ref out_p) = out {
        let written = export_scene_to_path(&eval_res.scene, Path::new(out_p), &view, size)?;
        Some((out_p.clone(), written))
    } else {
        None
    };

    if json_out {
        let payload = json!({
            "schema": eval_res.schema,
            "deltas": deltas,
            "parts": eval_res.scene.part_names(),
            "exported": exported.as_ref().map(|(p, b)| json!({ "out": p, "bytes": b }))
        });
        println!(
            "{}",
            serde_json::to_string_pretty(&payload).unwrap_or_else(|_| "{}".into())
        );
    } else {
        println!(
            "Evaluated {} part(s) with {} override(s)",
            eval_res.scene.part_names().len(),
            deltas.len()
        );
        for d in &deltas {
            println!("  {} : {} -> {} ({:+.3})", d.name, d.baseline, d.current, d.delta);
        }
        if let Some((out_p, written)) = exported {
            println!("Wrote {out_p} ({written} bytes)");
        }
    }
    Ok(ExitCode::Ok)
}

fn cmd_probe(args: &[String]) -> std::result::Result<ExitCode, CliErr> {
    let mut input: Option<String> = None;
    let mut point: Option<[f64; 3]> = None;
    let mut part: Option<String> = None;
    let mut json_out = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--json" => json_out = true,
            "--part" => {
                i += 1;
                part = Some(
                    args.get(i)
                        .ok_or_else(|| CliErr::usage("--part requires a part name"))?
                        .clone(),
                );
            }
            "--point" => {
                i += 1;
                let s = args
                    .get(i)
                    .ok_or_else(|| CliErr::usage("--point requires x,y,z"))?;
                let coords: Vec<f64> = s
                    .split(',')
                    .map(|c| c.trim().parse::<f64>())
                    .collect::<std::result::Result<Vec<_>, _>>()
                    .map_err(|_| CliErr::usage(format!("invalid --point '{s}' (use x,y,z)")))?;
                if coords.len() != 3 {
                    return Err(CliErr::usage("--point requires 3 comma-separated floats"));
                }
                point = Some([coords[0], coords[1], coords[2]]);
            }
            a if a.starts_with('-') => return Err(CliErr::usage(format!("unknown flag '{a}'"))),
            a => {
                if input.is_none() {
                    input = Some(a.to_string());
                } else {
                    return Err(CliErr::usage(format!("unexpected argument '{a}'")));
                }
            }
        }
        i += 1;
    }
    let path = input.ok_or_else(|| CliErr::usage("missing <file>"))?;
    let pt = point.ok_or_else(|| CliErr::usage("missing --point <x,y,z>"))?;
    let loaded = load_cad_path(Path::new(&path))?;
    let hit = match loaded {
        LoadedCadInput::Scene(scene) => probe_scene_surface(&scene, pt, part.as_deref())?,
        LoadedCadInput::Mesh(mesh) => {
            probe_mesh_surface(part.as_deref().unwrap_or("part"), &mesh, pt)?
        }
    };
    if json_out {
        println!(
            "{}",
            serde_json::to_string_pretty(&hit).unwrap_or_else(|_| "{}".into())
        );
    } else {
        let surf_desc = match &hit.surface {
            ProbedSurfaceKind::Plane { normal } => {
                format!("Plane n=({:.2},{:.2},{:.2})", normal[0], normal[1], normal[2])
            }
            ProbedSurfaceKind::Cylinder {
                diameter,
                concave_bore,
                ..
            } => format!(
                "Cylinder {} O{:.3}",
                if *concave_bore { "bore" } else { "boss" },
                diameter
            ),
            ProbedSurfaceKind::Cone { half_angle_deg, .. } => {
                format!("Cone half_angle={half_angle_deg:.2} deg")
            }
            ProbedSurfaceKind::Sphere { diameter, .. } => format!("Sphere O{diameter:.3}"),
            ProbedSurfaceKind::Torus {
                major_diameter,
                minor_diameter,
                ..
            } => format!("Torus O{major_diameter:.3}/O{minor_diameter:.3}"),
            ProbedSurfaceKind::Freeform { .. } => "Freeform".to_string(),
        };
        println!(
            "part={} face={} dist={:.4} pt=({:.3},{:.3},{:.3}) surface={}",
            hit.part,
            hit.face_index,
            hit.distance,
            hit.closest_point[0],
            hit.closest_point[1],
            hit.closest_point[2],
            surf_desc
        );
    }
    Ok(ExitCode::Ok)
}
