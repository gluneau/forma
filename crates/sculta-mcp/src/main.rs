//! sculta-mcp: Compact stdio JSON-RPC 2.0 MCP server (~1,000 o200k tokens across 4 tools).
//!
//! Tools:
//!   1. `eval`    — Execute transactional Sculta-Pipe code; returns compact state & spatial diff
//!   2. `inspect` — Return scene invariants/tags or a domain topic spec without mutating state
//!   3. `tx`      — Copy-on-write snapshot control (`checkpoint`, `rollback`, `undo`, `reset`)
//!   4. `export`  — Export `.glb`, `.step`, `.3mf`, `.stl`, `.obj`, `.svg`, `.blend` (via Blender bridge), or 4-view `.png`

use sculta_core::invariants::DisplayVolume;
use sculta_core::{Scene, SceneError};
use sculta_lang::{eval_script, spec_topic, Dialect, SPEC_PIPE};
use serde_json::{json, Value};
use std::fs::OpenOptions;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::time::Instant;

/// Opt-in file-access roots (`--root DIR`, repeatable, or `SCULTA_MCP_ROOT=DIR[:DIR]`).
/// Empty = unrestricted (previous behaviour).
static ROOTS: OnceLock<Vec<PathBuf>> = OnceLock::new();

use sculta_core::fs_roots::parse_roots_from;

fn check_inside_roots(roots: &[PathBuf], p: &str, what: &str) -> Result<(), String> {
    sculta_core::fs_roots::check_inside_roots(roots, p, what).map_err(|e| format!("ERR: {e}"))
}

fn check_out_paths(paths: &[String]) -> Result<(), String> {
    let roots = ROOTS.get().map(Vec::as_slice).unwrap_or(&[]);
    for p in paths {
        check_inside_roots(roots, p, "output path")?;
    }
    Ok(())
}

struct ToolCallResult {
    is_error: bool,
    text: String,
    png_blocks: Vec<Vec<u8>>,
}

impl ToolCallResult {
    fn ok_with_pngs(text: impl Into<String>, png_blocks: Vec<Vec<u8>>) -> Self {
        Self {
            is_error: false,
            text: text.into(),
            png_blocks,
        }
    }

    fn err(text: impl Into<String>) -> Self {
        Self {
            is_error: true,
            text: text.into(),
            png_blocks: Vec::new(),
        }
    }
}

fn base64_encode(input: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    for chunk in input.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = chunk.get(1).copied().unwrap_or(0) as u32;
        let b2 = chunk.get(2).copied().unwrap_or(0) as u32;
        let triple = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[((triple >> 18) & 0x3f) as usize] as char);
        out.push(TABLE[((triple >> 12) & 0x3f) as usize] as char);
        out.push(if chunk.len() > 1 {
            TABLE[((triple >> 6) & 0x3f) as usize] as char
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            TABLE[(triple & 0x3f) as usize] as char
        } else {
            '='
        });
    }
    out
}

fn tools_schema() -> Value {
    json!([
        {
            "name": "eval",
            "description": format!("Run Sculta-Pipe (strict=true default auto-rolls back; auto-lints; out[] exports + inline PNG).\n{SPEC_PIPE}"),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "code": { "type": "string" },
                    "strict": { "type": "boolean" },
                    "out": { "type": "array", "items": { "type": "string" }, "description": "Export/render paths (.png returns inline)." },
                    "part": { "type": "string" },
                    "scene": { "type": "boolean", "description": "All parts." },
                    "size": { "type": "integer" },
                    "view": { "type": "string", "enum": ["quad", "front", "back", "right", "left", "top", "iso"] }
                },
                "required": ["code"]
            }
        },
        {
            "name": "inspect",
            "description": "Scene invariants, single-part features, full lint/contacts, or topic spec.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "topic": {
                        "type": "string",
                        "enum": ["deform", "curves", "uv", "normals", "remesh", "scene", "render"],
                        "description": "Spec topic."
                    },
                    "part": { "type": "string" },
                    "lint": { "type": "boolean" }
                }
            }
        },
        {
            "name": "tx",
            "description": "CoW snapshot (eval strict=true already auto-rolls back errors).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "action": { "type": "string", "enum": ["checkpoint", "rollback", "undo", "reset"] },
                    "tag": { "type": "string" }
                },
                "required": ["action"]
            }
        },
        {
            "name": "export",
            "description": "Export .glb/.step/.3mf/.stl/.obj/.svg/.blend/.png (PNGs return inline).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "path": { "type": "string" },
                    "paths": { "type": "array", "items": { "type": "string" } },
                    "part": { "type": "string" },
                    "scene": { "type": "boolean", "description": "All parts." },
                    "size": { "type": "integer", "description": "PNG px." },
                    "view": { "type": "string", "description": "quad|front|back|right|left|top|iso, or a camera: \"yaw=45 pitch=55\"" }
                }
            }
        }
    ])
}

fn collect_eval_out_paths(args: &Value) -> Result<Vec<String>, String> {
    let Some(val) = args.get("out") else {
        return Ok(Vec::new());
    };
    if val.is_null() {
        return Ok(Vec::new());
    }
    let mut out = Vec::new();
    if let Some(s) = val.as_str() {
        let trimmed = s.trim();
        if trimmed.is_empty() {
            return Err("ERR: 'out' path must be non-empty".to_string());
        }
        out.push(trimmed.to_string());
        return Ok(out);
    }
    let Some(arr) = val.as_array() else {
        return Err("ERR: 'out' must be a path string or array of path strings".to_string());
    };
    for item in arr {
        let s = item
            .as_str()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| "ERR: every entry in 'out' must be a non-empty string".to_string())?;
        if !out.iter().any(|existing| existing == s) {
            out.push(s.to_string());
        }
    }
    Ok(out)
}

fn collect_export_paths(args: &Value) -> Result<Vec<String>, String> {
    let mut out: Vec<String> = Vec::new();
    if let Some(p) = args.get("path") {
        let s = p
            .as_str()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| "ERR: 'path' must be a non-empty string".to_string())?;
        out.push(s.to_string());
    }
    if let Some(arr) = args.get("paths") {
        let items = arr
            .as_array()
            .ok_or_else(|| "ERR: 'paths' must be an array of non-empty strings".to_string())?;
        for item in items {
            let s = item
                .as_str()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| "ERR: every entry in 'paths' must be a non-empty string".to_string())?;
            if !out.iter().any(|existing| existing == s) {
                out.push(s.to_string());
            }
        }
    }
    if out.is_empty() {
        return Err("ERR: missing 'path' or non-empty 'paths'".to_string());
    }
    Ok(out)
}

fn png_dimensions(bytes: &[u8]) -> Option<(u32, u32)> {
    if bytes.len() >= 24 && &bytes[0..8] == b"\x89PNG\r\n\x1a\n" && &bytes[12..16] == b"IHDR" {
        let w = u32::from_be_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]);
        let h = u32::from_be_bytes([bytes[20], bytes[21], bytes[22], bytes[23]]);
        return Some((w, h));
    }
    None
}

fn export_single_path(
    scene: &mut Scene,
    p: &str,
    part: Option<&str>,
    is_scene: bool,
    size: usize,
    view: &str,
) -> Result<(String, Option<Vec<u8>>), String> {
    let path = PathBuf::from(p);
    if let Some(parent) = path.parent().filter(|dir| !dir.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent).map_err(|e| format!("ERR: {e}"))?;
    }
    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .map(|s| s.to_lowercase())
        .unwrap_or_default();

    let camera = view.contains('=') || view.starts_with("ortho") || view.starts_with("persp");
    if ext == "png" && camera {
        let t0 = Instant::now();
        let (bytes, warn) = render_camera(scene, part, is_scene, view, Some(size as u32), &path).map_err(|e| format!("ERR: {e}"))?;
        scene.mark_rendered();
        let msg = format!("OK rendered camera view '{p}' [{:.0}ms]{warn}", t0.elapsed().as_secs_f64() * 1000.0);
        return Ok((msg, Some(bytes)));
    }
    if is_scene {
        if ext == "png" {
            let t0 = Instant::now();
            let bytes = scene
                .render_preview_scene_view_bytes(size, view)
                .and_then(|bytes| {
                    std::fs::write(&path, &bytes)
                        .map(|()| bytes)
                        .map_err(|e| SceneError::OpFailed(e.to_string()))
                })
                .map_err(|e| format!("ERR: {e}"))?;
            scene.mark_rendered();
            let (w, h) = png_dimensions(&bytes).unwrap_or((size as u32, size as u32));
            let msg = format!(
                "OK rendered {w}x{h} scene {view} preview '{p}' (parts={}) [{:.2}ms]",
                scene.part_names().len(),
                t0.elapsed().as_secs_f64() * 1000.0
            );
            Ok((msg, Some(bytes)))
        } else if ext == "svg" {
            let t0 = Instant::now();
            scene
                .export_blueprint_svg_scene(&path)
                .map_err(|e| format!("ERR: {e}"))?;
            scene.mark_exported();
            let msg = format!(
                "OK drew scene engineering blueprint '{p}' (parts={}) [{:.2}ms]",
                scene.part_names().len(),
                t0.elapsed().as_secs_f64() * 1000.0
            );
            Ok((msg, None))
        } else {
            let byte_len = scene
                .export_scene_path(&path)
                .map_err(|e| format!("ERR: {e}"))?;
            scene.mark_exported();
            let msg = format!(
                "OK exported multi-node scene '{p}' ({byte_len} bytes, parts={})",
                scene.part_names().len()
            );
            Ok((msg, None))
        }
    } else if ext == "png" {
        let t0 = Instant::now();
        let bytes = scene
            .render_preview_view_bytes(part, size, view)
            .and_then(|bytes| {
                std::fs::write(&path, &bytes)
                    .map(|()| bytes)
                    .map_err(|e| SceneError::OpFailed(e.to_string()))
            })
            .map_err(|e| format!("ERR: {e}"))?;
        scene.mark_rendered();
        let (w, h) = png_dimensions(&bytes).unwrap_or((size as u32, size as u32));
        let msg = format!(
            "OK rendered {w}x{h} {view} preview '{p}' [{:.2}ms]",
            t0.elapsed().as_secs_f64() * 1000.0
        );
        Ok((msg, Some(bytes)))
    } else if ext == "svg" {
        let t0 = Instant::now();
        scene
            .export_blueprint_svg(&path, part)
            .map_err(|e| format!("ERR: {e}"))?;
        scene.mark_exported();
        let msg = format!(
            "OK drew engineering blueprint '{p}' [{:.2}ms]",
            t0.elapsed().as_secs_f64() * 1000.0
        );
        Ok((msg, None))
    } else {
        let inv = scene.export(&path, part).map_err(|e| format!("ERR: {e}"))?;
        scene.mark_exported();
        let msg = format!(
            "OK exported '{p}' V={} F={} WT={} NM={} vol={}",
            inv.verts,
            inv.faces,
            if inv.watertight { "ok" } else { "BAD" },
            inv.non_manifold_edges,
            DisplayVolume(inv.volume)
        );
        Ok((msg, None))
    }
}

fn multi_part_single_export_note(scene: &Scene, part: Option<&str>, is_scene: bool) -> Option<String> {
    if is_scene || part.is_some() {
        return None;
    }
    let count = scene.part_names().len();
    if count <= 1 {
        return None;
    }
    let last = scene.last_part_name().unwrap_or("last");
    Some(format!(
        "NOTE: exported last part '{last}' only (parts={count}); pass scene=true for all parts"
    ))
}

fn consumed_helper_export_note(scene: &Scene, is_scene: bool) -> Option<String> {
    if !is_scene {
        return None;
    }
    let helpers = scene.consumed_helper_names();
    if helpers.is_empty() {
        return None;
    }
    Some(format!(
        "note: scene includes {} consumed helper(s) [{}]; prefix with '_' or del() to omit",
        helpers.len(),
        helpers.join(", ")
    ))
}

struct ToolOk {
    text: String,
    png_blocks: Vec<Vec<u8>>,
}

impl ToolOk {
    fn text(text: impl Into<String>) -> Self {
        Self {
            text: text.into(),
            png_blocks: Vec::new(),
        }
    }

    fn with_pngs(text: impl Into<String>, png_blocks: Vec<Vec<u8>>) -> Self {
        Self {
            text: text.into(),
            png_blocks,
        }
    }
}

fn handle_tool_call(scene: &mut Scene, name: &str, args: &Value) -> ToolCallResult {
    match handle_tool_call_result(scene, name, args) {
        Ok(ok) => ToolCallResult::ok_with_pngs(ok.text, ok.png_blocks),
        Err(msg) => ToolCallResult::err(msg),
    }
}

fn handle_tool_call_result(scene: &mut Scene, name: &str, args: &Value) -> Result<ToolOk, String> {
    match name {
        "eval" => {
            let code = args
                .get("code")
                .and_then(|v| v.as_str())
                .ok_or_else(|| "ERR: missing 'code' string".to_string())?;
            let out_paths = collect_eval_out_paths(args)?;
            check_out_paths(&out_paths)?;
            scene.strict_manifold = args.get("strict").and_then(|v| v.as_bool()).unwrap_or(true);
            let obs = eval_script(scene, Dialect::Pipe, code).map_err(|e| format!("ERR: {e}"))?;
            let mut lines = vec![obs.text];
            if let Some(crit) = scene.lint(sculta_core::LintOptions::default()).critique_text() {
                lines.push(crit);
            }
            if out_paths.is_empty() {
                return Ok(ToolOk::text(lines.join("\n")));
            }
            let part = args
                .get("part")
                .and_then(|v| v.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty());
            let is_scene = args.get("scene").and_then(|v| v.as_bool()).unwrap_or(false);
            let size = args.get("size").and_then(|v| v.as_u64()).unwrap_or(512) as usize;
            let view = args
                .get("view")
                .and_then(|v| v.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or("quad");
            let mut pngs = Vec::new();
            for p in &out_paths {
                match export_single_path(scene, p, part, is_scene, size, view) {
                    Ok((msg, maybe_png)) => {
                        lines.push(msg);
                        if let Some(bytes) = maybe_png {
                            pngs.push(bytes);
                        }
                    }
                    Err(e) => {
                        let detail = e.strip_prefix("ERR: ").unwrap_or(&e);
                        lines.push(format!(
                            "ERR: export '{p}' failed after eval succeeded (scene at r{}): {detail}",
                            scene.revision()
                        ));
                        return Err(lines.join("\n"));
                    }
                }
            }
            if let Some(note) = multi_part_single_export_note(scene, part, is_scene) {
                lines.push(note);
            }
            if let Some(note) = consumed_helper_export_note(scene, is_scene) {
                lines.push(note);
            }
            Ok(ToolOk::with_pngs(lines.join("\n"), pngs))
        }
        "inspect" => {
            if let Some(topic) = args
                .get("topic")
                .and_then(|v| v.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                spec_topic(topic)
                    .map(ToolOk::text)
                    .map_err(|e| format!("ERR: {e}"))
            } else if args.get("lint").and_then(|v| v.as_bool()).unwrap_or(false) {
                let rep = scene.lint(sculta_core::LintOptions::default());
                Ok(ToolOk::text(rep.full_text()))
            } else if let Some(part) = args
                .get("part")
                .and_then(|v| v.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                let mut text = scene.observe_part(part).map_err(|e| format!("ERR: {e}"))?;
                if let Ok((name, feats)) = scene.features(Some(part)) {
                    text.push('\n');
                    text.push_str(&feats.summary(name, scene.unit));
                }
                Ok(ToolOk::text(text))
            } else {
                let mut text = scene.observe(0.0, None).text;
                if !text.contains("\nsync: ") {
                    if let Some(sync) = scene.sync_status(false) {
                        text.push('\n');
                        text.push_str(&sync);
                    }
                }
                Ok(ToolOk::text(text))
            }
        }
        "tx" => {
            let action = args.get("action").and_then(|v| v.as_str()).unwrap_or("");
            let tag_opt = args
                .get("tag")
                .and_then(|v| v.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty());
            let msg = match action {
                "checkpoint" => {
                    let tag = tag_opt.unwrap_or("default");
                    scene.checkpoint(tag);
                    format!(
                        "OK checkpoint '{tag}' saved (parts={}, rev=r{})",
                        scene.part_names().len(),
                        scene.revision()
                    )
                }
                "rollback" => {
                    let rolled = match tag_opt {
                        Some(tag) => scene.rollback(tag).map(|()| tag.to_string()),
                        None => scene.rollback_latest(),
                    };
                    rolled
                        .map(|tag| format!("OK rolled back to '{tag}'\n{}", scene.observe(0.0, None).text))
                        .map_err(|e| format!("ERR: {e}"))?
                }
                "undo" => scene
                    .undo()
                    .map(|_| format!("OK undo\n{}", scene.observe(0.0, None).text))
                    .map_err(|e| format!("ERR: {e}"))?,
                "reset" => {
                    // A fresh scene keeps the --root limit on load()/import().
                    let roots = scene.fs_import_roots().to_vec();
                    let allow = scene.allow_fs_import;
                    *scene = Scene::new();
                    scene.set_fs_import_roots(roots);
                    scene.allow_fs_import = allow;
                    "OK scene reset".into()
                }
                _ => {
                    return Err(format!(
                        "ERR: unknown tx action '{action}' (valid: checkpoint, rollback, undo, reset)"
                    ))
                }
            };
            Ok(ToolOk::text(msg))
        }
        "export" => {
            let paths = collect_export_paths(args)?;
            check_out_paths(&paths)?;
            let part = args
                .get("part")
                .and_then(|v| v.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty());
            let is_scene = args.get("scene").and_then(|v| v.as_bool()).unwrap_or(false);
            let size = args.get("size").and_then(|v| v.as_u64()).unwrap_or(512) as usize;
            let view = args
                .get("view")
                .and_then(|v| v.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or("quad");

            let mut messages = Vec::with_capacity(paths.len() + 2);
            let mut pngs = Vec::new();
            for p in &paths {
                let (msg, maybe_png) = export_single_path(scene, p, part, is_scene, size, view)?;
                messages.push(msg);
                if let Some(bytes) = maybe_png {
                    pngs.push(bytes);
                }
            }
            if let Some(note) = multi_part_single_export_note(scene, part, is_scene) {
                messages.push(note);
            }
            if let Some(note) = consumed_helper_export_note(scene, is_scene) {
                messages.push(note);
            }
            Ok(ToolOk::with_pngs(messages.join("\n"), pngs))
        }
        other => Err(format!(
            "ERR: unknown tool '{other}' (valid: eval, inspect, tx, export)"
        )),
    }
}

/// One-camera render for `export(path="x.png", view="key=value ...")`: the CLI's camera flags
/// without dashes, plus `clip=NAME`, `t=SECONDS` and `in_place=true` for rigged parts.
fn render_camera(scene: &Scene, part: Option<&str>, all_parts: bool, view: &str, size: Option<u32>, path: &std::path::Path) -> Result<(Vec<u8>, String), String> {
    use sculta_core::view::{png_bytes, render_view, ViewOpts};
    let mut opts = ViewOpts::default();
    if let Some(s) = size {
        opts.set_opt("size", &s.to_string())?;
    }
    let (mut clip, mut t, mut in_place) = (None, None, false);
    for tok in view.split_whitespace() {
        let (k, v) = tok.split_once('=').unwrap_or((tok, ""));
        match (k.trim_start_matches("--"), v) {
            ("ortho" | "persp", "") => opts.set_opt("camera", k)?,
            ("clip", v) => clip = Some(v.to_string()),
            ("t" | "time", v) => t = Some(v.parse::<f64>().map_err(|_| format!("t expects seconds, got '{v}'"))?),
            ("in_place" | "in-place", v) => in_place = v.is_empty() || v == "true" || v == "1",
            (k, v) => opts.set_opt(k, v)?,
        }
    }
    let names: Vec<Option<String>> = if all_parts {
        scene.part_names().into_iter().map(Some).collect()
    } else {
        vec![part.map(str::to_string)]
    };
    let posing = clip.is_some() || t.is_some();
    let mut meshes = Vec::with_capacity(names.len());
    let mut any_rig = false;
    for name in &names {
        let mesh = scene.merged_mesh(name.as_deref()).map_err(|e| e.to_string())?;
        any_rig |= mesh.skin.is_some();
        let mesh = match &mesh.skin {
            Some(skin) if posing => {
                let ci = match &clip {
                    Some(n) => Some(skin.rig.clip_index(n).ok_or_else(|| format!("no clip matching '{n}'"))?),
                    None => (!skin.rig.clips.is_empty()).then_some(0),
                };
                sculta_core::skin::posed(&mesh, ci, t.unwrap_or(0.0), in_place)?
            }
            _ => mesh,
        };
        meshes.push(mesh);
    }
    if posing && !any_rig {
        return Err("clip/t given but no part has a rig".into());
    }
    let refs: Vec<&sculta_core::PolyMesh> = meshes.iter().collect();
    let (img, warns) = render_view(&refs, &opts)?;
    let bytes = png_bytes(&img);
    std::fs::write(path, &bytes).map_err(|e| format!("write {}: {e}", path.display()))?;
    Ok((bytes, warns.iter().map(|w| format!("\nWARN: {w}")).collect()))
}

fn tool_call_content(res: ToolCallResult) -> (Vec<Value>, bool) {
    let mut content = vec![json!({ "type": "text", "text": res.text })];
    if !res.is_error {
        for bytes in res.png_blocks {
            if !bytes.is_empty() {
                content.push(json!({
                    "type": "image",
                    "data": base64_encode(&bytes),
                    "mimeType": "image/png"
                }));
            }
        }
    }
    (content, res.is_error)
}

fn parse_log_path_from<I, S>(args: I, env_log: Option<String>) -> Option<PathBuf>
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    let mut iter = args.into_iter();
    while let Some(arg) = iter.next() {
        let s = arg.as_ref();
        if s == "--log" {
            if let Some(val) = iter.next() {
                let trimmed = val.as_ref().trim();
                if !trimmed.is_empty() {
                    return Some(PathBuf::from(trimmed));
                }
            }
        } else if let Some(rest) = s.strip_prefix("--log=") {
            let trimmed = rest.trim();
            if !trimmed.is_empty() {
                return Some(PathBuf::from(trimmed));
            }
        }
    }
    env_log
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
}

fn append_journal_record(
    log_path: &Path,
    rec_seq: u64,
    tool: &str,
    args: &Value,
    scene: &Scene,
    res: &ToolCallResult,
    elapsed_ms: f64,
) {
    if let Some(parent) = log_path.parent().filter(|p| !p.as_os_str().is_empty()) {
        let _ = std::fs::create_dir_all(parent);
    }
    let summary = res.text.lines().next().unwrap_or("");
    let entry = json!({
        "rec": format!("r{rec_seq}"),
        "tool": tool,
        "rev": scene.revision(),
        "ms": (elapsed_ms * 100.0).round() / 100.0,
        "ok": !res.is_error,
        "stale_render": scene.is_stale_since_render(),
        "stale_export": scene.is_stale_since_export(),
        "images": if res.is_error { 0 } else { res.png_blocks.len() },
        "args": args,
        "summary": summary,
        "text": res.text,
    });
    if let Ok(mut file) = OpenOptions::new().create(true).append(true).open(log_path) {
        let _ = writeln!(file, "{entry}");
    }
}

fn write_line(out: &io::Stdout, payload: &Value) -> bool {
    let mut lock = io::BufWriter::new(out.lock());
    writeln!(lock, "{payload}").is_ok() && lock.flush().is_ok()
}

const MAX_FRAME_BYTES: usize = 16 * 1024 * 1024; // matches sculta-server's request cap

enum Frame {
    Line(String),
    TooLong,
    Eof,
}

/// Read one newline-delimited JSON-RPC frame, fenced by `max_bytes`.
/// An oversized frame is drained up to its newline so the next call starts on
/// a fresh request; the caller can report the error and keep the session.
fn read_frame<R: io::BufRead>(reader: &mut R, max_bytes: usize) -> io::Result<Frame> {
    let mut raw: Vec<u8> = Vec::new();
    let mut too_long = false;
    loop {
        let avail = match reader.fill_buf() {
            Ok(b) => b,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        };
        if avail.is_empty() {
            break;
        }
        let nl = avail.iter().position(|&b| b == b'\n');
        let take = nl.map_or(avail.len(), |p| p + 1);
        if !too_long {
            if raw.len() + take > max_bytes {
                too_long = true;
                raw = Vec::new(); // drop the oversized prefix instead of buffering it
            } else {
                raw.extend_from_slice(&avail[..take]);
            }
        }
        reader.consume(take);
        if nl.is_some() {
            return frame_from_bytes(raw, too_long);
        }
    }
    frame_from_bytes(raw, too_long)
}

fn frame_from_bytes(raw: Vec<u8>, too_long: bool) -> io::Result<Frame> {
    if too_long {
        return Ok(Frame::TooLong);
    }
    if raw.is_empty() {
        return Ok(Frame::Eof);
    }
    let line = String::from_utf8(raw)
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "invalid utf-8 in frame"))?;
    Ok(Frame::Line(line))
}

fn main() {
    let log_path = parse_log_path_from(std::env::args().skip(1), std::env::var("SCULTA_MCP_LOG").ok());
    // A blank, bare or missing --root stops the server: dropping it would start with no limit.
    let roots = match parse_roots_from(std::env::args().skip(1), std::env::var("SCULTA_MCP_ROOT").ok()) {
        Ok(roots) => roots,
        Err(e) => {
            eprintln!("ERR: {e}");
            std::process::exit(2);
        }
    };
    let _ = ROOTS.set(roots.clone());
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut scene = Scene::new();
    scene.set_fs_import_roots(roots);
    let mut rec_seq: u64 = 0;

    loop {
        // Lock stdin per frame: no stdin/stdout lock is held across handle_tool_call.
        let frame = {
            let mut reader = stdin.lock();
            match read_frame(&mut reader, MAX_FRAME_BYTES) {
                Ok(frame) => frame,
                Err(_) => break,
            }
        };
        let line = match frame {
            Frame::Eof => break,
            Frame::TooLong => {
                let err = json!({
                    "jsonrpc": "2.0",
                    "id": null,
                    "error": {
                        "code": -32600,
                        "message": format!("request exceeds {MAX_FRAME_BYTES}-byte frame limit")
                    }
                });
                if !write_line(&stdout, &err) {
                    break;
                }
                continue;
            }
            Frame::Line(line) => line,
        };
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let req: Value = match serde_json::from_str(trimmed) {
            Ok(v) => v,
            Err(e) => {
                let err = json!({
                    "jsonrpc": "2.0",
                    "id": null,
                    "error": { "code": -32700, "message": format!("parse error: {e}") }
                });
                if !write_line(&stdout, &err) {
                    break;
                }
                continue;
            }
        };

        // Notifications have no id -> no response
        let Some(id) = req.get("id").cloned() else {
            continue;
        };
        let method = req.get("method").and_then(|v| v.as_str()).unwrap_or("");

        let resp = match method {
            "initialize" => json!({
                "jsonrpc": "2.0",
                "id": id,
                "result": {
                    "protocolVersion": "2024-11-05",
                    "capabilities": { "tools": {} },
                    "serverInfo": { "name": "sculta-mcp", "version": env!("CARGO_PKG_VERSION") }
                }
            }),
            "ping" => json!({ "jsonrpc": "2.0", "id": id, "result": {} }),
            "tools/list" => json!({
                "jsonrpc": "2.0",
                "id": id,
                "result": { "tools": tools_schema() }
            }),
            "tools/call" => {
                let params = req.get("params").cloned().unwrap_or(json!({}));
                let name = params.get("name").and_then(|v| v.as_str()).unwrap_or("");
                let args = params.get("arguments").cloned().unwrap_or(json!({}));
                rec_seq += 1;
                let t0 = Instant::now();
                // Neither stdin nor stdout lock is held across handle_tool_call (avoids lock-order
                // deadlock with scoped worker threads in boolean.rs), and panics are isolated.
                let call_res = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    handle_tool_call(&mut scene, name, &args)
                })) {
                    Ok(res) => res,
                    Err(payload) => {
                        let msg = payload
                            .downcast_ref::<&str>()
                            .copied()
                            .or_else(|| payload.downcast_ref::<String>().map(|s| s.as_str()))
                            .unwrap_or("internal panic");
                        ToolCallResult::err(format!("ERR: internal panic in tool '{name}': {msg}"))
                    }
                };
                if let Some(ref lp) = log_path {
                    append_journal_record(
                        lp,
                        rec_seq,
                        name,
                        &args,
                        &scene,
                        &call_res,
                        t0.elapsed().as_secs_f64() * 1000.0,
                    );
                }
                let (content, is_err) = tool_call_content(call_res);
                json!({
                    "jsonrpc": "2.0",
                    "id": id,
                    "result": {
                        "content": content,
                        "isError": is_err
                    }
                })
            }
            _ => json!({
                "jsonrpc": "2.0",
                "id": id,
                "error": { "code": -32601, "message": format!("method not found: {method}") }
            }),
        };

        if !write_line(&stdout, &resp) {
            break;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{BufReader, Cursor};

    #[test]
    fn root_confinement_refuses_outside_paths() {
        let base = std::env::temp_dir().join(format!("sculta_mcp_root_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let root = base.join("root");
        let outside = base.join("outside");
        std::fs::create_dir_all(&root).unwrap();
        std::fs::create_dir_all(&outside).unwrap();
        let roots = parse_roots_from(["--root", root.to_str().unwrap()], None).unwrap();
        assert_eq!(roots.len(), 1);
        let inside = root.join("nested").join("a.stl");
        assert!(check_inside_roots(&roots, inside.to_str().unwrap(), "output path").is_ok());
        let dotdot = root.join("..").join("outside").join("b.stl");
        assert!(check_inside_roots(&roots, dotdot.to_str().unwrap(), "output path").is_err());
        let abs_out = outside.join("c.stl");
        let err = check_inside_roots(&roots, abs_out.to_str().unwrap(), "output path").unwrap_err();
        assert!(err.contains("outside the allowed --root"), "{err}");
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(&outside, root.join("link")).unwrap();
            let via_link = root.join("link").join("d.stl");
            assert!(check_inside_roots(&roots, via_link.to_str().unwrap(), "output path").is_err());
            // Dangling symlink pointing to a not-yet-existing file outside --root must also be refused.
            let dangling = root.join("dangling.stl");
            std::os::unix::fs::symlink(outside.join("new_outside.stl"), &dangling).unwrap();
            assert!(check_inside_roots(&roots, dangling.to_str().unwrap(), "output path").is_err());
        }
        // Native Scene::fs_import_roots confines load() inside eval as well.
        let obj = "v 0 0 0\nv 1 0 0\nv 0 1 0\nv 0 0 1\nf 1 3 2\nf 1 2 4\nf 1 4 3\nf 2 3 4\n";
        let inside_obj = root.join("in.obj");
        let outside_obj = outside.join("out.obj");
        std::fs::write(&inside_obj, obj).unwrap();
        std::fs::write(&outside_obj, obj).unwrap();
        let mut scene = Scene::new();
        scene.set_fs_import_roots(roots);
        let blocked = handle_tool_call(
            &mut scene,
            "eval",
            &json!({ "code": format!("p = load({:?})", outside_obj.to_string_lossy()) }),
        );
        assert!(blocked.is_error, "outside load() must fail: {}", blocked.text);
        assert!(blocked.text.contains("outside the allowed --root"), "{}", blocked.text);
        let allowed = handle_tool_call(
            &mut scene,
            "eval",
            &json!({ "code": format!("p = load({:?})", inside_obj.to_string_lossy()) }),
        );
        assert!(!allowed.is_error, "inside load() must succeed: {}", allowed.text);
        // tx reset keeps the limit: a fresh scene must not read outside --root.
        let reset = handle_tool_call(&mut scene, "tx", &json!({ "action": "reset" }));
        assert!(!reset.is_error, "{}", reset.text);
        let after_reset = handle_tool_call(
            &mut scene,
            "eval",
            &json!({ "code": format!("p = load({:?})", outside_obj.to_string_lossy()) }),
        );
        assert!(after_reset.is_error, "outside load() after tx reset must fail: {}", after_reset.text);
        assert!(after_reset.text.contains("outside the allowed --root"), "{}", after_reset.text);

        assert!(check_inside_roots(&[], abs_out.to_str().unwrap(), "output path").is_ok());
        assert!(parse_roots_from(Vec::<String>::new(), None).unwrap().is_empty());
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn base64_matches_rfc4648_vectors() {
        assert_eq!(base64_encode(b""), "");
        assert_eq!(base64_encode(b"f"), "Zg==");
        assert_eq!(base64_encode(b"fo"), "Zm8=");
        assert_eq!(base64_encode(b"foo"), "Zm9v");
        assert_eq!(base64_encode(b"foob"), "Zm9vYg==");
        assert_eq!(base64_encode(b"fooba"), "Zm9vYmE=");
        assert_eq!(base64_encode(b"foobar"), "Zm9vYmFy");
        assert_eq!(base64_encode(&[0x89, 0x50, 0x4e, 0x47]), "iVBORw==");
    }

    #[test]
    fn normals_topic_is_advertised_and_served() {
        let schema = tools_schema();
        let tools = schema.as_array().unwrap();
        let inspect = tools.iter().find(|t| t["name"] == "inspect").unwrap();
        let topics = inspect["inputSchema"]["properties"]["topic"]["enum"]
            .as_array()
            .unwrap();
        assert!(
            topics.iter().any(|t| t == "normals"),
            "inspect topic enum must advertise `normals`: {topics:?}"
        );

        let mut scene = Scene::new();
        let served = handle_tool_call(&mut scene, "inspect", &json!({ "topic": "normals" }));
        assert!(!served.is_error, "{}", served.text);
        assert!(served.text.contains("Smooth Normals"), "{}", served.text);
    }

    #[test]
    fn schema_and_tool_parity() {
        let schema = tools_schema();
        let tools = schema.as_array().unwrap();
        let inspect = tools.iter().find(|t| t["name"] == "inspect").unwrap();
        let topic_prop = &inspect["inputSchema"]["properties"]["topic"];
        assert_eq!(
            topic_prop["enum"],
            json!(["deform", "curves", "uv", "normals", "remesh", "scene", "render"])
        );
        assert!(topic_prop["description"].as_str().is_some());

        let export = tools.iter().find(|t| t["name"] == "export").unwrap();
        assert!(export["inputSchema"]["properties"]["scene"]["description"].as_str().is_some());
        assert!(export["inputSchema"]["properties"]["size"]["description"].as_str().is_some());

        let mut scene = Scene::new();
        let r = handle_tool_call(&mut scene, "eval", &json!({ "code": "a = box(2,2,2)" }));
        assert!(!r.is_error);

        // Whitespace-only topic behaves like absent topic (inspects scene).
        let insp = handle_tool_call(&mut scene, "inspect", &json!({ "topic": "   " }));
        assert!(!insp.is_error, "{}", insp.text);
        assert!(insp.text.contains("parts=1"), "{}", insp.text);

        // inspect(part="a") compiles and returns compact geometric facts.
        let feats = handle_tool_call(&mut scene, "inspect", &json!({ "part": "a" }));
        assert!(!feats.is_error, "{}", feats.text);
        assert!(feats.text.contains("features(a):"), "{}", feats.text);
        assert!(feats.text.contains("planes(6):"), "{}", feats.text);
        assert!(feats.text.contains("sym=XYZ"), "{}", feats.text);

        // Unknown tool lists valid tool names.
        let bad = handle_tool_call(&mut scene, "nope", &json!({}));
        assert!(bad.is_error);
        assert!(bad.text.contains("eval, inspect, tx, export"), "{}", bad.text);

        // PNG export (single & scene) includes inline image/png base64 block.
        let tmp_dir = std::env::temp_dir().join(format!("sculta-mcp-test-{}", std::process::id()));
        std::fs::create_dir_all(&tmp_dir).unwrap();
        for (fname, is_scene) in [("part.png", false), ("scene.png", true)] {
            let p = tmp_dir.join(fname);
            let res = handle_tool_call(
                &mut scene,
                "export",
                &json!({ "path": p.to_str().unwrap(), "size": 128, "scene": is_scene }),
            );
            let (content, is_err) = tool_call_content(res);
            assert!(!is_err, "{content:?}");
            assert_eq!(content.len(), 2, "expected text + image content blocks");
            assert_eq!(content[1]["type"], "image");
            assert_eq!(content[1]["mimeType"], "image/png");
            assert!(
                content[1]["data"].as_str().unwrap().starts_with("iVBORw"),
                "inline base64 must start with PNG magic"
            );
        }
        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn batch_export_view_inspect_part_and_staleness_lifecycle() {
        let schema = tools_schema();
        let tools = schema.as_array().unwrap();
        let export = tools.iter().find(|t| t["name"] == "export").unwrap();
        assert!(
            export["inputSchema"]["properties"]["view"]["description"]
                .as_str()
                .is_some_and(|d| d.contains("quad") && d.contains("iso"))
        );
        assert_eq!(export["inputSchema"]["properties"]["paths"]["type"], json!("array"));

        let tmp_dir = std::env::temp_dir().join(format!("sculta-mcp-batch-{}", std::process::id()));
        std::fs::create_dir_all(&tmp_dir).unwrap();

        let mut scene = Scene::new();
        let r1 = handle_tool_call(
            &mut scene,
            "eval",
            &json!({ "code": "base = box(2, 2, 1, z0=0)\ntop = cyl(0.5, 1, z0=1)" }),
        );
        assert!(!r1.is_error, "{}", r1.text);
        assert!(!r1.text.contains("sync:"), "fresh unrendered eval should stay silent: {}", r1.text);
        assert_eq!(scene.revision(), 1);

        // On-demand single-part inspect drill-down omits unrelated parts and reports sync status
        let insp_part = handle_tool_call(&mut scene, "inspect", &json!({ "part": "top" }));
        assert!(!insp_part.is_error, "{}", insp_part.text);
        assert!(insp_part.text.contains("- top:"), "{}", insp_part.text);
        assert!(!insp_part.text.contains("- base:"), "{}", insp_part.text);
        assert!(insp_part.text.contains("sync: rev=r1 render=none export=none"), "{}", insp_part.text);

        let bad_part = handle_tool_call(&mut scene, "inspect", &json!({ "part": "missing" }));
        assert!(bad_part.is_error);

        // Single batch export call: PNG (iso view) + GLB + SVG for the whole scene
        let p_png = tmp_dir.join("iso.png");
        let p_glb = tmp_dir.join("assembly.glb");
        let p_svg = tmp_dir.join("blueprint.svg");
        let batch = handle_tool_call(
            &mut scene,
            "export",
            &json!({
                "paths": [
                    p_png.to_str().unwrap(),
                    p_glb.to_str().unwrap(),
                    p_svg.to_str().unwrap()
                ],
                "scene": true,
                "size": 128,
                "view": "iso"
            }),
        );
        let (content, is_err) = tool_call_content(batch);
        assert!(!is_err, "{content:?}");
        let text = content[0]["text"].as_str().unwrap();
        assert!(text.contains("scene iso preview"), "{text}");
        assert!(text.contains("exported multi-node scene"), "{text}");
        assert!(text.contains("drew scene engineering blueprint"), "{text}");
        assert_eq!(content.len(), 2, "expected 1 text + 1 inline PNG image block");
        assert_eq!(content[1]["type"], "image");
        assert!(p_png.exists() && p_glb.exists() && p_svg.exists());
        assert!(!scene.is_stale_since_render());
        assert!(!scene.is_stale_since_export());

        // Read-only spatial query does NOT mark rendered/exported scene stale
        let q = handle_tool_call(&mut scene, "eval", &json!({ "code": "clearance(base, top)" }));
        assert!(!q.is_error, "{}", q.text);
        assert_eq!(scene.revision(), 1);
        assert!(!q.text.contains("stale"), "{}", q.text);

        // Failed strict eval rolls back and does NOT mark scene stale
        let bad_eval = handle_tool_call(
            &mut scene,
            "eval",
            &json!({ "code": "base = base | cut(box(10, 10, 10))", "strict": true }),
        );
        assert!(bad_eval.is_error);
        assert_eq!(scene.revision(), 1);
        assert!(!scene.is_stale_since_render());
        assert!(!scene.is_stale_since_export());

        // Mutating eval advances revision and flags stale render/export
        let r2 = handle_tool_call(
            &mut scene,
            "eval",
            &json!({ "code": "base = base | cut(cyl(0.3, 2, z0=-0.5))" }),
        );
        assert!(!r2.is_error, "{}", r2.text);
        assert_eq!(scene.revision(), 2);
        assert!(scene.is_stale_since_render());
        assert!(scene.is_stale_since_export());
        assert!(
            r2.text.contains("sync: rev=r2 render=r1(stale) export=r1(stale)"),
            "{}",
            r2.text
        );

        // Invalid view is rejected cleanly
        let bad_view = handle_tool_call(
            &mut scene,
            "export",
            &json!({ "path": tmp_dir.join("bad.png").to_str().unwrap(), "view": "bottom_diagonal" }),
        );
        assert!(bad_view.is_error, "{}", bad_view.text);

        // Missing path & paths is rejected cleanly
        let no_path = handle_tool_call(&mut scene, "export", &json!({}));
        assert!(no_path.is_error);

        // Journal logging writes structured JSONL records with rec IDs and staleness flags
        let log_file = tmp_dir.join("session.jsonl");
        assert_eq!(
            parse_log_path_from(["--log", log_file.to_str().unwrap()], None),
            Some(log_file.clone())
        );
        assert_eq!(
            parse_log_path_from(Vec::<String>::new(), Some(log_file.to_str().unwrap().into())),
            Some(log_file.clone())
        );
        append_journal_record(
            &log_file,
            7,
            "eval",
            &json!({ "code": "base = box(2,2,1)" }),
            &scene,
            &r2,
            3.25,
        );
        let logged: Value =
            serde_json::from_str(std::fs::read_to_string(&log_file).unwrap().trim()).unwrap();
        assert_eq!(logged["rec"], "r7");
        assert_eq!(logged["tool"], "eval");
        assert_eq!(logged["rev"], 2);
        assert_eq!(logged["ok"], true);
        assert_eq!(logged["stale_render"], true);
        assert_eq!(logged["stale_export"], true);
        assert_eq!(logged["images"], 0);

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn delta_first_eval_and_fused_eval_out_one_turn_workflow() {
        let tmp_dir = std::env::temp_dir().join(format!("sculta-mcp-fused-{}", std::process::id()));
        std::fs::create_dir_all(&tmp_dir).unwrap();
        let p_png = tmp_dir.join("fused_iso.png");
        let p_glb = tmp_dir.join("fused.glb");
        let p_svg = tmp_dir.join("fused.svg");

        let mut scene = Scene::new();
        // 1-turn fused eval + scene render (iso) + GLB + SVG for a 5-part assembly
        let code = "\
p0 = box(1, 1, 1, at=(0, 0, 0))
p1 = box(1, 1, 1, at=(3, 0, 0))
p2 = box(1, 1, 1, at=(6, 0, 0))
p3 = box(1, 1, 1, at=(9, 0, 0))
p4 = cyl(0.5, 1, at=(12, 0, 0))";
        let res = handle_tool_call(
            &mut scene,
            "eval",
            &json!({
                "code": code,
                "strict": true,
                "out": [p_png.to_str().unwrap(), p_glb.to_str().unwrap(), p_svg.to_str().unwrap()],
                "scene": true,
                "size": 128,
                "view": "iso"
            }),
        );
        let (content, is_err) = tool_call_content(res);
        assert!(!is_err, "{content:?}");
        let txt = content[0]["text"].as_str().unwrap();
        // Initial creation prints all 5 newly added parts
        for i in 0..5 {
            assert!(txt.contains(&format!("- p{i}:")), "{txt}");
        }
        assert!(txt.contains("scene iso preview"), "{txt}");
        assert!(txt.contains("exported multi-node scene"), "{txt}");
        assert!(txt.contains("drew scene engineering blueprint"), "{txt}");
        assert_eq!(content.len(), 2, "expected inline PNG from fused eval");
        assert!(p_png.exists() && p_glb.exists() && p_svg.exists());
        assert!(!scene.is_stale_since_render());
        assert!(!scene.is_stale_since_export());

        // Incremental edit to p2 collapses the 4 unchanged parts into 1 compact line
        let inc = handle_tool_call(
            &mut scene,
            "eval",
            &json!({ "code": "p2 = p2 | bevel(vertical, 0.1, segs=1)" }),
        );
        assert!(!inc.is_error, "{}", inc.text);
        assert!(inc.text.contains("- p2:"), "{}", inc.text);
        assert!(!inc.text.contains("- p0:"), "unchanged p0 should be collapsed:\n{}", inc.text);
        assert!(!inc.text.contains("- p4:"), "unchanged p4 should be collapsed:\n{}", inc.text);
        assert!(inc.text.contains("unchanged(4): p0, p1, p3, p4 (all WT=ok)"), "{}", inc.text);
        assert!(inc.text.contains("sync: rev=r2 render=r1(stale) export=r1(stale)"), "{}", inc.text);

        // Read-only query collapses all 5 unchanged parts
        let q = handle_tool_call(&mut scene, "eval", &json!({ "code": "clearance(p0, p1)" }));
        assert!(!q.is_error, "{}", q.text);
        assert!(q.text.contains("unchanged(5): p0, p1, p2, p3, p4 (all WT=ok)"), "{}", q.text);
        assert!(q.text.contains("query: clearance(p0, p1):"), "{}", q.text);

        // Bad 'out' argument fails BEFORE mutating scene
        let rev_before = scene.revision();
        let bad_out = handle_tool_call(
            &mut scene,
            "eval",
            &json!({ "code": "p5 = box(1,1,1)", "out": [""] }),
        );
        assert!(bad_out.is_error);
        assert_eq!(scene.revision(), rev_before);
        assert!(scene.get_part("p5").is_err());

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn fuzz_250_mcp_session_state_machine_invariants() {
        let tmp_dir = std::env::temp_dir().join(format!("sculta-mcp-fuzz-{}", std::process::id()));
        std::fs::create_dir_all(&tmp_dir).unwrap();
        let log_file = tmp_dir.join("fuzz_session.jsonl");
        let views = ["quad", "front", "back", "right", "left", "top", "iso"];
        let topics = ["deform", "curves", "uv", "remesh", "scene", "render"];

        let mut rng: u64 = 0x5A6E_4721_CAFE_BEEF;
        let mut next_u64 = || -> u64 {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };

        let mut scene = Scene::new();
        let mut checkpoints: Vec<String> = Vec::new();
        let mut rec_seq: u64 = 0;

        for step in 0..250u64 {
            let op = next_u64() % 11;
            let rev_before = scene.revision();
            let stale_r_before = scene.is_stale_since_render();
            let stale_e_before = scene.is_stale_since_export();
            let parts_before = scene.part_names();

            let (tool, args, kind) = match op {
                0 | 1 => {
                    // Add or mutate a valid part
                    let pid = next_u64() % 5;
                    let x = (pid as f64) * 3.0;
                    let sx = 1.0 + ((next_u64() % 10) as f64) * 0.1;
                    let code = if next_u64() % 2 == 0 {
                        format!("p{pid} = box({sx:.2}, 1.2, 1.0, at=({x:.1}, 0, 0)) | bevel(vertical, 0.08, segs=1)")
                    } else {
                        format!("p{pid} = cyl(0.55, 1.2, segs=16, at=({x:.1}, 0, 0)) | cut(cyl(0.2, 2.0, segs=12, at=({x:.1}, 0, 0)))")
                    };
                    ("eval", json!({ "code": code, "strict": true }), "mut_eval")
                }
                2 => {
                    // Fused eval + render + export in one call
                    let pid = next_u64() % 4;
                    let x = (pid as f64) * 3.0;
                    let view = views[(next_u64() as usize) % views.len()];
                    let p_png = tmp_dir.join(format!("s{step}.png"));
                    let p_glb = tmp_dir.join(format!("s{step}.glb"));
                    let code = format!("p{pid} = box(1.2, 1.2, 1.0, at=({x:.1}, 0, 0))");
                    (
                        "eval",
                        json!({
                            "code": code,
                            "strict": true,
                            "out": [p_png.to_str().unwrap(), p_glb.to_str().unwrap()],
                            "scene": true,
                            "size": 64,
                            "view": view
                        }),
                        "fused_eval",
                    )
                }
                3 => {
                    // Intentionally failing strict eval (empty cut) -> must auto-rollback with zero state drift
                    if let Some(p) = parts_before.first() {
                        (
                            "eval",
                            json!({ "code": format!("{p} = {p} | cut(box(100, 100, 100))"), "strict": true }),
                            "fail_eval",
                        )
                    } else {
                        ("eval", json!({ "code": "p0 = box(-1, 1, 1)", "strict": true }), "fail_eval")
                    }
                }
                4 => {
                    // Read-only spatial query (must NOT advance rev or mark stale)
                    if parts_before.len() >= 2 {
                        (
                            "eval",
                            json!({ "code": format!("clearance({}, {})", parts_before[0], parts_before[1]) }),
                            "readonly_eval",
                        )
                    } else if let Some(p) = parts_before.first() {
                        ("eval", json!({ "code": format!("section({p}, 0.0)") }), "readonly_eval")
                    } else {
                        ("inspect", json!({}), "inspect")
                    }
                }
                5 => {
                    // Single-part or full or topic inspect
                    let mode = next_u64() % 3;
                    if mode == 0 && !parts_before.is_empty() {
                        let p = &parts_before[(next_u64() as usize) % parts_before.len()];
                        ("inspect", json!({ "part": p }), "inspect")
                    } else if mode == 1 {
                        let t = topics[(next_u64() as usize) % topics.len()];
                        ("inspect", json!({ "topic": t }), "inspect")
                    } else {
                        ("inspect", json!({}), "inspect")
                    }
                }
                6 => {
                    // Checkpoint
                    let tag = format!("cp{}", step % 6);
                    if !checkpoints.contains(&tag) {
                        checkpoints.push(tag.clone());
                    }
                    ("tx", json!({ "action": "checkpoint", "tag": tag }), "checkpoint")
                }
                7 => {
                    // Rollback or undo
                    if !checkpoints.is_empty() && next_u64() % 2 == 0 {
                        let tag = checkpoints[(next_u64() as usize) % checkpoints.len()].clone();
                        ("tx", json!({ "action": "rollback", "tag": tag }), "rollback")
                    } else {
                        ("tx", json!({ "action": "undo" }), "undo")
                    }
                }
                8 | 9 => {
                    // Batch export (PNG view + GLB or SVG)
                    let view = views[(next_u64() as usize) % views.len()];
                    let p_png = tmp_dir.join(format!("e{step}.png"));
                    let p_out = if next_u64() % 2 == 0 {
                        tmp_dir.join(format!("e{step}.glb"))
                    } else {
                        tmp_dir.join(format!("e{step}.svg"))
                    };
                    (
                        "export",
                        json!({
                            "paths": [p_png.to_str().unwrap(), p_out.to_str().unwrap()],
                            "scene": !parts_before.is_empty(),
                            "size": 64,
                            "view": view
                        }),
                        "batch_export",
                    )
                }
                _ => {
                    // Reset occasionally
                    if step > 0 && step % 60 == 0 {
                        checkpoints.clear();
                        ("tx", json!({ "action": "reset" }), "reset")
                    } else {
                        ("export", json!({ "path": tmp_dir.join(format!("only{step}.stl")).to_str().unwrap() }), "stl_export")
                    }
                }
            };

            rec_seq += 1;
            let res = handle_tool_call(&mut scene, tool, &args);
            append_journal_record(&log_file, rec_seq, tool, &args, &scene, &res, 0.5);

            match kind {
                "mut_eval" => {
                    assert!(!res.is_error, "step {step} mut_eval failed: {}", res.text);
                    assert_eq!(scene.revision(), rev_before + 1);
                }
                "fused_eval" => {
                    assert!(!res.is_error, "step {step} fused_eval failed: {}", res.text);
                    assert_eq!(scene.revision(), rev_before + 1);
                    assert!(!scene.is_stale_since_render());
                    assert!(!scene.is_stale_since_export());
                    assert_eq!(res.png_blocks.len(), 1);
                }
                "fail_eval" => {
                    assert!(res.is_error, "step {step} fail_eval unexpectedly succeeded");
                    assert_eq!(scene.revision(), rev_before);
                    assert_eq!(scene.is_stale_since_render(), stale_r_before);
                    assert_eq!(scene.is_stale_since_export(), stale_e_before);
                    assert_eq!(scene.part_names(), parts_before);
                }
                "readonly_eval" | "inspect" | "checkpoint" => {
                    assert!(!res.is_error, "step {step} {kind} failed: {}", res.text);
                    assert_eq!(scene.revision(), rev_before);
                    assert_eq!(scene.is_stale_since_render(), stale_r_before);
                    assert_eq!(scene.is_stale_since_export(), stale_e_before);
                }
                "batch_export" => {
                    if parts_before.is_empty() {
                        assert!(res.is_error);
                    } else {
                        assert!(!res.is_error, "step {step} batch_export failed: {}", res.text);
                        assert!(!scene.is_stale_since_render());
                        assert!(!scene.is_stale_since_export());
                    }
                }
                "stl_export" => {
                    if parts_before.is_empty() {
                        assert!(res.is_error);
                    } else {
                        assert!(!res.is_error, "step {step} stl_export failed: {}", res.text);
                        assert!(!scene.is_stale_since_export());
                    }
                }
                "reset" => {
                    assert!(!res.is_error);
                    assert_eq!(scene.revision(), 0);
                    assert!(scene.part_names().is_empty());
                }
                _ => {
                    if !res.is_error {
                        assert!(scene.revision() > rev_before);
                    }
                }
            }

            // Every surviving part in strict mode must remain watertight & manifold
            for name in scene.part_names() {
                let inv = scene.get_invariants(&name).unwrap();
                assert!(inv.watertight && inv.non_manifold_edges == 0, "step {step} part {name} invalid");
            }
        }

        // Verify full 250-record JSONL journal integrity
        let log_text = std::fs::read_to_string(&log_file).unwrap();
        let records: Vec<Value> = log_text
            .lines()
            .filter(|l| !l.trim().is_empty())
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        assert_eq!(records.len(), 250);
        assert_eq!(records[0]["rec"], "r1");
        assert_eq!(records[249]["rec"], "r250");

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn inspect_lint_reports_contacts_and_defects() {
        let schema = tools_schema();
        let tools = schema.as_array().unwrap();
        let inspect = tools.iter().find(|t| t["name"] == "inspect").unwrap();
        assert_eq!(inspect["inputSchema"]["properties"]["lint"]["type"], json!("boolean"));

        let mut scene = Scene::new();
        let r = handle_tool_call(
            &mut scene,
            "eval",
            &json!({ "code": "base = box(3, 3, 1, z0=0) | bevel(vertical, 0.2)\ntop = cyl(0.6, 1.5, segs=24) | on(base)" }),
        );
        assert!(!r.is_error, "{}", r.text);
        let clean = handle_tool_call(&mut scene, "inspect", &json!({ "lint": true }));
        assert!(!clean.is_error, "{}", clean.text);
        assert!(clean.text.contains("OK lint: 0 findings"), "{}", clean.text);
        assert!(clean.text.contains("base<->top=CONTACT"), "{}", clean.text);

        // Introduce interpenetration + grazing gap
        let r2 = handle_tool_call(
            &mut scene,
            "eval",
            &json!({ "code": "clash = box(2, 2, 2, at=(0.5, 0, 0.5))\nfloat = box(1, 1, 1, z0=2.5004)" }),
        );
        assert!(!r2.is_error, "{}", r2.text);
        let bad = handle_tool_call(&mut scene, "inspect", &json!({ "lint": true }));
        assert!(!bad.is_error, "{}", bad.text);
        assert!(bad.text.contains("PART_INTERSECTION"), "{}", bad.text);
        assert!(bad.text.contains("GRAZING_GAP"), "{}", bad.text);
    }

    #[test]
    fn mcp_ax_auto_lint_nested_dirs_partial_out_and_multipart_note() {
        let schema = tools_schema();
        let tools = schema.as_array().unwrap();
        let eval_tool = tools.iter().find(|t| t["name"] == "eval").unwrap();
        assert_eq!(eval_tool["inputSchema"]["properties"]["part"]["type"], json!("string"));
        assert!(eval_tool["inputSchema"]["properties"]["out"]["description"].as_str().is_some());
        assert_eq!(
            eval_tool["inputSchema"]["properties"]["view"]["enum"],
            json!(["quad", "front", "back", "right", "left", "top", "iso"])
        );

        let tmp_dir = std::env::temp_dir().join(format!("sculta-mcp-ax-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp_dir);

        let mut scene = Scene::new();
        // Clean build emits 0 lint lines
        let clean = handle_tool_call(
            &mut scene,
            "eval",
            &json!({ "code": "base = box(3, 3, 1, z0=0) | bevel(vertical, 0.2)\ntop = cyl(0.6, 1.5, segs=24) | on(base)" }),
        );
        assert!(!clean.is_error, "{}", clean.text);
        assert!(!clean.text.contains("lint["), "clean eval must emit 0 lint tokens:\n{}", clean.text);

        // Multi-part single export without scene=true or part emits NOTE + auto-creates nested parent dirs
        let nested_png = tmp_dir.join("nested/dir/preview.png");
        let single_exp = handle_tool_call(
            &mut scene,
            "export",
            &json!({ "path": nested_png.to_str().unwrap(), "size": 64, "view": "iso" }),
        );
        assert!(!single_exp.is_error, "{}", single_exp.text);
        assert!(nested_png.exists(), "nested parent dirs should be auto-created");
        assert!(
            single_exp.text.contains("NOTE: exported last part 'top' only (parts=2); pass scene=true for all parts"),
            "{}",
            single_exp.text
        );

        // Explicit part suppresses the multi-part NOTE
        let explicit_png = tmp_dir.join("nested/dir/base.png");
        let explicit_exp = handle_tool_call(
            &mut scene,
            "export",
            &json!({ "path": explicit_png.to_str().unwrap(), "part": "base", "size": 64 }),
        );
        assert!(!explicit_exp.is_error, "{}", explicit_exp.text);
        assert!(!explicit_exp.text.contains("NOTE: exported last part"), "{}", explicit_exp.text);

        // Defective eval auto-appends compact critique lines directly on eval
        let dirty = handle_tool_call(
            &mut scene,
            "eval",
            &json!({ "code": "clash = box(2, 2, 2, at=(0.5, 0, 0.5))\nfloat = box(1, 1, 1, z0=2.5004)" }),
        );
        assert!(!dirty.is_error, "{}", dirty.text);
        assert!(dirty.text.contains("lint[WARN|PART_INTERSECTION]"), "{}", dirty.text);
        assert!(dirty.text.contains("lint[WARN|GRAZING_GAP]"), "{}", dirty.text);

        // Partial eval(out=[...]) failure preserves obs.text and reports committed revision
        let ok_png = tmp_dir.join("partial/ok.png");
        let bad_ext = tmp_dir.join("partial/bad.xyz");
        let partial = handle_tool_call(
            &mut scene,
            "eval",
            &json!({
                "code": "extra = box(1, 1, 1, at=(10, 0, 0))",
                "out": [ok_png.to_str().unwrap(), bad_ext.to_str().unwrap()],
                "scene": true,
                "size": 64
            }),
        );
        assert!(partial.is_error, "{}", partial.text);
        assert!(ok_png.exists());
        assert!(partial.text.contains("- extra:"), "obs.text should be preserved:\n{}", partial.text);
        assert!(
            partial.text.contains(&format!("failed after eval succeeded (scene at r{})", scene.revision())),
            "{}",
            partial.text
        );

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn issue_144_tx_rollback_without_tag_restores_latest_checkpoint() {
        let mut scene = Scene::new();
        let empty = handle_tool_call(&mut scene, "tx", &json!({ "action": "rollback" }));
        assert!(empty.is_error, "rollback with no checkpoints must error");
        assert!(empty.text.contains("no checkpoints saved"), "{}", empty.text);

        let r1 = handle_tool_call(&mut scene, "eval", &json!({ "code": "p = box(1,1,1)" }));
        assert!(!r1.is_error, "{}", r1.text);
        let ckpt = handle_tool_call(
            &mut scene,
            "tx",
            &json!({ "action": "checkpoint", "tag": "before" }),
        );
        assert!(!ckpt.is_error, "{}", ckpt.text);

        let r2 = handle_tool_call(&mut scene, "eval", &json!({ "code": "q = sphere(3)" }));
        assert!(!r2.is_error, "{}", r2.text);
        assert_eq!(scene.part_names().len(), 2);

        let rb = handle_tool_call(&mut scene, "tx", &json!({ "action": "rollback" }));
        assert!(!rb.is_error, "{}", rb.text);
        assert!(rb.text.contains("OK rolled back to 'before'"), "{}", rb.text);
        assert!(rb.text.contains("parts=1"), "{}", rb.text);
        assert_eq!(scene.part_names(), vec!["p".to_string()]);
    }

    #[test]
    fn issue_171_preview_success_text_reports_clamped_png_dimensions() {
        let tmp_dir = std::env::temp_dir().join(format!("sculta-mcp-size-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp_dir);
        std::fs::create_dir_all(&tmp_dir).unwrap();

        let mut scene = Scene::new();
        let fused = tmp_dir.join("fused.png");
        let r1 = handle_tool_call(
            &mut scene,
            "eval",
            &json!({
                "code": "units(\"mm\")\nplate = box(26, 9, 4, z0=0)",
                "strict": true,
                "out": [fused.to_str().unwrap()],
                "scene": true,
                "view": "top",
                "size": 96
            }),
        );
        assert!(!r1.is_error, "{}", r1.text);
        let fused_bytes = std::fs::read(&fused).unwrap();
        assert_eq!(png_dimensions(&fused_bytes), Some((128, 128)));
        assert!(r1.text.contains("OK rendered 128x128 scene top preview"), "{}", r1.text);

        let batch = tmp_dir.join("batch.png");
        let r2 = handle_tool_call(
            &mut scene,
            "export",
            &json!({ "paths": [batch.to_str().unwrap()], "scene": true, "view": "top", "size": 96 }),
        );
        assert!(!r2.is_error, "{}", r2.text);
        let batch_bytes = std::fs::read(&batch).unwrap();
        assert_eq!(png_dimensions(&batch_bytes), Some((128, 128)));
        assert!(r2.text.contains("OK rendered 128x128 scene top preview"), "{}", r2.text);

        let single_hi = tmp_dir.join("single_hi.png");
        let r3 = handle_tool_call(
            &mut scene,
            "export",
            &json!({ "path": single_hi.to_str().unwrap(), "view": "iso", "size": 4096 }),
        );
        assert!(!r3.is_error, "{}", r3.text);
        let hi_bytes = std::fs::read(&single_hi).unwrap();
        assert_eq!(png_dimensions(&hi_bytes), Some((2048, 2048)));
        assert!(r3.text.contains("OK rendered 2048x2048 iso preview"), "{}", r3.text);

        let control = tmp_dir.join("control.png");
        let r4 = handle_tool_call(
            &mut scene,
            "export",
            &json!({ "paths": [control.to_str().unwrap()], "scene": true, "view": "top", "size": 192 }),
        );
        assert!(!r4.is_error, "{}", r4.text);
        let ctrl_bytes = std::fs::read(&control).unwrap();
        assert_eq!(png_dimensions(&ctrl_bytes), Some((192, 192)));
        assert!(r4.text.contains("OK rendered 192x192 scene top preview"), "{}", r4.text);

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    fn reader(input: &[u8], cap: usize) -> BufReader<Cursor<Vec<u8>>> {
        BufReader::with_capacity(cap, Cursor::new(input.to_vec()))
    }

    fn read<R: io::BufRead>(reader: &mut R, max: usize) -> Frame {
        read_frame(reader, max).expect("frame read")
    }

    fn assert_line(frame: Frame, expected: &str) {
        match frame {
            Frame::Line(line) => assert_eq!(line, expected),
            Frame::TooLong => panic!("expected a line, got an oversized frame"),
            Frame::Eof => panic!("expected a line, got eof"),
        }
    }

    #[test]
    fn frames_within_limit_and_eof() {
        let mut r = reader(b"{\"a\":1}\n{\"b\":2}\n", 3);
        assert_line(read(&mut r, 64), "{\"a\":1}\n");
        assert_line(read(&mut r, 64), "{\"b\":2}\n");
        assert!(matches!(read(&mut r, 64), Frame::Eof));
    }

    #[test]
    fn frame_limit_includes_the_newline() {
        let mut r = reader(b"abcd\n", 16);
        assert_line(read(&mut r, 5), "abcd\n");
        let mut r = reader(b"abcd\n", 16);
        assert!(matches!(read(&mut r, 4), Frame::TooLong));
    }

    #[test]
    fn oversized_frame_is_drained_and_the_session_recovers() {
        let mut input = vec![b'x'; 128];
        input.push(b'\n');
        input.extend_from_slice(b"{\"ok\":true}\n");
        let mut r = reader(&input, 7);
        assert!(matches!(read(&mut r, 64), Frame::TooLong));
        assert_line(read(&mut r, 64), "{\"ok\":true}\n");
        assert!(matches!(read(&mut r, 64), Frame::Eof));
    }

    #[test]
    fn unterminated_final_frame_behaves_like_read_line() {
        let mut r = reader(b"last", 2);
        assert_line(read(&mut r, 16), "last");
        assert!(matches!(read(&mut r, 16), Frame::Eof));

        let mut r = reader(b"0123456789", 4);
        assert!(matches!(read(&mut r, 8), Frame::TooLong));
        assert!(matches!(read(&mut r, 8), Frame::Eof));
    }
}
