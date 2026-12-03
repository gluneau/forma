//! forma-mcp: Thin, minimal-schema, model-agnostic stdio JSON-RPC MCP server.
//!
//! Designed specifically for minimal context-window schema tax (<650 tokens total across
//! all tools!) with 4 composable stateful tools:
//!   1. `eval`     — Execute Forma modeling script (transactional; returns compact ~120-tok state + diff)
//!   2. `inspect`  — Return compact spatial/topological summary + face tags without mutating state
//!   3. `tx`       — Instant copy-on-write snapshot/rollback/undo/reset (`checkpoint`, `rollback`, `undo`, `reset`)
//!   4. `export`   — Export scene or single part to `.glb`, `.obj`, `.stl` (or `.blend` via bridge)

use forma_core::Scene;
use forma_lang::{eval_script, spec_topic, Dialect, SPEC_PIPE};
use serde_json::{json, Value};
use std::io::{self, BufRead, Write};
use std::path::PathBuf;

fn tools_schema() -> Value {
    json!([
        {
            "name": "eval",
            "description": format!("Run transactional Forma-Pipe code; returns bbox/vol/manifold diff.\n{SPEC_PIPE}"),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "code": { "type": "string" },
                    "strict": { "type": "boolean" }
                },
                "required": ["code"]
            }
        },
        {
            "name": "inspect",
            "description": "Scene invariants/tags, or domain spec if topic set.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "topic": { "type": "string" }
                }
            }
        },
        {
            "name": "tx",
            "description": "CoW snapshot: checkpoint|rollback|undo|reset.",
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
            "description": "Export .glb/.step/.3mf/.stl/.obj/.svg or 4-view .png.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "path": { "type": "string" },
                    "part": { "type": "string" },
                    "scene": { "type": "boolean" },
                    "size": { "type": "integer" },
                    "view": { "type": "string" }
                },
                "required": ["path"]
            }
        }
    ])
}

fn handle_tool_call(scene: &mut Scene, name: &str, args: &Value) -> (bool, String) {
    match name {
        "eval" => {
            let Some(code) = args.get("code").and_then(|v| v.as_str()) else {
                return (true, "ERR: missing 'code' string".into());
            };
            scene.strict_manifold = args.get("strict").and_then(|v| v.as_bool()).unwrap_or(true);
            match eval_script(scene, Dialect::Pipe, code) {
                Ok(obs) => (false, obs.text),
                Err(e) => (true, format!("ERR: {e}")),
            }
        }
        "inspect" => {
            if let Some(topic) = args.get("topic").and_then(|v| v.as_str()).filter(|s| !s.is_empty()) {
                match spec_topic(topic) {
                    Ok(s) => (false, s.to_string()),
                    Err(e) => (true, format!("ERR: {e}")),
                }
            } else {
                (false, scene.observe(0.0, None).text)
            }
        }
        "tx" => {
            let action = args.get("action").and_then(|v| v.as_str()).unwrap_or("");
            let tag = args.get("tag").and_then(|v| v.as_str()).unwrap_or("default");
            let res: Result<String, String> = match action {
                "checkpoint" => {
                    scene.checkpoint(tag);
                    Ok(format!("OK checkpoint '{tag}' saved (parts={})", scene.part_names().len()))
                }
                "rollback" => scene
                    .rollback(tag)
                    .map(|_| format!("OK rolled back to '{tag}'\n{}", scene.observe(0.0, None).text))
                    .map_err(|e| e.to_string()),
                "undo" => scene
                    .undo()
                    .map(|_| format!("OK undo\n{}", scene.observe(0.0, None).text))
                    .map_err(|e| e.to_string()),
                "reset" => {
                    *scene = Scene::new();
                    Ok("OK scene reset".into())
                }
                _ => Err(format!("unknown tx action '{action}'")),
            };
            match res {
                Ok(msg) => (false, msg),
                Err(e) => (true, format!("ERR: {e}")),
            }
        }
        "export" => {
            let Some(p) = args.get("path").and_then(|v| v.as_str()) else {
                return (true, "ERR: missing 'path'".into());
            };
            let part = args.get("part").and_then(|v| v.as_str());
            let path = PathBuf::from(p);
            let is_png = path
                .extension()
                .and_then(|s| s.to_str())
                .map_or(false, |s| s.eq_ignore_ascii_case("png"));
            let is_scene = args.get("scene").and_then(|v| v.as_bool()).unwrap_or(false);
            if is_scene {
                match scene.export_scene_glb_bytes(true) {
                    Ok(bytes) => match std::fs::write(&path, &bytes) {
                        Ok(()) => (false, format!("OK exported multi-node scene '{p}' ({} bytes, parts={})", bytes.len(), scene.part_names().len())),
                        Err(e) => (true, format!("ERR: {e}")),
                    },
                    Err(e) => (true, format!("ERR: {e}")),
                }
            } else if let (true, Some(view)) = (is_png, args.get("view").and_then(|v| v.as_str())) {
                let sz = args.get("size").and_then(|v| v.as_u64()).map(|s| s as u32);
                let t0 = std::time::Instant::now();
                match render_camera(scene, part, view, sz, &path) {
                    Ok(w) => (false, format!("OK rendered camera view '{p}' [{:.0}ms]{w}", t0.elapsed().as_secs_f64() * 1000.0)),
                    Err(e) => (true, format!("ERR: {e}")),
                }
            } else if is_png {
                let sz = args.get("size").and_then(|v| v.as_u64()).unwrap_or(512) as usize;
                let t0 = std::time::Instant::now();
                match scene.render_preview(&path, part, sz) {
                    Ok(()) => (
                        false,
                        format!("OK rendered {sz}x{sz} quad preview '{p}' [{:.2}ms]", t0.elapsed().as_secs_f64() * 1000.0),
                    ),
                    Err(e) => (true, format!("ERR: {e}")),
                }
            } else {
                match scene.export(&path, part) {
                    Ok(inv) => (
                        false,
                        format!(
                            "OK exported '{p}' V={} F={} WT={} NM={} vol={:.3}",
                            inv.verts, inv.faces, inv.watertight, inv.non_manifold_edges, inv.volume
                        ),
                    ),
                    Err(e) => (true, format!("ERR: {e}")),
                }
            }
        }
        other => (true, format!("ERR: unknown tool '{other}'")),
    }
}

/// One-camera render for `export(path="x.png", view="key=value ...")`: the CLI's camera flags
/// without dashes, plus `clip=NAME`, `t=SECONDS` and `in_place=true` for rigged parts.
fn render_camera(scene: &Scene, part: Option<&str>, view: &str, size: Option<u32>, path: &std::path::Path) -> Result<String, String> {
    use forma_core::view::{png_bytes, render_view, ViewOpts};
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
    let mesh = scene.merged_mesh(part).map_err(|e| e.to_string())?;
    let mesh = match (&mesh.skin, clip.is_some() || t.is_some()) {
        (Some(skin), true) => {
            let ci = match &clip {
                Some(n) => Some(skin.rig.clip_index(n).ok_or_else(|| format!("no clip matching '{n}'"))?),
                None => (!skin.rig.clips.is_empty()).then_some(0),
            };
            forma_core::skin::posed(&mesh, ci, t.unwrap_or(0.0), in_place)?
        }
        (None, true) => return Err("clip/t given but the part has no rig".into()),
        _ => mesh,
    };
    let (img, warns) = render_view(&[&mesh], &opts)?;
    std::fs::write(path, png_bytes(&img)).map_err(|e| format!("write {}: {e}", path.display()))?;
    Ok(warns.iter().map(|w| format!("\nWARN: {w}")).collect())
}

fn main() {
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut out = io::BufWriter::new(stdout.lock());
    let mut scene = Scene::new();

    for line in stdin.lock().lines() {
        let Ok(line) = line else { break };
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
                let _ = writeln!(out, "{err}");
                let _ = out.flush();
                continue;
            }
        };

        let id = req.get("id").cloned();
        let method = req.get("method").and_then(|v| v.as_str()).unwrap_or("");

        // Notifications have no id -> no response
        if id.is_none() {
            continue;
        }
        let id = id.unwrap();

        let resp = match method {
            "initialize" => json!({
                "jsonrpc": "2.0",
                "id": id,
                "result": {
                    "protocolVersion": "2024-11-05",
                    "capabilities": { "tools": {} },
                    "serverInfo": { "name": "forma-mcp", "version": env!("CARGO_PKG_VERSION") }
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
                let (is_err, text) = handle_tool_call(&mut scene, name, &args);
                json!({
                    "jsonrpc": "2.0",
                    "id": id,
                    "result": {
                        "content": [{ "type": "text", "text": text }],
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

        let _ = writeln!(out, "{resp}");
        let _ = out.flush();
    }
}
