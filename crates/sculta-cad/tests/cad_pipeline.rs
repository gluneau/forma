//! End-to-end integration tests for `sculta-cad`:
//! 1. Sculta -> analytic STEP AP214 -> `sculta-cad` STEP inspect & import roundtrip (units, assembly, colors, analytic tags)
//! 2. NURBS Coons & rational surface evaluation + tessellation
//! 3. Subtractive CNC DFM audit (machinable flange vs deep narrow bore + sharp corners)
//! 4. ISO 286 clearance/transition/interference fits + ISO metric fastener hardware table
//! 5. Parametric slider schema extraction, bounded overrides, drift diffs & re-evaluation
//! 6. Spatial grounding: point-at-the-part analytic surface probe + Named Spots rebuild survival
//! 7. JSON-RPC 2.0 MCP server tool dispatch

use sculta_cad::{
    apply_param_overrides, audit_cnc_scene, compute_iso_fit, eval_with_params, extract_params,
    import_step_bytes, inspect_step_bytes, list_metric_fasteners, lookup_metric_fastener, mcp,
    probe_scene_surface, verify_anchors, AnchorStatus, CncCheckStatus, CncMachine, CncMaterial,
    CncOptions, FitClass, NamedAnchor, NurbsSurface, NurbsTessOptions, ProbedSurfaceKind,
};
use sculta_core::math::Vec3;
use sculta_core::Scene;
use sculta_lang::{eval_script, Dialect};
use serde_json::json;
use std::collections::BTreeMap;

#[test]
fn step_analytic_export_and_import_roundtrip_preserves_colors_and_assembly() {
    let script = r#"
units("mm")
base = box(40, 30, 10)
  | cut(cyl(5, 20, segs=32))
  | mat("steel", color=(0.55, 0.65, 0.78))
pin = cyl(4.5, 18, segs=32)
  | move(0, 0, 4)
  | mat("brass", color=(0.85, 0.72, 0.30))
"#;
    let mut scene = Scene::new();
    eval_script(&mut scene, Dialect::Pipe, script).expect("eval script");

    let step_bytes = scene.export_scene_bytes("step").expect("export STEP");
    let summary = inspect_step_bytes(&step_bytes).expect("inspect STEP");
    assert_eq!(summary.unit, "mm");
    assert_eq!(summary.solids.len(), 2);
    assert!(
        !summary.assembly.is_empty(),
        "multi-part STEP should contain assembly links"
    );
    assert!(
        summary.total_surfaces.get("Plane").copied().unwrap_or(0) >= 6,
        "expected analytic Plane faces in STEP, got {:?}",
        summary.total_surfaces
    );
    assert!(
        summary
            .total_surfaces
            .get("Cylinder")
            .copied()
            .unwrap_or(0)
            >= 2,
        "expected analytic Cylinder faces in STEP, got {:?}",
        summary.total_surfaces
    );
    assert!(
        summary.colors.len() >= 2,
        "expected AP214 COLOUR_RGB materials in STEP"
    );

    let imported = import_step_bytes(&step_bytes).expect("import STEP");
    assert_eq!(imported.scene.part_names().len(), 2);
    for name in imported.scene.part_names() {
        let mesh = imported.scene.get_part(&name).expect("part mesh");
        assert!(mesh.faces.len() >= 6, "imported part '{name}' has faces");
        assert!(
            !mesh.surfaces.is_empty(),
            "imported part '{name}' should preserve AnalyticSurface table"
        );
    }
}

#[test]
fn nurbs_coons_patch_evaluates_and_tessellates() {
    let patch = NurbsSurface::coons_patch(
        &[
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(5.0, 0.0, 2.0),
            Vec3::new(10.0, 0.0, 0.0),
        ],
        &[
            Vec3::new(0.0, 10.0, 0.0),
            Vec3::new(5.0, 10.0, 2.0),
            Vec3::new(10.0, 10.0, 0.0),
        ],
        &[
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(0.0, 5.0, 1.0),
            Vec3::new(0.0, 10.0, 0.0),
        ],
        &[
            Vec3::new(10.0, 0.0, 0.0),
            Vec3::new(10.0, 5.0, 1.0),
            Vec3::new(10.0, 10.0, 0.0),
        ],
    )
    .expect("build Coons NURBS patch");

    let (mid, n) = patch.eval_point_and_normal(0.5, 0.5);
    assert!((mid.x - 5.0).abs() < 1e-6);
    assert!((mid.y - 5.0).abs() < 1e-6);
    assert!(mid.z > 1.0, "dome midpoint should arch upward, got {}", mid.z);
    assert!(n.z.abs() > 0.9, "midpoint normal should point near ±Z");

    let mesh = patch
        .tessellate(NurbsTessOptions {
            u_segs: 8,
            v_segs: 8,
            ..Default::default()
        })
        .expect("tessellate NURBS patch");
    assert_eq!(mesh.verts.len(), 81);
    assert!(mesh.faces.len() == 64 || mesh.faces.len() == 128);
}

#[test]
fn cnc_dfm_audits_bore_aspect_ratio_and_clean_flange() {
    let clean_script = r#"
units("mm")
plate = box(60, 40, 10) | cut(cyl(5.0, 20, segs=32))
"#;
    let mut clean_scene = Scene::new();
    eval_script(&mut clean_scene, Dialect::Pipe, clean_script).expect("eval clean plate");
    let clean_reports = audit_cnc_scene(
        &clean_scene,
        CncOptions {
            machine: CncMachine::ThreeAxis,
            material: CncMaterial::Alu6061,
            min_endmill_radius_mm: 1.0,
            scale_to_mm: 1.0,
        },
    )
    .expect("audit clean");
    assert_eq!(clean_reports.len(), 1);
    assert_ne!(
        clean_reports[0].overall,
        CncCheckStatus::Fail,
        "clean 10 mm flange with O10 bore should pass"
    );

    let deep_bore_script = r#"
units("mm")
block = box(30, 30, 40) | cut(cyl(1.5, 50, segs=32))
"#;
    let mut deep_scene = Scene::new();
    eval_script(&mut deep_scene, Dialect::Pipe, deep_bore_script).expect("eval deep bore");
    let deep_reports = audit_cnc_scene(&deep_scene, CncOptions::default()).expect("audit deep");
    let bore_check = deep_reports[0]
        .checks
        .iter()
        .find(|c| c.id == "bore_depth_ratio")
        .expect("bore_depth_ratio check");
    assert_eq!(
        bore_check.status,
        CncCheckStatus::Fail,
        "40 mm deep O3 mm bore (L/D=13.3x) must fail bore_depth_ratio"
    );
    assert_eq!(deep_reports[0].overall, CncCheckStatus::Fail);
}

#[test]
fn iso_286_fits_and_metric_fasteners() {
    let clearance = compute_iso_fit(20.0, "H7", "g6").expect("H7/g6");
    assert_eq!(clearance.fit_class, FitClass::Clearance);
    assert!(clearance.min_clearance_um > 0.0);

    let transition = compute_iso_fit(20.0, "H7", "k6").expect("H7/k6");
    assert_eq!(transition.fit_class, FitClass::Transition);

    let interference = compute_iso_fit(20.0, "H7", "p6").expect("H7/p6");
    assert_eq!(interference.fit_class, FitClass::Interference);
    assert!(interference.max_clearance_um < 0.0);

    let m3 = lookup_metric_fastener("m3").expect("M3 spec");
    assert!((m3.tap_drill_mm - 2.5).abs() < 1e-6);
    assert!((m3.clearance_normal_mm - 3.4).abs() < 1e-6);
    assert!(list_metric_fasteners().len() >= 9);
}

#[test]
fn parametric_schema_extraction_bounds_and_override_eval() {
    let script = r#"
units("mm")
width = 50.0    # [20..120, step=1] mm: Outer flange width
bore_r = 6.0    # [2..20, step=0.5] mm: Center bore radius
thick = 8.0     # [4..25] mm: Plate thickness

flange = box(width, 30, thick) | cut(cyl(bore_r, thick * 2, segs=32))
"#;
    let schema = extract_params(script);
    assert_eq!(schema.params.len(), 3);
    assert_eq!(schema.params[0].name, "width");
    assert_eq!(schema.params[0].min, Some(20.0));
    assert_eq!(schema.params[0].max, Some(120.0));
    assert_eq!(schema.params[0].step, Some(1.0));
    assert_eq!(schema.params[0].unit.as_deref(), Some("mm"));

    // Out-of-bounds override must be rejected when enforce_bounds=true.
    let mut bad = BTreeMap::new();
    bad.insert("width".to_string(), 250.0);
    assert!(apply_param_overrides(script, &bad, true).is_err());

    // Valid override updates geometry dimensions accurately.
    let mut good = BTreeMap::new();
    good.insert("width".to_string(), 80.0);
    good.insert("bore_r".to_string(), 10.0);
    let res = eval_with_params(script, &good, true, true).expect("eval overrides");
    assert!(res.schema.params[0].drifted);
    let mesh = res.scene.get_part("flange").expect("flange part");
    let inv = sculta_core::MeshInvariants::compute(mesh);
    let dx = inv.bbox_max[0] - inv.bbox_min[0];
    assert!((dx - 80.0).abs() < 1e-3, "expected width 80.0, got {dx}");
}

#[test]
fn spatial_surface_probe_and_named_anchor_verification() {
    let v1_script = r#"
units("mm")
plate = box(40, 40, 10) | cut(cyl(8.0, 20, segs=32))
"#;
    let mut scene_v1 = Scene::new();
    eval_script(&mut scene_v1, Dialect::Pipe, v1_script).expect("eval v1");

    // Probe a point right next to the inner cylindrical bore wall at (+8, 0, 0).
    let bore_hit = probe_scene_surface(&scene_v1, [7.9, 0.0, 0.0], None).expect("probe bore");
    match bore_hit.surface {
        ProbedSurfaceKind::Cylinder {
            diameter,
            concave_bore,
            ..
        } => {
            assert!((diameter - 16.0).abs() < 1e-2, "expected O16 bore, got {diameter}");
            assert!(concave_bore, "inner hole should be classified as concave_bore");
        }
        other => panic!("expected Cylinder bore surface, got {other:?}"),
    }

    // Attach Named Spots on the top face (z=5) and bore wall (x=8, z=0), then rebuild thicker.
    let anchors = vec![
        NamedAnchor {
            name: "top_datum".into(),
            part: Some("plate".into()),
            point: [15.0, 0.0, 5.0],
            expected_normal: Some([0.0, 0.0, 1.0]),
        },
        NamedAnchor {
            name: "bore_wall".into(),
            part: Some("plate".into()),
            point: [8.0, 0.0, 0.0],
            expected_normal: None,
        },
    ];
    let v1_checks = verify_anchors(&scene_v1, &anchors, 0.25, 4.0, 10.0);
    assert_eq!(v1_checks[0].status, AnchorStatus::OnSurface);
    assert_eq!(v1_checks[1].status, AnchorStatus::OnSurface);

    // Rebuild with narrower plate (x spans -10..+10) and larger bore (r=9):
    // top_datum at x=15 is now 5 mm outside the plate (Detached); bore_wall moved 1 mm (Drifted)!
    let v2_script = r#"
units("mm")
plate = box(20, 40, 10) | cut(cyl(9.0, 20, segs=32))
"#;
    let mut scene_v2 = Scene::new();
    eval_script(&mut scene_v2, Dialect::Pipe, v2_script).expect("eval v2");
    let v2_checks = verify_anchors(&scene_v2, &anchors, 0.25, 4.5, 10.0);
    assert_eq!(v2_checks[0].status, AnchorStatus::Detached);
    assert_eq!(v2_checks[1].status, AnchorStatus::Drifted);
}

#[test]
fn mcp_jsonrpc_lists_tools_and_executes_cad_calls() {
    let list_req = json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/list"
    });
    let list_resp = mcp::handle_request(&list_req).expect("tools/list response");
    let tools = list_resp["result"]["tools"]
        .as_array()
        .expect("tools array");
    assert_eq!(tools.len(), 6);

    let fit_req = json!({
        "jsonrpc": "2.0",
        "id": 2,
        "method": "tools/call",
        "params": {
            "name": "cad_iso_fit",
            "arguments": { "nominal_mm": 12.0, "hole": "H7", "shaft": "g6" }
        }
    });
    let fit_resp = mcp::handle_request(&fit_req).expect("cad_iso_fit response");
    assert_eq!(fit_resp["result"]["isError"], json!(false));
    let txt = fit_resp["result"]["content"][0]["text"]
        .as_str()
        .expect("text content");
    assert!(txt.contains("H7/g6"));
    assert!(txt.contains("clearance"));
}

#[test]
fn cli_binary_fit_and_hardware_json_succeed() {
    let bin = env!("CARGO_BIN_EXE_sculta-cad");

    let fit_out = std::process::Command::new(bin)
        .args(["fit", "20", "H7", "g6", "--json"])
        .output()
        .expect("run sculta-cad fit");
    assert!(fit_out.status.success());
    let fit_json: serde_json::Value =
        serde_json::from_slice(&fit_out.stdout).expect("valid fit JSON");
    assert_eq!(fit_json["fit_class"], "clearance");

    let hw_out = std::process::Command::new(bin)
        .args(["hardware", "M4", "--json"])
        .output()
        .expect("run sculta-cad hardware");
    assert!(hw_out.status.success());
    let hw_json: serde_json::Value =
        serde_json::from_slice(&hw_out.stdout).expect("valid hardware JSON");
    assert_eq!(hw_json["size"], "M4");
    assert_eq!(hw_json["tap_drill_mm"], 3.3);
}

#[test]
fn mcp_root_limits_reads_writes_and_load() {
    use std::path::PathBuf;
    let base = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("cad_mcp_root_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    let root = base.join("root");
    let outside = base.join("outside");
    std::fs::create_dir_all(&root).unwrap();
    std::fs::create_dir_all(&outside).unwrap();
    let tet = "v 0 0 0\nv 10 0 0\nv 0 10 0\nv 0 0 10\nf 1 3 2\nf 1 2 4\nf 1 4 3\nf 2 3 4\n";
    std::fs::write(root.join("tet.obj"), tet).unwrap();
    std::fs::write(outside.join("tet.obj"), tet).unwrap();
    std::fs::write(outside.join("part.sculta"), "p = box(10, 10, 10)\n").unwrap();
    std::fs::write(
        outside.join("part.step"),
        "ISO-10303-21;\nEND-ISO-10303-21;\n",
    )
    .unwrap();
    let p = |d: &PathBuf, f: &str| d.join(f).to_str().unwrap().to_string();
    let roots = vec![std::fs::canonicalize(&root).unwrap()];
    let call = |name: &str, args: serde_json::Value| -> (bool, String) {
        let req = json!({ "jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": { "name": name, "arguments": args } });
        let resp = mcp::handle_request_with_roots(&req, &roots).expect("response");
        (
            resp["result"]["isError"].as_bool().unwrap(),
            resp["result"]["content"][0]["text"]
                .as_str()
                .unwrap()
                .to_string(),
        )
    };
    let script = "p = box(10, 10, 10)";
    let refused = [
        call(
            "cad_params",
            json!({ "input": script, "out": p(&outside, "a.glb") }),
        ),
        call(
            "cad_params",
            json!({ "input": script, "out": p(&root, "../outside/b.glb") }),
        ),
        call(
            "cad_params",
            json!({ "input": p(&outside, "part.sculta"), "out": p(&root, "c.glb") }),
        ),
        call(
            "cad_import_step",
            json!({ "input": p(&outside, "part.step"), "out": p(&root, "d.glb") }),
        ),
        call(
            "cad_import_step",
            json!({ "input": "ISO-10303-21;\nEND-ISO-10303-21;", "out": p(&outside, "e.glb") }),
        ),
        call(
            "cad_inspect_step",
            json!({ "input": p(&outside, "part.step") }),
        ),
        call("cad_cnc_check", json!({ "input": p(&outside, "tet.obj") })),
        call(
            "cad_probe",
            json!({ "input": format!("p = load(\"{}\")", p(&outside, "tet.obj")), "point": [1, 1, 0] }),
        ),
        call(
            "cad_params",
            json!({ "input": format!("p = load(\"{}\")", p(&outside, "tet.obj")), "out": p(&root, "f.glb") }),
        ),
    ];
    for (i, (is_err, text)) in refused.iter().enumerate() {
        assert!(*is_err, "call {} should be refused: {text}", i + 1);
        assert!(
            text.contains("outside the allowed --root"),
            "call {}: {text}",
            i + 1
        );
    }
    let mut outside_files: Vec<_> = std::fs::read_dir(&outside)
        .unwrap()
        .map(|e| e.unwrap().file_name().into_string().unwrap())
        .collect();
    outside_files.sort();
    assert_eq!(
        outside_files,
        ["part.sculta", "part.step", "tet.obj"],
        "nothing may be written outside the root"
    );
    assert!(
        std::fs::read_dir(&root).unwrap().count() == 1,
        "refused calls must write nothing"
    );

    // Everything inside the root still works, load() included.
    let (is_err, text) = call(
        "cad_params",
        json!({ "input": format!("p = load(\"{}\")", p(&root, "tet.obj")), "out": p(&root, "g.glb") }),
    );
    assert!(!is_err, "{text}");
    assert!(root.join("g.glb").is_file());
    let (is_err, text) = call("cad_cnc_check", json!({ "input": p(&root, "tet.obj") }));
    assert!(!is_err, "{text}");

    // Without a root the server keeps its unrestricted behaviour.
    let req = json!({ "jsonrpc": "2.0", "id": 1, "method": "tools/call",
        "params": { "name": "cad_params", "arguments": { "input": script, "out": p(&outside, "h.glb") } } });
    let resp = mcp::handle_request(&req).unwrap();
    assert_eq!(resp["result"]["isError"], json!(false), "{resp}");
    assert!(outside.join("h.glb").is_file());

    // A mistyped flag must fail instead of starting an unrestricted server.
    let typo = std::process::Command::new(env!("CARGO_BIN_EXE_sculta-cad"))
        .args(["--mcp", "--roots", root.to_str().unwrap()])
        .env_remove("SCULTA_MCP_ROOT")
        .stdin(std::process::Stdio::null())
        .output()
        .unwrap();
    assert_eq!(typo.status.code(), Some(2));
    let _ = std::fs::remove_dir_all(&base);
}
