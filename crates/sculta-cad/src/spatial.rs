//! Spatial grounding for CAD assemblies: point-at-the-part surface probing and
//! persistent Named Spot anchor verification across parametric rebuilds.
//!
//! Powered by `sculta-core`'s exact [`AnalyticSurface`] tags so clicking or querying any 3D
//! point immediately identifies whether the surface is planar, cylindrical (with exact bore/boss
//! diameter and axis), conical, spherical, toroidal, or freeform — and verifying named surface
//! anchors after a parametric edit immediately detects when a surface drifted or disappeared.

use crate::{CadError, Result};
use sculta_core::analytic::AnalyticSurface;
use sculta_core::math::Vec3;
use sculta_core::{PolyMesh, Scene};
use serde::{Deserialize, Serialize};

/// Classified geometric surface at a probed point.
#[derive(Debug, Clone, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ProbedSurfaceKind {
    Plane {
        normal: [f64; 3],
    },
    Cylinder {
        diameter: f64,
        radius: f64,
        axis: [f64; 3],
        origin: [f64; 3],
        concave_bore: bool,
    },
    Cone {
        apex: [f64; 3],
        axis: [f64; 3],
        half_angle_deg: f64,
        concave: bool,
    },
    Sphere {
        center: [f64; 3],
        diameter: f64,
        radius: f64,
        concave: bool,
    },
    Torus {
        center: [f64; 3],
        axis: [f64; 3],
        major_diameter: f64,
        minor_diameter: f64,
        concave: bool,
    },
    Freeform {
        normal: [f64; 3],
    },
}

/// Result of probing the closest surface to a 3D query point.
#[derive(Debug, Clone, Serialize)]
pub struct SurfaceProbeResult {
    pub part: String,
    pub face_index: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub face_tag: Option<String>,
    pub query_point: [f64; 3],
    pub closest_point: [f64; 3],
    pub distance: f64,
    pub normal: [f64; 3],
    pub surface: ProbedSurfaceKind,
}

/// A named surface anchor ("Named Spot") attached to a model feature so rebuilds can verify
/// whether the underlying surface stayed attached.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NamedAnchor {
    pub name: String,
    #[serde(default)]
    pub part: Option<String>,
    pub point: [f64; 3],
    #[serde(default)]
    pub expected_normal: Option<[f64; 3]>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum AnchorStatus {
    /// Anchor sits on the target surface within positional and normal tolerances.
    OnSurface,
    /// Anchor still projects onto a nearby face, but its surface moved or tilted past tolerance.
    Drifted,
    /// Target part disappeared or the nearest surface is far from the recorded anchor.
    Detached,
}

/// Verification result for one [`NamedAnchor`] against a rebuilt [`Scene`].
#[derive(Debug, Clone, Serialize)]
pub struct AnchorCheckResult {
    pub name: String,
    pub status: AnchorStatus,
    pub part: Option<String>,
    pub displacement: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub normal_angle_deg: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub closest_point: Option<[f64; 3]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub surface: Option<ProbedSurfaceKind>,
    pub message: String,
}

/// Probe the closest surface across an entire [`Scene`] to `query_point`.
pub fn probe_scene_surface(
    scene: &Scene,
    query_point: [f64; 3],
    part_filter: Option<&str>,
) -> Result<SurfaceProbeResult> {
    let mut best: Option<SurfaceProbeResult> = None;
    for name in scene.part_names() {
        if let Some(filter) = part_filter {
            if name != filter {
                continue;
            }
        }
        let Ok(mesh) = scene.get_part(&name) else {
            continue;
        };
        if let Ok(hit) = probe_mesh_surface(&name, mesh, query_point) {
            let replace = match &best {
                None => true,
                Some(prev) => hit.distance < prev.distance,
            };
            if replace {
                best = Some(hit);
            }
        }
    }
    best.ok_or_else(|| {
        CadError::InvalidGeometry(match part_filter {
            Some(p) => format!("part '{p}' not found or has no faces"),
            None => "scene has no faces to probe".to_string(),
        })
    })
}

/// Probe the closest surface on a single [`PolyMesh`] to `query_point`.
pub fn probe_mesh_surface(
    part_name: &str,
    mesh: &PolyMesh,
    query_point: [f64; 3],
) -> Result<SurfaceProbeResult> {
    if mesh.faces.is_empty() {
        return Err(CadError::InvalidGeometry(format!(
            "part '{part_name}' has no faces"
        )));
    }
    let q = Vec3::new(query_point[0], query_point[1], query_point[2]);
    let mut best_dist_sq = f64::INFINITY;
    let mut best_face = 0usize;
    let mut best_pt = Vec3::ZERO;

    for (fi, face) in mesh.faces.iter().enumerate() {
        if face.verts.len() < 3 {
            continue;
        }
        let p0 = mesh.verts[face.verts[0]];
        for k in 1..face.verts.len() - 1 {
            let p1 = mesh.verts[face.verts[k]];
            let p2 = mesh.verts[face.verts[k + 1]];
            let c = closest_point_on_triangle(q, p0, p1, p2);
            let d2 = (q - c).len_sq();
            if d2 < best_dist_sq {
                best_dist_sq = d2;
                best_face = fi;
                best_pt = c;
            }
        }
    }

    if !best_dist_sq.is_finite() {
        return Err(CadError::InvalidGeometry(format!(
            "part '{part_name}' contains only degenerate faces"
        )));
    }

    let n = mesh.face_normal(best_face);
    let n_unit = if n.len_sq() > 1e-24 {
        n.normalized()
    } else {
        Vec3::Z
    };

    let surface = classify_face_surface(mesh, best_face, n_unit);
    let face_tag = mesh.faces[best_face].tags.first().map(|t| t.to_string());

    Ok(SurfaceProbeResult {
        part: part_name.to_string(),
        face_index: best_face,
        face_tag,
        query_point,
        closest_point: [best_pt.x, best_pt.y, best_pt.z],
        distance: best_dist_sq.sqrt(),
        normal: [n_unit.x, n_unit.y, n_unit.z],
        surface,
    })
}

/// Verify a list of [`NamedAnchor`] spots against a rebuilt [`Scene`].
///
/// - `pos_tol`: maximum surface displacement still considered `OnSurface` (e.g. `0.25` mm)
/// - `detach_tol`: displacement above which the anchor is flagged `Detached` (e.g. `5.0` mm)
/// - `normal_tol_deg`: maximum normal tilt still considered `OnSurface` (e.g. `10.0` deg)
pub fn verify_anchors(
    scene: &Scene,
    anchors: &[NamedAnchor],
    pos_tol: f64,
    detach_tol: f64,
    normal_tol_deg: f64,
) -> Vec<AnchorCheckResult> {
    anchors
        .iter()
        .map(|a| {
            let probe = probe_scene_surface(scene, a.point, a.part.as_deref());
            match probe {
                Err(e) => AnchorCheckResult {
                    name: a.name.clone(),
                    status: AnchorStatus::Detached,
                    part: a.part.clone(),
                    displacement: f64::INFINITY,
                    normal_angle_deg: None,
                    closest_point: None,
                    surface: None,
                    message: format!("anchor '{}' detached: {e}", a.name),
                },
                Ok(hit) => {
                    let normal_angle = a.expected_normal.map(|en| {
                        let a_n = Vec3::new(en[0], en[1], en[2]).normalized();
                        let b_n = Vec3::new(hit.normal[0], hit.normal[1], hit.normal[2]).normalized();
                        a_n.dot(b_n).clamp(-1.0, 1.0).acos().to_degrees()
                    });
                    let normal_ok = normal_angle.map(|deg| deg <= normal_tol_deg).unwrap_or(true);
                    let (status, message) = if hit.distance > detach_tol {
                        (
                            AnchorStatus::Detached,
                            format!(
                                "anchor '{}' is {:.2} units away from nearest surface on '{}'",
                                a.name, hit.distance, hit.part
                            ),
                        )
                    } else if hit.distance > pos_tol || !normal_ok {
                        (
                            AnchorStatus::Drifted,
                            format!(
                                "anchor '{}' drifted {:.2} units{} on '{}'",
                                a.name,
                                hit.distance,
                                normal_angle
                                    .map(|d| format!(" (normal tilt {d:.1}°)"))
                                    .unwrap_or_default(),
                                hit.part
                            ),
                        )
                    } else {
                        (
                            AnchorStatus::OnSurface,
                            format!("anchor '{}' remains attached to '{}'", a.name, hit.part),
                        )
                    };
                    AnchorCheckResult {
                        name: a.name.clone(),
                        status,
                        part: Some(hit.part),
                        displacement: hit.distance,
                        normal_angle_deg: normal_angle,
                        closest_point: Some(hit.closest_point),
                        surface: Some(hit.surface),
                        message,
                    }
                }
            }
        })
        .collect()
}

fn classify_face_surface(mesh: &PolyMesh, face_idx: usize, fallback_normal: Vec3) -> ProbedSurfaceKind {
    if let Some(sref) = mesh.faces[face_idx].surface {
        if let Some(surf) = mesh.surfaces.get(sref.id as usize) {
            return match *surf {
                AnalyticSurface::Plane { normal, .. } => {
                    let n = if !sref.same_sense { -normal } else { normal };
                    ProbedSurfaceKind::Plane {
                        normal: [n.x, n.y, n.z],
                    }
                }
                AnalyticSurface::Cylinder {
                    origin,
                    axis,
                    radius,
                    ..
                } => ProbedSurfaceKind::Cylinder {
                    diameter: radius * 2.0,
                    radius,
                    axis: [axis.x, axis.y, axis.z],
                    origin: [origin.x, origin.y, origin.z],
                    concave_bore: !sref.same_sense,
                },
                AnalyticSurface::Cone {
                    origin,
                    axis,
                    base_radius,
                    semi_angle,
                    ..
                } => {
                    let apex = if semi_angle.tan().abs() > 1e-12 {
                        origin - axis * (base_radius / semi_angle.tan())
                    } else {
                        origin
                    };
                    ProbedSurfaceKind::Cone {
                        apex: [apex.x, apex.y, apex.z],
                        axis: [axis.x, axis.y, axis.z],
                        half_angle_deg: semi_angle.to_degrees(),
                        concave: !sref.same_sense,
                    }
                }
                AnalyticSurface::Sphere { center, radius, .. } => ProbedSurfaceKind::Sphere {
                    center: [center.x, center.y, center.z],
                    diameter: radius * 2.0,
                    radius,
                    concave: !sref.same_sense,
                },
                AnalyticSurface::Torus {
                    center,
                    axis,
                    major_radius,
                    minor_radius,
                    ..
                } => ProbedSurfaceKind::Torus {
                    center: [center.x, center.y, center.z],
                    axis: [axis.x, axis.y, axis.z],
                    major_diameter: major_radius * 2.0,
                    minor_diameter: minor_radius * 2.0,
                    concave: !sref.same_sense,
                },
            };
        }
    }
    ProbedSurfaceKind::Freeform {
        normal: [fallback_normal.x, fallback_normal.y, fallback_normal.z],
    }
}

/// Standard Ericson (Real-Time Collision Detection §5.1.5) closest point on triangle `abc` to `p`.
fn closest_point_on_triangle(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> Vec3 {
    let ab = b - a;
    let ac = c - a;
    let ap = p - a;
    let d1 = ab.dot(ap);
    let d2 = ac.dot(ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return a;
    }

    let bp = p - b;
    let d3 = ab.dot(bp);
    let d4 = ac.dot(bp);
    if d3 >= 0.0 && d4 <= d3 {
        return b;
    }

    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        return a + ab * v;
    }

    let cp = p - c;
    let d5 = ab.dot(cp);
    let d6 = ac.dot(cp);
    if d6 >= 0.0 && d5 <= d6 {
        return c;
    }

    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        return a + ac * w;
    }

    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return b + (c - b) * w;
    }

    let denom = 1.0 / (va + vb + vc);
    let v = vb * denom;
    let w = vc * denom;
    a + ab * v + ac * w
}
