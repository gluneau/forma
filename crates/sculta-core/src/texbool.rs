//! Booleans and mirroring that keep an imported mesh's UVs and materials.
//!
//! Booleans run the regular CSG engine with every source face given a unique lineage, so each
//! output face knows the source triangle it lies in; its UVs are then interpolated from that
//! triangle. Faces contributed by the tool (cut caps, intersect walls) get a [`CapStyle`].

use crate::boolean::{boolean_batch, BoolOp, LineageSafeGuard};
use crate::math::Vec3;
use crate::mesh::{Material, PolyMesh};
use smallvec::SmallVec;
use std::collections::HashMap;

/// How faces that come from the tool (caps) are coloured on a textured mesh.
#[derive(Debug, Clone, PartialEq)]
pub enum CapStyle {
    /// Keep the tool's own material if it has one, else [`CapStyle::Nearest`].
    Auto,
    /// Each connected cap takes the material and the (single) atlas colour of the nearest cut face.
    Nearest,
    /// Every cap takes the material and atlas colour of the mesh surface nearest this point.
    At(Vec3),
    /// A flat, untextured colour.
    Color([f32; 3]),
}

const TOOL_LINEAGE: u64 = 1 << 48;

/// True when every face of `m` carries one UV per corner (the case [`textured_boolean`] preserves).
pub fn has_uvs(m: &PolyMesh) -> bool {
    !m.faces.is_empty() && m.faces.iter().all(|f| f.uvs.len() == f.verts.len())
}

/// Barycentric coordinates of `p` projected onto triangle (a, b, c).
fn bary(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> [f64; 3] {
    let (v0, v1, v2) = (b - a, c - a, p - a);
    let (d00, d01, d11) = (v0.dot(v0), v0.dot(v1), v1.dot(v1));
    let (d20, d21) = (v2.dot(v0), v2.dot(v1));
    let den = d00 * d11 - d01 * d01;
    if den.abs() < 1e-30 {
        return [1.0, 0.0, 0.0];
    }
    let v = (d11 * d20 - d01 * d21) / den;
    let w = (d00 * d21 - d01 * d20) / den;
    [1.0 - v - w, v, w]
}

/// Source-side lookup: each source face as triangles of (positions, uvs).
/// One source triangle: corner positions and corner UVs.
type SrcTri = ([Vec3; 3], [[f32; 2]; 3]);

struct SourceUv {
    tris: Vec<SmallVec<[SrcTri; 2]>>,
    mats: Vec<u16>,
}

impl SourceUv {
    fn new(m: &PolyMesh) -> Self {
        let tris = (0..m.faces.len())
            .map(|fi| {
                let f = &m.faces[fi];
                m.triangulate_face_corners(fi)
                    .into_iter()
                    .map(|[a, b, c]| ([a, b, c].map(|k| m.verts[f.verts[k]]), [a, b, c].map(|k| f.uvs[k])))
                    .collect()
            })
            .collect();
        Self { tris, mats: m.faces.iter().map(|f| f.mat_id).collect() }
    }

    /// UV of point `p` on source face `fi` (the sub-triangle that contains it best).
    fn uv_at(&self, fi: usize, p: Vec3) -> [f32; 2] {
        let mut best = (f64::NEG_INFINITY, [0.0f32; 2]);
        for (pos, uv) in &self.tris[fi] {
            let w = bary(p, pos[0], pos[1], pos[2]);
            let inside = w[0].min(w[1]).min(w[2]);
            if inside > best.0 {
                let u = (w[0] * uv[0][0] as f64 + w[1] * uv[1][0] as f64 + w[2] * uv[2][0] as f64) as f32;
                let v = (w[0] * uv[0][1] as f64 + w[1] * uv[1][1] as f64 + w[2] * uv[2][1] as f64) as f32;
                best = (inside, [u, v]);
            }
        }
        best.1
    }

    /// Nearest source face to `p` and the UV there.
    fn nearest(&self, p: Vec3) -> (usize, [f32; 2]) {
        let mut best = (f64::INFINITY, 0usize, Vec3::ZERO);
        for (fi, tris) in self.tris.iter().enumerate() {
            for (pos, _) in tris {
                let q = closest_on_tri(p, pos[0], pos[1], pos[2]);
                let d = (q - p).len_sq();
                if d < best.0 {
                    best = (d, fi, q);
                }
            }
        }
        (best.1, self.uv_at(best.1, best.2))
    }
}

/// Closest point to `p` on triangle (a, b, c).
fn closest_on_tri(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> Vec3 {
    let (ab, ac, ap) = (b - a, c - a, p - a);
    let (d1, d2) = (ab.dot(ap), ac.dot(ap));
    if d1 <= 0.0 && d2 <= 0.0 {
        return a;
    }
    let bp = p - b;
    let (d3, d4) = (ab.dot(bp), ac.dot(bp));
    if d3 >= 0.0 && d4 <= d3 {
        return b;
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        return a + ab * (d1 / (d1 - d3));
    }
    let cp = p - c;
    let (d5, d6) = (ab.dot(cp), ac.dot(cp));
    if d6 >= 0.0 && d5 <= d6 {
        return c;
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        return a + ac * (d2 / (d2 - d6));
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        return b + (c - b) * ((d4 - d3) / ((d4 - d3) + (d5 - d6)));
    }
    let den = 1.0 / (va + vb + vc);
    a + ab * (vb * den) + ac * (vc * den)
}

/// Boolean of `a` with `tools` that keeps `a`'s UVs and materials when `a` is fully UV-mapped
/// (otherwise identical to [`boolean_batch`]). Tool faces in the result are coloured by `cap`.
pub fn textured_boolean(a: &PolyMesh, tools: &[PolyMesh], op: BoolOp, b_name: Option<&str>, op_id: u32, cap: &CapStyle) -> Result<PolyMesh, String> {
    if !has_uvs(a) {
        return boolean_batch(a, tools, op, b_name, op_id);
    }
    let src = SourceUv::new(a);
    let tool_lineages: Vec<u64> = tools.iter().flat_map(|t| t.faces.iter().map(|f| f.lineage)).collect();
    let cap_lineage = tool_lineages.first().copied().unwrap_or(0);
    let exact = match (op, tool_box(tools)) {
        (BoolOp::Intersect | BoolOp::Difference, Some((lo, hi))) => box_clip(a, &src, lo, hi, op == BoolOp::Intersect, cap_lineage, op_id)
            .filter(|(m, _)| {
                let inv = crate::invariants::MeshInvariants::compute(m);
                inv.watertight && inv.consistent_winding && inv.non_manifold_edges == 0
            }),
        _ => None,
    };
    let (mut out, cap_faces) = match exact {
        Some((mut m, caps)) => {
            // The box's own material (if any) goes on its caps, as the general boolean does.
            if let Some(mt) = tools[0].faces.first().and_then(|f| tools[0].materials.get(f.mat_id as usize)) {
                let id = m.add_material(mt.clone());
                for &fi in &caps {
                    m.faces[fi].mat_id = id;
                }
            }
            (m, caps)
        }
        None => {
            let mut a2 = a.clone();
            for (fi, f) in a2.faces.iter_mut().enumerate() {
                f.lineage = fi as u64 + 1;
            }
            let mut base = 0u64;
            let tools2: Vec<PolyMesh> = tools
                .iter()
                .map(|t| {
                    let mut t = t.clone();
                    for f in t.faces.iter_mut() {
                        f.lineage = TOOL_LINEAGE + base;
                        base += 1;
                    }
                    t
                })
                .collect();
            let mut out = {
                let _guard = LineageSafeGuard::new();
                boolean_batch(&a2, &tools2, op, b_name, op_id)?
            };
            let n_src = a.faces.len() as u64;
            let mut cap_faces: Vec<usize> = Vec::new();
            for fi in 0..out.faces.len() {
                let l = out.faces[fi].lineage;
                if (1..=n_src).contains(&l) {
                    let s = (l - 1) as usize;
                    let uvs: Vec<[f32; 2]> = out.faces[fi].verts.iter().map(|&v| src.uv_at(s, out.verts[v])).collect();
                    out.faces[fi].uvs = uvs;
                    out.faces[fi].mat_id = src.mats[s];
                    out.faces[fi].lineage = a.faces[s].lineage;
                } else {
                    out.faces[fi].lineage = tool_lineages.get((l.saturating_sub(TOOL_LINEAGE)) as usize).copied().unwrap_or(cap_lineage);
                    cap_faces.push(fi);
                }
            }
            (out, cap_faces)
        }
    };
    color_caps(&mut out, &cap_faces, &src, tools.iter().any(|t| !t.materials.is_empty()), cap);
    out.smooth_angle_deg = a.smooth_angle_deg;
    out.weighted_normals = a.weighted_normals;
    Ok(out)
}

/// Give tool-made faces a material and a single atlas UV per connected cap.
fn color_caps(out: &mut PolyMesh, caps: &[usize], src: &SourceUv, tool_has_mats: bool, style: &CapStyle) {
    if caps.is_empty() {
        return;
    }
    let flat = |out: &mut PolyMesh, fi: usize, mat: u16, uv: [f32; 2]| {
        let n = out.faces[fi].verts.len();
        out.faces[fi].mat_id = mat;
        out.faces[fi].uvs = vec![uv; n];
    };
    match style {
        CapStyle::Auto if tool_has_mats => {
            for &fi in caps {
                let mat = out.faces[fi].mat_id;
                flat(out, fi, mat, [0.0, 0.0]);
            }
            return;
        }
        CapStyle::Color(c) => {
            let id = out.add_material(Material { name: "cap".into(), color: [c[0], c[1], c[2], 1.0], metallic: 0.0, roughness: 0.9, ..Default::default() });
            for &fi in caps {
                flat(out, fi, id, [0.0, 0.0]);
            }
            return;
        }
        CapStyle::At(p) => {
            let (sf, uv) = src.nearest(*p);
            for &fi in caps {
                flat(out, fi, src.mats[sf], uv);
            }
            return;
        }
        _ => {}
    }
    // Nearest: connected caps (sharing vertices), each coloured from the cut face nearest its centre.
    let is_cap: std::collections::HashSet<usize> = caps.iter().copied().collect();
    let mut v_faces: HashMap<usize, Vec<usize>> = HashMap::new();
    for (fi, f) in out.faces.iter().enumerate() {
        for &v in &f.verts {
            v_faces.entry(v).or_default().push(fi);
        }
    }
    let mut seen: std::collections::HashSet<usize> = std::collections::HashSet::new();
    for &start in caps {
        if !seen.insert(start) {
            continue;
        }
        let (mut comp, mut stack, mut ring) = (Vec::new(), vec![start], std::collections::BTreeSet::new());
        while let Some(fi) = stack.pop() {
            comp.push(fi);
            for &v in &out.faces[fi].verts {
                for &g in &v_faces[&v] {
                    if is_cap.contains(&g) {
                        if seen.insert(g) {
                            stack.push(g);
                        }
                    } else {
                        ring.insert(g);
                    }
                }
            }
        }
        let centre = |fi: usize| {
            let f = &out.faces[fi];
            f.verts.iter().fold(Vec3::ZERO, |a, &v| a + out.verts[v]) * (1.0 / f.verts.len() as f64)
        };
        let c = comp.iter().fold(Vec3::ZERO, |a, &fi| a + centre(fi)) * (1.0 / comp.len() as f64);
        let (mat, uv) = match ring.iter().min_by(|&&x, &&y| (centre(x) - c).len_sq().total_cmp(&(centre(y) - c).len_sq())) {
            Some(&r) => {
                let f = &out.faces[r];
                let n = f.uvs.len().max(1) as f32;
                (f.mat_id, [f.uvs.iter().map(|t| t[0]).sum::<f32>() / n, f.uvs.iter().map(|t| t[1]).sum::<f32>() / n])
            }
            None => {
                let (sf, uv) = src.nearest(c);
                (src.mats[sf], uv)
            }
        };
        for fi in comp {
            flat(out, fi, mat, uv);
        }
    }
}

/// Keep one half of `mesh` (the `keep_negative` side of the plane `axis` = 0) and mirror it onto
/// the other, welded at the plane. UVs and materials are kept (the copy reuses them, mirrored).
pub fn mirror_keep(mesh: &PolyMesh, axis: char, keep_negative: bool, op_id: u32) -> Result<PolyMesh, String> {
    let k = match axis.to_ascii_lowercase() {
        'x' => 0,
        'y' => 1,
        'z' => 2,
        _ => return Err(format!("invalid mirror axis '{axis}' (use x, y, z)")),
    };
    let get = |p: Vec3| [p.x, p.y, p.z][k];
    let sign = if keep_negative { 1.0 } else { -1.0 }; // keep where sign * coord <= 0
    let bb = mesh.aabb();
    let eps = 1e-7 * (bb.max - bb.min).len().max(1e-9);
    let dist: Vec<f64> = mesh.verts.iter().map(|&p| {
        let d = sign * get(p);
        if d.abs() <= eps { 0.0 } else { d }
    }).collect();
    let with_uv = has_uvs(mesh);

    // Clip every face to the kept half; edge crossings are shared between neighbouring faces.
    let mut out = PolyMesh::new();
    out.materials = mesh.materials.clone();
    out.smooth_angle_deg = mesh.smooth_angle_deg;
    out.weighted_normals = mesh.weighted_normals;
    let mut vmap: HashMap<usize, usize> = HashMap::new();
    let mut cross: HashMap<(usize, usize), usize> = HashMap::new();
    let snap = |mut p: Vec3, on_plane: bool| {
        if on_plane {
            match k {
                0 => p.x = 0.0,
                1 => p.y = 0.0,
                _ => p.z = 0.0,
            }
        }
        p
    };
    type HalfFace = (SmallVec<[usize; 4]>, Vec<[f32; 2]>, u16, SmallVec<[crate::mesh::Tag; 2]>, u64);
    let mut half: Vec<HalfFace> = Vec::new();
    for (fi, f) in mesh.faces.iter().enumerate() {
        for tri in mesh.triangulate_face_corners(fi) {
            let corners: Vec<(usize, [f32; 2])> = tri.iter().map(|&c| (f.verts[c], if with_uv { f.uvs[c] } else { [0.0, 0.0] })).collect();
            let mut poly: Vec<(usize, [f32; 2])> = Vec::with_capacity(4);
            for i in 0..3 {
                let (a, ua) = corners[i];
                let (b, ub) = corners[(i + 1) % 3];
                let (da, db) = (dist[a], dist[b]);
                if da <= 0.0 {
                    let id = *vmap.entry(a).or_insert_with(|| out.add_vert(snap(mesh.verts[a], da == 0.0)));
                    poly.push((id, ua));
                }
                if (da < 0.0 && db > 0.0) || (da > 0.0 && db < 0.0) {
                    let t = da / (da - db);
                    let key = (a.min(b), a.max(b));
                    let id = *cross.entry(key).or_insert_with(|| {
                        let p = mesh.verts[a] + (mesh.verts[b] - mesh.verts[a]) * t;
                        out.add_vert(snap(p, true))
                    });
                    let tf = t as f32;
                    poly.push((id, [ua[0] + (ub[0] - ua[0]) * tf, ua[1] + (ub[1] - ua[1]) * tf]));
                }
            }
            for j in 1..poly.len().saturating_sub(1) {
                let tri = [poly[0], poly[j], poly[j + 1]];
                if tri[0].0 == tri[1].0 || tri[1].0 == tri[2].0 || tri[0].0 == tri[2].0 {
                    continue;
                }
                half.push((SmallVec::from_slice(&tri.map(|c| c.0)), tri.iter().map(|c| c.1).collect(), f.mat_id, f.tags.clone(), f.lineage));
            }
        }
    }
    // Faces lying in the plane would meet their own mirror image: drop them.
    let on_plane = |v: usize, out: &PolyMesh| get(out.verts[v]) == 0.0;
    half.retain(|(vs, ..)| !vs.iter().all(|&v| on_plane(v, &out)));
    if half.is_empty() {
        return Err("mirror: nothing on the kept side of the plane".into());
    }
    // Mirrored copy: plane vertices are shared, the rest reflected.
    let n_half = out.verts.len();
    let mut refl: Vec<usize> = Vec::with_capacity(n_half);
    for v in 0..n_half {
        let r = if on_plane(v, &out) {
            v
        } else {
            let mut p = out.verts[v];
            match k {
                0 => p.x = -p.x,
                1 => p.y = -p.y,
                _ => p.z = -p.z,
            }
            out.add_vert(p)
        };
        refl.push(r);
    }
    for (vs, uvs, mat, tags, lineage) in &half {
        for mirrored in [false, true] {
            let (mut verts, mut uv): (SmallVec<[usize; 4]>, Vec<[f32; 2]>) = if mirrored { (vs.iter().map(|&v| refl[v]).collect(), uvs.clone()) } else { (vs.clone(), uvs.clone()) };
            if mirrored {
                verts.reverse();
                uv.reverse();
            }
            let fi = out.add_face_with_tags(verts, op_id, Some(*lineage), tags);
            out.faces[fi].mat_id = *mat;
            if with_uv {
                out.faces[fi].uvs = uv;
            }
        }
    }
    out.compact_unused_verts();
    Ok(out)
}

// ---------------------------------------------------------------- exact box clip

#[inline]
fn comp(p: Vec3, k: usize) -> f64 {
    match k {
        0 => p.x,
        1 => p.y,
        _ => p.z,
    }
}

#[inline]
fn set_comp(p: &mut Vec3, k: usize, c: f64) {
    match k {
        0 => p.x = c,
        1 => p.y = c,
        _ => p.z = c,
    }
}

/// The box a single tool mesh is, when it is an axis-aligned box.
fn tool_box(tools: &[PolyMesh]) -> Option<(Vec3, Vec3)> {
    let [t] = tools else { return None };
    let bb = t.aabb();
    let ext = bb.max - bb.min;
    if ext.x <= 0.0 || ext.y <= 0.0 || ext.z <= 0.0 || t.faces.len() < 6 {
        return None;
    }
    let tol = 1e-9 * ext.len();
    let on = |v: f64, lo: f64, hi: f64| (v - lo).abs() <= tol || (v - hi).abs() <= tol;
    let used: std::collections::HashSet<usize> = t.faces.iter().flat_map(|f| f.verts.iter().copied()).collect();
    used.iter()
        .all(|&v| {
            let p = t.verts[v];
            on(p.x, bb.min.x, bb.max.x) && on(p.y, bb.min.y, bb.max.y) && on(p.z, bb.min.z, bb.max.z)
        })
        .then_some((bb.min, bb.max))
}

/// Ray-parity point-in-mesh test against `m`'s triangles.
fn inside_mesh(m: &PolyMesh, p: Vec3) -> bool {
    let dir = Vec3::new(0.5773, 0.5774, 0.5775);
    let mut hits = 0usize;
    for fi in 0..m.faces.len() {
        for [a, b, c] in m.triangulate_face(fi) {
            let (v0, v1, v2) = (m.verts[a], m.verts[b], m.verts[c]);
            let (e1, e2) = (v1 - v0, v2 - v0);
            let h = dir.cross(e2);
            let det = e1.dot(h);
            if det.abs() < 1e-15 {
                continue;
            }
            let s = p - v0;
            let u = s.dot(h) / det;
            if !(0.0..=1.0).contains(&u) {
                continue;
            }
            let q = s.cross(e1);
            let v = dir.dot(q) / det;
            if v < 0.0 || u + v > 1.0 {
                continue;
            }
            if e2.dot(q) / det > 0.0 {
                hits += 1;
            }
        }
    }
    hits % 2 == 1
}

/// Exact clip of a closed triangle mesh by an axis-aligned box: keep what is inside (intersect)
/// or outside (cut), and close every opening with flat caps in the box faces. Triangles are split
/// conformingly by the box planes, so the kept surface needs no welding; caps are triangulated
/// from the opening's own vertices. Returns the mesh and its cap faces, or None when the case is
/// not supported (the caller then uses the general boolean).
fn box_clip(a: &PolyMesh, src: &SourceUv, lo: Vec3, hi: Vec3, keep_inside: bool, cap_lineage: u64, op_id: u32) -> Option<(PolyMesh, Vec<usize>)> {
    let bb = a.aabb();
    let eps = 1e-9 * (bb.max - bb.min).len().max(1e-9);
    let mut verts = a.verts.clone();
    let mut tris: Vec<([usize; 3], usize)> = Vec::with_capacity(a.faces.len() * 2);
    for fi in 0..a.faces.len() {
        for t in a.triangulate_face(fi) {
            tris.push((t, fi));
        }
    }
    // Box faces: (axis, value, is_max). Only planes that pass through the mesh split it.
    let faces: Vec<(usize, f64, bool)> = (0..3).flat_map(|k| [(k, comp(lo, k), false), (k, comp(hi, k), true)]).collect();
    let active: Vec<bool> = faces.iter().map(|&(k, c, _)| c > comp(bb.min, k) + eps && c < comp(bb.max, k) - eps).collect();
    for (fidx, &(k, c, _)) in faces.iter().enumerate() {
        if !active[fidx] {
            continue;
        }
        for p in verts.iter_mut() {
            if (comp(*p, k) - c).abs() <= eps {
                set_comp(p, k, c);
            }
        }
        let mut cross: HashMap<(usize, usize), usize> = HashMap::new();
        let mut next = Vec::with_capacity(tris.len() + tris.len() / 8);
        for (t, s) in tris {
            let d = t.map(|v| comp(verts[v], k) - c);
            if d.iter().all(|&x| x >= 0.0) || d.iter().all(|&x| x <= 0.0) {
                next.push((t, s));
                continue;
            }
            let (mut pos, mut neg): (SmallVec<[usize; 4]>, SmallVec<[usize; 4]>) = (SmallVec::new(), SmallVec::new());
            for i in 0..3 {
                let (va, vb, da, db) = (t[i], t[(i + 1) % 3], d[i], d[(i + 1) % 3]);
                if da >= 0.0 {
                    pos.push(va);
                }
                if da <= 0.0 {
                    neg.push(va);
                }
                if (da > 0.0 && db < 0.0) || (da < 0.0 && db > 0.0) {
                    let key = (va.min(vb), va.max(vb));
                    let id = *cross.entry(key).or_insert_with(|| {
                        let (p0, p1) = (verts[key.0], verts[key.1]);
                        let (d0, d1) = (comp(p0, k) - c, comp(p1, k) - c);
                        let mut p = p0 + (p1 - p0) * (d0 / (d0 - d1));
                        set_comp(&mut p, k, c);
                        verts.push(p);
                        verts.len() - 1
                    });
                    pos.push(id);
                    neg.push(id);
                }
            }
            for poly in [pos, neg] {
                for j in 1..poly.len().saturating_sub(1) {
                    next.push(([poly[0], poly[j], poly[j + 1]], s));
                }
            }
        }
        tris = next;
    }

    // Keep whole triangles by the cell they fall in.
    let in_box = |p: Vec3| (0..3).all(|k| comp(p, k) > comp(lo, k) && comp(p, k) < comp(hi, k));
    let mut kept: Vec<([usize; 3], usize)> = Vec::with_capacity(tris.len());
    for (t, s) in tris {
        let ctr = (verts[t[0]] + verts[t[1]] + verts[t[2]]) * (1.0 / 3.0);
        if faces.iter().enumerate().any(|(i, &(k, c, _))| active[i] && (comp(ctr, k) - c).abs() <= eps) {
            return None; // a triangle lies in a box face: coplanar case, leave it to the general boolean
        }
        if in_box(ctr) == keep_inside {
            kept.push((t, s));
        }
    }
    let mut half: HashMap<(usize, usize), u32> = HashMap::with_capacity(kept.len() * 3);
    for (t, _) in &kept {
        for i in 0..3 {
            *half.entry((t[i], t[(i + 1) % 3])).or_default() += 1;
        }
    }
    if half.values().any(|&n| n > 1) {
        return None;
    }
    // Cap edges run opposite to the opening's half-edges; sort them into box faces.
    let within = |p: Vec3, k: usize| (0..3).filter(|&j| j != k).all(|j| comp(p, j) >= comp(lo, j) - eps && comp(p, j) <= comp(hi, j) + eps);
    let mut by_face: Vec<Vec<(usize, usize)>> = vec![Vec::new(); 6];
    for &(x, y) in half.keys() {
        if half.contains_key(&(y, x)) {
            continue;
        }
        let (pa, pb) = (verts[x], verts[y]);
        let hit: SmallVec<[usize; 2]> = (0..6)
            .filter(|&i| {
                let (k, c, _) = faces[i];
                active[i] && comp(pa, k) == c && comp(pb, k) == c && within(pa, k) && within(pb, k)
            })
            .collect();
        if hit.len() != 1 {
            return None;
        }
        by_face[hit[0]].push((y, x));
    }

    let mut corner_ids: HashMap<[bool; 3], usize> = HashMap::new();
    let mut cap_tris: Vec<[usize; 3]> = Vec::new();
    for (fidx, &(k, c, is_max)) in faces.iter().enumerate() {
        if !active[fidx] {
            continue;
        }
        let (u, v) = ((k + 1) % 3, (k + 2) % 3);
        // Cap outward normal is +e_k (s = 1) or -e_k (s = -1); flipping v makes every cap CCW in 2D.
        let s = if is_max == keep_inside { 1.0 } else { -1.0 };
        let to2 = |p: Vec3| (comp(p, u), s * comp(p, v));
        let (u0, u1) = (comp(lo, u), comp(hi, u));
        let (v0, v1) = if s > 0.0 { (comp(lo, v), comp(hi, v)) } else { (-comp(hi, v), -comp(lo, v)) };
        // CCW corners in 2D and their 3D box corner keys.
        let corners2 = [(u0, v0), (u1, v0), (u1, v1), (u0, v1)];
        let corner_id = |q: (f64, f64), verts: &mut Vec<Vec3>, ids: &mut HashMap<[bool; 3], usize>| {
            let mut p = Vec3::ZERO;
            set_comp(&mut p, k, c);
            set_comp(&mut p, u, q.0);
            set_comp(&mut p, v, s * q.1);
            let key = [0, 1, 2].map(|j| comp(p, j) == comp(hi, j));
            *ids.entry(key).or_insert_with(|| {
                verts.push(p);
                verts.len() - 1
            })
        };
        let border_t = |q: (f64, f64)| -> Option<f64> {
            let (du, dv) = (u1 - u0, v1 - v0);
            if (q.1 - v0).abs() <= eps {
                Some((q.0 - u0) / du)
            } else if (q.0 - u1).abs() <= eps {
                Some(1.0 + (q.1 - v0) / dv)
            } else if (q.1 - v1).abs() <= eps {
                Some(2.0 + (u1 - q.0) / du)
            } else if (q.0 - u0).abs() <= eps {
                Some(3.0 + (v1 - q.1) / dv)
            } else {
                None
            }
        };
        let edges = &by_face[fidx];
        let mut next: HashMap<usize, usize> = HashMap::with_capacity(edges.len());
        let mut has_in: std::collections::HashSet<usize> = std::collections::HashSet::new();
        for &(x, y) in edges {
            if next.insert(x, y).is_some() || !has_in.insert(y) {
                return None; // pinched opening
            }
        }
        // Open chains run from the face border to the face border.
        let mut chains: Vec<Vec<usize>> = Vec::new();
        let mut used: std::collections::HashSet<usize> = std::collections::HashSet::new();
        let mut starts: Vec<usize> = next.keys().copied().filter(|x| !has_in.contains(x)).collect();
        starts.sort_unstable();
        for st in starts {
            let mut ch = vec![st];
            used.insert(st);
            let mut cur = st;
            while let Some(&n) = next.get(&cur) {
                ch.push(n);
                used.insert(n);
                cur = n;
            }
            chains.push(ch);
        }
        let mut loops: Vec<Vec<usize>> = Vec::new();
        let mut keys: Vec<usize> = next.keys().copied().collect();
        keys.sort_unstable();
        for st in keys {
            if used.contains(&st) {
                continue;
            }
            let mut lp = Vec::new();
            let mut cur = st;
            while used.insert(cur) {
                lp.push(cur);
                cur = next[&cur];
            }
            if cur != st {
                return None;
            }
            loops.push(lp);
        }
        if chains.is_empty() {
            // The face border is wholly inside or wholly outside the mesh.
            let mut mid = Vec3::ZERO;
            set_comp(&mut mid, k, c);
            set_comp(&mut mid, u, 0.5 * (u0 + u1));
            set_comp(&mut mid, v, s * v0);
            if inside_mesh(a, mid) {
                loops.push(corners2.iter().map(|&q| corner_id(q, &mut verts, &mut corner_ids)).collect());
            }
        } else {
            // Join each chain's end to the next chain start counter-clockwise along the border.
            let mut t_start = Vec::with_capacity(chains.len());
            let mut t_end = Vec::with_capacity(chains.len());
            for ch in &chains {
                t_start.push(border_t(to2(verts[ch[0]]))?);
                t_end.push(border_t(to2(verts[*ch.last().expect("chains are non-empty")]))?);
            }
            let mut done = vec![false; chains.len()];
            for first in 0..chains.len() {
                if done[first] {
                    continue;
                }
                let mut lp: Vec<usize> = Vec::new();
                let mut ci = first;
                while !done[ci] {
                    done[ci] = true;
                    lp.extend_from_slice(&chains[ci]);
                    let te = t_end[ci];
                    let (nj, dist) = (0..chains.len())
                        .map(|j| (j, (t_start[j] - te).rem_euclid(4.0)))
                        .min_by(|x, y| x.1.total_cmp(&y.1))?;
                    for step in 1..=4 {
                        let tc = (te.floor() + step as f64).rem_euclid(4.0);
                        let dc = (tc - te).rem_euclid(4.0);
                        if dc > 0.0 && dc < dist {
                            lp.push(corner_id(corners2[tc as usize % 4], &mut verts, &mut corner_ids));
                        }
                    }
                    ci = nj;
                }
                if ci != first {
                    return None;
                }
                loops.push(lp);
            }
        }
        // Triangulate: CCW loops are outlines, CW loops are holes inside the smallest outline around them.
        let pts = |lp: &[usize], verts: &[Vec3]| lp.iter().map(|&i| to2(verts[i])).collect::<Vec<_>>();
        let mut outers: Vec<(Vec<usize>, f64, Vec<Vec<usize>>)> = Vec::new();
        let mut holes: Vec<Vec<usize>> = Vec::new();
        for lp in loops {
            let ar = crate::curves::poly_area_2d(&pts(&lp, &verts));
            if ar > 0.0 {
                outers.push((lp, ar, Vec::new()));
            } else if ar < 0.0 {
                holes.push(lp);
            }
        }
        for h in holes {
            let q = to2(verts[h[0]]);
            let host = outers
                .iter()
                .enumerate()
                .filter(|(_, (o, _, _))| point_in_poly(q, &pts(o, &verts)))
                .min_by(|x, y| x.1 .1.total_cmp(&y.1 .1))
                .map(|(i, _)| i)?;
            outers[host].2.push(h);
        }
        for (outer, _, hs) in outers {
            let ring = bridge_holes(outer, hs, &verts, &to2)?;
            let p2 = pts(&ring, &verts);
            for [x, y, z] in crate::curves::ear_clip_2d(&p2, &ring) {
                cap_tris.push([x, y, z]);
            }
        }
    }

    let mut out = PolyMesh::new();
    out.verts = verts;
    out.materials = a.materials.clone();
    for (t, s) in &kept {
        let f = &a.faces[*s];
        let fi = out.add_face_with_tags(SmallVec::from_slice(t), op_id, Some(f.lineage), &f.tags);
        out.faces[fi].mat_id = src.mats[*s];
        out.faces[fi].uvs = t.iter().map(|&v| src.uv_at(*s, out.verts[v])).collect();
    }
    let first_cap = out.faces.len();
    for t in cap_tris {
        out.add_face_with_tags(SmallVec::from_slice(&t), op_id, Some(cap_lineage), &[]);
    }
    let caps: Vec<usize> = (first_cap..out.faces.len()).collect();
    out.compact_unused_verts();
    Some((out, caps))
}

fn point_in_poly(q: (f64, f64), poly: &[(f64, f64)]) -> bool {
    let mut inside = false;
    let n = poly.len();
    for i in 0..n {
        let (a, b) = (poly[i], poly[(i + 1) % n]);
        if (a.1 > q.1) != (b.1 > q.1) && q.0 < a.0 + (q.1 - a.1) * (b.0 - a.0) / (b.1 - a.1) {
            inside = !inside;
        }
    }
    inside
}

/// Splice CW holes into a CCW outline through mutually visible vertex pairs (rightmost hole first).
fn bridge_holes(outer: Vec<usize>, mut holes: Vec<Vec<usize>>, verts: &[Vec3], to2: &dyn Fn(Vec3) -> (f64, f64)) -> Option<Vec<usize>> {
    let p = |i: usize| to2(verts[i]);
    let max_u = |h: &Vec<usize>| h.iter().map(|&i| p(i).0).fold(f64::NEG_INFINITY, f64::max);
    holes.sort_by(|x, y| max_u(y).total_cmp(&max_u(x)));
    let mut ring = outer;
    for hi in 0..holes.len() {
        let h = &holes[hi];
        let hs = (0..h.len()).max_by(|&x, &y| p(h[x]).0.total_cmp(&p(h[y]).0))?;
        let hp = p(h[hs]);
        let blocked = |q: (f64, f64)| {
            let crosses = |lp: &[usize]| (0..lp.len()).any(|e| crate::curves::segs_properly_intersect(hp, q, p(lp[e]), p(lp[(e + 1) % lp.len()])));
            crosses(&ring) || holes[hi..].iter().any(|lp| crosses(lp))
        };
        let mut cand: Vec<usize> = (0..ring.len()).collect();
        cand.sort_by(|&x, &y| {
            let (a, b) = (p(ring[x]), p(ring[y]));
            ((a.0 - hp.0).powi(2) + (a.1 - hp.1).powi(2)).total_cmp(&((b.0 - hp.0).powi(2) + (b.1 - hp.1).powi(2)))
        });
        let oi = cand.into_iter().find(|&i| !blocked(p(ring[i])))?;
        let mut spliced = Vec::with_capacity(ring.len() + h.len() + 2);
        spliced.extend_from_slice(&ring[..=oi]);
        spliced.extend(h[hs..].iter().chain(h[..=hs].iter()).copied());
        spliced.push(ring[oi]);
        spliced.extend_from_slice(&ring[oi + 1..]);
        ring = spliced;
    }
    Some(ring)
}
