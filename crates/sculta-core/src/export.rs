//! Native exporters: Binary glTF 2.0 (.glb), Wavefront (.obj), Binary (.stl),
//! 3MF (.3mf), faceted STEP (.step/.stp), and Blender (.blend via optional Blender CLI bridge).

use crate::math::Vec3;
use crate::mesh::{Material, PolyMesh};
use crate::units::Unit;
use std::collections::BTreeSet;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

/// Convert a single sRGB channel `[0, 1]` to linear light (IEC 61966-2-1) for glTF 2.0 `baseColorFactor`.
#[inline]
pub(crate) fn srgb_to_linear(c: f32) -> f32 {
    let c = c.clamp(0.0, 1.0);
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

/// Convert a single linear channel `[0, 1]` back to sRGB (IEC 61966-2-1) when importing glTF 2.0 colors.
#[inline]
pub(crate) fn linear_to_srgb(c: f32) -> f32 {
    let c = c.clamp(0.0, 1.0);
    if c <= 0.0031308 {
        c * 12.92
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    }
}

/// Convert sRGB `[r, g, b, a]` (alpha stays linear per glTF 2.0) to linear `[r, g, b, a]`.
#[inline]
pub(crate) fn srgb_rgba_to_linear(rgba: [f32; 4]) -> [f32; 4] {
    [
        srgb_to_linear(rgba[0]),
        srgb_to_linear(rgba[1]),
        srgb_to_linear(rgba[2]),
        rgba[3].clamp(0.0, 1.0),
    ]
}

/// Convert linear `[r, g, b, a]` (alpha stays linear per glTF 2.0) to sRGB `[r, g, b, a]`.
#[inline]
pub(crate) fn linear_rgba_to_srgb(rgba: [f32; 4]) -> [f32; 4] {
    [
        linear_to_srgb(rgba[0]),
        linear_to_srgb(rgba[1]),
        linear_to_srgb(rgba[2]),
        rgba[3].clamp(0.0, 1.0),
    ]
}

/// Build a spec-compliant glTF 2.0 material JSON object from a Sculta `Material`.
/// Converts sRGB `color[0..3]` and `emissive[0..3]` to linear RGB per glTF 2.0,
/// emits `alphaMode: "BLEND"` whenever `color[3] < 1.0`, and records any used KHR
/// material extensions (`KHR_materials_transmission`, `KHR_materials_ior`,
/// `KHR_materials_emissive_strength`) in `used_extensions`.
fn build_gltf_material(
    mat: &Material,
    used_extensions: &mut BTreeSet<&'static str>,
) -> serde_json::Value {
    let base_color = srgb_rgba_to_linear(mat.color);
    let mut obj = serde_json::json!({
        "name": mat.name,
        "pbrMetallicRoughness": {
            "baseColorFactor": base_color,
            "metallicFactor": mat.metallic.clamp(0.0, 1.0),
            "roughnessFactor": mat.roughness.clamp(0.0, 1.0)
        }
    });
    if mat.is_alpha_blended() {
        obj["alphaMode"] = serde_json::json!("BLEND");
    }
    if mat.double_sided {
        obj["doubleSided"] = serde_json::json!(true);
    }
    let mut mat_exts = serde_json::Map::new();
    if mat.has_emissive() {
        let em = [
            srgb_to_linear(mat.emissive[0]),
            srgb_to_linear(mat.emissive[1]),
            srgb_to_linear(mat.emissive[2]),
        ];
        obj["emissiveFactor"] = serde_json::json!(em);
        if (mat.emissive_strength - 1.0).abs() > 1e-4 {
            used_extensions.insert("KHR_materials_emissive_strength");
            mat_exts.insert(
                "KHR_materials_emissive_strength".into(),
                serde_json::json!({ "emissiveStrength": mat.emissive_strength.max(0.0) }),
            );
        }
    }
    let trans = mat.transmission.clamp(0.0, 1.0);
    if trans > 1e-4 {
        used_extensions.insert("KHR_materials_transmission");
        mat_exts.insert(
            "KHR_materials_transmission".into(),
            serde_json::json!({ "transmissionFactor": trans }),
        );
    }
    let ior = mat.ior.clamp(1.0, 3.0);
    if (ior - 1.5).abs() > 1e-4 {
        used_extensions.insert("KHR_materials_ior");
        mat_exts.insert("KHR_materials_ior".into(), serde_json::json!({ "ior": ior }));
    }
    if !mat_exts.is_empty() {
        obj["extensions"] = serde_json::Value::Object(mat_exts);
    }
    obj
}

fn gltf_material_dedup_key(mat: &Material) -> String {
    format!(
        "{}:{:?}:{}:{}:{:?}:{}:{}:{}:{}",
        mat.name,
        mat.color,
        mat.metallic,
        mat.roughness,
        mat.emissive,
        mat.emissive_strength,
        mat.transmission,
        mat.ior,
        mat.double_sided,
    )
}

/// Compute deterministic triplanar box UV coordinates for vertex `p` on a face with normal `n`.
#[inline]
fn triplanar_uv(p: Vec3, n: Vec3) -> [f32; 2] {
    let ax = n.x.abs();
    let ay = n.y.abs();
    let az = n.z.abs();
    if az >= ax && az >= ay {
        [p.x as f32, p.y as f32]
    } else if ax >= ay {
        [p.y as f32, p.z as f32]
    } else {
        [p.x as f32, p.z as f32]
    }
}

#[inline]
fn normalize_f32_unit(n: [f32; 3], fallback: [f32; 3], yup: bool) -> [f32; 3] {
    if n[0].is_finite() && n[1].is_finite() && n[2].is_finite() {
        let l2 = (n[0] as f64) * (n[0] as f64) + (n[1] as f64) * (n[1] as f64) + (n[2] as f64) * (n[2] as f64);
        if l2 > 1e-12 {
            let inv = 1.0 / l2.sqrt();
            return [(n[0] as f64 * inv) as f32, (n[1] as f64 * inv) as f32, (n[2] as f64 * inv) as f32];
        }
    }
    if fallback[0].is_finite() && fallback[1].is_finite() && fallback[2].is_finite() {
        let l2 = (fallback[0] as f64) * (fallback[0] as f64)
            + (fallback[1] as f64) * (fallback[1] as f64)
            + (fallback[2] as f64) * (fallback[2] as f64);
        if l2 > 1e-12 {
            let inv = 1.0 / l2.sqrt();
            return [
                (fallback[0] as f64 * inv) as f32,
                (fallback[1] as f64 * inv) as f32,
                (fallback[2] as f64 * inv) as f32,
            ];
        }
    }
    if yup { [0.0, 1.0, 0.0] } else { [0.0, 0.0, 1.0] }
}

struct PackedGlbPrim {
    gid: usize,
    positions: Vec<[f32; 3]>,
    normals: Vec<[f32; 3]>,
    uvs: Vec<[f32; 2]>,
    colors: Vec<[u16; 4]>,
    indices: Vec<u32>,
    bmin: [f32; 3],
    bmax: [f32; 3],
    /// Mesh vertex of each exported vertex (filled for skinned meshes, which never weld two).
    src: Vec<usize>,
}

/// Build per-material-group compacted, unconditionally welded triangle primitives with
/// strictly unit-length normals for compact, engine-clean glTF 2.0 export.
/// Positions are scaled by `scale` (`unit.meters_per_unit()`) to glTF metres.
/// With `skinned`, vertices are only welded within one mesh vertex so each keeps its influences.
fn pack_glb_primitives(mesh: &PolyMesh, yup: bool, scale: f64, skinned: bool) -> Vec<PackedGlbPrim> {
    let pos_quant = 1e6 / scale.clamp(1e-12, 1.0);
    let conv = |p: Vec3| -> [f32; 3] {
        if yup {
            [p.x as f32, p.z as f32, (-p.y) as f32]
        } else {
            p.to_f32_array()
        }
    };

    let has_mats = !mesh.materials.is_empty();
    let num_groups = if has_mats { mesh.materials.len() } else { 1 };
    let mut group_has_uvs = vec![false; num_groups];
    let mut group_has_colors = vec![false; num_groups];
    let mut group_face_counts = vec![0usize; num_groups];
    for f in &mesh.faces {
        let gid = if has_mats {
            (f.mat_id as usize).min(num_groups - 1)
        } else {
            0
        };
        group_face_counts[gid] += 1;
        if !f.uvs.is_empty() && f.uvs.len() == f.verts.len() {
            group_has_uvs[gid] = true;
        }
        if !f.colors.is_empty() && f.colors.len() == f.verts.len() {
            group_has_colors[gid] = true;
        }
    }
    let (corner_normals_flat, corner_offsets) = mesh.compute_corner_normals_flat();

    // The trailing mesh-vertex index is 0 unless `skinned` (see above).
    type WeldKey = ([i64; 3], [i64; 3], [u32; 2], [u16; 4], usize);

    #[inline]
    fn hash_weld_key(k: &WeldKey) -> u64 {
        let mut h = (k.0[0] as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ (k.0[1] as u64)
                .rotate_left(17)
                .wrapping_mul(0xBF58_476D_1CE4_E5B9)
            ^ (k.0[2] as u64)
                .rotate_left(34)
                .wrapping_mul(0x94D0_49BB_1331_11EB);
        h ^= (k.1[0] as u64).wrapping_mul(0xD6E8_FEB8_6659_FD93)
            ^ (k.1[1] as u64)
                .rotate_left(23)
                .wrapping_mul(0xA076_1D64_78BD_642F)
            ^ (k.1[2] as u64)
                .rotate_left(41)
                .wrapping_mul(0xE703_7ED1_A0B4_28DB);
        h ^= ((k.2[0] as u64) | ((k.2[1] as u64) << 32)).wrapping_mul(0x8EBC_6AF0_9C88_C6E3);
        let col64 = (k.3[0] as u64)
            | ((k.3[1] as u64) << 16)
            | ((k.3[2] as u64) << 32)
            | ((k.3[3] as u64) << 48);
        h ^= col64.wrapping_mul(0x5899_65CC_7537_4CC3);
        h ^= (k.4 as u64).wrapping_mul(0x2545_F491_4F6C_DD1D);
        h ^ (h >> 32)
    }

    struct GroupBuilder {
        positions: Vec<[f32; 3]>,
        normals: Vec<[f32; 3]>,
        uvs: Vec<[f32; 2]>,
        colors: Vec<[u16; 4]>,
        indices: Vec<u32>,
        bmin: [f32; 3],
        bmax: [f32; 3],
        src: Vec<usize>,
        keys: Vec<WeldKey>,
        slots: Vec<u32>,
        mask: usize,
    }

    impl GroupBuilder {
        fn with_face_hint(nf: usize, has_uvs: bool, has_cols: bool) -> Self {
            let v_est = nf * 4;
            let cap = (v_est * 2).next_power_of_two().max(64);
            Self {
                positions: Vec::with_capacity(v_est),
                normals: Vec::with_capacity(v_est),
                uvs: if has_uvs {
                    Vec::with_capacity(v_est)
                } else {
                    Vec::new()
                },
                colors: if has_cols {
                    Vec::with_capacity(v_est)
                } else {
                    Vec::new()
                },
                indices: Vec::with_capacity(nf * 6),
                bmin: [f32::INFINITY; 3],
                bmax: [f32::NEG_INFINITY; 3],
                src: Vec::with_capacity(v_est),
                keys: Vec::with_capacity(v_est),
                slots: vec![u32::MAX; cap],
                mask: cap - 1,
            }
        }

        fn grow_table(&mut self) {
            let new_cap = (self.slots.len() * 2).max(64);
            let new_mask = new_cap - 1;
            let mut new_slots = vec![u32::MAX; new_cap];
            for (id, key) in self.keys.iter().enumerate() {
                let mut pos = (hash_weld_key(key) as usize) & new_mask;
                while new_slots[pos] != u32::MAX {
                    pos = (pos + 1) & new_mask;
                }
                new_slots[pos] = id as u32;
            }
            self.slots = new_slots;
            self.mask = new_mask;
        }
    }

    let mut groups: Vec<GroupBuilder> = (0..num_groups)
        .map(|gid| {
            GroupBuilder::with_face_hint(
                group_face_counts[gid],
                group_has_uvs[gid],
                group_has_colors[gid],
            )
        })
        .collect();

    for (fi, f) in mesh.faces.iter().enumerate() {
        let raw_n = mesh.face_normal(fi);
        let gid = if has_mats { (f.mat_id as usize).min(num_groups - 1) } else { 0 };
        let emit_group_uvs = group_has_uvs[gid];
        let emit_group_colors = group_has_colors[gid];
        let grp = &mut groups[gid];
        let has_face_uvs = f.uvs.len() == f.verts.len();
        let has_face_colors = f.colors.len() == f.verts.len();
        let cn = &corner_normals_flat[corner_offsets[fi]..corner_offsets[fi + 1]];

        for [ca, cb, cc] in mesh.triangulate_face_corners(fi) {
            let va = mesh.verts[f.verts[ca]];
            let vb = mesh.verts[f.verts[cb]];
            let vc = mesh.verts[f.verts[cc]];
            let tri_n = (vb - va).cross(vc - va).normalized();
            let fallback_n = if tri_n.len_sq() > 1e-18 {
                conv(tri_n)
            } else {
                conv(raw_n)
            };
            let proj_n = if raw_n.len_sq() > 1e-18 {
                raw_n
            } else if tri_n.len_sq() > 1e-18 {
                tri_n
            } else {
                cn[ca]
            };

            let mut tri_idx = [0u32; 3];
            for (slot, ci) in [ca, cb, cc].into_iter().enumerate() {
                let vi = f.verts[ci];
                let v = mesh.verts[vi] * scale;
                let p = conv(v);
                let n = normalize_f32_unit(conv(cn[ci]), fallback_n, yup);
                let uv_opt = if emit_group_uvs {
                    let uv = if has_face_uvs {
                        let u = f.uvs[ci];
                        [
                            if u[0].is_finite() { u[0] } else { 0.0 },
                            if u[1].is_finite() { u[1] } else { 0.0 },
                        ]
                    } else {
                        triplanar_uv(v, proj_n)
                    };
                    // glTF's V axis points down; Sculta's unwrap is V-up, so flip it here
                    // (without this every UV triangle arrives mirrored in Blender and other glTF tools).
                    Some([uv[0], 1.0 - uv[1]])
                } else {
                    None
                };
                let col_opt = if emit_group_colors {
                    let rgba = if has_face_colors {
                        let c = f.colors[ci];
                        srgb_rgba_to_linear([
                            if c[0].is_finite() { c[0] } else { 1.0 },
                            if c[1].is_finite() { c[1] } else { 1.0 },
                            if c[2].is_finite() { c[2] } else { 1.0 },
                            if c[3].is_finite() { c[3] } else { 1.0 },
                        ])
                    } else {
                        [1.0, 1.0, 1.0, 1.0]
                    };
                    let q = |x: f32| -> u16 { (x.clamp(0.0, 1.0) * 65535.0).round() as u16 };
                    Some([q(rgba[0]), q(rgba[1]), q(rgba[2]), q(rgba[3])])
                } else {
                    None
                };
                let uv_bits = |x: f32| -> u32 {
                    if x == 0.0 { 0 } else { x.to_bits() }
                };
                let uv_key = match uv_opt {
                    Some(uv) => [uv_bits(uv[0]), uv_bits(uv[1])],
                    None => [0, 0],
                };
                let col_key = col_opt.unwrap_or([0, 0, 0, 0]);
                let key = (
                    [
                        (p[0] as f64 * pos_quant).round() as i64,
                        (p[1] as f64 * pos_quant).round() as i64,
                        (p[2] as f64 * pos_quant).round() as i64,
                    ],
                    [
                        (n[0] as f64 * 1e4).round() as i64,
                        (n[1] as f64 * 1e4).round() as i64,
                        (n[2] as f64 * 1e4).round() as i64,
                    ],
                    uv_key,
                    col_key,
                    if skinned { vi } else { 0 },
                );
                if (grp.keys.len() + 1) * 2 > grp.slots.len() {
                    grp.grow_table();
                }
                let mut pos = (hash_weld_key(&key) as usize) & grp.mask;
                let idx = loop {
                    let entry = grp.slots[pos];
                    if entry == u32::MAX {
                        let id = grp.positions.len() as u32;
                        grp.slots[pos] = id;
                        grp.keys.push(key);
                        for (k, &coord) in p.iter().enumerate() {
                            grp.bmin[k] = grp.bmin[k].min(coord);
                            grp.bmax[k] = grp.bmax[k].max(coord);
                        }
                        grp.positions.push(p);
                        grp.normals.push(n);
                        if let Some(uv) = uv_opt {
                            grp.uvs.push(uv);
                        }
                        if let Some(col) = col_opt {
                            grp.colors.push(col);
                        }
                        grp.src.push(vi);
                        break id;
                    }
                    if grp.keys[entry as usize] == key {
                        break entry;
                    }
                    pos = (pos + 1) & grp.mask;
                };
                tri_idx[slot] = idx;
            }
            if tri_idx[0] != tri_idx[1] && tri_idx[1] != tri_idx[2] && tri_idx[2] != tri_idx[0] {
                grp.indices.extend_from_slice(&tri_idx);
            }
        }
    }

    groups
        .into_iter()
        .enumerate()
        .filter(|(_, g)| !g.indices.is_empty() && !g.positions.is_empty())
        .map(|(gid, g)| PackedGlbPrim {
            gid,
            positions: g.positions,
            normals: g.normals,
            uvs: g.uvs,
            colors: g.colors,
            indices: g.indices,
            bmin: g.bmin,
            bmax: g.bmax,
            src: g.src,
        })
        .collect()
}

/// Serialize a PolyMesh to binary glTF 2.0 (.glb) bytes in memory (zero disk I/O),
/// treating model coordinates as metres.
pub fn write_glb_bytes(mesh: &PolyMesh, yup: bool) -> Result<Vec<u8>, String> {
    write_glb_bytes_with_unit(mesh, yup, Unit::Meter)
}

/// Serialize a PolyMesh to binary glTF 2.0 (.glb) bytes. glTF positions are defined in metres,
/// so vertex positions are scaled from `unit` to metres (normals are unaffected).
pub fn write_glb_bytes_with_unit(mesh: &PolyMesh, yup: bool, unit: Unit) -> Result<Vec<u8>, String> {
    write_named_glb_bytes(mesh, yup, unit, "sculta_mesh")
}

pub(crate) fn write_named_glb_bytes(
    mesh: &PolyMesh,
    yup: bool,
    unit: Unit,
    name: &str,
) -> Result<Vec<u8>, String> {
    let has_mats = !mesh.materials.is_empty();
    let skin = mesh.skin.as_ref().filter(|s| s.joints.len() == mesh.verts.len() && s.weights.len() == mesh.verts.len());
    let prims = pack_glb_primitives(mesh, yup, unit.meters_per_unit(), skin.is_some());
    if prims.is_empty() {
        return Err("cannot export empty mesh to GLB".into());
    }

    let est_bytes: usize = prims
        .iter()
        .map(|p| {
            p.positions.len() * if p.uvs.is_empty() { 24 } else { 32 } + p.indices.len() * 4 + 16
        })
        .sum();
    let mut bin = Vec::with_capacity(est_bytes);
    let mut bviews_json = String::new();
    let mut accs_json = String::new();
    let mut prims_json = String::new();
    let mut bv_idx = 0usize;
    let mut acc_idx = 0usize;
    let mut prim_pos_acc: Vec<usize> = Vec::with_capacity(prims.len());

    for (k, p) in prims.iter().enumerate() {
        while (bin.len() & 3) != 0 {
            bin.push(0);
        }
        let pos_off = bin.len();
        for v in &p.positions {
            bin.extend_from_slice(&v[0].to_le_bytes());
            bin.extend_from_slice(&v[1].to_le_bytes());
            bin.extend_from_slice(&v[2].to_le_bytes());
        }
        let pos_blen = p.positions.len() * 12;

        let nrm_off = bin.len();
        for n in &p.normals {
            bin.extend_from_slice(&n[0].to_le_bytes());
            bin.extend_from_slice(&n[1].to_le_bytes());
            bin.extend_from_slice(&n[2].to_le_bytes());
        }
        let nrm_blen = p.normals.len() * 12;

        let has_uvs = !p.uvs.is_empty();
        let uv_slice = if has_uvs {
            let uv_off = bin.len();
            for uv in &p.uvs {
                bin.extend_from_slice(&uv[0].to_le_bytes());
                bin.extend_from_slice(&uv[1].to_le_bytes());
            }
            Some((uv_off, p.uvs.len() * 8))
        } else {
            None
        };

        let col_slice = if !p.colors.is_empty() {
            let col_off = bin.len();
            for col in &p.colors {
                for &ch in col {
                    bin.extend_from_slice(&ch.to_le_bytes());
                }
            }
            Some((col_off, p.colors.len() * 8))
        } else {
            None
        };

        let idx_off = bin.len();
        let use_u16 = p.positions.len() < u16::MAX as usize;
        let (idx_ctype, idx_blen) = if use_u16 {
            for &ix in &p.indices {
                bin.extend_from_slice(&(ix as u16).to_le_bytes());
            }
            (5123u32, p.indices.len() * 2)
        } else {
            for &ix in &p.indices {
                bin.extend_from_slice(&ix.to_le_bytes());
            }
            (5125u32, p.indices.len() * 4)
        };
        while (bin.len() & 3) != 0 {
            bin.push(0);
        }

        if k > 0 {
            bviews_json.push(',');
            accs_json.push(',');
            prims_json.push(',');
        }
        let pos_bv = bv_idx;
        let pos_acc = acc_idx;
        prim_pos_acc.push(pos_acc);
        let nrm_bv = bv_idx + 1;
        let nrm_acc = acc_idx + 1;
        bv_idx += 2;
        acc_idx += 2;

        bviews_json.push_str(&format!(
            r#"{{"buffer":0,"byteOffset":{pos_off},"byteLength":{pos_blen},"target":34962}},{{"buffer":0,"byteOffset":{nrm_off},"byteLength":{nrm_blen},"target":34962}}"#
        ));
        accs_json.push_str(&format!(
            r#"{{"bufferView":{pos_bv},"componentType":5126,"count":{},"type":"VEC3","min":[{},{},{}],"max":[{},{},{}]}},{{"bufferView":{nrm_bv},"componentType":5126,"count":{},"type":"VEC3"}}"#,
            p.positions.len(),
            p.bmin[0], p.bmin[1], p.bmin[2],
            p.bmax[0], p.bmax[1], p.bmax[2],
            p.normals.len(),
        ));

        let uv_acc_opt = if let Some((uv_off, uv_blen)) = uv_slice {
            let uv_bv = bv_idx;
            let uv_acc = acc_idx;
            bv_idx += 1;
            acc_idx += 1;
            bviews_json.push_str(&format!(
                r#",{{"buffer":0,"byteOffset":{uv_off},"byteLength":{uv_blen},"target":34962}}"#
            ));
            accs_json.push_str(&format!(
                r#",{{"bufferView":{uv_bv},"componentType":5126,"count":{},"type":"VEC2"}}"#,
                p.uvs.len(),
            ));
            Some(uv_acc)
        } else {
            None
        };

        let col_acc_opt = if let Some((col_off, col_blen)) = col_slice {
            let col_bv = bv_idx;
            let col_acc = acc_idx;
            bv_idx += 1;
            acc_idx += 1;
            bviews_json.push_str(&format!(
                r#",{{"buffer":0,"byteOffset":{col_off},"byteLength":{col_blen},"target":34962}}"#
            ));
            accs_json.push_str(&format!(
                r#",{{"bufferView":{col_bv},"componentType":5123,"normalized":true,"count":{},"type":"VEC4"}}"#,
                p.colors.len(),
            ));
            Some(col_acc)
        } else {
            None
        };

        let idx_bv = bv_idx;
        let idx_acc = acc_idx;
        bv_idx += 1;
        acc_idx += 1;
        bviews_json.push_str(&format!(
            r#",{{"buffer":0,"byteOffset":{idx_off},"byteLength":{idx_blen},"target":34963}}"#
        ));
        accs_json.push_str(&format!(
            r#",{{"bufferView":{idx_bv},"componentType":{idx_ctype},"count":{},"type":"SCALAR"}}"#,
            p.indices.len(),
        ));

        let mut attrs = format!(r#"{{"POSITION":{pos_acc},"NORMAL":{nrm_acc}"#);
        if let Some(uv_acc) = uv_acc_opt {
            attrs.push_str(&format!(r#","TEXCOORD_0":{uv_acc}"#));
        }
        if let Some(col_acc) = col_acc_opt {
            attrs.push_str(&format!(r#","COLOR_0":{col_acc}"#));
        }
        attrs.push('}');
        if has_mats {
            prims_json.push_str(&format!(
                r#"{{"attributes":{attrs},"indices":{idx_acc},"material":{},"mode":4}}"#,
                p.gid
            ));
        } else {
            prims_json.push_str(&format!(
                r#"{{"attributes":{attrs},"indices":{idx_acc},"mode":4}}"#,
            ));
        }
    }

    // Embedded texture images (deduplicated by shared buffer), each in its own bufferView
    let mut images: Vec<&crate::mesh::Texture> = Vec::new();
    let mut mat_tex: Vec<[Option<usize>; 2]> = Vec::with_capacity(mesh.materials.len());
    if has_mats {
        for mat in &mesh.materials {
            let mut slots = [None, None];
            for (k, tex) in [&mat.base_color_tex, &mat.emissive_tex].into_iter().enumerate() {
                if let Some(t) = tex {
                    let pos = images.iter().position(|e| *e == t).unwrap_or_else(|| {
                        images.push(t);
                        images.len() - 1
                    });
                    slots[k] = Some(pos);
                }
            }
            mat_tex.push(slots);
        }
    }
    let mut image_views: Vec<(usize, usize)> = Vec::with_capacity(images.len()); // (byte_offset, byte_len)
    for t in &images {
        while (bin.len() & 3) != 0 {
            bin.push(0);
        }
        image_views.push((bin.len(), t.data.len()));
        bin.extend_from_slice(&t.data);
    }
    while (bin.len() & 3) != 0 {
        bin.push(0);
    }

    // Skin: joints/weights per primitive, then the rig's nodes, skin and clips (after the images).
    let rig_json = skin.map(|s| {
        let srcs: Vec<&[usize]> = prims.iter().map(|p| p.src.as_slice()).collect();
        crate::skin::write_gltf_rig(s, &srcs, &mut bin, bv_idx + images.len(), acc_idx, yup, unit.meters_per_unit(), name)
    });

    // Escaped JSON string contents (without the quotes), control characters included.
    let json_str = |v: &str| {
        let q = serde_json::to_string(v).unwrap_or_else(|_| "\"\"".to_string());
        q[1..q.len() - 1].to_string()
    };
    let first_image_bv = bv_idx;
    let mut images_json = String::new();
    let mut textures_json = String::new();
    let mut any_webp = false;
    for (i, (t, &(off, len))) in images.iter().zip(image_views.iter()).enumerate() {
        if i > 0 {
            images_json.push(',');
            textures_json.push(',');
        }
        bviews_json.push_str(&format!(r#",{{"buffer":0,"byteOffset":{},"byteLength":{}}}"#, off, len));
        images_json.push_str(&format!(
            r#"{{"bufferView":{},"mimeType":"{}","name":"{}"}}"#,
            first_image_bv + i,
            json_str(&t.mime),
            json_str(&t.name)
        ));
        if t.mime == "image/webp" {
            any_webp = true;
            textures_json.push_str(&format!(r#"{{"sampler":0,"extensions":{{"EXT_texture_webp":{{"source":{i}}}}}}}"#));
        } else {
            textures_json.push_str(&format!(r#"{{"sampler":0,"source":{i}}}"#));
        }
    }

    let mut used_extensions: BTreeSet<&'static str> = BTreeSet::new();
    let mats_json = if has_mats {
        let mats: Vec<serde_json::Value> = mesh
            .materials
            .iter()
            .zip(&mat_tex)
            .map(|(mat, &[base_img, emit_img])| {
                let mut m = build_gltf_material(mat, &mut used_extensions);
                if let Some(t) = base_img {
                    m["pbrMetallicRoughness"]["baseColorTexture"] = serde_json::json!({ "index": t });
                }
                if let Some(t) = emit_img {
                    m["emissiveTexture"] = serde_json::json!({ "index": t });
                }
                m
            })
            .collect();
        let mut s = format!(r#","materials":{}"#, serde_json::Value::Array(mats));
        if !images.is_empty() {
            s.push_str(&format!(
                r#","samplers":[{{"magFilter":9729,"minFilter":9987}}],"images":[{}],"textures":[{}]"#,
                images_json, textures_json
            ));
        }
        s
    } else {
        String::new()
    };
    if any_webp {
        used_extensions.insert("EXT_texture_webp");
    }
    let mut ext_json = String::new();
    if !used_extensions.is_empty() {
        let list: Vec<&str> = used_extensions.into_iter().collect();
        ext_json = format!(r#","extensionsUsed":{}"#, serde_json::json!(list));
    }
    if any_webp {
        ext_json.push_str(r#","extensionsRequired":["EXT_texture_webp"]"#);
    }

    let (mut scene_nodes, mut nodes_json, mut rig_tail) = ("[0]".to_string(), format!(r#"[{{"mesh":0,"name":{}}}]"#, serde_json::json!(name)), String::new());
    if let Some(r) = &rig_json {
        // Primitives have no UV accessor when their material group has no UVs, so find each
        // primitive by its POSITION accessor rather than by a fixed accessor stride.
        for (attrs, pos_acc) in r.attrs.iter().zip(&prim_pos_acc) {
            let at = format!(r#"{{"POSITION":{pos_acc},"#);
            prims_json = prims_json.replacen(&at, &format!(r#"{{"POSITION":{pos_acc}{attrs},"#), 1);
        }
        bviews_json.push_str(&r.bviews);
        accs_json.push_str(&r.accs);
        scene_nodes = r.scene_nodes.clone();
        nodes_json = r.nodes.clone();
        rig_tail = format!("{}{}", r.skins, r.anims);
    }

    let yup_flag = if yup { "true" } else { "false" };
    let name_json = serde_json::json!(name);
    let mut json_bytes = format!(
        r#"{{"asset":{{"version":"2.0","generator":"sculta-core 0.4","extras":{{"sculta_yup":{}}}}}{},"scene":0,"scenes":[{{"nodes":{}}}],"nodes":{},"meshes":[{{"name":{name_json},"primitives":[{}]}}]{}{},"buffers":[{{"byteLength":{}}}],"bufferViews":[{}],"accessors":[{}]}}"#,
        yup_flag,
        ext_json,
        scene_nodes,
        nodes_json,
        prims_json,
        mats_json,
        rig_tail,
        bin.len(),
        bviews_json,
        accs_json,
    )
    .into_bytes();
    while json_bytes.len() % 4 != 0 {
        json_bytes.push(b' ');
    }

    let total_len = 12 + 8 + json_bytes.len() + 8 + bin.len();
    let mut out = Vec::with_capacity(total_len);
    // GLB Header
    out.extend_from_slice(&0x46546C67u32.to_le_bytes()); // "glTF"
    out.extend_from_slice(&2u32.to_le_bytes());          // version 2
    out.extend_from_slice(&(total_len as u32).to_le_bytes());
    // JSON Chunk
    out.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
    out.extend_from_slice(&0x4E4F534Au32.to_le_bytes()); // "JSON"
    out.extend_from_slice(&json_bytes);
    // BIN Chunk
    out.extend_from_slice(&(bin.len() as u32).to_le_bytes());
    out.extend_from_slice(&0x004E4942u32.to_le_bytes()); // "BIN\0"
    out.extend_from_slice(&bin);
    Ok(out)
}

/// Export several named parts as one glTF 2.0 scene (`.glb`). Textures, skins and animation
/// clips are kept (see [`write_scene_glb_bytes_with_options`]).
pub fn write_scene_glb_bytes(
    nodes: &[(&str, &std::sync::Arc<PolyMesh>, [f64; 3])],
    yup: bool,
) -> Result<Vec<u8>, String> {
    write_scene_glb_bytes_with_unit(nodes, yup, Unit::Meter)
}

/// Multi-node glTF export with positions and node translations scaled from `unit` to metres.
/// Automatically runs O(V) structural/geometric deduplication (`deduplicate_scene_nodes`) so
/// translated, rotated, or scaled copies share a single glTF mesh buffer.
pub fn write_scene_glb_bytes_with_unit(
    nodes: &[(&str, &std::sync::Arc<PolyMesh>, [f64; 3])],
    yup: bool,
    unit: Unit,
) -> Result<Vec<u8>, String> {
    use crate::instancing::{GlbSceneOptions, SceneExportNode, Trs};
    let wrapped: Vec<SceneExportNode<'_>> = nodes
        .iter()
        .map(|&(name, mesh, trans)| SceneExportNode {
            name,
            group: None,
            mesh,
            trs: Trs::from_translation(Vec3::new(trans[0], trans[1], trans[2])),
        })
        .collect();
    let opts = GlbSceneOptions { yup, ..Default::default() };
    write_scene_glb_bytes_with_options(&wrapped, unit, opts)
}

/// Hierarchical multi-node glTF 2.0 export with O(V) structural/geometric deduplication,
/// nested slash-path group nodes, and quantized `int4` packaging policy (`DataInstance`,
/// `EXT_mesh_gpu_instancing`, or spatial-cell GPU instancing).
pub fn write_scene_glb_bytes_with_options(
    nodes: &[crate::instancing::SceneExportNode<'_>],
    unit: Unit,
    opts: crate::instancing::GlbSceneOptions,
) -> Result<Vec<u8>, String> {
    use crate::instancing::{
        choose_scene_pack_strategy, deduplicate_scene_nodes, partition_spatial_cells,
        ClusterPackFeatures, DedupInstance, ScenePackStrategy,
    };
    use std::collections::{BTreeMap, HashMap};

    let k = unit.meters_per_unit();
    if nodes.is_empty() {
        return Err("cannot export empty scene to GLB".into());
    }
    // The instancing packer writes plain primitives; textured or rigged parts go through
    // write_glb_bytes one by one so their images, skins and clips are kept.
    if nodes.iter().any(|n| n.mesh.skin.is_some() || n.mesh.materials.iter().any(|m| m.base_color_tex.is_some() || m.emissive_tex.is_some())) {
        return write_scene_glb_parts(nodes, unit, opts.yup);
    }

    let (prototypes, instances): (Vec<&std::sync::Arc<PolyMesh>>, Vec<DedupInstance<'_>>) =
        if opts.deduplicate {
            let dedup = deduplicate_scene_nodes(nodes);
            (dedup.prototypes, dedup.instances)
        } else {
            let mut protos: Vec<&std::sync::Arc<PolyMesh>> = Vec::new();
            let mut ptr_map: HashMap<usize, usize> = HashMap::new();
            let mut insts: Vec<DedupInstance<'_>> = Vec::with_capacity(nodes.len());
            for n in nodes {
                if n.mesh.faces.is_empty() || n.mesh.verts.is_empty() {
                    continue;
                }
                let ptr = std::sync::Arc::as_ptr(n.mesh) as usize;
                let proto_idx = *ptr_map.entry(ptr).or_insert_with(|| {
                    let id = protos.len();
                    protos.push(n.mesh);
                    id
                });
                insts.push(DedupInstance {
                    name: n.name,
                    group: n.group,
                    proto_idx,
                    trs: n.trs,
                });
            }
            (protos, insts)
        };

    if prototypes.is_empty() || instances.is_empty() {
        return Err("scene had no non-empty meshes to export".into());
    }

    let mut bin: Vec<u8> = Vec::new();
    let mut bviews: Vec<serde_json::Value> = Vec::new();
    let mut accessors: Vec<serde_json::Value> = Vec::new();
    let mut gltf_materials: Vec<serde_json::Value> = Vec::new();
    let mut mat_dedup: HashMap<String, usize> = HashMap::new();
    let mut used_extensions: BTreeSet<&'static str> = BTreeSet::new();
    let mut gltf_meshes: Vec<serde_json::Value> = Vec::new();
    let mut proto_to_gltf_mesh: Vec<Option<usize>> = vec![None; prototypes.len()];

    let mut proto_clusters: Vec<Vec<usize>> = vec![Vec::new(); prototypes.len()];
    for (ii, inst) in instances.iter().enumerate() {
        proto_clusters[inst.proto_idx].push(ii);
    }

    for (pi, arc_mesh) in prototypes.iter().enumerate() {
        let mesh = arc_mesh.as_ref();
        let has_mats = !mesh.materials.is_empty();
        let packed = pack_glb_primitives(mesh, opts.yup, k, false);
        if packed.is_empty() {
            continue;
        }

        let mut prims: Vec<serde_json::Value> = Vec::with_capacity(packed.len());
        for p in &packed {
            while (bin.len() & 3) != 0 { bin.push(0); }
            let pos_off = bin.len();
            for v in &p.positions { for c in v { bin.extend_from_slice(&c.to_le_bytes()); } }
            let pos_bv = bviews.len();
            bviews.push(serde_json::json!({"buffer":0,"byteOffset":pos_off,"byteLength":p.positions.len()*12,"target":34962}));
            let pos_acc = accessors.len();
            accessors.push(serde_json::json!({"bufferView":pos_bv,"componentType":5126,"count":p.positions.len(),"type":"VEC3","min":p.bmin,"max":p.bmax}));

            let nrm_off = bin.len();
            for n in &p.normals { for c in n { bin.extend_from_slice(&c.to_le_bytes()); } }
            let nrm_bv = bviews.len();
            bviews.push(serde_json::json!({"buffer":0,"byteOffset":nrm_off,"byteLength":p.normals.len()*12,"target":34962}));
            let nrm_acc = accessors.len();
            accessors.push(serde_json::json!({"bufferView":nrm_bv,"componentType":5126,"count":p.normals.len(),"type":"VEC3"}));

            let mut attrs = serde_json::json!({"POSITION": pos_acc, "NORMAL": nrm_acc});
            if !p.uvs.is_empty() {
                let uv_off = bin.len();
                for uv in &p.uvs { for c in uv { bin.extend_from_slice(&c.to_le_bytes()); } }
                let uv_bv = bviews.len();
                bviews.push(serde_json::json!({"buffer":0,"byteOffset":uv_off,"byteLength":p.uvs.len()*8,"target":34962}));
                let uv_acc = accessors.len();
                accessors.push(serde_json::json!({"bufferView":uv_bv,"componentType":5126,"count":p.uvs.len(),"type":"VEC2"}));
                attrs["TEXCOORD_0"] = serde_json::json!(uv_acc);
            }
            if !p.colors.is_empty() {
                let col_off = bin.len();
                for col in &p.colors { for &c in col { bin.extend_from_slice(&c.to_le_bytes()); } }
                let col_bv = bviews.len();
                bviews.push(serde_json::json!({"buffer":0,"byteOffset":col_off,"byteLength":p.colors.len()*8,"target":34962}));
                let col_acc = accessors.len();
                accessors.push(serde_json::json!({"bufferView":col_bv,"componentType":5123,"normalized":true,"count":p.colors.len(),"type":"VEC4"}));
                attrs["COLOR_0"] = serde_json::json!(col_acc);
            }

            let ioff = bin.len();
            let use_u16 = p.positions.len() < u16::MAX as usize;
            let (ictype, iblen) = if use_u16 {
                for &ix in &p.indices { bin.extend_from_slice(&(ix as u16).to_le_bytes()); }
                (5123u32, p.indices.len() * 2)
            } else {
                for &ix in &p.indices { bin.extend_from_slice(&ix.to_le_bytes()); }
                (5125u32, p.indices.len() * 4)
            };
            while (bin.len() & 3) != 0 { bin.push(0); }
            let ibv = bviews.len();
            bviews.push(serde_json::json!({"buffer":0,"byteOffset":ioff,"byteLength":iblen,"target":34963}));
            let iacc = accessors.len();
            accessors.push(serde_json::json!({"bufferView":ibv,"componentType":ictype,"count":p.indices.len(),"type":"SCALAR"}));

            let mut prim = serde_json::json!({
                "attributes": attrs,
                "indices": iacc,
                "mode": 4
            });
            if has_mats {
                let mat = &mesh.materials[p.gid];
                let key = gltf_material_dedup_key(mat);
                let mslot = *mat_dedup.entry(key).or_insert_with(|| {
                    let idx = gltf_materials.len();
                    gltf_materials.push(build_gltf_material(mat, &mut used_extensions));
                    idx
                });
                prim["material"] = serde_json::json!(mslot);
            }
            prims.push(prim);
        }

        let mesh_name = proto_clusters[pi]
            .first()
            .map(|&ii| instances[ii].name)
            .unwrap_or("mesh");
        let mid = gltf_meshes.len();
        gltf_meshes.push(serde_json::json!({"name": mesh_name, "primitives": prims}));
        proto_to_gltf_mesh[pi] = Some(mid);
    }

    let mut gltf_nodes: Vec<serde_json::Value> = Vec::new();
    let mut root_node_indices: Vec<usize> = Vec::new();
    let mut group_node_map: HashMap<String, usize> = HashMap::new();
    let mut group_children: BTreeMap<usize, Vec<usize>> = BTreeMap::new();

    let ensure_group = |group_path: &str,
                        gltf_nodes: &mut Vec<serde_json::Value>,
                        root_nodes: &mut Vec<usize>,
                        group_map: &mut HashMap<String, usize>,
                        children_map: &mut BTreeMap<usize, Vec<usize>>|
     -> Option<usize> {
        let mut cur_path = String::new();
        let mut parent_idx: Option<usize> = None;
        for seg in group_path.split('/').map(str::trim).filter(|s| !s.is_empty()) {
            if !cur_path.is_empty() {
                cur_path.push('/');
            }
            cur_path.push_str(seg);
            let idx = if let Some(&existing) = group_map.get(&cur_path) {
                existing
            } else {
                let id = gltf_nodes.len();
                gltf_nodes.push(serde_json::json!({"name": seg}));
                group_map.insert(cur_path.clone(), id);
                if let Some(pidx) = parent_idx {
                    children_map.entry(pidx).or_default().push(id);
                } else {
                    root_nodes.push(id);
                }
                id
            };
            parent_idx = Some(idx);
        }
        parent_idx
    };

    let push_child_node = |node_obj: serde_json::Value,
                           group: Option<&str>,
                           gltf_nodes: &mut Vec<serde_json::Value>,
                           root_nodes: &mut Vec<usize>,
                           group_map: &mut HashMap<String, usize>,
                           children_map: &mut BTreeMap<usize, Vec<usize>>| {
        let parent = group.and_then(|g| ensure_group(g, gltf_nodes, root_nodes, group_map, children_map));
        let node_idx = gltf_nodes.len();
        gltf_nodes.push(node_obj);
        if let Some(pidx) = parent {
            children_map.entry(pidx).or_default().push(node_idx);
        } else {
            root_nodes.push(node_idx);
        }
    };

    let emit_trs_node = |name: &str, mesh_idx: usize, trs: crate::instancing::Trs| -> serde_json::Value {
        let mut node_obj = serde_json::json!({"name": name, "mesh": mesh_idx});
        if trs.has_translation() {
            node_obj["translation"] = serde_json::json!([
                trs.translation[0] as f32,
                trs.translation[1] as f32,
                trs.translation[2] as f32
            ]);
        }
        if trs.has_rotation() {
            node_obj["rotation"] = serde_json::json!([
                trs.rotation[0] as f32,
                trs.rotation[1] as f32,
                trs.rotation[2] as f32,
                trs.rotation[3] as f32
            ]);
        }
        if trs.has_scale() {
            node_obj["scale"] = serde_json::json!([
                trs.scale[0] as f32,
                trs.scale[1] as f32,
                trs.scale[2] as f32
            ]);
        }
        node_obj
    };

    let mut used_gpu_instancing = false;

    let mut proto_strategies: Vec<ScenePackStrategy> = vec![ScenePackStrategy::Standalone; prototypes.len()];
    for (pi, idxs) in proto_clusters.iter().enumerate() {
        let Some(_) = proto_to_gltf_mesh[pi] else {
            continue;
        };
        let proto = prototypes[pi];
        let proto_bb = proto.aabb();
        let proto_diag = proto_bb.size().len().max(1e-6);
        let proto_center = (proto_bb.min + proto_bb.max) * 0.5;

        let mut cmin = [f64::INFINITY; 3];
        let mut cmax = [f64::NEG_INFINITY; 3];
        let mut has_rot = false;
        let mut has_nonunif = false;
        let mut group_counts: HashMap<Option<&str>, usize> = HashMap::new();
        for &ii in idxs {
            let inst = &instances[ii];
            let c = inst.trs.apply_point(proto_center);
            cmin[0] = cmin[0].min(c.x);
            cmin[1] = cmin[1].min(c.y);
            cmin[2] = cmin[2].min(c.z);
            cmax[0] = cmax[0].max(c.x);
            cmax[1] = cmax[1].max(c.y);
            cmax[2] = cmax[2].max(c.z);
            has_rot |= inst.trs.has_rotation();
            has_nonunif |= inst.trs.is_nonuniform_scale();
            *group_counts.entry(inst.group).or_insert(0) += 1;
        }
        let spread_diag = ((cmax[0] - cmin[0]).powi(2)
            + (cmax[1] - cmin[1]).powi(2)
            + (cmax[2] - cmin[2]).powi(2))
        .sqrt();
        let max_grp = group_counts.values().copied().max().unwrap_or(0);
        let feats = ClusterPackFeatures {
            instance_count: idxs.len(),
            faces_per_instance: proto.faces.len(),
            verts_per_instance: proto.verts.len(),
            material_count: proto.materials.len().max(1),
            has_uvs: proto.faces.iter().any(|f| !f.uvs.is_empty()),
            has_rotation: has_rot,
            has_nonuniform_scale: has_nonunif,
            spatial_spread_ratio: spread_diag / proto_diag,
            same_group_fraction: if idxs.is_empty() { 0.0 } else { max_grp as f64 / idxs.len() as f64 },
            allow_gpu_instancing: opts.gpu_instancing,
            preserve_node_names: opts.preserve_node_names,
        };
        proto_strategies[pi] = choose_scene_pack_strategy(&feats);
    }

    let mut emitted_gpu_proto = vec![false; prototypes.len()];
    for inst in &instances {
        let Some(mesh_idx) = proto_to_gltf_mesh[inst.proto_idx] else {
            continue;
        };
        let strat = proto_strategies[inst.proto_idx];
        match strat {
            ScenePackStrategy::Standalone | ScenePackStrategy::DataInstance => {
                let gtrs = inst.trs.to_gltf_space(opts.yup, k);
                push_child_node(
                    emit_trs_node(inst.name, mesh_idx, gtrs),
                    inst.group,
                    &mut gltf_nodes,
                    &mut root_node_indices,
                    &mut group_node_map,
                    &mut group_children,
                );
            }
            ScenePackStrategy::GpuInstance | ScenePackStrategy::GpuInstanceSpatialCells => {
                if emitted_gpu_proto[inst.proto_idx] {
                    continue;
                }
                emitted_gpu_proto[inst.proto_idx] = true;
                let cluster = &proto_clusters[inst.proto_idx];
                let proto = prototypes[inst.proto_idx];
                let proto_center = {
                    let bb = proto.aabb();
                    (bb.min + bb.max) * 0.5
                };
                let mut by_group: BTreeMap<Option<&str>, Vec<usize>> = BTreeMap::new();
                for &ii in cluster {
                    by_group.entry(instances[ii].group).or_default().push(ii);
                }

                let world_centers: Vec<[f64; 3]> = instances
                    .iter()
                    .map(|it| {
                        let c = it.trs.apply_point(proto_center);
                        [c.x, c.y, c.z]
                    })
                    .collect();

                for (grp_opt, grp_idxs) in by_group {
                    let batches = if strat == ScenePackStrategy::GpuInstanceSpatialCells {
                        partition_spatial_cells(&world_centers, &grp_idxs)
                    } else {
                        vec![grp_idxs]
                    };
                    let multi_cell = batches.len() > 1;
                    for (cell_i, batch) in batches.into_iter().enumerate() {
                        if batch.len() == 1 {
                            let one = &instances[batch[0]];
                            let gtrs = one.trs.to_gltf_space(opts.yup, k);
                            push_child_node(
                                emit_trs_node(one.name, mesh_idx, gtrs),
                                grp_opt,
                                &mut gltf_nodes,
                                &mut root_node_indices,
                                &mut group_node_map,
                                &mut group_children,
                            );
                            continue;
                        }
                        let gtrs_list: Vec<crate::instancing::Trs> = batch
                            .iter()
                            .map(|&ii| instances[ii].trs.to_gltf_space(opts.yup, k))
                            .collect();
                        let any_rot = gtrs_list.iter().any(|t| t.has_rotation());
                        let any_scale = gtrs_list.iter().any(|t| t.has_scale());

                        let mut inst_attrs = serde_json::Map::new();

                        while (bin.len() & 3) != 0 { bin.push(0); }
                        let t_off = bin.len();
                        for t in &gtrs_list {
                            for c in t.translation {
                                bin.extend_from_slice(&(c as f32).to_le_bytes());
                            }
                        }
                        let t_bv = bviews.len();
                        bviews.push(serde_json::json!({"buffer":0,"byteOffset":t_off,"byteLength":gtrs_list.len()*12}));
                        let t_acc = accessors.len();
                        accessors.push(serde_json::json!({"bufferView":t_bv,"componentType":5126,"count":gtrs_list.len(),"type":"VEC3"}));
                        inst_attrs.insert("TRANSLATION".into(), serde_json::json!(t_acc));

                        if any_rot {
                            let r_off = bin.len();
                            for t in &gtrs_list {
                                for c in t.rotation {
                                    bin.extend_from_slice(&(c as f32).to_le_bytes());
                                }
                            }
                            let r_bv = bviews.len();
                            bviews.push(serde_json::json!({"buffer":0,"byteOffset":r_off,"byteLength":gtrs_list.len()*16}));
                            let r_acc = accessors.len();
                            accessors.push(serde_json::json!({"bufferView":r_bv,"componentType":5126,"count":gtrs_list.len(),"type":"VEC4"}));
                            inst_attrs.insert("ROTATION".into(), serde_json::json!(r_acc));
                        }

                        if any_scale {
                            let s_off = bin.len();
                            for t in &gtrs_list {
                                for c in t.scale {
                                    bin.extend_from_slice(&(c as f32).to_le_bytes());
                                }
                            }
                            let s_bv = bviews.len();
                            bviews.push(serde_json::json!({"buffer":0,"byteOffset":s_off,"byteLength":gtrs_list.len()*12}));
                            let s_acc = accessors.len();
                            accessors.push(serde_json::json!({"bufferView":s_bv,"componentType":5126,"count":gtrs_list.len(),"type":"VEC3"}));
                            inst_attrs.insert("SCALE".into(), serde_json::json!(s_acc));
                        }

                        let base_name = instances[batch[0]].name;
                        let node_name = if multi_cell {
                            format!("{base_name}_cell{cell_i}")
                        } else {
                            format!("{base_name}_instances")
                        };
                        push_child_node(
                            serde_json::json!({
                                "name": node_name,
                                "mesh": mesh_idx,
                                "extensions": {
                                    "EXT_mesh_gpu_instancing": {
                                        "attributes": serde_json::Value::Object(inst_attrs)
                                    }
                                }
                            }),
                            grp_opt,
                            &mut gltf_nodes,
                            &mut root_node_indices,
                            &mut group_node_map,
                            &mut group_children,
                        );
                        used_gpu_instancing = true;
                    }
                }
            }
        }
    }

    for (pidx, children) in group_children {
        if !children.is_empty() {
            gltf_nodes[pidx]["children"] = serde_json::json!(children);
        }
    }

    if gltf_nodes.is_empty() || root_node_indices.is_empty() {
        return Err("scene had no non-empty meshes to export".into());
    }
    while bin.len() % 4 != 0 { bin.push(0); }

    let mut root = serde_json::json!({
        "asset": {"version": "2.0", "generator": "sculta-core 0.4", "extras": {"sculta_yup": opts.yup}},
        "scene": 0,
        "scenes": [{"nodes": root_node_indices}],
        "nodes": gltf_nodes,
        "meshes": gltf_meshes,
        "accessors": accessors,
        "bufferViews": bviews,
        "buffers": [{"byteLength": bin.len()}]
    });
    if !gltf_materials.is_empty() {
        root["materials"] = serde_json::json!(gltf_materials);
    }
    if used_gpu_instancing {
        used_extensions.insert("EXT_mesh_gpu_instancing");
        root["extensionsRequired"] = serde_json::json!(["EXT_mesh_gpu_instancing"]);
    }
    if !used_extensions.is_empty() {
        let list: Vec<&str> = used_extensions.into_iter().collect();
        root["extensionsUsed"] = serde_json::json!(list);
    }

    Ok(glb_container(&root, &bin))
}


/// Scene export for textured or rigged parts: each part goes through [`write_glb_bytes_with_unit`],
/// so textures, emissive, skins and animation clips are kept, and the part documents are merged
/// with every index re-based. Unskinned parts that share one `Arc<PolyMesh>` share one glTF mesh.
/// A part with a non-identity transform gets a parent node carrying it. Group paths are not kept.
fn write_scene_glb_parts(nodes: &[crate::instancing::SceneExportNode<'_>], unit: Unit, yup: bool) -> Result<Vec<u8>, String> {
    use serde_json::{json, Value};
    use std::collections::HashMap;
    const LISTS: [&str; 10] = ["nodes", "meshes", "accessors", "bufferViews", "materials", "textures", "images", "samplers", "skins", "animations"];
    let mut lists: HashMap<&str, Vec<Value>> = LISTS.iter().map(|&k| (k, Vec::new())).collect();
    let mut roots: Vec<usize> = Vec::new();
    let (mut used, mut required): (BTreeSet<String>, BTreeSet<String>) = (BTreeSet::new(), BTreeSet::new());
    let mut asset = Value::Null;
    let mut bin: Vec<u8> = Vec::new();
    let mut shared: HashMap<usize, usize> = HashMap::new();
    let bump = |v: &mut Value, key: &str, off: usize| {
        if let Some(i) = v.get(key).and_then(Value::as_u64) {
            v[key] = json!(i as usize + off);
        }
    };
    fn bump_textures(v: &mut Value, off: usize) {
        match v {
            Value::Object(m) => {
                for (k, x) in m.iter_mut() {
                    if k.ends_with("Texture") {
                        if let Some(i) = x.get("index").and_then(Value::as_u64) {
                            x["index"] = json!(i as usize + off);
                        }
                    } else {
                        bump_textures(x, off);
                    }
                }
            }
            Value::Array(a) => a.iter_mut().for_each(|x| bump_textures(x, off)),
            _ => {}
        }
    }

    for n in nodes {
        let (name, arc_mesh) = (n.name, n.mesh);
        let mesh = arc_mesh.as_ref();
        if mesh.faces.is_empty() {
            continue;
        }
        let ptr = std::sync::Arc::as_ptr(arc_mesh) as usize;
        let mut part_roots: Vec<usize> = Vec::new();
        if let Some(&mi) = shared.get(&ptr) {
            let ni = lists["nodes"].len();
            lists.get_mut("nodes").expect("every LISTS key is present").push(json!({"name": name, "mesh": mi}));
            part_roots.push(ni);
        } else {
            let glb = write_glb_bytes_with_unit(mesh, yup, unit)?;
            let jl = u32::from_le_bytes(glb[12..16].try_into().expect("4-byte slice")) as usize;
            let mut doc: Value = serde_json::from_slice(&glb[20..20 + jl]).map_err(|e| e.to_string())?;
            let bl = u32::from_le_bytes(glb[20 + jl..24 + jl].try_into().expect("4-byte slice")) as usize;
            let part_bin = &glb[28 + jl..28 + jl + bl];
            let off: HashMap<&str, usize> = LISTS.iter().map(|&k| (k, lists[k].len())).collect();
            while bin.len() % 4 != 0 {
                bin.push(0);
            }
            let boff = bin.len();
            bin.extend_from_slice(part_bin);
            if asset.is_null() {
                asset = doc["asset"].take();
            }
            for (key, set) in [("extensionsUsed", &mut used), ("extensionsRequired", &mut required)] {
                for e in doc[key].as_array().into_iter().flatten() {
                    set.insert(e.as_str().unwrap_or_default().to_string());
                }
            }
            for &k in &LISTS {
                let Some(items) = doc.get_mut(k).and_then(Value::as_array_mut) else { continue };
                for mut it in items.drain(..) {
                    match k {
                        "nodes" => {
                            bump(&mut it, "mesh", off["meshes"]);
                            bump(&mut it, "skin", off["skins"]);
                            if let Some(ch) = it.get_mut("children").and_then(Value::as_array_mut) {
                                ch.iter_mut().for_each(|c| *c = json!(c.as_u64().unwrap_or(0) as usize + off["nodes"]));
                            }
                            if it.get("mesh").is_some() {
                                it["name"] = json!(name);
                            }
                        }
                        "meshes" => {
                            it["name"] = json!(name);
                            for p in it["primitives"].as_array_mut().into_iter().flatten() {
                                for (_, a) in p["attributes"].as_object_mut().into_iter().flatten() {
                                    *a = json!(a.as_u64().unwrap_or(0) as usize + off["accessors"]);
                                }
                                bump(p, "indices", off["accessors"]);
                                bump(p, "material", off["materials"]);
                            }
                        }
                        "accessors" => bump(&mut it, "bufferView", off["bufferViews"]),
                        "bufferViews" => {
                            let o = it.get("byteOffset").and_then(Value::as_u64).unwrap_or(0) as usize;
                            it["byteOffset"] = json!(o + boff);
                            it["buffer"] = json!(0);
                        }
                        "materials" => bump_textures(&mut it, off["textures"]),
                        "textures" => {
                            bump(&mut it, "source", off["images"]);
                            bump(&mut it, "sampler", off["samplers"]);
                            for (_, e) in it.get_mut("extensions").and_then(Value::as_object_mut).into_iter().flatten() {
                                bump(e, "source", off["images"]);
                            }
                        }
                        "images" => bump(&mut it, "bufferView", off["bufferViews"]),
                        "skins" => {
                            bump(&mut it, "inverseBindMatrices", off["accessors"]);
                            bump(&mut it, "skeleton", off["nodes"]);
                            if let Some(js) = it.get_mut("joints").and_then(Value::as_array_mut) {
                                js.iter_mut().for_each(|j| *j = json!(j.as_u64().unwrap_or(0) as usize + off["nodes"]));
                            }
                        }
                        "animations" => {
                            for c in it["channels"].as_array_mut().into_iter().flatten() {
                                bump(&mut c["target"], "node", off["nodes"]);
                            }
                            for s in it["samplers"].as_array_mut().into_iter().flatten() {
                                bump(s, "input", off["accessors"]);
                                bump(s, "output", off["accessors"]);
                            }
                        }
                        _ => {}
                    }
                    lists.get_mut(k).expect("every LISTS key is present").push(it);
                }
            }
            for r in doc["scenes"][0]["nodes"].as_array().into_iter().flatten() {
                part_roots.push(r.as_u64().unwrap_or(0) as usize + off["nodes"]);
            }
            if mesh.skin.is_none() {
                shared.insert(ptr, off["meshes"]);
            }
        }
        if !n.trs.is_identity() {
            let g = n.trs.to_gltf_space(yup, unit.meters_per_unit());
            let mut node = json!({"name": format!("{name}_at"), "children": part_roots});
            if g.has_translation() {
                node["translation"] = json!(g.translation);
            }
            if g.has_rotation() {
                node["rotation"] = json!(g.rotation);
            }
            if g.has_scale() {
                node["scale"] = json!(g.scale);
            }
            let ni = lists["nodes"].len();
            lists.get_mut("nodes").expect("every LISTS key is present").push(node);
            roots.push(ni);
        } else {
            roots.extend(part_roots);
        }
    }
    if roots.is_empty() {
        return Err("scene had no non-empty meshes to export".into());
    }
    while bin.len() % 4 != 0 {
        bin.push(0);
    }
    let mut root = json!({"asset": asset, "scene": 0, "scenes": [{"nodes": roots}], "buffers": [{"byteLength": bin.len()}]});
    for &k in &LISTS {
        if !lists[k].is_empty() {
            root[k] = json!(lists[k]);
        }
    }
    if !used.is_empty() {
        root["extensionsUsed"] = json!(used);
    }
    if !required.is_empty() {
        root["extensionsRequired"] = json!(required);
    }
    Ok(glb_container(&root, &bin))
}

/// Wrap a glTF JSON document and its binary buffer as GLB bytes.
fn glb_container(root: &serde_json::Value, bin: &[u8]) -> Vec<u8> {
    let mut json_bytes = root.to_string().into_bytes();
    while json_bytes.len() % 4 != 0 {
        json_bytes.push(b' ');
    }
    let total = 12 + 8 + json_bytes.len() + 8 + bin.len();
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(&0x46546C67u32.to_le_bytes());
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&(total as u32).to_le_bytes());
    out.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
    out.extend_from_slice(&0x4E4F534Au32.to_le_bytes());
    out.extend_from_slice(&json_bytes);
    out.extend_from_slice(&(bin.len() as u32).to_le_bytes());
    out.extend_from_slice(&0x004E4942u32.to_le_bytes());
    out.extend_from_slice(bin);
    out
}

/// Export a PolyMesh to binary glTF 2.0 (.glb) with flat/smooth normals,
/// optional explicit `TEXCOORD_0` UVs (omitted when no UVs exist so smooth `(POSITION, NORMAL)` vertices weld cleanly),
/// and optional per-face PBR `materials`.
/// Note: `yup = true` emits glTF 2.0 spec-compliant Y-up coordinates (`(x,y,z) -> (x,z,-y)`).
pub fn write_glb(mesh: &PolyMesh, path: &Path, yup: bool) -> Result<(), String> {
    write_glb_with_unit(mesh, path, yup, Unit::Meter)
}

/// Write a `.glb` file, scaling positions from `unit` to glTF metres.
pub fn write_glb_with_unit(mesh: &PolyMesh, path: &Path, yup: bool, unit: Unit) -> Result<(), String> {
    write_named_glb(mesh, path, yup, unit, "sculta_mesh")
}

fn write_named_glb(
    mesh: &PolyMesh,
    path: &Path,
    yup: bool,
    unit: Unit,
    name: &str,
) -> Result<(), String> {
    let bytes = write_named_glb_bytes(mesh, yup, unit, name)?;
    let f = File::create(path).map_err(|e| format!("create {}: {e}", path.display()))?;
    let mut w = BufWriter::new(f);
    w.write_all(&bytes).map_err(|e| e.to_string())?;
    w.flush().map_err(|e| e.to_string())
}

pub fn write_obj_bytes(mesh: &PolyMesh) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity(mesh.verts.len() * 32 + mesh.faces.len() * 20);
    writeln!(out, "# Exported by sculta-core 0.4").map_err(|e| e.to_string())?;
    for v in &mesh.verts {
        writeln!(out, "v {:.6} {:.6} {:.6}", v.x, v.y, v.z).map_err(|e| e.to_string())?;
    }
    for face in &mesh.faces {
        write!(out, "f").map_err(|e| e.to_string())?;
        for &vi in &face.verts {
            write!(out, " {}", vi + 1).map_err(|e| e.to_string())?;
        }
        writeln!(out).map_err(|e| e.to_string())?;
    }
    Ok(out)
}

/// Export a multi-object named scene to Wavefront `.obj` bytes with `o <name>` object groups.
pub fn write_scene_obj_bytes(parts: &[(&str, &PolyMesh)]) -> Result<Vec<u8>, String> {
    if parts.is_empty() {
        return Err("cannot export empty scene to OBJ".into());
    }
    let total_v: usize = parts.iter().map(|(_, m)| m.verts.len()).sum();
    let total_f: usize = parts.iter().map(|(_, m)| m.faces.len()).sum();
    if total_v == 0 || total_f == 0 {
        return Err("scene had no non-empty meshes to export".into());
    }
    let mut out = Vec::with_capacity(total_v * 32 + total_f * 20 + parts.len() * 24);
    writeln!(out, "# Exported by sculta-core 0.4 (multi-object scene)").map_err(|e| e.to_string())?;
    let mut v_offset = 0usize;
    for &(name, mesh) in parts {
        if mesh.verts.is_empty() || mesh.faces.is_empty() {
            continue;
        }
        let clean_name: String = name
            .chars()
            .map(|c| if c.is_whitespace() { '_' } else { c })
            .collect();
        writeln!(out, "o {}", if clean_name.is_empty() { "part" } else { &clean_name })
            .map_err(|e| e.to_string())?;
        for v in &mesh.verts {
            writeln!(out, "v {:.6} {:.6} {:.6}", v.x, v.y, v.z).map_err(|e| e.to_string())?;
        }
        for face in &mesh.faces {
            write!(out, "f").map_err(|e| e.to_string())?;
            for &vi in &face.verts {
                write!(out, " {}", v_offset + vi + 1).map_err(|e| e.to_string())?;
            }
            writeln!(out).map_err(|e| e.to_string())?;
        }
        v_offset += mesh.verts.len();
    }
    Ok(out)
}

pub fn write_obj(mesh: &PolyMesh, path: &Path) -> Result<(), String> {
    let bytes = write_obj_bytes(mesh)?;
    let f = File::create(path).map_err(|e| format!("create {}: {e}", path.display()))?;
    let mut w = BufWriter::new(f);
    w.write_all(&bytes).map_err(|e| e.to_string())?;
    w.flush().map_err(|e| e.to_string())
}

pub fn write_stl_binary_bytes(mesh: &PolyMesh) -> Result<Vec<u8>, String> {
    type StlTri = ([f32; 3], [f32; 3], [f32; 3], [f32; 3]);
    let mut tris: Vec<StlTri> = Vec::new();
    for fi in 0..mesh.faces.len() {
        let n = mesh.face_normal(fi).to_f32_array();
        for [a, b, c] in mesh.triangulate_face(fi) {
            tris.push((
                n,
                mesh.verts[a].to_f32_array(),
                mesh.verts[b].to_f32_array(),
                mesh.verts[c].to_f32_array(),
            ));
        }
    }
    let mut out = Vec::with_capacity(84 + tris.len() * 50);
    let mut header = [0u8; 80];
    let msg = b"sculta-core 0.4 binary STL";
    header[..msg.len()].copy_from_slice(msg);
    out.extend_from_slice(&header);
    out.extend_from_slice(&(tris.len() as u32).to_le_bytes());
    for (n, a, b, c) in tris {
        for v in [n, a, b, c] {
            for x in v {
                out.extend_from_slice(&x.to_le_bytes());
            }
        }
        out.extend_from_slice(&0u16.to_le_bytes());
    }
    Ok(out)
}

pub fn write_stl_binary(mesh: &PolyMesh, path: &Path) -> Result<(), String> {
    let bytes = write_stl_binary_bytes(mesh)?;
    let f = File::create(path).map_err(|e| format!("create {}: {e}", path.display()))?;
    let mut w = BufWriter::new(f);
    w.write_all(&bytes).map_err(|e| e.to_string())?;
    w.flush().map_err(|e| e.to_string())
}

/// Export a PolyMesh to 3MF bytes, declaring model coordinates as metres.
pub fn write_3mf_bytes(mesh: &PolyMesh) -> Result<Vec<u8>, String> {
    write_3mf_bytes_with_unit(mesh, Unit::Meter)
}

fn xml_escape_attr(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            c if c.is_control() => out.push(' '),
            c => out.push(c),
        }
    }
    out
}

fn package_3mf_zip(model: &str) -> Vec<u8> {
    let content_types = concat!(
        r#"<?xml version="1.0" encoding="UTF-8"?>"#,
        r#"<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">"#,
        r#"<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>"#,
        r#"<Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/>"#,
        r#"</Types>"#
    );
    let rels = concat!(
        r#"<?xml version="1.0" encoding="UTF-8"?>"#,
        r#"<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">"#,
        r#"<Relationship Target="/3D/3dmodel.model" Id="rel0" Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/>"#,
        r#"</Relationships>"#
    );
    let files: [(&str, &[u8]); 3] = [
        ("[Content_Types].xml", content_types.as_bytes()),
        ("_rels/.rels", rels.as_bytes()),
        ("3D/3dmodel.model", model.as_bytes()),
    ];

    let mut zip = Vec::with_capacity(model.len() + 1024);
    let mut central = Vec::with_capacity(256);
    for (name, data) in &files {
        let off = zip.len() as u32;
        let crc = zip_crc32(data);
        let len = data.len() as u32;
        let nb = name.as_bytes();
        zip.extend_from_slice(&0x0403_4B50u32.to_le_bytes());
        zip.extend_from_slice(&20u16.to_le_bytes());
        zip.extend_from_slice(&0u16.to_le_bytes());
        zip.extend_from_slice(&0u16.to_le_bytes());
        zip.extend_from_slice(&0u16.to_le_bytes());
        zip.extend_from_slice(&0u16.to_le_bytes());
        zip.extend_from_slice(&crc.to_le_bytes());
        zip.extend_from_slice(&len.to_le_bytes());
        zip.extend_from_slice(&len.to_le_bytes());
        zip.extend_from_slice(&(nb.len() as u16).to_le_bytes());
        zip.extend_from_slice(&0u16.to_le_bytes());
        zip.extend_from_slice(nb);
        zip.extend_from_slice(data);

        central.extend_from_slice(&0x0201_4B50u32.to_le_bytes());
        central.extend_from_slice(&20u16.to_le_bytes());
        central.extend_from_slice(&20u16.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&crc.to_le_bytes());
        central.extend_from_slice(&len.to_le_bytes());
        central.extend_from_slice(&len.to_le_bytes());
        central.extend_from_slice(&(nb.len() as u16).to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&0u32.to_le_bytes());
        central.extend_from_slice(&off.to_le_bytes());
        central.extend_from_slice(nb);
    }
    let cd_off = zip.len() as u32;
    let cd_len = central.len() as u32;
    zip.extend_from_slice(&central);
    zip.extend_from_slice(&0x0605_4B50u32.to_le_bytes());
    zip.extend_from_slice(&0u16.to_le_bytes());
    zip.extend_from_slice(&0u16.to_le_bytes());
    zip.extend_from_slice(&(files.len() as u16).to_le_bytes());
    zip.extend_from_slice(&(files.len() as u16).to_le_bytes());
    zip.extend_from_slice(&cd_len.to_le_bytes());
    zip.extend_from_slice(&cd_off.to_le_bytes());
    zip.extend_from_slice(&0u16.to_le_bytes());
    zip
}

/// Export a PolyMesh to 3MF bytes (3D Manufacturing Format: pure-Rust OPC ZIP + XML, zero crates).
/// Vertices are written in model units and `model/@unit` declares `unit`, so slicers and CAD
/// tools interpret the coordinates at the right physical size.
pub fn write_3mf_bytes_with_unit(mesh: &PolyMesh, unit: Unit) -> Result<Vec<u8>, String> {
    if mesh.faces.is_empty() || mesh.verts.is_empty() {
        return Err("cannot export empty mesh to 3MF".into());
    }
    let mut model = String::with_capacity(mesh.verts.len() * 48 + mesh.faces.len() * 40 + 512);
    model.push_str(&format!(
        r#"<?xml version="1.0" encoding="UTF-8"?><model unit="{}" xml:lang="en-US" xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02"><resources><object id="1" type="model"><mesh><vertices>"#,
        unit.threemf_name()
    ));
    for v in &mesh.verts {
        model.push_str(&format!(r#"<vertex x="{:.6}" y="{:.6}" z="{:.6}"/>"#, v.x, v.y, v.z));
    }
    model.push_str("</vertices><triangles>");
    for fi in 0..mesh.faces.len() {
        for [a, b, c] in mesh.triangulate_face(fi) {
            model.push_str(&format!(r#"<triangle v1="{a}" v2="{b}" v3="{c}"/>"#));
        }
    }
    model.push_str(
        r#"</triangles></mesh></object></resources><build><item objectid="1"/></build></model>"#,
    );
    Ok(package_3mf_zip(&model))
}

/// Export a multi-object named scene to 3MF bytes with separate named `<object>` entries.
pub fn write_scene_3mf_bytes_with_unit(parts: &[(&str, &PolyMesh)], unit: Unit) -> Result<Vec<u8>, String> {
    let non_empty: Vec<(&str, &PolyMesh)> = parts
        .iter()
        .copied()
        .filter(|(_, m)| !m.verts.is_empty() && !m.faces.is_empty())
        .collect();
    if non_empty.is_empty() {
        return Err("cannot export empty scene to 3MF".into());
    }
    let est_v: usize = non_empty.iter().map(|(_, m)| m.verts.len()).sum();
    let est_f: usize = non_empty.iter().map(|(_, m)| m.faces.len()).sum();
    let mut model = String::with_capacity(est_v * 48 + est_f * 40 + 512 + non_empty.len() * 128);
    model.push_str(&format!(
        r#"<?xml version="1.0" encoding="UTF-8"?><model unit="{}" xml:lang="en-US" xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02"><resources>"#,
        unit.threemf_name()
    ));
    let mut ids: Vec<usize> = Vec::with_capacity(non_empty.len());
    for (idx, &(name, mesh)) in non_empty.iter().enumerate() {
        let oid = idx + 1;
        ids.push(oid);
        model.push_str(&format!(
            r#"<object id="{oid}" name="{}" type="model"><mesh><vertices>"#,
            xml_escape_attr(name)
        ));
        for v in &mesh.verts {
            model.push_str(&format!(r#"<vertex x="{:.6}" y="{:.6}" z="{:.6}"/>"#, v.x, v.y, v.z));
        }
        model.push_str("</vertices><triangles>");
        for fi in 0..mesh.faces.len() {
            for [a, b, c] in mesh.triangulate_face(fi) {
                model.push_str(&format!(r#"<triangle v1="{a}" v2="{b}" v3="{c}"/>"#));
            }
        }
        model.push_str("</triangles></mesh></object>");
    }
    model.push_str("</resources><build>");
    for oid in ids {
        model.push_str(&format!(r#"<item objectid="{oid}"/>"#));
    }
    model.push_str("</build></model>");
    Ok(package_3mf_zip(&model))
}

/// Export a PolyMesh to 3MF (3D Manufacturing Format: pure-Rust OPC ZIP + XML, zero crates).
pub fn write_3mf(mesh: &PolyMesh, path: &Path) -> Result<(), String> {
    write_3mf_with_unit(mesh, path, Unit::Meter)
}

/// Export a PolyMesh to a 3MF file declaring `unit`.
pub fn write_3mf_with_unit(mesh: &PolyMesh, path: &Path, unit: Unit) -> Result<(), String> {
    let zip = write_3mf_bytes_with_unit(mesh, unit)?;
    let f = File::create(path).map_err(|e| format!("create {}: {e}", path.display()))?;
    let mut w = BufWriter::new(f);
    w.write_all(&zip).map_err(|e| e.to_string())?;
    w.flush().map_err(|e| e.to_string())
}

fn zip_crc32(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in data {
        crc ^= b as u32;
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !crc
}

/// Export a PolyMesh to faceted ISO 10303-21 STEP (AP214) bytes (watertight planar-face solid;
/// no analytic cylindrical/NURBS surfaces).
pub fn write_step_bytes(mesh: &PolyMesh) -> Result<Vec<u8>, String> {
    write_step_bytes_with_unit(mesh, Unit::Meter)
}

/// STEP `#9` LENGTH_UNIT entity (plus helper entities `#14..#17` for non-SI units such as inches).
/// Metric units use `SI_UNIT` with an SI prefix; imperial units use `CONVERSION_BASED_UNIT`
/// defined against millimetres.
fn step_length_unit_entities(unit: Unit) -> String {
    let si = |prefix: &str| format!("#9=(LENGTH_UNIT()NAMED_UNIT(*)SI_UNIT({prefix},.METRE.));\n");
    let imperial = |name: &str, mm: &str| {
        format!(
            "#9=(CONVERSION_BASED_UNIT('{name}',#14)LENGTH_UNIT()NAMED_UNIT(#15));\n\
             #14=LENGTH_MEASURE_WITH_UNIT(LENGTH_MEASURE({mm}),#16);\n\
             #15=DIMENSIONAL_EXPONENTS(1.,0.,0.,0.,0.,0.,0.);\n\
             #16=(LENGTH_UNIT()NAMED_UNIT(*)SI_UNIT(.MILLI.,.METRE.));\n"
        )
    };
    match unit {
        Unit::Meter => si("$"),
        Unit::Centimeter => si(".CENTI."),
        Unit::Millimeter => si(".MILLI."),
        Unit::Micrometer => si(".MICRO."),
        Unit::Inch => imperial("INCH", "25.4"),
        Unit::Foot => imperial("FOOT", "304.8"),
    }
}

fn step_escape_str(s: &str) -> String {
    s.chars()
        .map(|c| if c == '\'' || c.is_control() { '_' } else { c })
        .collect()
}

/// Connected outer shells become solids; an inward shell belongs to the smallest
/// outer shell that contains it. The signed volume is computed about a local
/// origin so translating a small solid does not change its classification.
struct StepShell {
    faces: Vec<usize>,
    bounds: crate::math::Aabb,
    volume: f64,
}

impl StepShell {
    fn new(mesh: &PolyMesh, faces: Vec<usize>) -> Self {
        let mut bounds = crate::math::Aabb::empty();
        let mut volume = 0.0;
        let origin = faces
            .iter()
            .find_map(|&fi| mesh.faces[fi].verts.first())
            .map_or(Vec3::ZERO, |&vi| mesh.verts[vi]);
        for &fi in &faces {
            for [a, b, c] in mesh.triangulate_face(fi) {
                let [a, b, c] = [a, b, c].map(|vi| mesh.verts[vi]);
                for p in [a, b, c] {
                    bounds.include(p);
                }
                volume += (a - origin).dot((b - origin).cross(c - origin)) / 6.0;
            }
        }
        Self { faces, bounds, volume }
    }

    fn contains(&self, mesh: &PolyMesh, p: Vec3) -> bool {
        self.bounds.overlaps(&crate::math::Aabb { min: p, max: p }, 0.0)
            && crate::spatial::point_inside_triangles(
                self.faces
                    .iter()
                    .flat_map(|&fi| mesh.triangulate_face(fi))
                    .map(|indices| indices.map(|i| mesh.verts[i])),
                p,
            )
    }
}

fn extract_shell_submesh(mesh: &PolyMesh, face_indices: &[usize]) -> PolyMesh {
    let mut sub = PolyMesh::new();
    sub.materials = mesh.materials.clone();
    sub.surfaces = mesh.surfaces.clone();
    sub.smooth_angle_deg = mesh.smooth_angle_deg;
    sub.weighted_normals = mesh.weighted_normals;
    let mut vmap = std::collections::HashMap::new();
    for &fi in face_indices {
        let f = &mesh.faces[fi];
        let mut nf = f.clone();
        for vi in &mut nf.verts {
            let next_idx = sub.verts.len();
            let mapped = *vmap.entry(*vi).or_insert_with(|| {
                sub.verts.push(mesh.verts[*vi]);
                next_idx
            });
            *vi = mapped;
        }
        sub.faces.push(nf);
    }
    sub
}

fn append_step_solids(
    mesh: &PolyMesh,
    solid_name: &str,
    s: &mut String,
    next_id: &mut usize,
) -> Result<Vec<crate::step_brep::StepSolidInfo>, String> {
    if mesh.verts.is_empty() || mesh.faces.is_empty() {
        return Ok(Vec::new());
    }
    let shells: Vec<_> = crate::boolean::connected_face_groups(mesh)
        .into_iter()
        .map(|faces| StepShell::new(mesh, faces))
        .collect();
    if shells.len() == 1 && shells[0].volume > 0.0 {
        if let Some(info) = crate::step_brep::append_analytic_step_solid(mesh, solid_name, s, next_id) {
            return Ok(vec![info]);
        }
    } else if shells.len() > 1 && shells.iter().all(|sh| sh.volume > 0.0) {
        let saved_len = s.len();
        let saved_id = *next_id;
        let mut lifted = Vec::with_capacity(shells.len());
        let mut all_ok = true;
        for sh in &shells {
            let sub = extract_shell_submesh(mesh, &sh.faces);
            if let Some(info) = crate::step_brep::append_analytic_step_solid(&sub, solid_name, s, next_id) {
                lifted.push(info);
            } else {
                all_ok = false;
                break;
            }
        }
        if all_ok && !lifted.is_empty() {
            return Ok(lifted);
        }
        s.truncate(saved_len);
        *next_id = saved_id;
    }
    let mut alloc = || {
        let id = *next_id;
        *next_id += 1;
        id
    };

    let mut vp_ids = Vec::with_capacity(mesh.verts.len());
    let mut cp_ids = Vec::with_capacity(mesh.verts.len());
    for v in &mesh.verts {
        let cpid = alloc();
        let vpid = alloc();
        s.push_str(&format!("#{cpid}=CARTESIAN_POINT('',({:.8},{:.8},{:.8}));\n", v.x, v.y, v.z));
        s.push_str(&format!("#{vpid}=VERTEX_POINT('',#{cpid});\n"));
        cp_ids.push(cpid);
        vp_ids.push(vpid);
    }

    let mut planar_faces: Vec<(usize, Vec<usize>, u16)> = Vec::with_capacity(mesh.faces.len());
    for (shell_id, shell) in shells.iter().enumerate() {
        for &fi in &shell.faces {
            let f = &mesh.faces[fi];
            let n = f.verts.len();
            if n < 3 {
                continue;
            }
            if n == 3 {
                planar_faces.push((shell_id, f.verts.to_vec(), f.mat_id));
                continue;
            }
            let fnrm = mesh.face_normal(fi);
            let p0 = mesh.verts[f.verts[0]];
            let max_dev = f.verts[1..]
                .iter()
                .map(|&vi| (mesh.verts[vi] - p0).dot(fnrm).abs())
                .fold(0.0_f64, f64::max);
            if fnrm.len_sq() >= 0.5 && max_dev <= 1e-6 {
                planar_faces.push((shell_id, f.verts.to_vec(), f.mat_id));
            } else {
                for [a, b, c] in mesh.triangulate_face(fi) {
                    planar_faces.push((shell_id, vec![a, b, c], f.mat_id));
                }
            }
        }
    }

    let mut edge_map: std::collections::BTreeMap<(usize, usize), usize> = std::collections::BTreeMap::new();
    for (_, fv, _) in &planar_faces {
        let n = fv.len();
        for i in 0..n {
            let u = fv[i];
            let v = fv[(i + 1) % n];
            if u == v {
                continue;
            }
            let key = if u < v { (u, v) } else { (v, u) };
            let diff = mesh.verts[key.1] - mesh.verts[key.0];
            if diff.len_sq() <= 1e-18 {
                continue;
            }
            edge_map.entry(key).or_insert_with(|| {
                let d = diff.normalized();
                let dir_id = alloc();
                let vec_id = alloc();
                let line_id = alloc();
                let ec_id = alloc();
                s.push_str(&format!("#{dir_id}=DIRECTION('',({:.8},{:.8},{:.8}));\n", d.x, d.y, d.z));
                s.push_str(&format!("#{vec_id}=VECTOR('',#{dir_id},1.0);\n"));
                s.push_str(&format!("#{line_id}=LINE('',#{},#{vec_id});\n", cp_ids[key.0]));
                s.push_str(&format!(
                    "#{ec_id}=EDGE_CURVE('',#{},#{},#{line_id},.T.);\n",
                    vp_ids[key.0], vp_ids[key.1]
                ));
                ec_id
            });
        }
    }

    let mut face_ids = vec![Vec::new(); shells.len()];
    let mut shell_face_mats: Vec<Vec<(usize, u16)>> = vec![Vec::new(); shells.len()];
    for (shell_id, fv, mat_id) in &mut planar_faces {
        // STEP voids reference an outward closed shell with reversed orientation.
        if shells[*shell_id].volume < 0.0 {
            fv.reverse();
        }
        let n = fv.len();
        if n < 3 {
            continue;
        }
        let v0 = mesh.verts[fv[0]];
        let mut nsum = Vec3::ZERO;
        for k in 1..(n - 1) {
            nsum += (mesh.verts[fv[k]] - v0).cross(mesh.verts[fv[k + 1]] - v0);
        }
        let fnrm = nsum.normalized();
        if fnrm.len_sq() < 0.5 {
            continue;
        }
        let mut ref_dir = None;
        for i in 0..n {
            let edge = mesh.verts[fv[(i + 1) % n]] - mesh.verts[fv[i]];
            let ortho = edge - fnrm * edge.dot(fnrm);
            if ortho.len_sq() > 1e-20 {
                ref_dir = Some(ortho.normalized());
                break;
            }
        }
        let ref_dir = ref_dir.unwrap_or_else(|| {
            let fallback = if fnrm.x.abs() < 0.9 { Vec3::X } else { Vec3::Y };
            fnrm.cross(fallback).normalized()
        });
        let mut oe_ids = Vec::with_capacity(n);
        for i in 0..n {
            let u = fv[i];
            let v = fv[(i + 1) % n];
            if u == v {
                continue;
            }
            let (key, same_sense) = if u < v { ((u, v), ".T.") } else { ((v, u), ".F.") };
            let Some(&ec_id) = edge_map.get(&key) else {
                continue;
            };
            let oe_id = alloc();
            s.push_str(&format!("#{oe_id}=ORIENTED_EDGE('',*,*,#{ec_id},{same_sense});\n"));
            oe_ids.push(oe_id);
        }
        if oe_ids.len() < 3 {
            continue;
        }
        let el_id = alloc();
        let oe_list: Vec<String> = oe_ids.iter().map(|id| format!("#{id}")).collect();
        s.push_str(&format!("#{el_id}=EDGE_LOOP('',({}));\n", oe_list.join(",")));
        let fb_id = alloc();
        s.push_str(&format!("#{fb_id}=FACE_OUTER_BOUND('',#{el_id},.T.);\n"));
        let n_dir = alloc();
        let r_dir = alloc();
        let ax_id = alloc();
        let pl_id = alloc();
        let af_id = alloc();
        s.push_str(&format!("#{n_dir}=DIRECTION('',({:.8},{:.8},{:.8}));\n", fnrm.x, fnrm.y, fnrm.z));
        s.push_str(&format!("#{r_dir}=DIRECTION('',({:.8},{:.8},{:.8}));\n", ref_dir.x, ref_dir.y, ref_dir.z));
        s.push_str(&format!("#{ax_id}=AXIS2_PLACEMENT_3D('',#{},#{n_dir},#{r_dir});\n", cp_ids[fv[0]]));
        s.push_str(&format!("#{pl_id}=PLANE('',#{ax_id});\n"));
        s.push_str(&format!("#{af_id}=ADVANCED_FACE('',(#{fb_id}),#{pl_id},.T.);\n"));
        face_ids[*shell_id].push(af_id);
        shell_face_mats[*shell_id].push((af_id, *mat_id));
    }

    let mut shell_ids = Vec::with_capacity(shells.len());
    for faces in face_ids {
        if faces.is_empty() {
            return Err(format!("empty STEP shell in '{solid_name}'"));
        }
        let id = alloc();
        let refs: Vec<_> = faces.iter().map(|f| format!("#{f}")).collect();
        s.push_str(&format!("#{id}=CLOSED_SHELL('',({}));\n", refs.join(",")));
        shell_ids.push(id);
    }
    let mut voids = vec![Vec::new(); shells.len()];
    let mut void_mats: Vec<Vec<(usize, u16)>> = vec![Vec::new(); shells.len()];
    for (i, shell) in shells.iter().enumerate().filter(|(_, sh)| sh.volume < 0.0) {
        let sample = mesh.verts[mesh.faces[shell.faces[0]].verts[0]];
        let (owner, _) = shells
            .iter()
            .enumerate()
            .filter(|(_, outer)| outer.volume > 0.0 && outer.contains(mesh, sample))
            .min_by(|(_, a), (_, b)| a.volume.total_cmp(&b.volume))
            .ok_or_else(|| format!("orphan inward STEP shell in '{solid_name}'"))?;
        let id = alloc();
        s.push_str(&format!("#{id}=ORIENTED_CLOSED_SHELL('',*,#{},.F.);\n", shell_ids[i]));
        voids[owner].push(format!("#{id}"));
        void_mats[owner].extend_from_slice(&shell_face_mats[i]);
    }
    let name = step_escape_str(solid_name);
    let mut solids = Vec::new();
    for (i, shell) in shells.iter().enumerate().filter(|(_, sh)| sh.volume >= 0.0) {
        if shell.volume == 0.0 {
            return Err(format!("zero-volume STEP shell in '{solid_name}'"));
        }
        let id = alloc();
        let outer = shell_ids[i];
        if voids[i].is_empty() {
            s.push_str(&format!("#{id}=MANIFOLD_SOLID_BREP('{name}',#{outer});\n"));
        } else {
            s.push_str(&format!(
                "#{id}=BREP_WITH_VOIDS('{name}',#{outer},({}));\n",
                voids[i].join(",")
            ));
        }
        let mut fm = std::mem::take(&mut shell_face_mats[i]);
        fm.extend_from_slice(&void_mats[i]);
        solids.push(crate::step_brep::StepSolidInfo {
            msb_id: id,
            face_mats: fm,
        });
    }
    Ok(solids)
}

/// Emit ISO 10303-21 AP214 `COLOUR_RGB` / `STYLED_ITEM` /
/// `MECHANICAL_DESIGN_GEOMETRIC_PRESENTATION_REPRESENTATION` for all solids carrying materials.
fn emit_step_presentation_styles(
    solids: &[(crate::step_brep::StepSolidInfo, &PolyMesh)],
    s: &mut String,
    next_id: &mut usize,
) {
    let mut alloc = || {
        let id = *next_id;
        *next_id += 1;
        id
    };
    let mut style_cache: std::collections::BTreeMap<(String, i32, i32, i32), usize> =
        std::collections::BTreeMap::new();
    let mut styled_items: Vec<usize> = Vec::new();

    let mut get_psa = |name: &str, rgb: [f32; 3], s: &mut String, alloc: &mut dyn FnMut() -> usize| -> usize {
        let r = f64::from(rgb[0]).clamp(0.0, 1.0);
        let g = f64::from(rgb[1]).clamp(0.0, 1.0);
        let b = f64::from(rgb[2]).clamp(0.0, 1.0);
        let key = (
            step_escape_str(name),
            (r * 10000.0).round() as i32,
            (g * 10000.0).round() as i32,
            (b * 10000.0).round() as i32,
        );
        if let Some(&psa_id) = style_cache.get(&key) {
            return psa_id;
        }
        let col_id = alloc();
        let fasc_id = alloc();
        let fas_id = alloc();
        let ssfa_id = alloc();
        let sss_id = alloc();
        let ssu_id = alloc();
        let psa_id = alloc();
        s.push_str(&format!(
            "#{col_id}=COLOUR_RGB('{}',{:.6},{:.6},{:.6});\n",
            key.0, r, g, b
        ));
        s.push_str(&format!("#{fasc_id}=FILL_AREA_STYLE_COLOUR('',#{col_id});\n"));
        s.push_str(&format!("#{fas_id}=FILL_AREA_STYLE('',(#{fasc_id}));\n"));
        s.push_str(&format!("#{ssfa_id}=SURFACE_STYLE_FILL_AREA(#{fas_id});\n"));
        s.push_str(&format!("#{sss_id}=SURFACE_SIDE_STYLE('',(#{ssfa_id}));\n"));
        s.push_str(&format!("#{ssu_id}=SURFACE_STYLE_USAGE(.BOTH.,#{sss_id});\n"));
        s.push_str(&format!("#{psa_id}=PRESENTATION_STYLE_ASSIGNMENT((#{ssu_id}));\n"));
        style_cache.insert(key, psa_id);
        psa_id
    };

    for (info, mesh) in solids {
        if mesh.materials.is_empty() || info.face_mats.is_empty() {
            continue;
        }
        let first_mid = info.face_mats[0].1;
        let uniform = info.face_mats.iter().all(|&(_, m)| m == first_mid);
        if uniform {
            let mat = &mesh.materials[(first_mid as usize).min(mesh.materials.len() - 1)];
            let psa_id = get_psa(&mat.name, [mat.color[0], mat.color[1], mat.color[2]], s, &mut alloc);
            let si_id = alloc();
            s.push_str(&format!(
                "#{si_id}=STYLED_ITEM('{}',(#{psa_id}),#{});\n",
                step_escape_str(&mat.name),
                info.msb_id
            ));
            styled_items.push(si_id);
        } else {
            for &(af_id, mid) in &info.face_mats {
                let mat = &mesh.materials[(mid as usize).min(mesh.materials.len() - 1)];
                let psa_id = get_psa(&mat.name, [mat.color[0], mat.color[1], mat.color[2]], s, &mut alloc);
                let si_id = alloc();
                s.push_str(&format!(
                    "#{si_id}=STYLED_ITEM('{}',(#{psa_id}),#{af_id});\n",
                    step_escape_str(&mat.name),
                ));
                styled_items.push(si_id);
            }
        }
    }

    if !styled_items.is_empty() {
        let mdgpr_id = alloc();
        let list: Vec<String> = styled_items.iter().map(|id| format!("#{id}")).collect();
        s.push_str(&format!(
            "#{mdgpr_id}=MECHANICAL_DESIGN_GEOMETRIC_PRESENTATION_REPRESENTATION('',({}),#13);\n",
            list.join(",")
        ));
    }
}

/// Export a multi-solid analytic B-Rep STEP (AP214) scene declaring `unit`.
///
/// Single-part exports emit one `ADVANCED_BREP_SHAPE_REPRESENTATION`; multi-part scenes emit a
/// true AP214 assembly hierarchy (`PRODUCT` + `NEXT_ASSEMBLY_USAGE_OCCURRENCE` per part). Any
/// part/face `mat(...)` colors are preserved via `COLOUR_RGB` / `STYLED_ITEM`.
pub fn write_scene_step_bytes_with_unit(parts: &[(&str, &PolyMesh)], unit: Unit) -> Result<Vec<u8>, String> {
    let non_empty: Vec<(&str, &PolyMesh)> = parts
        .iter()
        .copied()
        .filter(|(_, m)| !m.verts.is_empty() && !m.faces.is_empty())
        .collect();
    if non_empty.is_empty() {
        return Err("cannot export empty scene to STEP".into());
    }
    let est_v: usize = non_empty.iter().map(|(_, m)| m.verts.len()).sum();
    let est_f: usize = non_empty.iter().map(|(_, m)| m.faces.len()).sum();
    let is_assembly = non_empty.len() > 1;
    let rep_name = if is_assembly { "sculta_scene" } else { "sculta_part" };
    let mut s = String::with_capacity(est_v * 120 + est_f * 480 + 2048);
    s.push_str(&format!(
        "ISO-10303-21;\n\
         HEADER;\n\
         FILE_DESCRIPTION(('Sculta Pure-Rust Manifold Solid B-Rep'),'2;1');\n\
         FILE_NAME('{rep_name}.step','2026-12-03T00:00:00',('sculta'),('sculta-core 0.4'),'sculta-core','sculta','');\n\
         FILE_SCHEMA(('AUTOMOTIVE_DESIGN {{ 1 0 10303 214 1 1 1 1 }}'));\n\
         ENDSEC;\n\
         DATA;\n\
         #1=APPLICATION_CONTEXT('automotive design');\n\
         #2=APPLICATION_PROTOCOL_DEFINITION('international standard','automotive_design',2000,#1);\n\
         #3=PRODUCT_CONTEXT('',#1,'mechanical');\n\
         #4=PRODUCT('{rep_name}','{rep_name}','',(#3));\n\
         #5=PRODUCT_DEFINITION_FORMATION('','',#4);\n\
         #6=PRODUCT_DEFINITION_CONTEXT('part definition',#1,'design');\n\
         #7=PRODUCT_DEFINITION('design','',#5,#6);\n\
         #8=PRODUCT_DEFINITION_SHAPE('','',#7);\n"
    ));
    s.push_str(&step_length_unit_entities(unit));
    s.push_str(&format!(
        "#10=(NAMED_UNIT(*)PLANE_ANGLE_UNIT()SI_UNIT($,.RADIAN.));\n\
         #11=(NAMED_UNIT(*)SI_UNIT($,.STERADIAN.)SOLID_ANGLE_UNIT());\n\
         #12=UNCERTAINTY_MEASURE_WITH_UNIT(LENGTH_MEASURE({:.6E}),#9,'distance_accuracy_value','');\n\
         #13=(GEOMETRIC_REPRESENTATION_CONTEXT(3)GLOBAL_UNCERTAINTY_ASSIGNED_CONTEXT((#12))GLOBAL_UNIT_ASSIGNED_CONTEXT((#9,#10,#11))REPRESENTATION_CONTEXT('Context3D','3D Context'));\n",
        1e-6 / unit.meters_per_unit()
    ));

    let mut next_id = 20usize;
    let mut emitted: Vec<(&str, Vec<crate::step_brep::StepSolidInfo>, &PolyMesh)> =
        Vec::with_capacity(non_empty.len());
    for &(name, mesh) in &non_empty {
        let infos = append_step_solids(mesh, name, &mut s, &mut next_id)?;
        if !infos.is_empty() {
            emitted.push((name, infos, mesh));
        }
    }
    if emitted.is_empty() {
        return Err("cannot export empty scene to STEP".into());
    }

    let mut alloc = || {
        let id = next_id;
        next_id += 1;
        id
    };

    if emitted.len() == 1 {
        let rep_id = alloc();
        let sdr_id = alloc();
        let prpc_id = alloc();
        let item_refs: Vec<String> = emitted[0]
            .1
            .iter()
            .map(|info| format!("#{}", info.msb_id))
            .collect();
        s.push_str(&format!(
            "#{rep_id}=ADVANCED_BREP_SHAPE_REPRESENTATION('{rep_name}',({}),#13);\n",
            item_refs.join(",")
        ));
        s.push_str(&format!("#{sdr_id}=SHAPE_DEFINITION_REPRESENTATION(#8,#{rep_id});\n"));
        s.push_str(&format!(
            "#{prpc_id}=PRODUCT_RELATED_PRODUCT_CATEGORY('part','',(#4));\n"
        ));
    } else {
        // Multi-part AP214 assembly hierarchy with per-part PRODUCT + NEXT_ASSEMBLY_USAGE_OCCURRENCE.
        let orig_cp = alloc();
        let dir_z = alloc();
        let dir_x = alloc();
        let root_ax = alloc();
        let root_rep = alloc();
        let root_sdr = alloc();
        s.push_str(&format!("#{orig_cp}=CARTESIAN_POINT('',(0.00000000,0.00000000,0.00000000));\n"));
        s.push_str(&format!("#{dir_z}=DIRECTION('',(0.00000000,0.00000000,1.00000000));\n"));
        s.push_str(&format!("#{dir_x}=DIRECTION('',(1.00000000,0.00000000,0.00000000));\n"));
        s.push_str(&format!("#{root_ax}=AXIS2_PLACEMENT_3D('world',#{orig_cp},#{dir_z},#{dir_x});\n"));
        s.push_str(&format!(
            "#{root_rep}=SHAPE_REPRESENTATION('{rep_name}',(#{root_ax}),#13);\n"
        ));
        s.push_str(&format!(
            "#{root_sdr}=SHAPE_DEFINITION_REPRESENTATION(#8,#{root_rep});\n"
        ));

        let mut all_prod_ids = vec![4usize];
        for (part_name, infos, _) in &emitted {
            let esc = step_escape_str(part_name);
            let p_id = alloc();
            let pdf_id = alloc();
            let pd_id = alloc();
            let pds_id = alloc();
            let p_ax = alloc();
            let p_rep = alloc();
            let p_sdr = alloc();
            let idt_id = alloc();
            let srr_id = alloc();
            let nauo_id = alloc();
            let npds_id = alloc();
            let cdsr_id = alloc();
            all_prod_ids.push(p_id);
            s.push_str(&format!("#{p_id}=PRODUCT('{esc}','{esc}','',(#3));\n"));
            s.push_str(&format!("#{pdf_id}=PRODUCT_DEFINITION_FORMATION('','',#{p_id});\n"));
            s.push_str(&format!("#{pd_id}=PRODUCT_DEFINITION('design','',#{pdf_id},#6);\n"));
            s.push_str(&format!("#{pds_id}=PRODUCT_DEFINITION_SHAPE('','',#{pd_id});\n"));
            s.push_str(&format!(
                "#{p_ax}=AXIS2_PLACEMENT_3D('{esc}',#{orig_cp},#{dir_z},#{dir_x});\n"
            ));
            let mut rep_items: Vec<String> = infos.iter().map(|info| format!("#{}", info.msb_id)).collect();
            rep_items.push(format!("#{p_ax}"));
            s.push_str(&format!(
                "#{p_rep}=ADVANCED_BREP_SHAPE_REPRESENTATION('{esc}',({}),#13);\n",
                rep_items.join(",")
            ));
            s.push_str(&format!(
                "#{p_sdr}=SHAPE_DEFINITION_REPRESENTATION(#{pds_id},#{p_rep});\n"
            ));
            s.push_str(&format!(
                "#{idt_id}=ITEM_DEFINED_TRANSFORMATION('','',#{root_ax},#{p_ax});\n"
            ));
            s.push_str(&format!(
                "#{srr_id}=(REPRESENTATION_RELATIONSHIP('','',#{p_rep},#{root_rep})REPRESENTATION_RELATIONSHIP_WITH_TRANSFORMATION(#{idt_id})SHAPE_REPRESENTATION_RELATIONSHIP());\n"
            ));
            s.push_str(&format!(
                "#{nauo_id}=NEXT_ASSEMBLY_USAGE_OCCURRENCE('{esc}','{esc}','',#7,#{pd_id},$);\n"
            ));
            s.push_str(&format!(
                "#{npds_id}=PRODUCT_DEFINITION_SHAPE('','',#{nauo_id});\n"
            ));
            s.push_str(&format!(
                "#{cdsr_id}=CONTEXT_DEPENDENT_SHAPE_REPRESENTATION(#{srr_id},#{npds_id});\n"
            ));
        }
        let prpc_id = alloc();
        let prod_list: Vec<String> = all_prod_ids.iter().map(|id| format!("#{id}")).collect();
        s.push_str(&format!(
            "#{prpc_id}=PRODUCT_RELATED_PRODUCT_CATEGORY('part','',({}));\n",
            prod_list.join(",")
        ));
    }

    let style_inputs: Vec<(crate::step_brep::StepSolidInfo, &PolyMesh)> = emitted
        .into_iter()
        .flat_map(|(_, infos, mesh)| infos.into_iter().map(move |info| (info, mesh)))
        .collect();
    emit_step_presentation_styles(&style_inputs, &mut s, &mut next_id);

    s.push_str("ENDSEC;\nEND-ISO-10303-21;\n");
    Ok(s.into_bytes())
}

/// Export a PolyMesh to analytic B-Rep STEP (AP214), falling back to planar-face STEP on
/// untagged or non-manifold meshes. Coordinates are written in model units and the
/// geometric context declares `unit` as its length unit. The 1e-6 m distance accuracy is
/// converted into model units so it stays physically constant.
pub fn write_step_bytes_with_unit(mesh: &PolyMesh, unit: Unit) -> Result<Vec<u8>, String> {
    if mesh.faces.is_empty() || mesh.verts.is_empty() {
        return Err("cannot export empty mesh to STEP".into());
    }
    write_scene_step_bytes_with_unit(&[("sculta_solid", mesh)], unit)
}

/// Export a PolyMesh to ISO 10303-21 STEP (AP214) analytic B-Rep manifold solid (`.step` / `.stp`).
pub fn write_step(mesh: &PolyMesh, path: &Path) -> Result<(), String> {
    write_step_with_unit(mesh, path, Unit::Meter)
}

/// Export a PolyMesh to an analytic B-Rep STEP file declaring `unit`.
pub fn write_step_with_unit(mesh: &PolyMesh, path: &Path, unit: Unit) -> Result<(), String> {
    let bytes = write_step_bytes_with_unit(mesh, unit)?;
    let f = File::create(path).map_err(|e| format!("create {}: {e}", path.display()))?;
    let mut w = BufWriter::new(f);
    w.write_all(&bytes).map_err(|e| e.to_string())?;
    w.flush().map_err(|e| e.to_string())
}

/// Export by extension string (`glb`, `obj`, `stl`, `3mf`, `step`, `stp`) into memory bytes,
/// treating model coordinates as metres.
pub fn export_mesh_bytes(mesh: &PolyMesh, ext: &str) -> Result<Vec<u8>, String> {
    export_mesh_bytes_with_unit(mesh, ext, Unit::Meter)
}

/// Export by extension string into memory bytes for a model authored in `unit`.
///
/// - `3mf` / `step` / `stp`: coordinates are kept in model units and the unit is declared in the file.
/// - `glb`: glTF is defined in metres, so positions are scaled from `unit` to metres.
/// - `obj` / `stl`: no unit field exists; coordinates are written in model units (slicers read STL as mm).
pub fn export_mesh_bytes_with_unit(mesh: &PolyMesh, ext: &str, unit: Unit) -> Result<Vec<u8>, String> {
    match ext.trim_start_matches('.').to_lowercase().as_str() {
        "glb" => write_glb_bytes_with_unit(mesh, true, unit),
        "obj" => write_obj_bytes(mesh),
        "stl" => write_stl_binary_bytes(mesh),
        "3mf" => write_3mf_bytes_with_unit(mesh, unit),
        "step" | "stp" => write_step_bytes_with_unit(mesh, unit),
        other => Err(format!(
            "unsupported export extension '.{other}' (supported: .glb, .obj, .stl, .3mf, .step)"
        )),
    }
}

/// Convert glTF 2.0 binary (`.glb`) bytes into a native Blender `.blend` file via Blender CLI.
///
/// Locates Blender via `BLENDER_BIN`, then `blender` on `PATH`, and on macOS falls back to
/// `/Applications/Blender.app/Contents/MacOS/Blender`.
#[cfg(not(target_arch = "wasm32"))]
pub fn write_blend_from_glb_bytes(glb_bytes: &[u8], out: &Path) -> Result<(), String> {
    use std::process::Command;
    use std::sync::atomic::{AtomicU64, Ordering};

    static COUNTER: AtomicU64 = AtomicU64::new(0);

    let abs_out = if out.is_absolute() {
        out.to_path_buf()
    } else {
        std::env::current_dir()
            .map_err(|e| format!("resolve current dir: {e}"))?
            .join(out)
    };
    if let Some(parent) = abs_out.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("create output dir {}: {e}", parent.display()))?;
        }
    }

    let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
    let tmp_glb = std::env::temp_dir().join(format!(
        "sculta_blend_bridge_{}_{}.glb",
        std::process::id(),
        seq
    ));
    std::fs::write(&tmp_glb, glb_bytes)
        .map_err(|e| format!("write temp glb {}: {e}", tmp_glb.display()))?;

    let py = format!(
        "import bpy; bpy.ops.wm.read_factory_settings(use_empty=True); \
         bpy.ops.import_scene.gltf(filepath={:?}); \
         bpy.ops.wm.save_as_mainfile(filepath={:?})",
        tmp_glb.to_string_lossy(),
        abs_out.to_string_lossy()
    );

    let candidates: Vec<String> = match std::env::var("BLENDER_BIN") {
        Ok(v) if !v.trim().is_empty() => vec![v],
        _ => {
            #[cfg(target_os = "macos")]
            {
                vec![
                    "blender".to_string(),
                    "/Applications/Blender.app/Contents/MacOS/Blender".to_string(),
                ]
            }
            #[cfg(not(target_os = "macos"))]
            {
                vec!["blender".to_string()]
            }
        }
    };

    let timeout_secs: u64 = std::env::var("BLENDER_TIMEOUT_SECS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(60)
        .clamp(5, 600);
    let timeout = std::time::Duration::from_secs(timeout_secs);

    let mut last_not_found = false;
    let mut result = None;
    for bin in &candidates {
        match Command::new(bin)
            .args(["--background", "--factory-startup", "--python-expr", &py])
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
        {
            Ok(mut child) => {
                let start = std::time::Instant::now();
                loop {
                    match child.try_wait() {
                        Ok(Some(_)) => {
                            let output = child.wait_with_output().map_err(|e| {
                                let _ = std::fs::remove_file(&tmp_glb);
                                format!("failed to read Blender bridge output ({bin}): {e}")
                            })?;
                            result = Some((bin.as_str(), output));
                            break;
                        }
                        Ok(None) => {
                            if start.elapsed() >= timeout {
                                let _ = child.kill();
                                let _ = child.wait();
                                let _ = std::fs::remove_file(&tmp_glb);
                                return Err(format!(
                                    "Blender .blend export timed out after {timeout_secs}s ({bin})"
                                ));
                            }
                            std::thread::sleep(std::time::Duration::from_millis(25));
                        }
                        Err(e) => {
                            let _ = child.kill();
                            let _ = child.wait();
                            let _ = std::fs::remove_file(&tmp_glb);
                            return Err(format!("failed waiting on Blender bridge ({bin}): {e}"));
                        }
                    }
                }
                break;
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                last_not_found = true;
                continue;
            }
            Err(e) => {
                let _ = std::fs::remove_file(&tmp_glb);
                return Err(format!("failed to invoke Blender bridge ({bin}): {e}"));
            }
        }
    }
    let _ = std::fs::remove_file(&tmp_glb);

    let Some((bin, output)) = result else {
        let tried = candidates.join(", ");
        let hint = if last_not_found {
            "install Blender or set BLENDER_BIN=/path/to/blender"
        } else {
            "set BLENDER_BIN=/path/to/blender"
        };
        return Err(format!(
            "Blender executable not found for .blend export (tried: {tried}; {hint})"
        ));
    };

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let stdout = String::from_utf8_lossy(&output.stdout);
        let detail = if stderr.trim().is_empty() { stdout.trim() } else { stderr.trim() };
        return Err(format!("Blender .blend export failed ({bin}): {detail}"));
    }
    Ok(())
}

/// Export a PolyMesh to a Blender `.blend` file via the optional Blender CLI bridge.
#[cfg(not(target_arch = "wasm32"))]
pub fn write_blend_with_unit(mesh: &PolyMesh, path: &Path, unit: Unit) -> Result<(), String> {
    let glb_bytes = write_glb_bytes_with_unit(mesh, true, unit)?;
    write_blend_from_glb_bytes(&glb_bytes, path)
}

/// Export by extension (.glb, .obj, .stl, .3mf, .step, .stp, and .blend on native),
/// treating model coordinates as metres.
pub fn export_mesh(mesh: &PolyMesh, path: &Path) -> Result<(), String> {
    export_mesh_with_unit(mesh, path, Unit::Meter)
}

/// Export by extension (.glb, .obj, .stl, .3mf, .step, .stp, and .blend on native)
/// for a model authored in `unit` (see [`export_mesh_bytes_with_unit`] for per-format behaviour).
pub fn export_mesh_with_unit(mesh: &PolyMesh, path: &Path, unit: Unit) -> Result<(), String> {
    export_mesh_with_name(mesh, path, unit, "sculta_mesh")
}

pub(crate) fn export_mesh_with_name(
    mesh: &PolyMesh,
    path: &Path,
    unit: Unit,
    name: &str,
) -> Result<(), String> {
    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .map(|s| s.to_lowercase())
        .unwrap_or_default();
    match ext.as_str() {
        "glb" => write_named_glb(mesh, path, true, unit, name),
        "obj" => write_obj(mesh, path),
        "stl" => write_stl_binary(mesh, path),
        "3mf" => write_3mf_with_unit(mesh, path, unit),
        "step" | "stp" => write_step_with_unit(mesh, path, unit),
        #[cfg(not(target_arch = "wasm32"))]
        "blend" => write_blend_with_unit(mesh, path, unit),
        _ => {
            #[cfg(not(target_arch = "wasm32"))]
            let supported = ".glb, .obj, .stl, .3mf, .step, .blend";
            #[cfg(target_arch = "wasm32")]
            let supported = ".glb, .obj, .stl, .3mf, .step";
            Err(format!("unsupported export extension '.{ext}' (supported: {supported})"))
        }
    }
}
