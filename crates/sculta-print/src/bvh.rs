//! Pure-Rust 4-wide SIMD triangle AABB BVH with Möller–Trumbore raycasting,
//! Ericson closest-point surface distance, and AABB overlap queries.

use sculta_core::bvh4::Bvh4;
use sculta_core::math::{Aabb, Vec3};
use sculta_core::PolyMesh;

#[derive(Debug, Clone, Copy)]
pub struct BvhTri {
    pub face_idx: usize,
    pub v0: Vec3,
    pub v1: Vec3,
    pub v2: Vec3,
    pub normal: Vec3,
    pub aabb: Aabb,
    pub centroid: Vec3,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RayHit {
    pub t: f64,
    pub point: Vec3,
    pub face_idx: usize,
    pub tri_idx: usize,
    pub normal: Vec3,
    pub u: f64,
    pub v: f64,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ClosestPointHit {
    pub dist_sq: f64,
    pub dist: f64,
    pub point: Vec3,
    pub face_idx: usize,
    pub tri_idx: usize,
    pub normal: Vec3,
}

pub struct TriBvh {
    tris: Vec<BvhTri>,
    bvh: Bvh4,
    root_aabb: Aabb,
}

impl TriBvh {
    pub fn build(mesh: &PolyMesh) -> Self {
        let mut tris = Vec::with_capacity(mesh.faces.len() * 2);
        let mut root_aabb = Aabb::empty();

        for fi in 0..mesh.faces.len() {
            for [ia, ib, ic] in mesh.triangulate_face(fi) {
                if ia >= mesh.verts.len() || ib >= mesh.verts.len() || ic >= mesh.verts.len() {
                    continue;
                }
                let v0 = mesh.verts[ia];
                let v1 = mesh.verts[ib];
                let v2 = mesh.verts[ic];
                if !v0.is_finite() || !v1.is_finite() || !v2.is_finite() {
                    continue;
                }
                let cross = (v1 - v0).cross(v2 - v0);
                let len = cross.len();
                if !len.is_finite() || len < 1e-12 {
                    continue;
                }
                let normal = cross / len;
                let aabb = Aabb {
                    min: v0.min(v1).min(v2),
                    max: v0.max(v1).max(v2),
                };
                let centroid = (v0 + v1 + v2) * (1.0 / 3.0);
                root_aabb.include(aabb.min);
                root_aabb.include(aabb.max);
                tris.push(BvhTri {
                    face_idx: fi,
                    v0,
                    v1,
                    v2,
                    normal,
                    aabb,
                    centroid,
                });
            }
        }

        let bvh = Bvh4::build(tris.len(), |i| tris[i].aabb, |i| tris[i].centroid);
        Self {
            tris,
            bvh,
            root_aabb,
        }
    }

    #[inline]
    pub fn tris(&self) -> &[BvhTri] {
        &self.tris
    }

    #[inline]
    pub fn root_aabb(&self) -> Aabb {
        self.root_aabb
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.tris.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.tris.is_empty()
    }

    #[inline]
    pub fn raycast(&self, origin: Vec3, dir: Vec3, skip_face: Option<usize>) -> Option<RayHit> {
        self.raycast_min_t(origin, dir, 1e-7, skip_face)
    }

    pub fn raycast_min_t(
        &self,
        origin: Vec3,
        dir: Vec3,
        min_t: f64,
        skip_face: Option<usize>,
    ) -> Option<RayHit> {
        if self.bvh.is_empty() || !origin.is_finite() || !dir.is_finite() {
            return None;
        }
        let len_sq = dir.len_sq();
        if !len_sq.is_finite() || len_sq < 1e-24 {
            return None;
        }
        let d = dir / len_sq.sqrt();
        let min_t = if min_t.is_finite() && min_t > 0.0 {
            min_t
        } else {
            1e-7
        };

        let mut best_t = f64::INFINITY;
        let mut best_hit: Option<RayHit> = None;

        self.bvh
            .traverse_ray_ordered(origin, d, 1e-7, &mut best_t, |leaf, cur_best_t| {
                for &ti_u32 in leaf {
                    let ti = ti_u32 as usize;
                    let tri = &self.tris[ti];
                    if Some(tri.face_idx) == skip_face {
                        continue;
                    }
                    if let Some((t, u, v)) = ray_tri_mt(origin, d, tri, min_t, *cur_best_t) {
                        *cur_best_t = t;
                        best_hit = Some(RayHit {
                            t,
                            point: origin + d * t,
                            face_idx: tri.face_idx,
                            tri_idx: ti,
                            normal: tri.normal,
                            u,
                            v,
                        });
                    }
                }
            });

        best_hit
    }

    pub fn closest_point(&self, p: Vec3) -> Option<ClosestPointHit> {
        if self.bvh.is_empty() || !p.is_finite() {
            return None;
        }
        let mut best_d2 = f64::INFINITY;
        let mut best_hit: Option<ClosestPointHit> = None;
        let query = Aabb { min: p, max: p };

        self.bvh
            .traverse_closest(&query, &mut best_d2, false, |leaf, cur_best_d2| {
                for &ti_u32 in leaf {
                    let ti = ti_u32 as usize;
                    let tri = &self.tris[ti];
                    if point_aabb_dist_sq(p, &tri.aabb) >= *cur_best_d2 {
                        continue;
                    }
                    let cp = closest_pt_on_tri(p, tri.v0, tri.v1, tri.v2);
                    let d2 = (cp - p).len_sq();
                    if d2 < *cur_best_d2 {
                        *cur_best_d2 = d2;
                        best_hit = Some(ClosestPointHit {
                            dist_sq: d2,
                            dist: d2.sqrt(),
                            point: cp,
                            face_idx: tri.face_idx,
                            tri_idx: ti,
                            normal: tri.normal,
                        });
                    }
                }
                false
            });

        best_hit
    }

    pub fn surface_distance(&self, p: Vec3) -> Option<f64> {
        self.closest_point(p).map(|h| h.dist)
    }

    pub fn query_aabb(&self, query: &Aabb, eps: f64, out: &mut Vec<usize>) {
        out.clear();
        self.bvh.for_each_aabb_overlap(query, eps, |leaf| {
            for &ti_u32 in leaf {
                let ti = ti_u32 as usize;
                if self.tris[ti].aabb.overlaps(query, eps) {
                    out.push(ti);
                }
            }
        });
    }
}

#[inline]
fn ray_tri_mt(
    origin: Vec3,
    dir: Vec3,
    tri: &BvhTri,
    min_t: f64,
    best_t: f64,
) -> Option<(f64, f64, f64)> {
    let e1 = tri.v1 - tri.v0;
    let e2 = tri.v2 - tri.v0;
    let h = dir.cross(e2);
    let a = e1.dot(h);
    if a.abs() < 1e-12 {
        return None;
    }
    let f = 1.0 / a;
    let s = origin - tri.v0;
    let u = f * s.dot(h);
    if !(-1e-7..=1.0 + 1e-7).contains(&u) {
        return None;
    }
    let q = s.cross(e1);
    let v = f * dir.dot(q);
    if v < -1e-7 || u + v > 1.0 + 1e-7 {
        return None;
    }
    let t = f * e2.dot(q);
    if t > min_t && t < best_t {
        Some((t, u.clamp(0.0, 1.0), v.clamp(0.0, 1.0)))
    } else {
        None
    }
}

#[inline]
fn point_aabb_dist_sq(p: Vec3, bb: &Aabb) -> f64 {
    let dx = (bb.min.x - p.x).max(0.0).max(p.x - bb.max.x);
    let dy = (bb.min.y - p.y).max(0.0).max(p.y - bb.max.y);
    let dz = (bb.min.z - p.z).max(0.0).max(p.z - bb.max.z);
    dx * dx + dy * dy + dz * dz
}

#[inline]
pub(crate) fn closest_pt_on_tri(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> Vec3 {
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

#[cfg(test)]
mod tests {
    use super::*;
    use sculta_core::primitives::{make_box, make_extrude_2d};

    #[test]
    fn test_bvh_raycast_axes_and_skip_face() {
        let m = make_box(20.0, 10.0, 6.0, 1);
        let bvh = TriBvh::build(&m);
        assert_eq!(bvh.len(), 12);
        assert!(!bvh.is_empty());

        // Top face is face 0 at z = +3.0; shooting -Z from z=2.999 skipping face 0 hits bottom at z = -3.0
        let top_fi = (0..m.faces.len())
            .find(|&fi| m.face_normal(fi).z > 0.9)
            .unwrap();
        let hit = bvh
            .raycast(Vec3::new(0.0, 0.0, 2.999), Vec3::new(0.0, 0.0, -1.0), Some(top_fi))
            .unwrap();
        assert!((hit.t - 5.999).abs() < 1e-6);
        assert!(hit.normal.z < -0.9);

        // Positive X and negative Y axis-aligned rays (testing zero-component slab safety)
        let hx = bvh
            .raycast(Vec3::new(-9.99, 0.0, 0.0), Vec3::new(1.0, 0.0, 0.0), None)
            .unwrap();
        assert!((hx.t - 19.99).abs() < 1e-6);

        let hy = bvh
            .raycast(Vec3::new(0.0, 10.0, 0.0), Vec3::new(0.0, -1.0, 0.0), None)
            .unwrap();
        assert!((hy.t - 5.0).abs() < 1e-6);

        // Oblique ray from outside
        let h_obl = bvh
            .raycast(Vec3::new(-20.0, -20.0, -20.0), Vec3::new(1.0, 1.0, 1.0), None)
            .unwrap();
        assert!(h_obl.t > 0.0);
    }

    #[test]
    fn test_bvh_concave_ngon_and_closest_point() {
        // Concave L-shape extruded 10 mm in Z
        let outer = vec![
            (0.0, 0.0),
            (20.0, 0.0),
            (20.0, 6.0),
            (6.0, 6.0),
            (6.0, 20.0),
            (0.0, 20.0),
        ];
        let l_mesh = make_extrude_2d(&outer, 0.0, 10.0, 1).unwrap();
        let bvh = TriBvh::build(&l_mesh);
        assert!(bvh.len() >= 16);

        // Inside the concave notch (15, 15, 5): ray in +Z should miss!
        assert!(bvh
            .raycast(Vec3::new(15.0, 15.0, 5.0), Vec3::new(0.0, 0.0, 1.0), None)
            .is_none());

        // Inside the L arm (3, 15, 10.1): ray in -Z should hit top face at t = 0.1
        let hit = bvh
            .raycast(Vec3::new(3.0, 15.0, 10.1), Vec3::new(0.0, 0.0, -1.0), None)
            .unwrap();
        assert!((hit.t - 0.1).abs() < 1e-6);

        // Closest point from (10, 10, 5) to the L-notch walls (x=6 or y=6) is distance 4.0
        let dist = bvh.surface_distance(Vec3::new(10.0, 10.0, 5.0)).unwrap();
        assert!((dist - 4.0).abs() < 1e-6);

        let mut hits = Vec::new();
        bvh.query_aabb(
            &Aabb {
                min: Vec3::new(0.0, 0.0, 0.0),
                max: Vec3::new(7.0, 7.0, 10.0),
            },
            1e-4,
            &mut hits,
        );
        assert!(!hits.is_empty());
    }

    #[test]
    fn test_bvh_query_aabb_negative_eps_and_deep_overflow() {
        let m = make_box(10.0, 10.0, 10.0, 1);
        let bvh = TriBvh::build(&m);
        let q = Aabb {
            min: Vec3::new(-6.0, -6.0, -6.0),
            max: Vec3::new(6.0, 6.0, 6.0),
        };
        let mut hits = Vec::new();
        bvh.query_aabb(&q, -0.5, &mut hits);
        assert_eq!(hits.len(), 12, "shrunk [-5.5..5.5]^3 should hit all 12 box tris");

        // Inverted shrunk box [1..-1]^3 must return 0 hits
        bvh.query_aabb(&q, -7.0, &mut hits);
        assert!(hits.is_empty(), "over-shrunk empty box must return no hits");

        // NaN eps must return 0 hits
        bvh.query_aabb(&q, f64::NAN, &mut hits);
        assert!(hits.is_empty(), "NaN eps must return no hits");

        // Skewed binary tree forcing >128 stack depth into overflow Vec
        let mut deep = PolyMesh::new();
        for i in 0..200 {
            let x = -2.0_f64.powi(200 - i);
            let v0 = deep.add_vert(Vec3::new(x, 0.0, 0.0));
            let v1 = deep.add_vert(Vec3::new(x, 1.0, 0.0));
            let v2 = deep.add_vert(Vec3::new(x, 0.0, 1.0));
            deep.add_face(vec![v0, v1, v2], 1, None);
        }
        let deep_bvh = TriBvh::build(&deep);
        assert_eq!(deep_bvh.len(), 200);
        let full_bb = deep_bvh.root_aabb();
        deep_bvh.query_aabb(&full_bb, 1.0, &mut hits);
        assert_eq!(hits.len(), 200);
    }
}
