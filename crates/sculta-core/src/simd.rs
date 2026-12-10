//! Zero-dependency, stable-Rust 128-bit 4-lane `f32` SIMD abstraction (`F32x4` + `Mask32x4`)
//! backed by `aarch64` NEON, `wasm32` `simd128`, `x86_64` SSE2, or an aligned scalar fallback.

use std::ops::{Add, Mul, Sub};

// ============================================================================
// Backend 1: Apple Silicon / ARM64 NEON (mandatory baseline on aarch64)
// ============================================================================
#[cfg(target_arch = "aarch64")]
mod imp {
    use core::arch::aarch64::{
        float32x4_t, uint32x4_t, vaddq_f32, vaddvq_u32, vandq_u32, vbslq_f32, vcgeq_f32, vcgtq_f32,
        vcltq_f32, vdupq_n_f32, vld1q_f32, vld1q_u32, vmaxq_f32, vmaxvq_u32, vminq_f32, vmulq_f32,
        vorrq_u32, vst1q_f32, vsubq_f32,
    };

    #[derive(Clone, Copy, Debug)]
    pub(crate) struct F32x4(pub(super) float32x4_t);

    #[derive(Clone, Copy, Debug)]
    pub(crate) struct Mask32x4(pub(super) uint32x4_t);

    impl F32x4 {
        #[inline]
        pub fn splat(v: f32) -> Self {
            // SAFETY: `vdupq_n_f32` is an unconditional baseline aarch64 NEON register broadcast.
            Self(unsafe { vdupq_n_f32(v) })
        }

        #[inline]
        pub fn new(a: f32, b: f32, c: f32, d: f32) -> Self {
            let arr = [a, b, c, d];
            // SAFETY: `arr` holds 4 initialized contiguous `f32` elements on the stack.
            Self(unsafe { vld1q_f32(arr.as_ptr()) })
        }

        #[inline]
        pub fn load_slice(s: &[f32]) -> Self {
            assert!(
                s.len() >= 4,
                "F32x4::load_slice requires >= 4 elements, got {}",
                s.len()
            );
            // SAFETY: `s.len() >= 4` guarantees 4 initialized contiguous `f32` values at `s.as_ptr()`.
            Self(unsafe { vld1q_f32(s.as_ptr()) })
        }

        #[inline]
        pub fn store_slice(self, dst: &mut [f32]) {
            assert!(
                dst.len() >= 4,
                "F32x4::store_slice requires >= 4 elements, got {}",
                dst.len()
            );
            // SAFETY: `dst.len() >= 4` guarantees 4 writable `f32` slots at `dst.as_mut_ptr()`.
            unsafe { vst1q_f32(dst.as_mut_ptr(), self.0) };
        }

        #[inline]
        pub fn to_array(self) -> [f32; 4] {
            let mut out = [0.0f32; 4];
            // SAFETY: `out` has 4 writable `f32` slots on the stack.
            unsafe { vst1q_f32(out.as_mut_ptr(), self.0) };
            out
        }

        #[inline]
        pub fn add_v(self, rhs: Self) -> Self {
            // SAFETY: baseline aarch64 NEON vector addition.
            Self(unsafe { vaddq_f32(self.0, rhs.0) })
        }

        #[inline]
        pub fn sub_v(self, rhs: Self) -> Self {
            // SAFETY: baseline aarch64 NEON vector subtraction.
            Self(unsafe { vsubq_f32(self.0, rhs.0) })
        }

        #[inline]
        pub fn mul_v(self, rhs: Self) -> Self {
            // SAFETY: baseline aarch64 NEON vector multiplication.
            Self(unsafe { vmulq_f32(self.0, rhs.0) })
        }

        #[inline]
        pub fn min(self, rhs: Self) -> Self {
            // SAFETY: baseline aarch64 NEON lane-wise minimum.
            Self(unsafe { vminq_f32(self.0, rhs.0) })
        }

        #[inline]
        pub fn max(self, rhs: Self) -> Self {
            // SAFETY: baseline aarch64 NEON lane-wise maximum.
            Self(unsafe { vmaxq_f32(self.0, rhs.0) })
        }

        #[inline]
        pub fn ge(self, rhs: Self) -> Mask32x4 {
            // SAFETY: baseline aarch64 NEON `>=` comparison.
            Mask32x4(unsafe { vcgeq_f32(self.0, rhs.0) })
        }

        #[inline]
        pub fn gt(self, rhs: Self) -> Mask32x4 {
            // SAFETY: baseline aarch64 NEON `>` comparison.
            Mask32x4(unsafe { vcgtq_f32(self.0, rhs.0) })
        }

        #[inline]
        pub fn lt(self, rhs: Self) -> Mask32x4 {
            // SAFETY: baseline aarch64 NEON `<` comparison.
            Mask32x4(unsafe { vcltq_f32(self.0, rhs.0) })
        }

        #[inline]
        pub fn select(mask: Mask32x4, if_true: Self, if_false: Self) -> Self {
            // SAFETY: baseline aarch64 NEON bitwise lane select.
            Self(unsafe { vbslq_f32(mask.0, if_true.0, if_false.0) })
        }
    }

    impl Mask32x4 {
        #[inline]
        pub fn and(self, rhs: Self) -> Self {
            // SAFETY: baseline aarch64 NEON bitwise AND.
            Self(unsafe { vandq_u32(self.0, rhs.0) })
        }

        #[inline]
        pub fn or(self, rhs: Self) -> Self {
            // SAFETY: baseline aarch64 NEON bitwise OR.
            Self(unsafe { vorrq_u32(self.0, rhs.0) })
        }

        #[inline]
        pub fn any(self) -> bool {
            // SAFETY: baseline aarch64 NEON horizontal max across 4 u32 mask lanes.
            (unsafe { vmaxvq_u32(self.0) }) != 0
        }

        #[inline]
        pub fn bitmask(self) -> u8 {
            const WEIGHTS: [u32; 4] = [1, 2, 4, 8];
            // SAFETY: `WEIGHTS` holds 4 initialized contiguous `u32` values.
            let w = unsafe { vld1q_u32(WEIGHTS.as_ptr()) };
            // SAFETY: baseline aarch64 NEON bitwise AND of `0`/`0xFFFF_FFFF` lanes with `[1, 2, 4, 8]`.
            let masked = unsafe { vandq_u32(self.0, w) };
            // SAFETY: baseline aarch64 NEON horizontal u32 sum producing a 4-bit mask in `0..=15`.
            (unsafe { vaddvq_u32(masked) }) as u8
        }
    }
}

// ============================================================================
// Backend 2: WebAssembly 128-bit SIMD (`target_feature = "simd128"`)
// ============================================================================
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod imp {
    use core::arch::wasm32::{
        f32x4, f32x4_add, f32x4_ge, f32x4_gt, f32x4_lt, f32x4_mul, f32x4_pmax, f32x4_pmin,
        f32x4_splat, f32x4_sub, i32x4_bitmask, v128, v128_and, v128_any_true, v128_bitselect,
        v128_load, v128_or, v128_store,
    };

    #[derive(Clone, Copy, Debug)]
    pub(crate) struct F32x4(pub(super) v128);

    #[derive(Clone, Copy, Debug)]
    pub(crate) struct Mask32x4(pub(super) v128);

    impl F32x4 {
        #[inline]
        pub fn splat(v: f32) -> Self {
            Self(f32x4_splat(v))
        }

        #[inline]
        pub fn new(a: f32, b: f32, c: f32, d: f32) -> Self {
            Self(f32x4(a, b, c, d))
        }

        #[inline]
        pub fn load_slice(s: &[f32]) -> Self {
            assert!(
                s.len() >= 4,
                "F32x4::load_slice requires >= 4 elements, got {}",
                s.len()
            );
            // SAFETY: `s.len() >= 4` guarantees 16 readable bytes at `s.as_ptr()`, and `v128_load` supports unaligned addresses.
            Self(unsafe { v128_load(s.as_ptr().cast::<v128>()) })
        }

        #[inline]
        pub fn store_slice(self, dst: &mut [f32]) {
            assert!(
                dst.len() >= 4,
                "F32x4::store_slice requires >= 4 elements, got {}",
                dst.len()
            );
            // SAFETY: `dst.len() >= 4` guarantees 16 writable bytes at `dst.as_mut_ptr()`, and `v128_store` supports unaligned addresses.
            unsafe { v128_store(dst.as_mut_ptr().cast::<v128>(), self.0) };
        }

        #[inline]
        pub fn to_array(self) -> [f32; 4] {
            let mut out = [0.0f32; 4];
            // SAFETY: `out` is a 16-byte stack array of 4 `f32` slots.
            unsafe { v128_store(out.as_mut_ptr().cast::<v128>(), self.0) };
            out
        }

        #[inline]
        pub fn add_v(self, rhs: Self) -> Self {
            Self(f32x4_add(self.0, rhs.0))
        }

        #[inline]
        pub fn sub_v(self, rhs: Self) -> Self {
            Self(f32x4_sub(self.0, rhs.0))
        }

        #[inline]
        pub fn mul_v(self, rhs: Self) -> Self {
            Self(f32x4_mul(self.0, rhs.0))
        }

        #[inline]
        pub fn min(self, rhs: Self) -> Self {
            Self(f32x4_pmin(self.0, rhs.0))
        }

        #[inline]
        pub fn max(self, rhs: Self) -> Self {
            Self(f32x4_pmax(self.0, rhs.0))
        }

        #[inline]
        pub fn ge(self, rhs: Self) -> Mask32x4 {
            Mask32x4(f32x4_ge(self.0, rhs.0))
        }

        #[inline]
        pub fn gt(self, rhs: Self) -> Mask32x4 {
            Mask32x4(f32x4_gt(self.0, rhs.0))
        }

        #[inline]
        pub fn lt(self, rhs: Self) -> Mask32x4 {
            Mask32x4(f32x4_lt(self.0, rhs.0))
        }

        #[inline]
        pub fn select(mask: Mask32x4, if_true: Self, if_false: Self) -> Self {
            Self(v128_bitselect(if_true.0, if_false.0, mask.0))
        }
    }

    impl Mask32x4 {
        #[inline]
        pub fn and(self, rhs: Self) -> Self {
            Self(v128_and(self.0, rhs.0))
        }

        #[inline]
        pub fn or(self, rhs: Self) -> Self {
            Self(v128_or(self.0, rhs.0))
        }

        #[inline]
        pub fn any(self) -> bool {
            v128_any_true(self.0)
        }

        #[inline]
        pub fn bitmask(self) -> u8 {
            i32x4_bitmask(self.0)
        }
    }
}

// ============================================================================
// Backend 3: x86_64 SSE2 (mandatory baseline on x86_64)
// ============================================================================
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
mod imp {
    use core::arch::x86_64::{
        __m128, _mm_add_ps, _mm_and_ps, _mm_andnot_ps, _mm_cmpge_ps, _mm_cmpgt_ps, _mm_cmplt_ps,
        _mm_loadu_ps, _mm_max_ps, _mm_min_ps, _mm_movemask_ps, _mm_mul_ps, _mm_or_ps, _mm_set1_ps,
        _mm_set_ps, _mm_storeu_ps, _mm_sub_ps,
    };

    #[derive(Clone, Copy, Debug)]
    pub(crate) struct F32x4(pub(super) __m128);

    #[derive(Clone, Copy, Debug)]
    pub(crate) struct Mask32x4(pub(super) __m128);

    impl F32x4 {
        #[inline]
        pub fn splat(v: f32) -> Self {
            // SAFETY: baseline x86_64 SSE register broadcast.
            Self(unsafe { _mm_set1_ps(v) })
        }

        #[inline]
        pub fn new(a: f32, b: f32, c: f32, d: f32) -> Self {
            // SAFETY: baseline x86_64 SSE lane pack (`_mm_set_ps` takes lanes in `(e3, e2, e1, e0)` order).
            Self(unsafe { _mm_set_ps(d, c, b, a) })
        }

        #[inline]
        pub fn load_slice(s: &[f32]) -> Self {
            assert!(
                s.len() >= 4,
                "F32x4::load_slice requires >= 4 elements, got {}",
                s.len()
            );
            // SAFETY: `s.len() >= 4` guarantees 4 readable `f32` values at `s.as_ptr()`, and `_mm_loadu_ps` is unaligned.
            Self(unsafe { _mm_loadu_ps(s.as_ptr()) })
        }

        #[inline]
        pub fn store_slice(self, dst: &mut [f32]) {
            assert!(
                dst.len() >= 4,
                "F32x4::store_slice requires >= 4 elements, got {}",
                dst.len()
            );
            // SAFETY: `dst.len() >= 4` guarantees 4 writable `f32` slots at `dst.as_mut_ptr()`, and `_mm_storeu_ps` is unaligned.
            unsafe { _mm_storeu_ps(dst.as_mut_ptr(), self.0) };
        }

        #[inline]
        pub fn to_array(self) -> [f32; 4] {
            let mut out = [0.0f32; 4];
            // SAFETY: `out` holds 4 writable `f32` slots on the stack.
            unsafe { _mm_storeu_ps(out.as_mut_ptr(), self.0) };
            out
        }

        #[inline]
        pub fn add_v(self, rhs: Self) -> Self {
            // SAFETY: baseline x86_64 SSE vector addition.
            Self(unsafe { _mm_add_ps(self.0, rhs.0) })
        }

        #[inline]
        pub fn sub_v(self, rhs: Self) -> Self {
            // SAFETY: baseline x86_64 SSE vector subtraction.
            Self(unsafe { _mm_sub_ps(self.0, rhs.0) })
        }

        #[inline]
        pub fn mul_v(self, rhs: Self) -> Self {
            // SAFETY: baseline x86_64 SSE vector multiplication.
            Self(unsafe { _mm_mul_ps(self.0, rhs.0) })
        }

        #[inline]
        pub fn min(self, rhs: Self) -> Self {
            // SAFETY: baseline x86_64 SSE lane-wise minimum.
            Self(unsafe { _mm_min_ps(self.0, rhs.0) })
        }

        #[inline]
        pub fn max(self, rhs: Self) -> Self {
            // SAFETY: baseline x86_64 SSE lane-wise maximum.
            Self(unsafe { _mm_max_ps(self.0, rhs.0) })
        }

        #[inline]
        pub fn ge(self, rhs: Self) -> Mask32x4 {
            // SAFETY: baseline x86_64 SSE `>=` comparison.
            Mask32x4(unsafe { _mm_cmpge_ps(self.0, rhs.0) })
        }

        #[inline]
        pub fn gt(self, rhs: Self) -> Mask32x4 {
            // SAFETY: baseline x86_64 SSE `>` comparison.
            Mask32x4(unsafe { _mm_cmpgt_ps(self.0, rhs.0) })
        }

        #[inline]
        pub fn lt(self, rhs: Self) -> Mask32x4 {
            // SAFETY: baseline x86_64 SSE `<` comparison.
            Mask32x4(unsafe { _mm_cmplt_ps(self.0, rhs.0) })
        }

        #[inline]
        pub fn select(mask: Mask32x4, if_true: Self, if_false: Self) -> Self {
            // SAFETY: baseline x86_64 SSE bitwise AND for true branch.
            let t = unsafe { _mm_and_ps(mask.0, if_true.0) };
            // SAFETY: baseline x86_64 SSE bitwise AND-NOT for false branch.
            let f = unsafe { _mm_andnot_ps(mask.0, if_false.0) };
            // SAFETY: baseline x86_64 SSE bitwise OR combining selected lanes.
            Self(unsafe { _mm_or_ps(t, f) })
        }
    }

    impl Mask32x4 {
        #[inline]
        pub fn and(self, rhs: Self) -> Self {
            // SAFETY: baseline x86_64 SSE bitwise AND.
            Self(unsafe { _mm_and_ps(self.0, rhs.0) })
        }

        #[inline]
        pub fn or(self, rhs: Self) -> Self {
            // SAFETY: baseline x86_64 SSE bitwise OR.
            Self(unsafe { _mm_or_ps(self.0, rhs.0) })
        }

        #[inline]
        pub fn any(self) -> bool {
            // SAFETY: baseline x86_64 SSE sign-bit extraction.
            (unsafe { _mm_movemask_ps(self.0) }) != 0
        }

        #[inline]
        pub fn bitmask(self) -> u8 {
            // SAFETY: baseline x86_64 SSE 4-bit lane mask extraction.
            (unsafe { _mm_movemask_ps(self.0) }) as u8
        }
    }
}

// ============================================================================
// Backend 4: Aligned Scalar Fallback (any other target, or wasm32 without simd128)
// ============================================================================
#[cfg(not(any(
    target_arch = "aarch64",
    all(target_arch = "wasm32", target_feature = "simd128"),
    all(target_arch = "x86_64", target_feature = "sse2")
)))]
mod imp {
    #[repr(C, align(16))]
    #[derive(Clone, Copy, Debug)]
    pub(crate) struct F32x4(pub(super) [f32; 4]);

    #[derive(Clone, Copy, Debug)]
    pub(crate) struct Mask32x4(pub(super) [bool; 4]);

    impl F32x4 {
        #[inline]
        pub fn splat(v: f32) -> Self {
            Self([v; 4])
        }

        #[inline]
        pub fn new(a: f32, b: f32, c: f32, d: f32) -> Self {
            Self([a, b, c, d])
        }

        #[inline]
        pub fn load_slice(s: &[f32]) -> Self {
            Self([s[0], s[1], s[2], s[3]])
        }

        #[inline]
        pub fn store_slice(self, dst: &mut [f32]) {
            dst[..4].copy_from_slice(&self.0);
        }

        #[inline]
        pub fn to_array(self) -> [f32; 4] {
            self.0
        }

        #[inline]
        pub fn add_v(self, rhs: Self) -> Self {
            Self([
                self.0[0] + rhs.0[0],
                self.0[1] + rhs.0[1],
                self.0[2] + rhs.0[2],
                self.0[3] + rhs.0[3],
            ])
        }

        #[inline]
        pub fn sub_v(self, rhs: Self) -> Self {
            Self([
                self.0[0] - rhs.0[0],
                self.0[1] - rhs.0[1],
                self.0[2] - rhs.0[2],
                self.0[3] - rhs.0[3],
            ])
        }

        #[inline]
        pub fn mul_v(self, rhs: Self) -> Self {
            Self([
                self.0[0] * rhs.0[0],
                self.0[1] * rhs.0[1],
                self.0[2] * rhs.0[2],
                self.0[3] * rhs.0[3],
            ])
        }

        #[inline]
        pub fn min(self, rhs: Self) -> Self {
            Self([
                self.0[0].min(rhs.0[0]),
                self.0[1].min(rhs.0[1]),
                self.0[2].min(rhs.0[2]),
                self.0[3].min(rhs.0[3]),
            ])
        }

        #[inline]
        pub fn max(self, rhs: Self) -> Self {
            Self([
                self.0[0].max(rhs.0[0]),
                self.0[1].max(rhs.0[1]),
                self.0[2].max(rhs.0[2]),
                self.0[3].max(rhs.0[3]),
            ])
        }

        #[inline]
        pub fn ge(self, rhs: Self) -> Mask32x4 {
            Mask32x4([
                self.0[0] >= rhs.0[0],
                self.0[1] >= rhs.0[1],
                self.0[2] >= rhs.0[2],
                self.0[3] >= rhs.0[3],
            ])
        }

        #[inline]
        pub fn gt(self, rhs: Self) -> Mask32x4 {
            Mask32x4([
                self.0[0] > rhs.0[0],
                self.0[1] > rhs.0[1],
                self.0[2] > rhs.0[2],
                self.0[3] > rhs.0[3],
            ])
        }

        #[inline]
        pub fn lt(self, rhs: Self) -> Mask32x4 {
            Mask32x4([
                self.0[0] < rhs.0[0],
                self.0[1] < rhs.0[1],
                self.0[2] < rhs.0[2],
                self.0[3] < rhs.0[3],
            ])
        }

        #[inline]
        pub fn select(mask: Mask32x4, if_true: Self, if_false: Self) -> Self {
            Self([
                if mask.0[0] {
                    if_true.0[0]
                } else {
                    if_false.0[0]
                },
                if mask.0[1] {
                    if_true.0[1]
                } else {
                    if_false.0[1]
                },
                if mask.0[2] {
                    if_true.0[2]
                } else {
                    if_false.0[2]
                },
                if mask.0[3] {
                    if_true.0[3]
                } else {
                    if_false.0[3]
                },
            ])
        }
    }

    impl Mask32x4 {
        #[inline]
        pub fn and(self, rhs: Self) -> Self {
            Self([
                self.0[0] && rhs.0[0],
                self.0[1] && rhs.0[1],
                self.0[2] && rhs.0[2],
                self.0[3] && rhs.0[3],
            ])
        }

        #[inline]
        pub fn or(self, rhs: Self) -> Self {
            Self([
                self.0[0] || rhs.0[0],
                self.0[1] || rhs.0[1],
                self.0[2] || rhs.0[2],
                self.0[3] || rhs.0[3],
            ])
        }

        #[inline]
        pub fn any(self) -> bool {
            self.0[0] || self.0[1] || self.0[2] || self.0[3]
        }

        #[inline]
        pub fn bitmask(self) -> u8 {
            (self.0[0] as u8)
                | ((self.0[1] as u8) << 1)
                | ((self.0[2] as u8) << 2)
                | ((self.0[3] as u8) << 3)
        }
    }
}

pub(crate) use imp::{F32x4, Mask32x4};

impl F32x4 {
    /// `[base, base + step, base + 2*step, base + 3*step]`.
    #[inline]
    pub fn step_from(base: f32, step: f32) -> Self {
        Self::new(base, base + step, base + step * 2.0, base + step * 3.0)
    }

    #[inline]
    pub fn clamp(self, lo: Self, hi: Self) -> Self {
        self.max(lo).min(hi)
    }
}

impl Add for F32x4 {
    type Output = Self;
    #[inline]
    fn add(self, rhs: Self) -> Self {
        self.add_v(rhs)
    }
}

impl Sub for F32x4 {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: Self) -> Self {
        self.sub_v(rhs)
    }
}

impl Mul for F32x4 {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: Self) -> Self {
        self.mul_v(rhs)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f32x4_ops_and_masks_match_scalar() {
        let a = F32x4::new(1.5, -2.0, 4.0, 0.25);
        let b = F32x4::new(0.5, 3.0, 4.0, -1.0);
        assert_eq!((a + b).to_array(), [2.0, 1.0, 8.0, -0.75]);
        assert_eq!((a - b).to_array(), [1.0, -5.0, 0.0, 1.25]);
        assert_eq!((a * b).to_array(), [0.75, -6.0, 16.0, -0.25]);
        assert_eq!(a.min(b).to_array(), [0.5, -2.0, 4.0, -1.0]);
        assert_eq!(a.max(b).to_array(), [1.5, 3.0, 4.0, 0.25]);

        let m_ge = a.ge(b);
        assert_eq!(m_ge.bitmask(), 0b1101);
        assert!(m_ge.any());

        let m_gt = a.gt(b);
        assert_eq!(m_gt.bitmask(), 0b1001);

        let m_lt = a.lt(b);
        assert_eq!(m_lt.bitmask(), 0b0010);

        let sel = F32x4::select(m_gt, F32x4::splat(10.0), F32x4::splat(-10.0));
        assert_eq!(sel.to_array(), [10.0, -10.0, -10.0, 10.0]);

        let mut buf = [0.0f32; 6];
        F32x4::step_from(2.0, 1.5).store_slice(&mut buf[1..5]);
        assert_eq!(buf, [0.0, 2.0, 3.5, 5.0, 6.5, 0.0]);
        assert_eq!(
            F32x4::load_slice(&buf[1..5]).to_array(),
            [2.0, 3.5, 5.0, 6.5]
        );
    }
}
