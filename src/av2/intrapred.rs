/*
 * Copyright (c) Radzivon Bartoshyk 6/2026. All rights reserved.
 *
 * Redistribution and use in source and binary forms, with or without modification,
 * are permitted provided that the following conditions are met:
 *
 * 1.  Redistributions of source code must retain the above copyright notice, this
 * list of conditions and the following disclaimer.
 *
 * 2.  Redistributions in binary form must reproduce the above copyright notice,
 * this list of conditions and the following disclaimer in the documentation
 * and/or other materials provided with the distribution.
 *
 * 3.  Neither the name of the copyright holder nor the names of its
 * contributors may be used to endorse or promote products derived from
 * this software without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
 * DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
 * FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
 * DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
 * SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
 * CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
 * OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 * OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 */
use crate::util::FastRound;

#[inline]
fn blk_size_log2(n: usize) -> i32 {
    match n {
        4 => 2,
        8 => 3,
        16 => 4,
        32 => 5,
        64 => 6,
        _ => (usize::BITS - 1 - n.leading_zeros()) as i32,
    }
}

#[inline]
fn abs_diff(a: i32, b: i32) -> i32 {
    if a > b { a - b } else { b - a }
}

/// avm `paeth_predictor_single`: nearest of {left, top, top_left} to
/// `top + left - top_left`, with the left/top/top_left tie order.
#[inline]
fn paeth_single(left: i32, top: i32, top_left: i32) -> i32 {
    let base = top + left - top_left;
    let p_left = abs_diff(base, left);
    let p_top = abs_diff(base, top);
    let p_top_left = abs_diff(base, top_left);
    if p_left <= p_top && p_left <= p_top_left {
        left
    } else if p_top <= p_top_left {
        top
    } else {
        top_left
    }
}

/// PAETH predictor for a `bs`x`bs` block → row-major `bs*bs` f32 samples.
pub(crate) fn paeth(bs: usize, above: &[i32], left: &[i32], corner: i32) -> Vec<f32> {
    let mut out = vec![0f32; bs * bs];
    paeth_into(bs, above, left, corner, &mut out);
    out
}

/// [`paeth`] into `out[..bs*bs]`.
pub(crate) fn paeth_into(bs: usize, above: &[i32], left: &[i32], corner: i32, out: &mut [f32]) {
    for (r, &l) in left[..bs].iter().enumerate() {
        let row = &mut out[r * bs..r * bs + bs];
        for (dst, &top) in row[..bs].iter_mut().zip(above[..bs].iter()) {
            *dst = paeth_single(l, top, corner) as f32;
        }
    }
}

#[rustfmt::skip]
static SM_WEIGHTS: [[i32; 64]; 3] = [
    [32, 8, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [32, 16, 8, 4, 2, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [32, 32, 16, 16, 8, 8, 4, 4, 2, 2, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
];

#[inline]
fn smooth_scale(bs: usize) -> usize {
    let n_pel = bs * bs;
    (n_pel >= 64) as usize + (n_pel > 512) as usize
}

fn smooth_scalar(bs: usize, above: &[i32], left: &[i32], out: &mut [f32]) {
    // AV2 highbd_smooth_predictor (avm_dsp/intrapred.c).
    let bl = left[bs];
    let tr = above[bs];
    let lg = blk_size_log2(bs);
    let scale = ((lg - 2) + (lg - 2) + 2) >> 2;
    let blend_max_log2 = blk_size_log2(32);
    let dr = |v: i32, bits: i32| (v + (1 << (bits - 1))) >> bits;
    for r in 0..bs {
        let s_top = 32 >> blk_size_log2(64).min(((r as i32) << 1) >> scale);
        let l = left[r];
        for c in 0..bs {
            let s_left = 32 >> blk_size_log2(64).min(((c as i32) << 1) >> scale);
            let top = above[c];
            let mut predv = bl + dr((top - bl) * (bs as i32 - 1 - r as i32), lg);
            let mut predh = tr + dr((l - tr) * (bs as i32 - 1 - c as i32), lg);
            predv += dr((top - predv) * s_top, blend_max_log2 + 1);
            predh += dr((l - predh) * s_left, blend_max_log2 + 1);
            out[r * bs + c] = dr(predv + predh, 1) as f32;
        }
    }
}

/// AV2/AVM SMOOTH_V: vertical half of [`smooth`]. Bit-exact to dav2d
/// `ipred_smooth_v_c`. `left[bs]` = bottom-left.
fn smooth_v_scalar(bs: usize, above: &[i32], left: &[i32], out: &mut [f32]) {
    let log2 = blk_size_log2(bs);
    let rnd = (bs as i32) >> 1;
    let w = &SM_WEIGHTS[smooth_scale(bs)];
    let bottom = left[bs];
    for y in 0..bs {
        let (off, w_ver) = (bs as i32 - 1 - y as i32, w[y]);
        let row = &mut out[y * bs..y * bs + bs];
        for (dst, &above_x) in row.iter_mut().zip(&above[..bs]) {
            let pred = bottom + (((above_x - bottom) * off + rnd) >> log2);
            *dst = (pred + (((above_x - pred) * w_ver + 32) >> 6)) as f32;
        }
    }
}

/// AV2/AVM SMOOTH_H: horizontal half of [`smooth`]. Bit-exact to dav2d
/// `ipred_smooth_h_c`. `above[bs]` = top-right.
fn smooth_h_scalar(bs: usize, above: &[i32], left: &[i32], out: &mut [f32]) {
    let log2 = blk_size_log2(bs);
    let rnd = (bs as i32) >> 1;
    let w = &SM_WEIGHTS[smooth_scale(bs)];
    let right = above[bs];
    for (y, &l) in left[..bs].iter().enumerate() {
        let diff = l - right;
        let row = &mut out[y * bs..y * bs + bs];
        for (x, dst) in row.iter_mut().enumerate() {
            let pred = right + ((diff * (bs as i32 - 1 - x as i32) + rnd) >> log2);
            *dst = (pred + (((l - pred) * w[x] + 32) >> 6)) as f32;
        }
    }
}

/// SMOOTH combines the vertical and horizontal predictors.
pub(crate) fn smooth(bs: usize, above: &[i32], left: &[i32]) -> Vec<f32> {
    let mut out = vec![0f32; bs * bs];
    smooth_into(bs, above, left, &mut out);
    out
}

/// [`smooth`] into `out[..bs*bs]`.
pub(crate) fn smooth_into(bs: usize, above: &[i32], left: &[i32], out: &mut [f32]) {
    smooth_scalar(bs, above, left, out)
}

/// Public SMOOTH_V dispatch (see [`smooth`]).
pub(crate) fn smooth_v(bs: usize, above: &[i32], left: &[i32]) -> Vec<f32> {
    let mut out = vec![0f32; bs * bs];
    smooth_v_into(bs, above, left, &mut out);
    out
}

/// [`smooth_v`] into `out[..bs*bs]`.
pub(crate) fn smooth_v_into(bs: usize, above: &[i32], left: &[i32], out: &mut [f32]) {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        if bs.is_multiple_of(4) {
            return unsafe { neon::smooth_v(bs, above, left, out) };
        }
    }
    #[cfg(all(target_arch = "x86_64", feature = "avx"))]
    if (bs == 4 || bs.is_multiple_of(8)) && std::is_x86_feature_detected!("avx2") {
        return unsafe { smooth_axis_avx2::<true>(bs, above, left[bs], out) };
    }
    smooth_v_scalar(bs, above, left, out)
}

/// Public SMOOTH_H dispatch (see [`smooth`]).
pub(crate) fn smooth_h(bs: usize, above: &[i32], left: &[i32]) -> Vec<f32> {
    let mut out = vec![0f32; bs * bs];
    smooth_h_into(bs, above, left, &mut out);
    out
}

/// [`smooth_h`] into `out[..bs*bs]`.
pub(crate) fn smooth_h_into(bs: usize, above: &[i32], left: &[i32], out: &mut [f32]) {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        if bs.is_multiple_of(4) {
            return unsafe { neon::smooth_h(bs, above, left, out) };
        }
    }
    #[cfg(all(target_arch = "x86_64", feature = "avx"))]
    if (bs == 4 || bs.is_multiple_of(8)) && std::is_x86_feature_detected!("avx2") {
        return unsafe { smooth_axis_avx2::<false>(bs, left, above[bs], out) };
    }
    smooth_h_scalar(bs, above, left, out)
}

/// Vertical prediction interpolates each top sample toward bottom-left.
/// Horizontal prediction interpolates each left sample toward top-right.
#[cfg(all(target_arch = "x86_64", feature = "avx"))]
#[target_feature(enable = "avx2")]
fn smooth_axis_avx2<const VERTICAL: bool>(bs: usize, edge: &[i32], end: i32, out: &mut [f32]) {
    use std::arch::x86_64::*;

    let edge = &edge[..bs];
    let w = &SM_WEIGHTS[smooth_scale(bs)][..bs];
    let out = &mut out[..bs * bs];
    let end = _mm256_set1_epi32(end);
    let rnd = _mm256_set1_epi32(bs as i32 >> 1);
    let shift = _mm_cvtsi32_si128(blk_size_log2(bs));
    let blend = |sample, offset, weight| {
        // Preserve the two separate rounding steps of the scalar predictor.
        let product = _mm256_mullo_epi32(_mm256_sub_epi32(sample, end), offset);
        let pred = _mm256_add_epi32(end, _mm256_sra_epi32(_mm256_add_epi32(product, rnd), shift));
        let adjust = _mm256_mullo_epi32(_mm256_sub_epi32(sample, pred), weight);
        let delta = _mm256_srai_epi32::<6>(_mm256_add_epi32(adjust, _mm256_set1_epi32(32)));
        _mm256_cvtepi32_ps(_mm256_add_epi32(pred, delta))
    };

    if bs == 4 {
        // Process two rows per vector, reading only four edge samples.
        let pair = |a, b| _mm256_set_m128i(_mm_set1_epi32(b), _mm_set1_epi32(a));
        let repeat =
            |v: &[i32]| unsafe { _mm256_broadcastsi128_si256(_mm_loadu_si128(v.as_ptr().cast())) };
        for (i, dst) in out.as_chunks_mut::<8>().0.iter_mut().enumerate() {
            let y = 2 * i;
            let pred = if VERTICAL {
                let off = 3 - y as i32;
                blend(repeat(edge), pair(off, off - 1), pair(w[y], w[y + 1]))
            } else {
                let off = _mm256_setr_epi32(3, 2, 1, 0, 3, 2, 1, 0);
                blend(pair(edge[y], edge[y + 1]), off, repeat(w))
            };
            unsafe { _mm256_storeu_ps(dst.as_mut_ptr(), pred) };
        }
        return;
    }

    let lane = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    let load = |v: &[i32; 8]| unsafe { _mm256_loadu_si256(v.as_ptr().cast()) };
    for (y, row) in out.chunks_exact_mut(bs).enumerate() {
        for (i, dst) in row.as_chunks_mut::<8>().0.iter_mut().enumerate() {
            let pred = if VERTICAL {
                let off = _mm256_set1_epi32((bs - 1 - y) as i32);
                blend(
                    load(&edge.as_chunks::<8>().0[i]),
                    off,
                    _mm256_set1_epi32(w[y]),
                )
            } else {
                let off = _mm256_sub_epi32(_mm256_set1_epi32((bs - 1 - 8 * i) as i32), lane);
                blend(
                    _mm256_set1_epi32(edge[y]),
                    off,
                    load(&w.as_chunks::<8>().0[i]),
                )
            };
            unsafe { _mm256_storeu_ps(dst.as_mut_ptr(), pred) };
        }
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
mod neon {
    use super::{SM_WEIGHTS, smooth_scale};
    use core::arch::aarch64::*;

    #[inline]
    #[target_feature(enable = "neon")]
    fn mla_n(acc: int32x4_t, v: int32x4_t, k: i32) -> int32x4_t {
        vmlaq_s32(acc, v, vdupq_n_s32(k))
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn shr(v: int32x4_t, n: i32) -> int32x4_t {
        vshlq_s32(v, vdupq_n_s32(-n))
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn store(v: int32x4_t, dst: &mut [f32]) {
        unsafe {
            vst1q_f32(dst.as_mut_ptr(), vcvtq_f32_s32(v));
        }
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn xcoef(base: i32) -> int32x4_t {
        static IDX: [i32; 4] = [0, 1, 2, 3];
        unsafe { vsubq_s32(vdupq_n_s32(base), vld1q_s32(IDX.as_ptr())) }
    }

    #[target_feature(enable = "neon")]
    pub(crate) fn smooth_v(bs: usize, above: &[i32], left: &[i32], out: &mut [f32]) {
        let log2 = 31 - (bs as u32).leading_zeros() as i32;
        let rnd = bs as i32 >> 1;
        let w = &SM_WEIGHTS[smooth_scale(bs)];
        let bottom = left[bs];
        let (bb, r32, rndb) = (vdupq_n_s32(bottom), vdupq_n_s32(32), vdupq_n_s32(rnd));
        for y in 0..bs {
            let (off, w_ver) = (bs as i32 - 1 - y as i32, w[y]);
            let row = &mut out[y * bs..y * bs + bs];
            let mut x = 0;
            while x < bs {
                unsafe {
                    let av = vld1q_s32(above[x..].as_ptr());
                    let mut pred = vaddq_s32(bb, shr(mla_n(rndb, vsubq_s32(av, bb), off), log2));
                    pred = vaddq_s32(pred, shr(mla_n(r32, vsubq_s32(av, pred), w_ver), 6));
                    store(pred, &mut row[x..]);
                    x += 4;
                }
            }
        }
    }

    #[target_feature(enable = "neon")]
    pub(crate) fn smooth_h(bs: usize, above: &[i32], left: &[i32], out: &mut [f32]) {
        let log2 = 31 - (bs as u32).leading_zeros() as i32;
        let rnd = bs as i32 >> 1;
        let w = &SM_WEIGHTS[smooth_scale(bs)];
        let right = above[bs];
        let (rb, r32, rndb) = (vdupq_n_s32(right), vdupq_n_s32(32), vdupq_n_s32(rnd));
        for (y, &l) in left[..bs].iter().enumerate() {
            let diff = l - right;
            let lb = vdupq_n_s32(l);
            let row = &mut out[y * bs..y * bs + bs];
            let mut x = 0;
            while x < bs {
                unsafe {
                    let wx = vld1q_s32(w[x..].as_ptr());
                    let xc = xcoef(bs as i32 - 1 - x as i32);
                    let mut pred = vaddq_s32(rb, shr(mla_n(rndb, xc, diff), log2));
                    pred = vaddq_s32(pred, shr(vmlaq_s32(r32, vsubq_s32(lb, pred), wx), 6));
                    store(pred, &mut row[x..]);
                }
                x += 4;
            }
        }
    }
}

/// Geometry and causal-neighbor availability for building one intra reference ring.
#[derive(Clone, Copy)]
pub(crate) struct IntraRefSpec {
    pub(crate) stride: usize,
    pub(crate) y: usize,
    pub(crate) x: usize,
    pub(crate) block_size: usize,
    pub(crate) have_above: bool,
    pub(crate) have_left: bool,
    pub(crate) top_right: usize,
    pub(crate) bottom_left: usize,
    pub(crate) neutral: f32,
    pub(crate) available_above: usize,
    pub(crate) available_left: usize,
}

/// Capacity of a [`build_refs`] edge: `2 * block_size` for blocks up to 64.
pub(crate) const REF_CAP: usize = 128;

/// Above / left reference rings (`[..2*bs]` valid) and the corner sample.
pub(crate) fn build_refs(
    rec: &[f32],
    spec: &IntraRefSpec,
) -> ([i32; REF_CAP], [i32; REF_CAP], i32) {
    let IntraRefSpec {
        stride: pw,
        y: y0,
        x: x0,
        block_size: bs,
        have_above,
        have_left,
        top_right: tr_px,
        bottom_left: bl_px,
        neutral,
        available_above: avail_above,
        available_left: avail_left,
    } = *spec;
    // AVM initializes missing intra references to the mid-sample value for
    // the coded bit depth: 128 for 8-bit, 512 for 10-bit, 2048 for 12-bit.
    // Using the 8-bit constant for high-bit-depth streams makes the encoder
    // subtract too-small predictors. The decoder then adds those residuals
    // to its correct high-bit-depth predictor, producing bright rectangular
    // blocks along frame/tile/partition edges.
    let base: i32 = neutral.fast_round() as i32;
    let g = |y: usize, x: usize| (rec[y * pw + x] + 0.5) as i32;
    assert!(2 * bs <= REF_CAP);
    let mut above = [0i32; REF_CAP];
    let mut left = [0i32; REF_CAP];
    let n_top = if have_above { bs } else { 0 };
    let n_left = if have_left { bs } else { 0 };

    // NEED_ABOVE
    if n_top > 0 {
        for (c, dst) in above[0..bs].iter_mut().enumerate() {
            // replicate the last in-frame column beyond avail_above (matches decoder edge)
            *dst = g(y0 - 1, x0 + c.min(avail_above - 1));
        }
        let tr = tr_px.min(bs);
        for c in 0..tr {
            above[bs + c] = g(y0 - 1, x0 + bs + c);
        }
        let repeat_val = if tr > 0 {
            above[bs + tr - 1]
        } else {
            above[bs - 1]
        };
        for s in above.iter_mut().take(2 * bs).skip(bs + tr) {
            *s = repeat_val;
        }
    } else if n_left > 0 {
        let v = g(y0, x0 - 1);
        for s in above[..2 * bs].iter_mut() {
            *s = v;
        }
    } else {
        for s in above[..2 * bs].iter_mut() {
            *s = base - 1;
        }
    }

    // NEED_LEFT
    if n_left > 0 {
        for (r, dst) in left[..bs].iter_mut().enumerate() {
            // replicate the last in-frame row beyond avail_left (matches decoder edge)
            *dst = g(y0 + r.min(avail_left - 1), x0 - 1);
        }
        let bln = bl_px.min(bs);
        for (r, dst) in left[bs..bs + bln].iter_mut().enumerate() {
            *dst = g(y0 + bs + r, x0 - 1);
        }
        let fill_from = bs + bln;
        let repeat_val = if bln > 0 {
            left[bs + bln - 1]
        } else {
            left[bs - 1]
        };
        for s in left.iter_mut().take(2 * bs).skip(fill_from) {
            *s = repeat_val;
        }
    } else if n_top > 0 {
        let v = g(y0 - 1, x0);
        for s in left[..2 * bs].iter_mut() {
            *s = v;
        }
    } else {
        for s in left[..2 * bs].iter_mut() {
            *s = base + 1;
        }
    }

    let corner = if n_top > 0 && n_left > 0 {
        g(y0 - 1, x0 - 1)
    } else if n_top > 0 {
        g(y0 - 1, x0)
    } else if n_left > 0 {
        g(y0, x0 - 1)
    } else {
        base
    };

    (above, left, corner)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn smooth_axes_match_scalar() {
        for bs in [4, 8, 16, 32, 64] {
            for max in [255, 1023, 4095] {
                let mut above: Vec<i32> = (0..=bs).map(|x| (x as i32 * 731 + 1) & max).collect();
                let mut left: Vec<i32> = (0..=bs).map(|y| (y as i32 * 543 + 7) & max).collect();
                for (tr, bl) in [(0, max), (max, 0), (max / 3, max / 2)] {
                    above[bs] = tr;
                    left[bs] = bl;
                    for vertical in [true, false] {
                        let mut expected = vec![-1.0; bs * bs + 8];
                        let mut actual = expected.clone();
                        if vertical {
                            smooth_v_scalar(bs, &above, &left, &mut expected);
                            smooth_v_into(bs, &above[..bs], &left, &mut actual);
                        } else {
                            smooth_h_scalar(bs, &above, &left, &mut expected);
                            smooth_h_into(bs, &above, &left[..bs], &mut actual);
                        }
                        for (i, (&a, &e)) in actual.iter().zip(&expected).enumerate() {
                            assert_eq!(
                                a.to_bits(),
                                e.to_bits(),
                                "bs={bs} max={max} vertical={vertical} i={i}"
                            );
                        }
                    }
                }
            }
        }
    }
}
