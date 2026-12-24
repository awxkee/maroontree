/*
 * Copyright (c) Radzivon Bartoshyk 7/2026. All rights reserved.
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

#[cfg(target_arch = "x86")]
use std::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

#[inline]
#[target_feature(enable = "avx2,fma")]
fn avx2_log2p1_f32(x: __m256) -> __m256 {
    let y = _mm256_add_ps(x, _mm256_set1_ps(1.0));

    // Decompose y = m * 2^e, m in [1, 2).
    let bits = _mm256_castps_si256(y);
    let exp_u = _mm256_srli_epi32::<23>(bits);
    let exp_i = _mm256_sub_epi32(exp_u, _mm256_set1_epi32(127));
    let e = _mm256_cvtepi32_ps(exp_i);

    let mant_bits = _mm256_or_si256(
        _mm256_and_si256(bits, _mm256_set1_epi32(0x007f_ffff)),
        _mm256_set1_epi32(0x3f80_0000u32 as i32),
    );
    let m = _mm256_castsi256_ps(mant_bits);
    let t = _mm256_sub_ps(m, _mm256_set1_ps(1.0));

    let c0 = _mm256_set1_ps(1.4426934719085693359375);
    let c1 = _mm256_set1_ps(-0.721179187297821044921875);
    let c2 = _mm256_set1_ps(0.477900087833404541015625);
    let c3 = _mm256_set1_ps(-0.340080082416534423828125);
    let c4 = _mm256_set1_ps(0.21719777584075927734375);
    let c5 = _mm256_set1_ps(-9.749893844127655029296875e-2);
    let c6 = _mm256_set1_ps(2.096841670572757720947265625e-2);

    let mut p = c6;
    p = _mm256_fmadd_ps(t, p, c5);
    p = _mm256_fmadd_ps(t, p, c4);
    p = _mm256_fmadd_ps(t, p, c3);
    p = _mm256_fmadd_ps(t, p, c2);
    p = _mm256_fmadd_ps(t, p, c1);
    p = _mm256_fmadd_ps(t, p, c0);

    _mm256_add_ps(e, _mm256_mul_ps(t, p))
}

#[inline]
#[target_feature(enable = "avx2")]
fn hsum_ps(v: __m256) -> f32 {
    let hi = _mm256_extractf128_ps::<1>(v);
    let lo = _mm256_castps256_ps128(v);
    let sum128 = _mm_add_ps(lo, hi);
    let sum64 = _mm_add_ps(sum128, _mm_movehl_ps(sum128, sum128));
    let sum32 = _mm_add_ss(sum64, _mm_shuffle_ps::<0x55>(sum64, sum64));
    _mm_cvtss_f32(sum32)
}

#[target_feature(enable = "avx2,fma")]
pub(crate) fn coeff_rate_f32_avx2(lev: &[f32]) -> f32 {
    let mut sum = _mm256_setzero_ps();
    let sign_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fff_ffff));
    let zero = _mm256_setzero_ps();
    let two = _mm256_set1_ps(2.0);

    let chunks = lev.as_chunks::<8>();
    let rem = chunks.1;

    for chunk in chunks.0.iter() {
        let v = unsafe { _mm256_loadu_ps(chunk.as_ptr()) };
        let a = _mm256_and_ps(v, sign_mask);
        let nz = _mm256_cmp_ps::<_CMP_GT_OQ>(a, zero);
        let cost = _mm256_add_ps(two, _mm256_mul_ps(two, avx2_log2p1_f32(a)));
        sum = _mm256_add_ps(sum, _mm256_and_ps(cost, nz));
    }

    let mut out = hsum_ps(sum);
    for &v in rem {
        if v != 0.0 {
            out += 2.0 + 2.0 * crate::av2::helpers::log2p1_approx_f32(v.abs());
        }
    }
    out
}

#[target_feature(enable = "avx2")]
pub(crate) fn coeff_abs_rate_f32_avx2(lev: &[f32]) -> f32 {
    let mut sum = _mm256_setzero_ps();
    let sign_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fff_ffff));

    let chunks = lev.as_chunks::<8>();
    let rem = chunks.1;

    for chunk in chunks.0.iter() {
        let v = unsafe { _mm256_loadu_ps(chunk.as_ptr()) };
        sum = _mm256_add_ps(sum, _mm256_and_ps(v, sign_mask));
    }

    let mut out = hsum_ps(sum);
    for &v in rem {
        out += v.abs();
    }
    out
}

#[inline]
#[target_feature(enable = "avx2")]
fn square_i32x8_to_i64(v: __m256i) -> __m256i {
    let even = _mm256_mul_epi32(v, v);
    let odd_src = _mm256_srli_epi64::<32>(v);
    let odd = _mm256_mul_epi32(odd_src, odd_src);
    _mm256_add_epi64(even, odd)
}

#[inline]
#[target_feature(enable = "avx2")]
fn square_i32x4_to_i64(v: __m128i) -> __m128i {
    let even = _mm_mul_epi32(v, v);
    let odd_src = _mm_srli_epi64::<32>(v);
    let odd = _mm_mul_epi32(odd_src, odd_src);
    _mm_add_epi64(even, odd)
}

#[inline]
#[target_feature(enable = "avx2")]
fn hsum_i64x4(v: __m256i) -> i64 {
    let lo = _mm256_castsi256_si128(v);
    let hi = _mm256_extracti128_si256::<1>(v);
    let sum2 = _mm_add_epi64(lo, hi);
    let hi64 = _mm_unpackhi_epi64(sum2, sum2);
    let sum1 = _mm_add_epi64(sum2, hi64);
    _mm_cvtsi128_si64(sum1)
}

#[inline]
#[target_feature(enable = "avx2")]
fn widen_i64x2_to_i64x4(v: __m128i) -> __m256i {
    _mm256_inserti128_si256::<0>(_mm256_setzero_si256(), v)
}

#[target_feature(enable = "avx2")]
pub(crate) fn sad_u8_avx2(a: &[u8], b: &[u8]) -> u32 {
    debug_assert_eq!(a.len(), b.len());
    let mut acc = _mm256_setzero_si256();
    let (a32, a_tail) = a.as_chunks::<32>();
    let (b32, b_tail) = b.as_chunks::<32>();
    for (aa, bb) in a32.iter().zip(b32) {
        let av = unsafe { _mm256_loadu_si256(aa.as_ptr().cast()) };
        let bv = unsafe { _mm256_loadu_si256(bb.as_ptr().cast()) };
        acc = _mm256_add_epi64(acc, _mm256_sad_epu8(av, bv));
    }
    let mut out = hsum_i64x4(acc).clamp(0, u32::MAX as i64) as u32;
    for (&x, &y) in a_tail.iter().zip(b_tail) {
        out = out.saturating_add((x as i32 - y as i32).unsigned_abs());
    }
    out
}

/// Strided SAD for integer-valued f32 video planes.
#[target_feature(enable = "avx2")]
pub(crate) fn sad_f32_avx2(
    src: &[f32],
    src_stride: usize,
    pred: &[f32],
    pred_stride: usize,
    width: usize,
    height: usize,
) -> u64 {
    let sign_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fff_ffff));
    let mut acc = _mm256_setzero_ps();
    let mut scalar = 0.0f32;
    for row in 0..height {
        let src = &src[row * src_stride..];
        let pred = &pred[row * pred_stride..];
        let mut x = 0;
        while x + 8 <= width {
            let delta = _mm256_sub_ps(unsafe { _mm256_loadu_ps(src[x..].as_ptr()) }, unsafe {
                _mm256_loadu_ps(pred[x..].as_ptr())
            });
            acc = _mm256_add_ps(acc, _mm256_and_ps(delta, sign_mask));
            x += 8;
        }
        while x < width {
            scalar += (src[x] - pred[x]).abs();
            x += 1;
        }
    }
    (hsum_ps(acc) + scalar) as u64
}

#[target_feature(enable = "avx2")]
pub(crate) fn scaled_residual_f32_avx2(
    dst: &mut [f32],
    src: &[f32],
    pred: &[f32],
    spec: crate::av2::metrics::ResidualSpec,
) {
    let crate::av2::metrics::ResidualSpec {
        src_stride,
        pred_stride,
        width,
        height,
        scale,
    } = spec;
    let scale_vector = _mm256_set1_ps(scale);
    for y in 0..height {
        let mut x = 0;
        while x + 8 <= width {
            let s = unsafe { _mm256_loadu_ps(src[y * src_stride + x..].as_ptr()) };
            let p = unsafe { _mm256_loadu_ps(pred[y * pred_stride + x..].as_ptr()) };
            unsafe {
                _mm256_storeu_ps(
                    dst[y * width + x..].as_mut_ptr(),
                    _mm256_mul_ps(_mm256_sub_ps(s, p), scale_vector),
                )
            };
            x += 8;
        }
        while x < width {
            dst[y * width + x] = (src[y * src_stride + x] - pred[y * pred_stride + x]) * scale;
            x += 1;
        }
    }
}

/// Strided 4x4-Hadamard SATD. Each 128-bit half carries a separate tile.
#[target_feature(enable = "avx2")]
pub(crate) fn satd_f32_avx2(
    src: &[f32],
    src_stride: usize,
    pred: &[f32],
    pred_stride: usize,
    width: usize,
    height: usize,
) -> u64 {
    assert!(width.is_multiple_of(4) && height.is_multiple_of(4));
    // Fold the last horizontal butterfly into the absolute sum using
    // |x+y| + |x-y| = 2 * max(|x|, |y|). The factor of two is applied once.
    let half_sum = |a, b| {
        let lo = _mm256_unpacklo_epi64(a, b);
        let hi = _mm256_unpackhi_epi64(a, b);
        let sum = _mm256_castsi256_ps(_mm256_abs_epi32(_mm256_add_epi32(lo, hi)));
        let diff = _mm256_castsi256_ps(_mm256_abs_epi32(_mm256_sub_epi32(lo, hi)));
        _mm256_max_epi32(
            _mm256_castps_si256(_mm256_shuffle_ps::<0x88>(sum, diff)),
            _mm256_castps_si256(_mm256_shuffle_ps::<0xdd>(sum, diff)),
        )
    };
    let mut total = _mm256_setzero_si256();
    for y in (0..height).step_by(4) {
        let row = |r: usize| {
            (
                &src[(y + r) * src_stride..][..width],
                &pred[(y + r) * pred_stride..][..width],
            )
        };
        let rows = [row(0), row(1), row(2), row(3)];
        for x in (0..width).step_by(8) {
            let [a, b, c, d] = rows.map(|(s, p)| {
                // Keep x86's original nearest-even conversion of the residual.
                // SAFETY: the checked rows have either four or at least eight pixels left.
                unsafe {
                    let s = s.as_ptr().add(x);
                    let p = p.as_ptr().add(x);
                    if x + 8 <= width {
                        _mm256_cvtps_epi32(_mm256_sub_ps(_mm256_loadu_ps(s), _mm256_loadu_ps(p)))
                    } else {
                        _mm256_zextsi128_si256(_mm_cvtps_epi32(_mm_sub_ps(
                            _mm_loadu_ps(s),
                            _mm_loadu_ps(p),
                        )))
                    }
                }
            });
            let e = _mm256_add_epi32(a, c);
            let f = _mm256_sub_epi32(a, c);
            let g = _mm256_add_epi32(b, d);
            let k = _mm256_sub_epi32(b, d);
            let ac = half_sum(_mm256_add_epi32(e, g), _mm256_sub_epi32(e, g));
            let bd = half_sum(_mm256_add_epi32(f, k), _mm256_sub_epi32(f, k));
            let sums = _mm256_add_epi32(ac, bd);
            total = _mm256_add_epi64(total, sum_pairs_u32(sums));
        }
    }
    2 * hsum_i64x4(total) as u64
}

#[inline]
#[target_feature(enable = "avx2")]
fn sum_pairs_u32(v: __m256i) -> __m256i {
    _mm256_add_epi64(
        _mm256_and_si256(v, _mm256_set1_epi64x(u32::MAX as i64)),
        _mm256_srli_epi64::<32>(v),
    )
}

#[test]
fn satd_preserves_rounded_differences_at_high_depth() {
    use crate::av2::metrics::satd_f32_scalar;
    if !std::is_x86_feature_detected!("avx2") {
        return;
    }
    for (w, h) in [(4, 4), (8, 16), (12, 8), (16, 8), (32, 32), (64, 64)] {
        let (ss, ps) = (w + 7, w + 3);
        let src: Vec<_> = (0..ss * h)
            .map(|i| ((i * 2399) % 16384) as f32 * 0.25)
            .collect();
        let pred: Vec<_> = (0..ps * h)
            .map(|i| ((i * 2203) % 16384) as f32 * 0.25)
            .collect();
        let mut residual = vec![0.; w * h];
        for y in 0..h {
            for x in 0..w {
                residual[y * w + x] = (src[y * ss + x] - pred[y * ps + x]).round_ties_even();
            }
        }
        let reference = satd_f32_scalar(&residual, w, &vec![0.; w * h], w, w, h);
        assert_eq!(
            unsafe { satd_f32_avx2(&src, ss, &pred, ps, w, h) },
            reference
        );
    }
}

#[target_feature(enable = "avx2")]
pub(crate) fn pixel_sse_f32_avx2(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let mut acc = _mm256_setzero_ps();
    let (a8, a_tail) = a.as_chunks::<8>();
    let (b8, b_tail) = b.as_chunks::<8>();
    for (aa, bb) in a8.iter().zip(b8) {
        let d = _mm256_sub_ps(unsafe { _mm256_loadu_ps(aa.as_ptr()) }, unsafe {
            _mm256_loadu_ps(bb.as_ptr())
        });
        acc = _mm256_add_ps(acc, _mm256_mul_ps(d, d));
    }
    let mut out = hsum_ps(acc);
    for (&x, &y) in a_tail.iter().zip(b_tail) {
        let d = x - y;
        out += d * d;
    }
    out
}

#[target_feature(enable = "avx2")]
pub(crate) fn pixel_sse_f32_u16_avx2(a: &[f32], b: &[u16]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let mut acc = _mm256_setzero_ps();
    let (a8, a_tail) = a.as_chunks::<8>();
    let (b8, b_tail) = b.as_chunks::<8>();
    for (aa, bb) in a8.iter().zip(b8) {
        let av = unsafe { _mm256_loadu_ps(aa.as_ptr()) };
        let bv16 = unsafe { _mm_loadu_si128(bb.as_ptr().cast()) };
        let bv = _mm256_cvtepi32_ps(_mm256_cvtepu16_epi32(bv16));
        let d = _mm256_sub_ps(av, bv);
        acc = _mm256_add_ps(acc, _mm256_mul_ps(d, d));
    }
    let mut out = hsum_ps(acc);
    for (&x, &y) in a_tail.iter().zip(b_tail) {
        let d = x - y as f32;
        out += d * d;
    }
    out
}

#[target_feature(enable = "avx2")]
pub(crate) fn weighted_pixel_sse_f32_avx2(a: &[f32], b: &[f32], weights: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    debug_assert_eq!(a.len(), weights.len());
    let mut acc = _mm256_setzero_ps();
    let (a8, a_tail) = a.as_chunks::<8>();
    let (b8, b_tail) = b.as_chunks::<8>();
    let (w8, w_tail) = weights.as_chunks::<8>();
    for ((aa, bb), ww) in a8.iter().zip(b8).zip(w8) {
        let d = _mm256_sub_ps(unsafe { _mm256_loadu_ps(aa.as_ptr()) }, unsafe {
            _mm256_loadu_ps(bb.as_ptr())
        });
        let wv = unsafe { _mm256_loadu_ps(ww.as_ptr()) };
        acc = _mm256_add_ps(acc, _mm256_mul_ps(_mm256_mul_ps(d, d), wv));
    }
    let mut out = hsum_ps(acc);
    for ((&x, &y), &w) in a_tail.iter().zip(b_tail).zip(w_tail) {
        let d = x - y;
        out += d * d * w;
    }
    out
}

#[target_feature(enable = "avx2")]
pub(crate) fn sum_sumsq_f32_avx2(v: &[f32]) -> (f32, f32) {
    let mut sum_v = _mm256_setzero_ps();
    let mut sq_v = _mm256_setzero_ps();
    let (v8, tail) = v.as_chunks::<8>();
    for x in v8 {
        let xv = unsafe { _mm256_loadu_ps(x.as_ptr()) };
        sum_v = _mm256_add_ps(sum_v, xv);
        sq_v = _mm256_add_ps(sq_v, _mm256_mul_ps(xv, xv));
    }
    let mut sum = hsum_ps(sum_v);
    let mut sumsq = hsum_ps(sq_v);
    for &x in tail {
        sum += x;
        sumsq += x * x;
    }
    (sum, sumsq)
}

#[target_feature(enable = "avx2")]
pub(crate) fn cfl_sse_i32_avx2(
    src: &[i32],
    ac: &[i32],
    alpha_q3: i32,
    dc_value: i32,
    maxv: i32,
) -> f32 {
    debug_assert_eq!(src.len(), ac.len());
    let alpha = _mm256_set1_epi32(alpha_q3);
    let dc = _mm256_set1_epi32(dc_value);
    let zero = _mm256_setzero_si256();
    let maxv_v = _mm256_set1_epi32(maxv);
    let round = _mm256_set1_epi32(1 << 10);
    let mut acc = _mm256_setzero_si256();
    let (src8, src_tail) = src.as_chunks::<8>();
    let (ac8, ac_tail) = ac.as_chunks::<8>();
    for (ss, aa) in src8.iter().zip(ac8) {
        let s = unsafe { _mm256_loadu_si256(ss.as_ptr().cast()) };
        let a = unsafe { _mm256_loadu_si256(aa.as_ptr().cast()) };
        let p = _mm256_mullo_epi32(a, alpha);
        let sign = _mm256_srai_epi32::<31>(p);
        let abs = _mm256_sub_epi32(_mm256_xor_si256(p, sign), sign);
        let q = _mm256_srli_epi32::<11>(_mm256_add_epi32(abs, round));
        let scaled = _mm256_sub_epi32(_mm256_xor_si256(q, sign), sign);
        let pred = _mm256_max_epi32(zero, _mm256_min_epi32(maxv_v, _mm256_add_epi32(dc, scaled)));
        acc = _mm256_add_epi64(acc, square_i32x8_to_i64(_mm256_sub_epi32(s, pred)));
    }
    let mut out = hsum_i64x4(acc) as f32;
    for (&s, &a) in src_tail.iter().zip(ac_tail) {
        let p = alpha_q3 * a;
        let sign = p >> 31;
        let abs = (p ^ sign) - sign;
        let q = (abs + (1 << 10)) >> 11;
        let scaled = (q ^ sign) - sign;
        let pred = (dc_value + scaled).clamp(0, maxv);
        out += crate::av2::helpers::sq_diff_f32(s, pred);
    }
    out
}

/// Compute both CfL signs for both planes at a single positive magnitude.
/// Each 128-bit half carries four samples for the negative sign followed by
/// the same four for the positive sign. All samples and Q3 AC fit i16 at 12 bits.
#[target_feature(enable = "avx2")]
pub(crate) fn cfl_pair_sse_avx2(
    u: &[i32],
    v: &[i32],
    ac: &[i32],
    alpha: i32,
    dc: [i32; 2],
    maxv: i32,
) -> [[f32; 2]; 2] {
    debug_assert!(ac.len().is_multiple_of(8) && u.len() == ac.len() && v.len() == ac.len());
    debug_assert!((1..=256).contains(&alpha) && maxv <= 4095);
    let zero = _mm256_setzero_si256();
    let max = _mm256_set1_epi16(maxv as i16);
    let base = dc.map(|d| _mm256_set1_epi16(d as i16));
    let factor = _mm256_set1_epi16((alpha << 4) as i16);
    let mut sums = [zero; 2];
    for ((a, su), sv) in ac
        .as_chunks::<8>()
        .0
        .iter()
        .zip(u.as_chunks::<8>().0)
        .zip(v.as_chunks::<8>().0)
    {
        // SAFETY: each array contains eight i32 samples.
        let load = |s: &[i32; 8]| unsafe { _mm256_loadu_si256(s.as_ptr().cast()) };
        let a = load(a);
        let x = _mm256_packs_epi32(_mm256_sub_epi32(zero, a), a);
        // PMULHRSW divides by 2^15. Scale alpha by 16 for Q11, then
        // restore the sign after rounding to send ties away from zero.
        let magnitude = _mm256_mulhrs_epi16(_mm256_abs_epi16(x), factor);
        let scaled = _mm256_sign_epi16(magnitude, x);
        for (plane, src) in [su, sv].into_iter().enumerate() {
            let s = load(src);
            let pixels = _mm256_packs_epi32(s, s);
            let pred = _mm256_add_epi16(base[plane], scaled);
            let d = _mm256_sub_epi16(pixels, _mm256_max_epi16(zero, _mm256_min_epi16(max, pred)));
            let sq = _mm256_madd_epi16(d, d);
            sums[plane] = _mm256_add_epi64(sums[plane], sum_pairs_u32(sq));
        }
    }
    sums.map(|acc| {
        let pair = _mm_add_epi64(
            _mm256_castsi256_si128(acc),
            _mm256_extracti128_si256::<1>(acc),
        );
        [
            _mm_cvtsi128_si64(pair) as f32,
            _mm_extract_epi64::<1>(pair) as f32,
        ]
    })
}

/// Use parallel sums only for integral errors with an exactly representable
/// total. The caller retains its ordered scalar reduction for all other inputs.
#[target_feature(enable = "avx2")]
pub(crate) fn integral_dist_rounded_avx2(src: &[f32], rec: &[f32]) -> Option<f32> {
    debug_assert_eq!(src.len(), rec.len());
    debug_assert!(src.len().is_multiple_of(8));
    let mut sum = _mm256_setzero_ps();
    let mut invalid = _mm256_setzero_ps();
    let sign = _mm256_set1_ps(-0.0);
    // The float immediately below 0.5 keeps 0.5.next_down() below 1.0
    // after addition, while an exact half rounds to the next integer.
    let bias = _mm256_set1_ps(0.5f32.next_down());
    let trunc = |x| _mm256_round_ps::<{ _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC }>(x);
    for (a, b) in src.as_chunks::<8>().0.iter().zip(rec.as_chunks::<8>().0) {
        // SAFETY: each chunk contains eight consecutive elements.
        let (x, y) = unsafe { (_mm256_loadu_ps(a.as_ptr()), _mm256_loadu_ps(b.as_ptr())) };
        let signed_bias = _mm256_or_ps(bias, _mm256_and_ps(y, sign));
        let d = _mm256_sub_ps(x, trunc(_mm256_add_ps(y, signed_bias)));
        invalid = _mm256_or_ps(invalid, _mm256_cmp_ps::<_CMP_NEQ_UQ>(d, trunc(d)));
        sum = _mm256_add_ps(sum, _mm256_mul_ps(d, d));
    }
    let total = hsum_ps(sum);
    (total < 16_777_216.0 && _mm256_movemask_ps(invalid) == 0).then_some(total)
}

#[target_feature(enable = "avx2")]
pub(crate) fn pixel_sse_rounded_avx2(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());

    let half = _mm256_set1_ps(0.5);
    let half4 = _mm_set1_ps(0.5);
    let mut acc = _mm256_setzero_si256();
    let mut scalar = 0.0f32;

    let (a8, a_tail) = a.as_chunks::<8>();
    let (b8, b_tail) = b.as_chunks::<8>();
    for (aa, bb) in a8.iter().zip(b8.iter()) {
        let ax = unsafe { _mm256_loadu_ps(aa.as_ptr()) };
        let bx = unsafe { _mm256_loadu_ps(bb.as_ptr()) };
        let ai = _mm256_cvttps_epi32(_mm256_add_ps(ax, half));
        let bi = _mm256_cvttps_epi32(_mm256_add_ps(bx, half));
        let d = _mm256_sub_epi32(ai, bi);
        acc = _mm256_add_epi64(acc, square_i32x8_to_i64(d));
    }

    let (a4, a_tail) = a_tail.as_chunks::<4>();
    let (b4, b_tail) = b_tail.as_chunks::<4>();
    for (aa, bb) in a4.iter().zip(b4.iter()) {
        let ax = unsafe { _mm_loadu_ps(aa.as_ptr()) };
        let bx = unsafe { _mm_loadu_ps(bb.as_ptr()) };
        let ai = _mm_cvttps_epi32(_mm_add_ps(ax, half4));
        let bi = _mm_cvttps_epi32(_mm_add_ps(bx, half4));
        let d = _mm_sub_epi32(ai, bi);
        acc = _mm256_add_epi64(acc, widen_i64x2_to_i64x4(square_i32x4_to_i64(d)));
    }

    for (&x, &y) in a_tail.iter().zip(b_tail.iter()) {
        scalar += crate::av2::helpers::sq_diff_f32(
            crate::av2::helpers::pixel_to_i32(x),
            crate::av2::helpers::pixel_to_i32(y),
        );
    }

    hsum_i64x4(acc) as f32 + scalar
}

#[target_feature(enable = "avx2")]
pub(crate) fn pixel_sse_rounded_const_avx2(a: &[f32], v: f32) -> f32 {
    let half = _mm256_set1_ps(0.5);
    let half4 = _mm_set1_ps(0.5);
    let vi8 = _mm256_cvttps_epi32(_mm256_add_ps(_mm256_set1_ps(v), half));
    let vi4 = _mm_cvttps_epi32(_mm_add_ps(_mm_set1_ps(v), half4));
    let mut acc = _mm256_setzero_si256();
    let mut scalar = 0.0f32;

    let (a8, a_tail) = a.as_chunks::<8>();
    for aa in a8.iter() {
        let ax = unsafe { _mm256_loadu_ps(aa.as_ptr()) };
        let ai = _mm256_cvttps_epi32(_mm256_add_ps(ax, half));
        let d = _mm256_sub_epi32(ai, vi8);
        acc = _mm256_add_epi64(acc, square_i32x8_to_i64(d));
    }

    let (a4, a_tail) = a_tail.as_chunks::<4>();
    for aa in a4.iter() {
        let ax = unsafe { _mm_loadu_ps(aa.as_ptr()) };
        let ai = _mm_cvttps_epi32(_mm_add_ps(ax, half4));
        let d = _mm_sub_epi32(ai, vi4);
        acc = _mm256_add_epi64(acc, widen_i64x2_to_i64x4(square_i32x4_to_i64(d)));
    }

    let vi = crate::av2::helpers::pixel_to_i32(v);
    for &x in a_tail.iter() {
        scalar += crate::av2::helpers::sq_diff_f32(crate::av2::helpers::pixel_to_i32(x), vi);
    }

    hsum_i64x4(acc) as f32 + scalar
}
