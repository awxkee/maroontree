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

use core::arch::x86_64::*;

use crate::cost::COEF_RATE_LUT;
use crate::trellis_dist::round_down_scalar_one;

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn load_scan8(scan: &[u32], i: usize) -> __m256i {
    debug_assert!(i + 8 <= scan.len());
    unsafe { _mm256_loadu_si256(scan.as_ptr().add(i).cast::<__m256i>()) }
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn load_scan4(scan: &[u32], i: usize) -> __m128i {
    debug_assert!(i + 4 <= scan.len());
    unsafe { _mm_loadu_si128(scan.as_ptr().add(i).cast::<__m128i>()) }
}

#[inline]
#[target_feature(enable = "avx2")]
fn q2_for_scan_chunk8(i: usize, dc_q2: f32, ac_q2: f32) -> __m256 {
    if i == 0 {
        _mm256_set_ps(ac_q2, ac_q2, ac_q2, ac_q2, ac_q2, ac_q2, ac_q2, dc_q2)
    } else {
        _mm256_set1_ps(ac_q2)
    }
}

#[inline]
#[target_feature(enable = "avx2")]
fn q2_for_scan_chunk4(i: usize, dc_q2: f32, ac_q2: f32) -> __m128 {
    if i == 0 {
        _mm_set_ps(ac_q2, ac_q2, ac_q2, dc_q2)
    } else {
        _mm_set1_ps(ac_q2)
    }
}

/// The eight most common levels fit in one register. Larger levels use
/// gathers, guarded by the caller's unsigned 0..64 range check.
#[inline]
#[target_feature(enable = "avx2")]
fn rate_pair(level: __m256i, lower: __m256i) -> (__m256, __m256) {
    if _mm256_testz_si256(level, _mm256_set1_epi32(!7)) != 0 {
        let rates = unsafe { _mm256_loadu_ps(COEF_RATE_LUT.as_ptr()) };
        (
            _mm256_permutevar8x32_ps(rates, level),
            _mm256_permutevar8x32_ps(rates, lower),
        )
    } else {
        unsafe {
            (
                _mm256_i32gather_ps::<4>(COEF_RATE_LUT.as_ptr(), level),
                _mm256_i32gather_ps::<4>(COEF_RATE_LUT.as_ptr(), lower),
            )
        }
    }
}

/// Compute both distortions with the targets still in registers. Keep the
/// original groups of eight, then four: a single large level switches the
/// whole group to non-fused scalar costs, which can change near-ties.
#[target_feature(enable = "avx2,fma")]
pub(crate) fn trellis_round_down_scan_avx2(
    cf: &mut [i32],
    tf: &[f32],
    scan: &[u32],
    dc_q2: f32,
    ac_q2: f32,
    lambda: f32,
    (dst_cur, dst_zero): (&mut [f32], &mut [f32]),
) {
    let n = scan.len();
    assert!(dst_cur.len() >= n && dst_zero.len() >= n);
    let lambda_v = _mm256_set1_ps(lambda);
    let abs = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fff_ffff));
    let mut i = 0;
    while i + 4 <= n {
        let wide = i + 8 <= n;
        let count = if wide { 8 } else { 4 };
        // The scan starts at DC and visits each coefficient exactly once.
        // Use a four-lane gather for the last quartet, with zero high lanes.
        let (levels, targets) = unsafe {
            if wide {
                let idx = load_scan8(scan, i);
                (
                    _mm256_i32gather_epi32::<4>(cf.as_ptr(), idx),
                    _mm256_i32gather_ps::<4>(tf.as_ptr(), idx),
                )
            } else {
                let idx = load_scan4(scan, i);
                (
                    _mm256_zextsi128_si256(_mm_i32gather_epi32::<4>(cf.as_ptr(), idx)),
                    _mm256_zextps128_ps256(_mm_i32gather_ps::<4>(tf.as_ptr(), idx)),
                )
            }
        };
        let level = _mm256_abs_epi32(levels);
        if _mm256_testz_si256(level, _mm256_set1_epi32(!63)) == 0 {
            for j in i..i + count {
                (dst_cur[j], dst_zero[j]) =
                    round_down_scalar_one(cf, tf, scan[j] as usize, dc_q2, ac_q2, lambda);
            }
            i += count;
            continue;
        }

        let at = _mm256_and_ps(targets, abs);
        let q = q2_for_scan_chunk8(i, dc_q2, ac_q2);
        let zero = _mm256_mul_ps(q, _mm256_mul_ps(at, at));
        let cur = if _mm256_testz_si256(level, level) != 0 {
            zero
        } else {
            let lower = _mm256_max_epi32(
                _mm256_sub_epi32(level, _mm256_set1_epi32(1)),
                _mm256_setzero_si256(),
            );
            let (rate, rate_dn) = rate_pair(level, lower);
            let e = _mm256_sub_ps(at, _mm256_cvtepi32_ps(level));
            let e_dn = _mm256_sub_ps(at, _mm256_cvtepi32_ps(lower));
            let sq = _mm256_mul_ps(e, e);
            let sq_dn = _mm256_mul_ps(e_dn, e_dn);
            let cost = _mm256_fmadd_ps(q, sq, _mm256_mul_ps(lambda_v, rate));
            let cost_dn = _mm256_fmadd_ps(q, sq_dn, _mm256_mul_ps(lambda_v, rate_dn));
            let better = _mm256_cmp_ps::<_CMP_LT_OS>(cost_dn, cost);
            // Only changed coefficients need scattering. Zero levels (and
            // upper padding lanes) always tie and cannot set a mask bit.
            let mut mask = _mm256_movemask_ps(better);
            while mask != 0 {
                let lane = mask.trailing_zeros() as usize;
                let c = &mut cf[scan[i + lane] as usize];
                *c -= c.signum();
                mask &= mask - 1;
            }
            // The selection uses fused costs, but distortion rounds separately.
            _mm256_mul_ps(q, _mm256_blendv_ps(sq, sq_dn, better))
        };
        // SAFETY: both outputs cover the scan and count values remain.
        unsafe {
            if wide {
                _mm256_storeu_ps(dst_cur.as_mut_ptr().add(i), cur);
                _mm256_storeu_ps(dst_zero.as_mut_ptr().add(i), zero);
            } else {
                _mm_storeu_ps(dst_cur.as_mut_ptr().add(i), _mm256_castps256_ps128(cur));
                _mm_storeu_ps(dst_zero.as_mut_ptr().add(i), _mm256_castps256_ps128(zero));
            }
        }
        i += count;
    }
    for j in i..n {
        (dst_cur[j], dst_zero[j]) =
            round_down_scalar_one(cf, tf, scan[j] as usize, dc_q2, ac_q2, lambda);
    }
}

#[target_feature(enable = "avx2")]
pub(crate) fn trellis_dist_current_zero_scan_avx2(
    dst_cur: &mut [f32],
    dst_zero: &mut [f32],
    tf: &[f32],
    cf: &[i32],
    scan: &[u32],
    dc_q2: f32,
    ac_q2: f32,
) {
    let mut i = 0usize;
    let n = scan.len();
    let abs_mask8 = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fff_ffff));
    let abs_mask4 = _mm_castsi128_ps(_mm_set1_epi32(0x7fff_ffff));
    while i + 8 <= n {
        let idx = unsafe { load_scan8(scan, i) };
        let t = unsafe { _mm256_i32gather_ps::<4>(tf.as_ptr(), idx) };
        let lev_i = _mm256_abs_epi32(unsafe { _mm256_i32gather_epi32::<4>(cf.as_ptr(), idx) });
        let lev = _mm256_cvtepi32_ps(lev_i);
        let q2 = q2_for_scan_chunk8(i, dc_q2, ac_q2);
        let at = _mm256_and_ps(t, abs_mask8);
        let e = _mm256_sub_ps(at, lev);
        let cur = _mm256_mul_ps(q2, _mm256_mul_ps(e, e));
        let zero = _mm256_mul_ps(q2, _mm256_mul_ps(at, at));
        unsafe {
            _mm256_storeu_ps(dst_cur.as_mut_ptr().add(i), cur);
            _mm256_storeu_ps(dst_zero.as_mut_ptr().add(i), zero);
        }
        i += 8;
    }
    while i + 4 <= n {
        let idx = unsafe { load_scan4(scan, i) };
        let t = unsafe { _mm_i32gather_ps::<4>(tf.as_ptr(), idx) };
        let lev_i = _mm_abs_epi32(unsafe { _mm_i32gather_epi32::<4>(cf.as_ptr(), idx) });
        let lev = _mm_cvtepi32_ps(lev_i);
        let q2 = q2_for_scan_chunk4(i, dc_q2, ac_q2);
        let at = _mm_and_ps(t, abs_mask4);
        let e = _mm_sub_ps(at, lev);
        let cur = _mm_mul_ps(q2, _mm_mul_ps(e, e));
        let zero = _mm_mul_ps(q2, _mm_mul_ps(at, at));
        unsafe {
            _mm_storeu_ps(dst_cur.as_mut_ptr().add(i), cur);
            _mm_storeu_ps(dst_zero.as_mut_ptr().add(i), zero);
        }
        i += 4;
    }
    for ((out_cur, out_zero), &rc32) in dst_cur[i..n]
        .iter_mut()
        .zip(dst_zero[i..n].iter_mut())
        .zip(scan[i..n].iter())
    {
        let rc = rc32 as usize;
        let dq2 = if rc == 0 { dc_q2 } else { ac_q2 };
        let at = unsafe { (*tf.get_unchecked(rc)).abs() };
        let e = at - unsafe { (*cf.get_unchecked(rc)).unsigned_abs() } as f32;
        *out_cur = dq2 * (e * e);
        *out_zero = dq2 * (at * at);
    }
}
