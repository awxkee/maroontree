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

use core::arch::aarch64::*;

use crate::cost::COEF_RATE_LUT;
use crate::trellis_dist::round_down_scalar_one;

#[target_feature(enable = "neon")]
pub(crate) fn trellis_dist_current_zero_scan_neon(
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
    while i + 4 <= n {
        let r0 = unsafe { *scan.get_unchecked(i) } as usize;
        let r1 = unsafe { *scan.get_unchecked(i + 1) } as usize;
        let r2 = unsafe { *scan.get_unchecked(i + 2) } as usize;
        let r3 = unsafe { *scan.get_unchecked(i + 3) } as usize;
        let tv = unsafe {
            [
                *tf.get_unchecked(r0),
                *tf.get_unchecked(r1),
                *tf.get_unchecked(r2),
                *tf.get_unchecked(r3),
            ]
        };
        let lv = unsafe {
            [
                *cf.get_unchecked(r0),
                *cf.get_unchecked(r1),
                *cf.get_unchecked(r2),
                *cf.get_unchecked(r3),
            ]
        };
        let t = vabsq_f32(unsafe { vld1q_f32(tv.as_ptr()) });
        let l = vcvtq_f32_s32(vabsq_s32(unsafe { vld1q_s32(lv.as_ptr()) }));
        let mut q = vdupq_n_f32(ac_q2);
        if i == 0 {
            q = vsetq_lane_f32::<0>(dc_q2, q);
        }
        let e = vsubq_f32(t, l);
        let cur = vmulq_f32(q, vmulq_f32(e, e));
        let zero = vmulq_f32(q, vmulq_f32(t, t));
        unsafe {
            vst1q_f32(dst_cur.as_mut_ptr().add(i), cur);
            vst1q_f32(dst_zero.as_mut_ptr().add(i), zero);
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

static RATE_PAIRS: [[f32; 2]; 64] = {
    let mut pairs = [[0.0; 2]; 64];
    let mut i = 0usize;
    while i < pairs.len() {
        pairs[i] = [COEF_RATE_LUT[i], COEF_RATE_LUT[i.saturating_sub(1)]];
        i += 1;
    }
    pairs
};

#[target_feature(enable = "neon")]
pub(crate) fn trellis_round_down_scan_neon(
    cf: &mut [i32],
    tf: &[f32],
    scan: &[u32],
    dc_q2: f32,
    ac_q2: f32,
    lambda: f32,
    (dst_cur, dst_zero): (&mut [f32], &mut [f32]),
) {
    let mut i = 0usize;
    let n = scan.len();
    assert!(dst_cur.len() >= n && dst_zero.len() >= n);
    let one_i = vdupq_n_s32(1);
    let zero_i = vdupq_n_s32(0);
    let lambda_v = vdupq_n_f32(lambda);

    while i + 4 <= n {
        let r0 = unsafe { *scan.get_unchecked(i) } as usize;
        let r1 = unsafe { *scan.get_unchecked(i + 1) } as usize;
        let r2 = unsafe { *scan.get_unchecked(i + 2) } as usize;
        let r3 = unsafe { *scan.get_unchecked(i + 3) } as usize;

        let c0 = unsafe { *cf.get_unchecked(r0) };
        let c1 = unsafe { *cf.get_unchecked(r1) };
        let c2 = unsafe { *cf.get_unchecked(r2) };
        let c3 = unsafe { *cf.get_unchecked(r3) };
        let l0 = c0.unsigned_abs() as i32;
        let l1 = c1.unsigned_abs() as i32;
        let l2 = c2.unsigned_abs() as i32;
        let l3 = c3.unsigned_abs() as i32;

        // COEF_RATE_LUT covers 0..63. Preserve exact scalar Golomb-tail behavior
        // by falling back chunk-wise as soon as any lane leaves the LUT domain.
        let magnitudes = (l0 | l1 | l2 | l3) as u32;
        if magnitudes >= 64 {
            for (lane, rc) in [r0, r1, r2, r3].into_iter().enumerate() {
                (dst_cur[i + lane], dst_zero[i + lane]) =
                    round_down_scalar_one(cf, tf, rc, dc_q2, ac_q2, lambda);
            }
            i += 4;
            continue;
        }

        let tv = unsafe {
            [
                *tf.get_unchecked(r0),
                *tf.get_unchecked(r1),
                *tf.get_unchecked(r2),
                *tf.get_unchecked(r3),
            ]
        };
        let at = vabsq_f32(unsafe { vld1q_f32(tv.as_ptr()) });
        // The scan starts with DC and visits each position exactly once.
        let mut q = vdupq_n_f32(ac_q2);
        if i == 0 {
            q = vsetq_lane_f32::<0>(dc_q2, q);
        }
        let zero = vmulq_f32(q, vmulq_f32(at, at));
        unsafe { vst1q_f32(dst_zero.as_mut_ptr().add(i), zero) };
        if magnitudes == 0 {
            unsafe { vst1q_f32(dst_cur.as_mut_ptr().add(i), zero) };
            i += 4;
            continue;
        }
        let lv = [l0, l1, l2, l3];
        // Fetch each current/lower pair together. The quartet guard above
        // guarantees that every index is in the 64-entry table.
        let pair = |k: i32| unsafe { vld1_f32(RATE_PAIRS[k as usize].as_ptr()) };
        let a = vcombine_f32(pair(l0), pair(l1));
        let b = vcombine_f32(pair(l2), pair(l3));
        let rate_l = vuzp1q_f32(a, b);
        let rate_dn = vuzp2q_f32(a, b);

        let lev = unsafe { vld1q_s32(lv.as_ptr()) };
        let lower = vmaxq_s32(vsubq_s32(lev, one_i), zero_i);
        let l = vcvtq_f32_s32(lev);
        let l_dn = vcvtq_f32_s32(lower);
        let e_l = vsubq_f32(at, l);
        let e_dn = vsubq_f32(at, l_dn);
        let sq_l = vmulq_f32(e_l, e_l);
        let sq_dn = vmulq_f32(e_dn, e_dn);
        let rate_l = vmulq_f32(lambda_v, rate_l);
        let rate_dn = vmulq_f32(lambda_v, rate_dn);
        let cost_l = vfmaq_f32(rate_l, q, sq_l);
        let cost_dn = vfmaq_f32(rate_dn, q, sq_dn);
        let better = vcltq_f32(cost_dn, cost_l);
        // Select with fused costs, but round the distortion independently.
        let cur = vmulq_f32(q, vbslq_f32(better, sq_dn, sq_l));
        unsafe { vst1q_f32(dst_cur.as_mut_ptr().add(i), cur) };
        // Apply the same comparison to all four signed coefficients.
        let chosen = vbslq_s32(better, lower, lev);
        let original = unsafe { vld1q_s32([c0, c1, c2, c3].as_ptr()) };
        let signed = vbslq_s32(vcltq_s32(original, zero_i), vnegq_s32(chosen), chosen);
        unsafe {
            *cf.get_unchecked_mut(r0) = vgetq_lane_s32::<0>(signed);
            *cf.get_unchecked_mut(r1) = vgetq_lane_s32::<1>(signed);
            *cf.get_unchecked_mut(r2) = vgetq_lane_s32::<2>(signed);
            *cf.get_unchecked_mut(r3) = vgetq_lane_s32::<3>(signed);
        }
        i += 4;
    }

    for j in i..n {
        (dst_cur[j], dst_zero[j]) =
            round_down_scalar_one(cf, tf, scan[j] as usize, dc_q2, ac_q2, lambda);
    }
}
