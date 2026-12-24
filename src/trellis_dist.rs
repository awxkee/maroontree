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

use std::sync::OnceLock;

use crate::cost::{coef_rate_bits, rate_cost};

pub(crate) type TrellisDistCurrentZeroScanFn =
    fn(&mut [f32], &mut [f32], &[f32], &[i32], &[u32], f32, f32);
pub(crate) type TrellisRoundDownScanFn =
    fn(&mut [i32], &[f32], &[u32], f32, f32, f32, (&mut [f32], &mut [f32]));

static TRELLIS_DIST_CURRENT_ZERO_SCAN: OnceLock<TrellisDistCurrentZeroScanFn> = OnceLock::new();
static TRELLIS_ROUND_DOWN_SCAN: OnceLock<TrellisRoundDownScanFn> = OnceLock::new();

#[cfg(all(target_arch = "aarch64", feature = "neon"))]
fn trellis_dist_current_zero_scan_neon_wrap(
    dst_cur: &mut [f32],
    dst_zero: &mut [f32],
    tf: &[f32],
    cf: &[i32],
    scan: &[u32],
    dc_q2: f32,
    ac_q2: f32,
) {
    unsafe {
        crate::neon::trellis_dist_current_zero_scan_neon(
            dst_cur, dst_zero, tf, cf, scan, dc_q2, ac_q2,
        )
    }
}

#[cfg(all(target_arch = "x86_64", feature = "avx"))]
fn trellis_dist_current_zero_scan_avx2_wrap(
    dst_cur: &mut [f32],
    dst_zero: &mut [f32],
    tf: &[f32],
    cf: &[i32],
    scan: &[u32],
    dc_q2: f32,
    ac_q2: f32,
) {
    unsafe {
        crate::avx::trellis_dist_current_zero_scan_avx2(
            dst_cur, dst_zero, tf, cf, scan, dc_q2, ac_q2,
        )
    }
}

#[cfg(all(target_arch = "aarch64", feature = "neon"))]
fn trellis_round_down_scan_neon_wrap(
    cf: &mut [i32],
    tf: &[f32],
    scan: &[u32],
    dc_q2: f32,
    ac_q2: f32,
    lambda: f32,
    dist: (&mut [f32], &mut [f32]),
) {
    unsafe { crate::neon::trellis_round_down_scan_neon(cf, tf, scan, dc_q2, ac_q2, lambda, dist) }
}

#[cfg(all(target_arch = "x86_64", feature = "avx"))]
fn trellis_round_down_scan_avx2_wrap(
    cf: &mut [i32],
    tf: &[f32],
    scan: &[u32],
    dc_q2: f32,
    ac_q2: f32,
    lambda: f32,
    dist: (&mut [f32], &mut [f32]),
) {
    unsafe { crate::avx::trellis_round_down_scan_avx2(cf, tf, scan, dc_q2, ac_q2, lambda, dist) }
}

/// Scalar tails and groups containing levels outside the SIMD rate table.
#[cfg(any(
    all(target_arch = "aarch64", feature = "neon"),
    all(target_arch = "x86_64", feature = "avx")
))]
#[inline]
pub(crate) fn round_down_scalar_one(
    cf: &mut [i32],
    tf: &[f32],
    rc: usize,
    dc_q2: f32,
    ac_q2: f32,
    lambda: f32,
) -> (f32, f32) {
    let c = cf[rc];
    let dq2 = if rc == 0 { dc_q2 } else { ac_q2 };
    let at = tf[rc].abs();
    let zero = dq2 * (at * at);
    if c == 0 {
        return (zero, zero);
    }
    let l = c.unsigned_abs();
    let e_l = at - l as f32;
    let e_dn = at - (l - 1) as f32;
    let cur = dq2 * (e_l * e_l);
    let down = dq2 * (e_dn * e_dn);
    let cost_l = cur + rate_cost(lambda, coef_rate_bits(l));
    let cost_dn = down + rate_cost(lambda, coef_rate_bits(l - 1));
    if cost_dn < cost_l {
        cf[rc] = if c < 0 { -(l as i32 - 1) } else { l as i32 - 1 };
        (down, zero)
    } else {
        (cur, zero)
    }
}

#[inline]
pub(crate) fn trellis_dist_one(tf: &[f32], rc: usize, lev: i32, dc_q2: f32, ac_q2: f32) -> f32 {
    let dq2 = if rc == 0 { dc_q2 } else { ac_q2 };
    let e = tf[rc].abs() - lev.unsigned_abs() as f32;
    dq2 * (e * e)
}

#[inline]
pub(crate) fn trellis_dist_current_zero_scan(
    dst_cur: &mut [f32],
    dst_zero: &mut [f32],
    tf: &[f32],
    cf: &[i32],
    scan: &[u32],
    dc_q2: f32,
    ac_q2: f32,
) {
    debug_assert!(dst_cur.len() >= scan.len());
    debug_assert!(dst_zero.len() >= scan.len());
    debug_assert_eq!(scan.first().copied(), Some(0));
    let n = scan.len();
    let f = *TRELLIS_DIST_CURRENT_ZERO_SCAN.get_or_init(resolve_current_zero_scan);
    f(
        &mut dst_cur[..n],
        &mut dst_zero[..n],
        tf,
        cf,
        scan,
        dc_q2,
        ac_q2,
    );
}

/// Round toward zero by local R-D and return both distortions in scan order.
/// NEON and AVX2/FMA compute them while the gathered targets are still in registers.
#[inline]
pub(crate) fn trellis_round_down_scan(
    cf: &mut [i32],
    tf: &[f32],
    scan: &[u32],
    dc_q2: f32,
    ac_q2: f32,
    lambda: f32,
    (cur, zero): (&mut [f32], &mut [f32]),
) {
    debug_assert_eq!(scan.first().copied(), Some(0));
    let n = scan.len();
    let f = *TRELLIS_ROUND_DOWN_SCAN.get_or_init(resolve_round_down_scan);
    f(
        cf,
        tf,
        scan,
        dc_q2,
        ac_q2,
        lambda,
        (&mut cur[..n], &mut zero[..n]),
    );
}

#[inline]
fn resolve_current_zero_scan() -> TrellisDistCurrentZeroScanFn {
    let mut _f: TrellisDistCurrentZeroScanFn = trellis_dist_current_zero_scan_scalar;
    #[cfg(all(target_arch = "aarch64", feature = "neon"))]
    {
        _f = trellis_dist_current_zero_scan_neon_wrap;
    }
    #[cfg(all(target_arch = "x86_64", feature = "avx"))]
    {
        if std::is_x86_feature_detected!("avx2") {
            _f = trellis_dist_current_zero_scan_avx2_wrap;
        }
    }
    _f
}

#[inline]
fn resolve_round_down_scan() -> TrellisRoundDownScanFn {
    let mut _f: TrellisRoundDownScanFn = trellis_round_down_scan_scalar;
    #[cfg(all(target_arch = "aarch64", feature = "neon"))]
    {
        _f = trellis_round_down_scan_neon_wrap;
    }
    #[cfg(all(target_arch = "x86_64", feature = "avx"))]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            _f = trellis_round_down_scan_avx2_wrap;
        }
    }
    _f
}

pub(crate) fn trellis_dist_current_zero_scan_scalar(
    dst_cur: &mut [f32],
    dst_zero: &mut [f32],
    tf: &[f32],
    cf: &[i32],
    scan: &[u32],
    dc_q2: f32,
    ac_q2: f32,
) {
    for ((out_cur, out_zero), &rc32) in dst_cur.iter_mut().zip(dst_zero.iter_mut()).zip(scan.iter())
    {
        let rc = rc32 as usize;
        let dq2 = if rc == 0 { dc_q2 } else { ac_q2 };
        let at = tf[rc].abs();
        let e = at - cf[rc].unsigned_abs() as f32;
        *out_cur = dq2 * (e * e);
        *out_zero = dq2 * (at * at);
    }
}

pub(crate) fn trellis_round_down_scan_scalar(
    cf: &mut [i32],
    tf: &[f32],
    scan: &[u32],
    dc_q2: f32,
    ac_q2: f32,
    lambda: f32,
    (cur, zero): (&mut [f32], &mut [f32]),
) {
    for &rc32 in scan.iter() {
        let rc = rc32 as usize;
        let c = cf[rc];
        if c == 0 {
            continue;
        }
        let l = c.unsigned_abs();
        let cost_l =
            trellis_dist_one(tf, rc, l as i32, dc_q2, ac_q2) + rate_cost(lambda, coef_rate_bits(l));
        let cost_dn = trellis_dist_one(tf, rc, l as i32 - 1, dc_q2, ac_q2)
            + rate_cost(lambda, coef_rate_bits(l - 1));
        if cost_dn < cost_l {
            cf[rc] = if c < 0 { -(l as i32 - 1) } else { l as i32 - 1 };
        }
    }
    // Hosts with AVX2 but no FMA still use their vector distortion kernel.
    trellis_dist_current_zero_scan(cur, zero, tf, cf, scan, dc_q2, ac_q2);
}

#[test]
fn fused_round_down_matches_separate_distortion() {
    use crate::tables::SCAN_8X8;
    #[cfg(all(target_arch = "x86_64", feature = "avx"))]
    let avx = std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma");
    #[cfg(not(all(target_arch = "x86_64", feature = "avx")))]
    let avx = false;
    let simd = avx || cfg!(all(target_arch = "aarch64", feature = "neon"));

    let (dc, ac, lambda) = (841.0f32, 1369.0f32, 47.3f32);
    // Register lookup, all zero, LUT gather, Golomb tail and mixed signs.
    #[rustfmt::skip]
    let levels = [
        1i32, -3, 0, 7, -1, 5, 0, 2,
        0, 0, 0, 0, 0, 0, 0, 0,
        -8, 15, -31, 63, 0, 1, -2, 0,
        -64, 1, -2, 300, 1, -1, 2, 0,
    ];
    let mut input = [0; 64];
    let mut tf = [0.0; 64];
    for (i, &rc) in SCAN_8X8.iter().enumerate() {
        input[rc as usize] = levels[i % levels.len()];
        tf[rc as usize] = input[rc as usize] as f32 + if i % 2 == 0 { 0.47 } else { -0.46 };
    }
    // At this target the separately rounded costs tie, while FMA chooses
    // zero. Prefix length and a large neighbor both affect group selection.
    tf[SCAN_8X8[4] as usize] = -0.5310957;
    tf[SCAN_8X8[28] as usize] = 0.5310957;
    for n in 1..=64 {
        let scan = &SCAN_8X8[..n];
        let mut expected = input;
        let mut remaining = scan;
        while !remaining.is_empty() {
            // SIMD compares fused costs unless a group contains a level >= 64.
            let width = if avx && remaining.len() >= 8 { 8 } else { 4 };
            let group = &remaining[..width.min(remaining.len())];
            let fused =
                simd && group.len() == width && group.iter().all(|&r| input[r as usize].abs() < 64);
            for &r in group {
                let rc = r as usize;
                let q = if rc == 0 { dc } else { ac };
                let cost = |k: u32| {
                    let e = tf[rc].abs() - k as f32;
                    let rate = lambda * coef_rate_bits(k);
                    if fused {
                        q.mul_add(e * e, rate)
                    } else {
                        q * (e * e) + rate
                    }
                };
                let k = input[rc].unsigned_abs();
                if k > 0 && cost(k - 1) < cost(k) {
                    expected[rc] -= input[rc].signum();
                }
            }
            remaining = &remaining[group.len()..];
        }
        let mut actual = input;
        let (mut cur, mut zero, mut want_cur, mut want_zero) =
            ([-1.0; 64], [-1.0; 64], [-1.0; 64], [-1.0; 64]);
        trellis_round_down_scan(
            &mut actual,
            &tf,
            scan,
            dc,
            ac,
            lambda,
            (&mut cur, &mut zero),
        );
        trellis_dist_current_zero_scan_scalar(
            &mut want_cur,
            &mut want_zero,
            &tf,
            &expected,
            scan,
            dc,
            ac,
        );
        assert_eq!(actual, expected, "levels n={n}");
        assert_eq!(
            cur.map(f32::to_bits),
            want_cur.map(f32::to_bits),
            "current n={n}"
        );
        assert_eq!(
            zero.map(f32::to_bits),
            want_zero.map(f32::to_bits),
            "zero n={n}"
        );
    }
}
