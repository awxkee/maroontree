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
use crate::aq_common::f_fmlaf;
use crate::coder::*;
use crate::coeffs::coef_positions;
use crate::cost::*;
use crate::tables::level_byte;
use crate::trellis_dist::trellis_round_down_scan;

const TRELLIS_AOM_CALIB: f32 = 0.045025873597302174 * 0.5525;

#[inline]
fn trellis_lambda_aom(dc_q: f32, _ac_q: f32) -> f32 {
    TRELLIS_AOM_CALIB * crate::tuning::get().trellis_calib * dc_q * dc_q * (3.3 + 0.0015 * dc_q)
}

#[inline]
fn scaled_trellis_lambda(dc_q: f32, ac_q: f32, lambda0: f32) -> f32 {
    trellis_lambda_aom(dc_q, ac_q) * (lambda0 / TRELLIS_LAMBDA0)
}

/// Frequency tilt depends on the scan index and transform area, independent
/// of shape and plane. The level search divides by the denominator, while
/// the suffix pass needs the separately rounded reciprocal.
#[derive(Default)]
struct TiltRow {
    band_bits: u32,
    factors: Vec<(f32, f32)>,
}

impl TiltRow {
    #[inline]
    fn get(&mut self, n: usize, band: f32) -> &[(f32, f32)] {
        if self.band_bits != band.to_bits() || self.factors.len() != n {
            let n_inv = 1.0 / n as f32;
            self.band_bits = band.to_bits();
            self.factors.clear();
            self.factors.extend((0..n).map(|i| {
                let denom = 1.0 + band * (i as f32 * n_inv);
                (denom, 1.0 / denom)
            }));
        }
        &self.factors
    }
}

/// Return a scan prefix containing every surviving coefficient. Rate
/// estimation can skip the cleared tail. Keep DC even on skip so callers
/// can still adjust it before pricing without invalidating the prefix.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub(crate) fn trellis_optimize_ctx<'s>(
    cf: &mut [i32],
    tf: &[f32],
    dc_q: f32,
    ac_q: f32,
    scan: &'s [u32],
    lambda0: f32,
    w: usize,
    h: usize,
    cdfs: &Cdfs,
    tables: &crate::rate::CoefCostTables,
    cls: usize,
    plane: usize,
    eob_bin_cdf: &[u16],
    dcs_ctx: usize,
    qm_level: u8,
    _qindex: i32,
) -> &'s [u32] {
    if lambda0 <= 0.0 {
        return scan;
    }
    let Some(eu) = crate::coeffs::last_nonzero(cf, scan) else {
        return &scan[..scan.len().min(1)];
    };
    let weights = crate::quant::trellis_qm_weights(qm_level, plane != 0, w, h);
    let lambda = scaled_trellis_lambda(dc_q, ac_q, lambda0);
    let positions = coef_positions(w, h);
    // Hoist the per-(class, plane) CDF tables once for clarity (and to avoid
    // re-walking the nested arrays on every coefficient).
    let base_tok = &tables.bt[cls][plane];
    let br_cum = &tables.br[cls.min(3)][plane];
    let eob_hi = &tables.eob_hi[cls][plane];
    let eob_base = &tables.eob_base[cls][plane];
    let dc_sign = &cdfs.dc_sign[plane];
    let cost_table = cost_q_table();
    let dq2_dc = dc_q * dc_q;
    let dq2_ac = ac_q * ac_q;
    let band_t = cdfs.band_tilt;
    // Reuse the rate walk's base-range ladder from this decision snapshot.
    let hi_cost = |m: u32, bc: usize| hi_tok_cost(m, &br_cum[bc]);
    #[derive(Default)]
    struct Scratch {
        tilts: [TiltRow; 7],
        levels: Vec<u8>,
        suf0: Vec<f32>,
        dist_cur: Vec<f32>,
        cost_i: Vec<f32>,
        iscan: Vec<u32>,
        orig: Vec<u8>,
    }
    thread_local! {
        static SCRATCH: std::cell::RefCell<Scratch> = std::cell::RefCell::default();
    }
    // Capture the immutable scalars by value: the hot AC loops can use
    // lambda and the quantizer steps without chasing stack references.
    SCRATCH.with_borrow_mut(move |scratch| {
        let Scratch {
            tilts,
            levels,
            suf0,
            dist_cur,
            cost_i,
            iscan,
            orig,
        } = scratch;
        // Read tuning constants here so the shipped configuration can
        // fold away padding and the alternate trellis paths within the
        // TLS closure, even if the compiler does not inline it.
        let tun = crate::tuning::get();
        // A zero cap disables tilt for every absolute target.
        let tilt_cap = if band_t == 0.0 {
            0.0
        } else {
            tun.trellis_tilt_mag_cap
        };

        let reprice_on = tun.trellis_eob_reprice;
        let zero_term = reprice_on && tun.trellis_eob_zero_term;
        // Coefficients are column-major. The position map uses the original
        // index even when the scratch levels have padding between columns.
        let log2h = h.trailing_zeros() as usize;
        // `h + 2` keeps the (y + 1, y + 2) stencil reads of the last two rows
        // inside zero padding instead of wrapping onto the next column's
        // coefficients (see `Tuning::trellis_pad_stride`).
        let stride = if tun.trellis_pad_stride { h + 2 } else { h };
        // Coded transform areas range from 4x4 through 32x32, including rectangles.
        let n = scan.len();
        debug_assert!(n.is_power_of_two() && n >= 16);
        debug_assert_eq!(scan[0], 0);
        assert!(eu < n && n <= 32 * 32);
        // Give all column-major lookups the same bound. Validating rc for
        // one slice covers the rest, including in the reverse level walk.
        let cf = &mut cf[..n];
        let tf = &tf[..n];
        let weights = &weights[..n];
        let positions = &positions[..n];
        let tilts = &tilts[n.trailing_zeros() as usize - 4].get(n, band_t)[..n];

        // Levels at a single position share the same target, weight and tilt.
        // Keep division here: multiplying by the reciprocal can round differently.
        let distortion_at = |idx: usize, rc: usize| {
            let target = tf[rc].abs();
            // Every scan is a permutation starting with DC. The AC
            // loops know the index is nonzero before fetching rc.
            let q2 = if idx == 0 { dq2_dc } else { dq2_ac };
            let weight = weights[rc];
            let (denom, _) = tilts[idx];
            let tilt = if target < tilt_cap { denom } else { 1.0 };
            move |level: u32| {
                let error = target - level as f32;
                q2 * (error * error) * weight / tilt
            }
        };
        let distw = |i, rc, k: i32| distortion_at(i, rc)(k.unsigned_abs());

        // Keep capacity for the padded 32x32 transform but clear only
        // active columns. An upper bound on idx and stride proves that
        // all five neighbor reads in the context stencil are in range.
        const MAX_STRIDE: usize = 32 + 2;
        const MAX_LEVELS: usize = (32 + 2) * MAX_STRIDE;
        if levels.len() < MAX_LEVELS {
            levels.resize(MAX_LEVELS, 0);
        }
        let levels = &mut levels[..MAX_LEVELS];
        assert!(stride <= MAX_STRIDE);
        let padding = stride - h;
        let level_index = move |rc: usize| rc + (rc >> log2h) * padding;
        // Positions past the last nonzero (eu) contribute the same zero-level
        // distortion constant to every EOB candidate and to skip, so all the
        // scans below truncate to m = eu + 1 — byte-identical decisions, but
        // a mid-q TX32 goes from 1024-length passes to a few tens. (`n` still
        // feeds ctx_e and the band-tilt normalizer, which are spec/n-based.)
        let m = eu + 1;
        // The distortion pass overwrites the active prefix on every call.
        if dist_cur.len() < m {
            dist_cur.resize(m, 0.0);
            suf0.resize(m + 1, 0.0);
        }
        let set_level = |levels: &mut [u8], rc: usize, m: u32| {
            levels[level_index(rc)] = level_byte(m);
        };
        // With native stride the input and level map have identical layout.
        // Dense blocks benefit from packing contiguous coefficients in SIMD.
        // For a short scan keep touching only the possibly nonzero prefix.
        if stride == h && m >= n / 4 {
            // The contiguous pack overwrites all coefficient slots.
            levels[n..(w + 2) * stride].fill(0);
            for (slot, &c) in levels[..n].iter_mut().zip(&cf[..n]) {
                *slot = level_byte(c.unsigned_abs());
            }
        } else {
            levels[..(w + 2) * stride].fill(0);
            for &rc32 in &scan[..m] {
                let rc = rc32 as usize;
                set_level(levels, rc, cf[rc].unsigned_abs());
            }
        }
        if zero_term {
            // Pre-Step-A magnitudes: a position the greedy level pass zeroes
            // may still be the best EOB coefficient (terminal pricing differs).
            orig.resize(m, 0);
            for (o, &rc32) in orig.iter_mut().zip(&scan[..m]) {
                *o = cf[rc32 as usize].unsigned_abs().min(255) as u8;
            }
        }

        let dc_brc = |levels: &[u8]| -> usize {
            let mag = (levels[1] as u32 + levels[stride] as u32 + levels[stride + 1] as u32) & 63;
            if mag > 12 {
                6
            } else {
                ((mag + 1) >> 1) as usize
            }
        };
        // Rate of an interior coefficient at level k (base_tok + br + AC sign).
        let interior_rate = |ctx: usize, bc: usize, k: u32| -> f32 {
            if k == 0 {
                return base_tok[ctx][0];
            }
            let tok = k.min(3);
            let mut b = base_tok[ctx][tok as usize];
            if tok == 3 {
                b += hi_cost(k, bc);
            }
            b + 1.0 // AC sign (bypass)
        };

        // EOB position (eob_pt + eob_extra) rate for a terminal at scan index e.
        let eob_pt_cost = |e: usize| -> f32 {
            let bin = (usize::BITS - e.leading_zeros()) as usize;
            let mut c = cdf_cost_with_table(eob_bin_cdf, bin, cost_table);
            if bin > 1 {
                let nbits = bin - 2;
                c += eob_hi[bin][(e >> nbits) & 1];
                c += nbits as f32; // remaining eob offset bits (bypass)
            }
            c
        };

        if tun.trellis_aom {
            // Port of libaom `av1_optimize_txb` (av1/encoder/txb_rdopt.c) on
            // OUR rate model and lambda. Structure, not costs, is what this
            // path tests: (1) the last coefficient is priced as a terminal
            // (level and level-1); (2) walking down the scan, every nonzero
            // is a candidate NEW EOB, compared against the accumulated
            // (rate, dist) of everything above it, as long as at most two
            // nonzeros have been kept above (`max_nz_num = 2`); each such
            // step also tries level-1 in the accumulated frame; coefficients
            // dropped by an EOB move are zeroed in the level map BEFORE the
            // lower positions are priced; (3) the all-zero alternative is
            // tested only if the walk reached DC with <= 2 nonzeros; (4) the
            // remaining interior positions try level-1 only (never lower),
            // and only when the level is not already rounded down; (5) DC
            // last, level and level-1. Distortion is accounted relative to
            // the zero level, exactly as libaom's `accu_dist`.
            let cur = |cf: &[i32], rc: usize| cf[rc].unsigned_abs();
            // Levels only fall, so the DC sign is fixed for the whole search.
            let dc_neg = (cf[scan[0] as usize] < 0) as usize;
            let ctx_eob = |e: usize| -> usize {
                if e == 0 {
                    0
                } else if e <= n / 8 {
                    1
                } else if e <= n / 4 {
                    2
                } else {
                    3
                }
            };
            // Terminal (EOB coefficient) rate at scan index e, magnitude k >= 1:
            // eob_base token in the position-only context, br ladder in the
            // position-only br context, sign (DC sign is context coded).
            let term_rate = |e: usize, k: u32| -> f32 {
                let tok = k.min(3);
                let mut c = eob_base[ctx_eob(e)][tok as usize - 1];
                if tok == 3 {
                    let rc = scan[e] as usize;
                    let bc = if e == 0 { 0 } else { positions[rc].br as usize };
                    c += hi_cost(k, bc);
                }
                c + if e == 0 {
                    cdf_cost_with_table(&dc_sign[dcs_ctx], dc_neg, cost_table)
                } else {
                    1.0
                }
            };
            // Interior (non-terminal) rate at scan index i, magnitude k >= 0,
            // contexts from the CURRENT level map.
            let gen_rate = |levels: &[u8], i: usize, k: u32| -> f32 {
                let rc = scan[i] as usize;
                if i == 0 {
                    if k == 0 {
                        return base_tok[0][0];
                    }
                    let tok = k.min(3);
                    let mut b = base_tok[0][tok as usize];
                    if tok == 3 {
                        b += hi_cost(k, dc_brc(levels));
                    }
                    b + cdf_cost_with_table(&dc_sign[dcs_ctx], dc_neg, cost_table)
                } else {
                    let (ctx, bc) = positions[rc].contexts(levels, level_index(rc), stride);
                    interior_rate(ctx, bc, k)
                }
            };
            let lower_cf = |cf: &mut [i32], rc: usize, k: u32| {
                cf[rc] = if cf[rc] < 0 { -(k as i32) } else { k as i32 };
            };

            // (1) the last coefficient.
            let mut accu_rate = eob_pt_cost(eu);
            let mut accu_dist = 0.0f32;
            {
                let rc = scan[eu] as usize;
                let l = cur(cf, rc);
                let d0 = distw(eu, rc, 0);
                let r = term_rate(eu, l);
                let d = distw(eu, rc, l as i32) - d0;
                let (mut bl, mut br, mut bd) = (l, r, d);
                if l >= 2 {
                    let rl = term_rate(eu, l - 1);
                    let dl = distw(eu, rc, l as i32 - 1) - d0;
                    if rate_cost(lambda, rl) + dl < rate_cost(lambda, r) + d {
                        (bl, br, bd) = (l - 1, rl, dl);
                    }
                }
                if bl != l {
                    lower_cf(cf, rc, bl);
                    set_level(levels, rc, bl);
                }
                accu_rate += br;
                accu_dist += bd;
            }
            // (2) EOB walk.
            let mut nz: [usize; 3] = [scan[eu] as usize, 0, 0];
            let mut nz_num = 1usize;
            let mut si: isize = eu as isize - 1;
            while si >= 0 && nz_num <= 2 {
                let i = si as usize;
                let rc = scan[i] as usize;
                let l = cur(cf, rc);
                if l == 0 {
                    accu_rate += gen_rate(levels, i, 0);
                    si -= 1;
                    continue;
                }
                let d0 = distw(i, rc, 0);
                let mut rate = gen_rate(levels, i, l);
                let mut dist = distw(i, rc, l as i32) - d0;
                let mut rd = rate_cost(lambda, accu_rate + rate) + accu_dist + dist;
                let (rate_low, dist_low) = if l == 1 {
                    (gen_rate(levels, i, 0), 0.0)
                } else {
                    (gen_rate(levels, i, l - 1), distw(i, rc, l as i32 - 1) - d0)
                };
                let rd_low = rate_cost(lambda, accu_rate + rate_low) + accu_dist + dist_low;
                // New EOB at i (everything above dropped).
                let ec = eob_pt_cost(i);
                let mut rate_eob = ec + term_rate(i, l);
                let mut dist_eob = dist;
                let mut rd_eob = rate_cost(lambda, rate_eob) + dist_eob;
                let mut low_eob = false;
                if l >= 2 {
                    let re = ec + term_rate(i, l - 1);
                    let rde = rate_cost(lambda, re) + dist_low;
                    if rde < rd_eob {
                        low_eob = true;
                        rd_eob = rde;
                        rate_eob = re;
                        dist_eob = dist_low;
                    }
                }
                let mut lower = false;
                if rd_low < rd {
                    lower = true;
                    rd = rd_low;
                    rate = rate_low;
                    dist = dist_low;
                }
                if rd_eob < rd {
                    for &q in &nz[..nz_num] {
                        cf[q] = 0;
                        set_level(levels, q, 0);
                    }
                    nz_num = 0;
                    accu_rate = rate_eob;
                    accu_dist = dist_eob;
                    lower = low_eob;
                } else {
                    accu_rate += rate;
                    accu_dist += dist;
                }
                if lower {
                    lower_cf(cf, rc, l - 1);
                    set_level(levels, rc, l - 1);
                }
                if cf[rc] != 0 {
                    nz[nz_num] = rc;
                    nz_num += 1;
                }
                si -= 1;
            }
            // (3) all-zero alternative.
            if si < 0 && nz_num <= 2 {
                let rd = rate_cost(lambda, accu_rate) + accu_dist;
                let rd_skip = rate_cost(lambda, tun.trellis_zero_bits);
                if rd_skip < rd {
                    for &rc32 in scan[..m].iter() {
                        cf[rc32 as usize] = 0;
                    }
                    return &scan[..1];
                }
            }
            // (4) interior, level-1 only.
            while si >= 1 {
                let i = si as usize;
                let rc = scan[i] as usize;
                let l = cur(cf, rc);
                si -= 1;
                if l == 0 || (l as f32) < tf[rc].abs() {
                    continue;
                }
                let rate = gen_rate(levels, i, l);
                let rd = rate_cost(lambda, rate) + distw(i, rc, l as i32);
                let rd_low =
                    rate_cost(lambda, gen_rate(levels, i, l - 1)) + distw(i, rc, l as i32 - 1);
                if rd_low < rd {
                    lower_cf(cf, rc, l - 1);
                    set_level(levels, rc, l - 1);
                }
            }
            // (5) DC, if the walk did not reach it.
            if si == 0 {
                let rc = scan[0] as usize;
                let l = cur(cf, rc);
                if l != 0 {
                    let rd = rate_cost(lambda, gen_rate(levels, 0, l)) + distw(0, rc, l as i32);
                    let rd_low =
                        rate_cost(lambda, gen_rate(levels, 0, l - 1)) + distw(0, rc, l as i32 - 1);
                    if rd_low < rd {
                        lower_cf(cf, rc, l - 1);
                        set_level(levels, rc, l - 1);
                    }
                }
            }
            return &scan[..m];
        }

        // Step A: reverse-scan per-coefficient RD-best level (interior), then DC.
        let dz = tun.trellis_dz;
        // Each in-bounds neighbor is later in the diagonal scan, so its level
        // is final when we price this AC. Keep just the scaled rate by rc.
        // Step B rounds the tilt reciprocal before multiplying distortion.
        if cost_i.len() < n {
            cost_i.resize(n, 0.0);
        }
        let ac_rates = &mut cost_i[..n];
        // One bit per coded column (at most 32). Only changes in the first
        // two rows can affect a context that wrapped across a column edge.
        let mut changed_top = 0u32;
        for i in (1..eu).rev() {
            let rc = scan[i] as usize;
            let l = cf[rc].unsigned_abs();
            let idx = level_index(rc);
            assert!(idx < 32 * MAX_STRIDE);
            let pos = positions[rc];
            let (ctx, hi_mag) = pos.base_context(levels, idx, stride);
            let [bt0, bt1, bt2, bt3] = base_tok[ctx];
            if l == 0 {
                ac_rates[rc] = rate_cost(lambda, bt0);
                continue;
            }
            let mut set_ac_level = |k: u32| {
                levels[idx] = level_byte(k);
                if (rc & (h - 1)) < 2 {
                    changed_top |= 1 << (rc >> log2h);
                }
            };
            if dz > 0.0 && l == 1 && tf[rc].abs() < dz {
                cf[rc] = 0;
                set_ac_level(0);
                ac_rates[rc] = rate_cost(lambda, bt0);
                continue;
            }
            if l == 1 {
                // Only zero can compete. Keep the loop's distortion cutoff
                // and its strict comparison so equal costs retain level one.
                let dist = distortion_at(i, rc);
                let r1 = rate_cost(lambda, bt1 + 1.0);
                let r0 = rate_cost(lambda, bt0);
                let c1 = dist(1) + r1;
                let d0 = dist(0);
                let drop = (d0 < c1) & (d0 + r0 < c1);
                ac_rates[rc] = if drop { r0 } else { r1 };
                if drop {
                    cf[rc] = 0;
                    set_ac_level(0);
                }
                continue;
            }
            // The search only lowers l. All levels above two share one
            // base-range cost row, and smaller levels never need it.
            let br_row = (l >= 3).then(|| &br_cum[pos.br_context(hi_mag)]);
            let rate_k = |k: u32| -> f32 {
                match k {
                    0 => bt0,
                    1 => bt1 + 1.0,
                    2 => bt2 + 1.0,
                    _ => (bt3 + hi_tok_cost(k, br_row.unwrap())) + 1.0,
                }
            };
            let dist = distortion_at(i, rc);
            let mut best_k = l;
            let mut best_r = rate_cost(lambda, rate_k(l));
            let mut best_c = dist(l) + best_r;

            for k in (0..l).rev() {
                let dk = dist(k);
                // dist grows monotonically as k falls below l (l <= |tf|), and the
                // rate is non-negative, so once dist alone reaches best_c no smaller
                // level can win. Exact, just stops the scan early.
                if dk >= best_c {
                    break;
                }
                let r = rate_cost(lambda, rate_k(k));
                let c = dk + r;
                if c < best_c {
                    best_r = r;
                    best_c = c;
                    best_k = k;
                }
            }
            ac_rates[rc] = best_r;
            if best_k != l {
                cf[rc] = if cf[rc] < 0 {
                    -(best_k as i32)
                } else {
                    best_k as i32
                };
                set_ac_level(best_k);
            }
        }
        {
            let rc = scan[0] as usize;
            let l = cf[rc].unsigned_abs();
            if l != 0 {
                let bc = dc_brc(levels);
                let sgn = (cf[rc] < 0) as usize;
                let sign_bits = cdf_cost_with_table(&dc_sign[dcs_ctx], sgn, cost_table);
                let dc_rate = |k: u32| -> f32 {
                    if k == 0 {
                        return base_tok[0][0];
                    }
                    let tok = k.min(3);
                    let mut b = base_tok[0][tok as usize];
                    if tok == 3 {
                        b += hi_cost(k, bc);
                    }
                    b + sign_bits
                };
                let dist = distortion_at(0, rc);
                let mut best_k = l;
                let mut best_c = dist(l) + rate_cost(lambda, dc_rate(l));
                for k in (0..l).rev() {
                    let dk = dist(k);
                    if dk >= best_c {
                        break;
                    }
                    let c = dk + rate_cost(lambda, dc_rate(k));
                    if c < best_c {
                        best_c = c;
                        best_k = k;
                    }
                }
                if best_k != l {
                    cf[rc] = if cf[rc] < 0 {
                        -(best_k as i32)
                    } else {
                        best_k as i32
                    };
                    set_level(levels, rc, best_k);
                }
            }
        }

        // Step B: EOB-position selection with accurate eob_pt / eob_base costs.
        let eob_coeff_cost = |e: usize, m: u32| -> f32 {
            let ctx_e = 1 + (e > n / 8) as usize + (e > n / 4) as usize;
            let tok = m.min(3);
            let mut c = eob_base[ctx_e][tok as usize - 1];
            if tok == 3 {
                let rc = scan[e] as usize;
                let bc = positions[rc].br as usize;
                c += hi_cost(m, bc);
            }
            c + 1.0 // sign
        };

        // Step B uses the rounded reciprocal, unlike the level trials.
        // Both distortion terms share the same target, weight and tilt.
        let distortions = |rc: usize, reciprocal: f32| {
            let t = tf[rc].abs();
            let error = t - cf[rc].unsigned_abs() as f32;
            let q2 = if rc == 0 { dq2_dc } else { dq2_ac };
            let weight = weights[rc];
            let scale = if t < tilt_cap { reciprocal } else { 1.0 };
            let current = q2 * (error * error) * weight * scale;
            let zero = q2 * (t * t) * weight * scale;
            (current, zero)
        };
        let dist_cur = &mut dist_cur[..m];
        let suf0 = &mut suf0[..=m];
        let dc_rc = scan[0] as usize;
        let dc_m = cf[dc_rc].unsigned_abs();

        let mut best_e: i32 = -1;
        let mut best_m: u32 = 0; // chosen level at the EOB coefficient
        let mut best_cost = f32::INFINITY;

        // eob_coeff cost + distortion for magnitude m at position e (m >= 1).
        let eob_cand = |e: usize, m: u32| -> f32 {
            rate_cost(lambda, eob_coeff_cost(e, m)) + distw(e, scan[e] as usize, m as i32)
        };

        // Every possible earlier ending, including DC and skip, pays at
        // least the accumulated zero suffix with nonnegative costs.
        let bounded = band_t >= 0.0 && lambda >= 0.0 && tun.trellis_zero_bits >= 0.0;
        if reprice_on {
            // Repricing needs random access to each individual distortion.
            suf0[m] = 0.0;
            let mut suffix = 0.0f32;
            for e in (0..m).rev() {
                let (current, zero) = distortions(scan[e] as usize, tilts[e].1);
                dist_cur[e] = current;
                suffix += zero;
                suf0[e] = suffix;
            }
            // Every EOB candidate priced in its own contexts. Invariant at
            // candidate e: `levels` holds positions <= e at their Step-A
            // levels and > e at zero; `cost_i[i]` (i < e) is position i's
            // rate+dist under that map and `prefix` is their sum (DC
            // included). Stepping e -> e-1 zeroes one position, whose level
            // feeds the base/br context of at most five EARLIER positions
            // ((x-1,y), (x,y-1), (x-1,y-1), (x-2,y), (x,y-2)): only those
            // are re-priced. Terminals themselves are priced off `eob_base`
            // with a position-only br context, so they need no map lookup.
            let hw = w * h;
            if iscan.len() < hw {
                iscan.resize(hw, u32::MAX);
            }
            for (i, &rc32) in scan[..m].iter().enumerate() {
                iscan[rc32 as usize] = i as u32;
            }

            // Dynamic repricing overwrites the rate cache with full costs
            // in scan order as each candidate changes the level map.
            let price = |levels: &[u8], i: usize| -> f32 {
                let rc = scan[i] as usize;
                let k = cf[rc].unsigned_abs();
                if i == 0 {
                    let b = if k == 0 {
                        base_tok[0][0]
                    } else {
                        let bc = dc_brc(levels);
                        let tok = k.min(3);
                        let mut b = base_tok[0][tok as usize];
                        if tok == 3 {
                            b += hi_cost(k, bc);
                        }
                        b + cdf_cost_with_table(
                            &dc_sign[dcs_ctx],
                            (cf[rc] < 0) as usize,
                            cost_table,
                        )
                    };
                    rate_cost(lambda, b) + dist_cur[0]
                } else {
                    let (ctx, bc) = positions[rc].contexts(levels, level_index(rc), stride);
                    rate_cost(lambda, interior_rate(ctx, bc, k)) + dist_cur[i]
                }
            };
            // Earlier positions whose context stencil contains `rc`.
            let deps_of = |rc: usize| -> ([usize; 5], usize) {
                let (x, y) = (rc >> log2h, rc & (h - 1));
                let mut d = [0usize; 5];
                let mut nd = 0;
                if x >= 1 {
                    d[nd] = ((x - 1) << log2h) | y;
                    nd += 1;
                }
                if y >= 1 {
                    d[nd] = (x << log2h) | (y - 1);
                    nd += 1;
                }
                if x >= 1 && y >= 1 {
                    d[nd] = ((x - 1) << log2h) | (y - 1);
                    nd += 1;
                }
                if x >= 2 {
                    d[nd] = ((x - 2) << log2h) | y;
                    nd += 1;
                }
                if y >= 2 {
                    d[nd] = (x << log2h) | (y - 2);
                    nd += 1;
                }
                (d, nd)
            };
            // Sum of cost changes over the dependants of `rc` that lie in the
            // prefix of candidate `e` (scan index < e); `commit` stores them.
            let reprice =
                |levels: &[u8], cost_i: &mut [f32], rc: usize, e: usize, commit: bool| -> f32 {
                    let (d, nd) = deps_of(rc);
                    let mut delta = 0.0f32;
                    for &q in &d[..nd] {
                        let iq = iscan[q];
                        if (iq as usize) < e {
                            let iq = iq as usize;
                            let c = price(levels, iq);
                            delta += c - cost_i[iq];
                            if commit {
                                cost_i[iq] = c;
                            }
                        }
                    }
                    delta
                };
            let mut prefix = 0.0f32;
            for (i, ci) in cost_i[..eu].iter_mut().enumerate() {
                let c = price(levels, i);
                *ci = c;
                prefix += c;
            }
            for e in (1..=eu).rev() {
                let rc = scan[e] as usize;
                let mcur = cf[rc].unsigned_abs();
                let base = prefix + rate_cost(lambda, eob_pt_cost(e)) + suf0[e + 1];
                if mcur != 0 {
                    let c = base + eob_cand(e, mcur);
                    if c < best_cost {
                        best_cost = c;
                        best_e = e as i32;
                        best_m = mcur;
                    }
                    if mcur >= 2 {
                        // Terminal at level-1 (libaom): its neighbours' contexts move too.
                        set_level(levels, rc, mcur - 1);
                        let d = reprice(levels, cost_i, rc, e, false);
                        set_level(levels, rc, mcur);
                        let c_low = base + d + eob_cand(e, mcur - 1);
                        if c_low < best_cost {
                            best_cost = c_low;
                            best_e = e as i32;
                            best_m = mcur - 1;
                        }
                    }
                } else if zero_term && orig[e] >= 1 {
                    let kmax = (orig[e] as u32).min(2);
                    for k in (1..=kmax).rev() {
                        set_level(levels, rc, k);
                        let d = reprice(levels, cost_i, rc, e, false);
                        set_level(levels, rc, 0);
                        let c = base + d + eob_cand(e, k);
                        if c < best_cost {
                            best_cost = c;
                            best_e = e as i32;
                            best_m = k;
                        }
                    }
                }
                if e > 1 {
                    if mcur != 0 {
                        set_level(levels, rc, 0);
                        prefix += reprice(levels, cost_i, rc, e, true);
                    }
                    prefix -= cost_i[e - 1];
                }
            }
            for &rc32 in &scan[..m] {
                iscan[rc32 as usize] = u32::MAX;
            }
        } else {
            // DC contribution (rate + distortion), constant across EOB choices ≥ 1.
            (dist_cur[0], suf0[0]) = distortions(dc_rc, tilts[0].1);
            let dc_cost = if dc_m == 0 {
                rate_cost(lambda, base_tok[0][0])
            } else {
                let bc = dc_brc(levels);
                let tok = dc_m.min(3);
                let mut b = base_tok[0][tok as usize];
                if tok == 3 {
                    b += hi_cost(dc_m, bc);
                }
                b += cdf_cost_with_table(&dc_sign[dcs_ctx], (cf[dc_rc] < 0) as usize, cost_table);
                rate_cost(lambda, b)
            } + dist_cur[0];

            // On the unpadded map, +1 and +2 can wrap from column x-1
            // into x, and +stride+1 can wrap from x-2 into x. Refresh
            // those bottom rows against the final levels before summing.
            if stride == h {
                let mut dirty = (changed_top >> 1) | (changed_top >> 2);
                while dirty != 0 {
                    let x = dirty.trailing_zeros() as usize;
                    dirty &= dirty - 1;
                    let end = (x + 1) * h;
                    for rc in [end - 2, end - 1] {
                        let (ctx, bc) = positions[rc].contexts(levels, rc, h);
                        ac_rates[rc] =
                            rate_cost(lambda, interior_rate(ctx, bc, cf[rc].unsigned_abs()));
                    }
                }
            }
            // Form the prefix as we calculate distortion, retaining only
            // the zero-level errors for the reverse EOB walk. This keeps
            // both sums in their original order without a separate pass.
            let mut prefix = 0.0f32;
            for e in 1..eu {
                let rc = scan[e] as usize;
                #[cfg(test)]
                {
                    let (ctx, bc) = positions[rc].contexts(levels, level_index(rc), stride);
                    let rate = interior_rate(ctx, bc, cf[rc].unsigned_abs());
                    assert_eq!(ac_rates[rc].to_bits(), rate_cost(lambda, rate).to_bits());
                }
                let (current, zero) = distortions(rc, tilts[e].1);
                dist_cur[e] = prefix;
                suf0[e] = zero;
                prefix += ac_rates[rc] + current;
            }
            if eu > 0 {
                dist_cur[eu] = prefix;
                suf0[eu] = distortions(scan[eu] as usize, tilts[eu].1).1;
            }

            // Visit late terminals first. Once the suffix alone rules out
            // the rest, even DC and skip need no further accumulation.
            let mut acc = 0.0f32;
            for e in (1..m).rev() {
                if bounded && acc > best_cost {
                    break;
                }
                let suffix = acc;
                acc += suf0[e];
                let rc = scan[e] as usize;
                let level = cf[rc].unsigned_abs();
                if level == 0 {
                    continue;
                }
                let partial = dc_cost + dist_cur[e];
                if bounded && partial + suffix > best_cost {
                    continue;
                }
                let base = partial + rate_cost(lambda, eob_pt_cost(e)) + suffix;
                let dist = distortion_at(e, rc);
                let terminal = |k| rate_cost(lambda, eob_coeff_cost(e, k)) + dist(k);
                let mut m_best = level;
                let mut c = base + terminal(level);
                if level >= 2 {
                    let c_low = base + terminal(level - 1);
                    if c_low < c {
                        c = c_low;
                        m_best = level - 1;
                    }
                }
                // The original ascending walk keeps the earliest equal-cost
                // AC position and the higher magnitude at the same position.
                if c < best_cost || (best_e >= 0 && c == best_cost) {
                    best_cost = c;
                    best_e = e as i32;
                    best_m = m_best;
                }
            }
            suf0[1] = acc;
            suf0[0] += acc;
        }
        // EOB at DC (only DC nonzero) and the all-zero (txb_skip) alternative.
        if dc_m != 0 && !(bounded && suf0[1] > best_cost) {
            // eob == 0 codes the DC token off `eob_base[0]` and its ladder off
            // `br_tok[0]` (see `encode_dc_tail` and the rate twin); the AC
            // levels still sitting in `levels` are exactly the ones this
            // candidate zeroes, so an AC-derived br context is wrong here.
            let (ctx_e, bc0) = if crate::tuning::get().trellis_dc_ctx0 {
                (0usize, 0usize)
            } else {
                (1usize, dc_brc(levels))
            };
            let dc_only_rate = |k: u32| -> f32 {
                let tok = k.min(3);
                let mut c0 = cdf_cost_with_table(eob_bin_cdf, 0, cost_table)
                    + eob_base[ctx_e][tok as usize - 1];
                if tok == 3 {
                    c0 += hi_cost(k, bc0);
                }
                c0 + cdf_cost_with_table(&dc_sign[dcs_ctx], (cf[dc_rc] < 0) as usize, cost_table)
            };
            let total0 = rate_cost(lambda, dc_only_rate(dc_m)) + dist_cur[0] + suf0[1];
            if total0 < best_cost {
                best_cost = total0;
                best_e = 0;
                best_m = dc_m;
            }
            // The DC level above was chosen by Step A under the ASSUMPTION
            // that the AC coefficients stay; as the sole coefficient it may
            // want a different (lower) level. Independent scan k = dc_m-1..1
            // priced in the DC-only terminal's own contexts.
            if crate::tuning::get().trellis_dc_only_scan {
                for k in (1..dc_m).rev() {
                    let dk = distw(0, dc_rc, k as i32) + suf0[1];
                    if dk >= best_cost {
                        break;
                    }
                    let c = dk + rate_cost(lambda, dc_only_rate(k));
                    if c < best_cost {
                        best_cost = c;
                        best_e = 0;
                        best_m = k;
                    }
                }
            }
        }
        let skip_cost = suf0[0] + rate_cost(lambda, crate::tuning::get().trellis_zero_bits);
        if best_e < 0 || skip_cost < best_cost {
            for &rc32 in scan[..m].iter() {
                cf[rc32 as usize] = 0;
            }
            &scan[..1]
        } else {
            let e = best_e as usize;
            let rc = scan[e] as usize;
            if best_m != cf[rc].unsigned_abs() {
                // A Step-A-zeroed terminal has lost its sign; the transform
                // target carries it.
                let neg = if cf[rc] != 0 {
                    cf[rc] < 0
                } else {
                    tf[rc] < 0.0
                };
                cf[rc] = if neg { -(best_m as i32) } else { best_m as i32 };
            }
            for &rc in scan[(e + 1)..m].iter() {
                cf[rc as usize] = 0;
            }
            &scan[..=e]
        }
    })
}

/// As in [`trellis_optimize_ctx`], the returned prefix covers every
/// nonzero coefficient, or the full scan when optimization is disabled.
pub(crate) fn trellis_optimize<'s>(
    cf: &mut [i32],
    tf: &[f32],
    dc_q: f32,
    ac_q: f32,
    scan: &'s [u32],
    lambda0: f32,
) -> &'s [u32] {
    if lambda0 <= 0.0 {
        return scan; // trellis disabled
    }
    let lambda = scaled_trellis_lambda(dc_q, ac_q, lambda0);
    let (dc_q2, ac_q2) = (dc_q * dc_q, ac_q * ac_q);

    let Some(eob_idx) = crate::coeffs::last_nonzero(cf, scan) else {
        return &scan[..scan.len().min(1)]; // already all-zero
    };

    // Everything past the last nonzero is already zero, and a zero coefficient
    // has dist_cur == dist_zero, so the tail past eob_idx adds the SAME
    // constant to every EOB candidate and to the skip cost — it cannot move
    // the argmin. Truncate every scan to m = eob_idx + 1 (a mid-q TX32 has
    // n = 1024 but eob ~ tens; decisions are byte-identical to the full scan).
    let m = eob_idx + 1;

    thread_local! {
        static SCRATCH: std::cell::RefCell<(Vec<f32>, Vec<f32>)> =
            const { std::cell::RefCell::new((Vec::new(), Vec::new())) };
    }
    SCRATCH.with_borrow_mut(|(dist_zero, dist_cur)| {
        // The distortion kernel overwrites the active prefix on every call.
        if dist_cur.len() < m {
            dist_cur.resize(m, 0.0);
            dist_zero.resize(m, 0.0);
        }
        // Step A also produces the distortion of the chosen and zero levels.
        // Keep the original scan length even if rounding drops the last level.
        trellis_round_down_scan(
            cf,
            tf,
            &scan[..m],
            dc_q2,
            ac_q2,
            lambda,
            (dist_cur, &mut dist_zero[..m]),
        );
        // All coded scans fit in 32×32. Build on the target to preserve
        // f_fmlaf rounding both with and without fused multiply-add.
        let eob_sig = |e: usize| -> f32 {
            let bin = (usize::BITS - e.leading_zeros()) as usize;
            let extra = bin.saturating_sub(2);
            f_fmlaf(bin as f32, 0.9, extra as f32 + 2.0) // eob_pt + extra bits + eob_base token
        };

        static EOB_COSTS: std::sync::OnceLock<[f32; 1024]> = std::sync::OnceLock::new();
        let eob_costs = &EOB_COSTS.get_or_init(|| std::array::from_fn(eob_sig))[..m];
        // Keep the original prefix order. Reuse each distortion slot for
        // the cost up to this position, excluding its terminal rate.
        let mut pre = 0.0f32;
        for (&rc, cur) in scan[..m].iter().zip(&mut dist_cur[..m]) {
            let level = cf[rc as usize].unsigned_abs();
            let base = pre + *cur;
            *cur = if level == 0 { f32::INFINITY } else { base };
            pre = base + rate_cost(lambda, coef_rate_bits(level));
        }
        // Earlier candidates and skip cannot beat the suffix alone. The
        // reverse walk prefers the earliest finite terminal on equal cost.
        let skip_rate = rate_cost(lambda, crate::tuning::get().trellis_zero_bits);
        let bounded = lambda >= 0.0 && skip_rate >= 0.0;
        let mut best_e: i32 = -1;
        let mut best_cost = f32::INFINITY;
        let mut suffix = 0.0f32;
        for e in (0..m).rev() {
            let cost = dist_cur[e] + rate_cost(lambda, eob_costs[e]) + suffix;
            if cost < best_cost || (best_e >= 0 && cost == best_cost) {
                best_cost = cost;
                best_e = e as i32;
            }
            suffix += dist_zero[e];
            if bounded && suffix > best_cost {
                break;
            }
        }
        let skip_cost = suffix + skip_rate;
        if best_e < 0 || skip_cost < best_cost {
            for &rc32 in scan[..m].iter() {
                cf[rc32 as usize] = 0;
            }
            &scan[..1]
        } else {
            for &x32 in scan[(best_e as usize + 1)..m].iter() {
                cf[x32 as usize] = 0;
            }
            &scan[..=best_e as usize]
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::coder::Cdfs;
    use crate::tables::SCAN_16X16;

    #[test]
    fn tilt_factors_match_both_rounding_paths_after_band_changes() {
        let mut row = TiltRow::default();
        for n in [16, 32, 64, 128, 256, 512, 1024] {
            for band in [1.9f32, 1.9, 1.9f32.next_up(), 0.0, 3.3, 1.9] {
                let factors = row.get(n, band);
                assert_eq!(factors.len(), n);
                for (i, &(denom, reciprocal)) in factors.iter().enumerate() {
                    let expected = 1.0 + band * (i as f32 * (1.0 / n as f32));
                    assert_eq!(denom.to_bits(), expected.to_bits());
                    assert_eq!(reciprocal.to_bits(), (1.0 / expected).to_bits());
                }
            }
        }
    }

    #[test]
    fn trellis_weights_match_inverse_matrices() {
        use crate::quant::{QM_FLAT_LEVEL, qm_weight, trellis_qm_weights};
        for level in 0..=QM_FLAT_LEVEL {
            for chroma in [false, true] {
                for (w, h) in [(4, 4), (8, 16), (16, 8), (32, 32)] {
                    let weights = trellis_qm_weights(level, chroma, w, h);
                    assert_eq!(weights.len(), w * h);
                    for (rc, &weight) in weights.iter().enumerate() {
                        let linear = qm_weight(level, chroma, rc, w, h) as f32 / 32.0;
                        let expected = if level >= 5 { linear * linear } else { linear };
                        assert_eq!(weight.to_bits(), expected.to_bits());
                    }
                }
            }
        }
    }

    #[test]
    fn trellis_uses_neighbor_prices_starting_at_level_three() {
        use crate::tables::SCAN_4X4;
        let cdfs = Cdfs::new(0);
        let mut tables = crate::rate::CoefCostTables::build(&cdfs);
        // At rc=1 the terminal at rc=2 is the only nonzero neighbor.
        // Its magnitude selects row 8 (2) or 9 (4). Make just the first
        // base-range symbol in row 9 expensive enough to drop 3 to 2.
        tables.bt[0][0].fill([0.0; 4]);
        tables.br[0][0].fill([0.0; 13]);
        tables.br[0][0][9][0] = 32.0;
        for (level, neighbor, expected) in [(2, 4, 2), (3, 2, 3), (-3, 4, -2), (4, 4, 4)] {
            let mut cf = [0; 16];
            cf[1] = level;
            cf[2] = neighbor;
            let tf = cf.map(|v| v as f32);
            let prefix = trellis_optimize_ctx(
                &mut cf,
                &tf,
                200.0,
                200.0,
                &SCAN_4X4,
                TRELLIS_LAMBDA0,
                4,
                4,
                &cdfs,
                &tables,
                0,
                0,
                &cdfs.eob_bin_16_l,
                0,
                15,
                60,
            );
            assert_eq!(prefix, &SCAN_4X4[..4]);
            assert_eq!(cf[1], expected);
        }
    }

    #[test]
    fn trellis_refreshes_rates_at_wrapped_column_edges() {
        use crate::tables::SCAN_4X4;
        let cdfs = Cdfs::new(0);
        let tables = crate::rate::CoefCostTables::build(&cdfs);
        // The level at changed falls from 1 to 0 after the edge coefficient
        // was priced. Using the old neighbor would flip the EOB decision.
        for (edge, changed, last, target, keep) in [
            (2, 4, 5, 0.59, false),
            (2, 4, 5, 0.61, true),
            (3, 4, 7, 0.627, true),
            (3, 5, 7, 0.627, true),
            (3, 8, 7, 0.627, true),
        ] {
            let mut cf = [0; 16];
            let mut tf = [0.0; 16];
            for rc in [0, edge, changed, last] {
                cf[rc] = 1;
                tf[rc] = 1.4;
            }
            if edge == 2 {
                tf[edge] = 1.2;
            }
            tf[changed] = 0.51;
            tf[last] = target;
            let mut expected = cf;
            expected[changed] = 0;
            expected[last] = i32::from(keep);
            trellis_optimize_ctx(
                &mut cf,
                &tf,
                200.0,
                200.0,
                &SCAN_4X4,
                TRELLIS_LAMBDA0,
                4,
                4,
                &cdfs,
                &tables,
                0,
                0,
                &cdfs.eob_bin_16_l,
                0,
                15,
                60,
            );
            assert_eq!(
                cf, expected,
                "edge={edge} changed={changed} target={target}"
            );
        }
    }

    #[test]
    fn requested_lambda_scales_trellis_rd_cost() {
        let base = scaled_trellis_lambda(200.0, 220.0, TRELLIS_LAMBDA0);
        let reduced = scaled_trellis_lambda(200.0, 220.0, TRELLIS_LAMBDA0 * 0.25);
        assert_eq!(base, trellis_lambda_aom(200.0, 220.0));
        assert!((reduced - base * 0.25).abs() <= f32::EPSILON * base);
    }

    fn random_block(rng: &mut impl FnMut() -> u64) -> ([f32; 256], [i32; 256]) {
        let (mut tf, mut cf) = ([0.0f32; 256], [0i32; 256]);
        for _ in 0..1 + (rng() % 40) as usize {
            let rc = (rng() % 256) as usize;
            let mag = (rng() % 6) as f32 + rng() as f32 / u64::MAX as f32;
            let sign = if rng() & 1 == 0 { 1.0 } else { -1.0 };
            tf[rc] = sign * mag;
            cf[rc] = (sign * mag.round()) as i32;
        }
        (tf, cf)
    }

    #[test]
    fn reverse_eob_search_matches_all_forward_endings() {
        let scan = &crate::tables::SCAN_4X4;

        // Enumerate endings in increasing order and independently sum each
        // discarded tail. The zero-step case ties every ending with skip.
        for (dc, ac) in [(0.0, 0.0), (20.0, 25.0), (200.0, 220.0)] {
            let lambda = scaled_trellis_lambda(dc, ac, TRELLIS_LAMBDA0);
            for seed in 0..256 {
                let tf = std::array::from_fn::<_, 16, _>(|i| {
                    let v = (i * 37 + seed * (i + 13)) % 101;
                    (v as f32 - 50.0) / (4 + seed % 70) as f32
                });
                let mut cf = tf.map(|v| v.round() as i32);
                let mut expected = cf;
                let mut cur = [0.0; 16];
                let mut zero = [0.0; 16];
                let m = scan
                    .iter()
                    .rposition(|&i| cf[i as usize] != 0)
                    .map_or(1, |e| e + 1);
                trellis_round_down_scan(
                    &mut expected,
                    &tf,
                    &scan[..m],
                    dc * dc,
                    ac * ac,
                    lambda,
                    (&mut cur, &mut zero),
                );
                let tail = |i| zero[i..m].iter().rev().fold(0.0, |s, &v| s + v);
                let mut prefix = 0.0;
                let mut best = f32::INFINITY;
                let mut len = 0;
                for e in 0..m {
                    let level = expected[scan[e] as usize].unsigned_abs();
                    let bin = (usize::BITS - e.leading_zeros()) as usize;
                    let bits = f_fmlaf(bin as f32, 0.9, bin.saturating_sub(2) as f32 + 2.0);
                    prefix += cur[e];
                    let cost = prefix + rate_cost(lambda, bits) + tail(e + 1);
                    if level != 0 && cost < best {
                        best = cost;
                        len = e + 1;
                    }
                    prefix += rate_cost(lambda, coef_rate_bits(level));
                }
                if tail(0) + rate_cost(lambda, crate::tuning::get().trellis_zero_bits) < best {
                    len = 0;
                }
                for &rc in &scan[len..] {
                    expected[rc as usize] = 0;
                }
                let got = trellis_optimize(&mut cf, &tf, dc, ac, scan, TRELLIS_LAMBDA0);
                assert_eq!(got, &scan[..len.max(1)]);
                assert_eq!(cf, expected, "seed={seed}, dc={dc}");
            }
        }
    }

    // Trellis only zeroes past the EOB and lowers magnitudes toward |tf|; it never
    // raises a level, flips a sign, or exceeds the original magnitude.
    #[test]
    fn trellis_output_is_valid() {
        let cdfs = Cdfs::new(0);
        let tables = crate::rate::CoefCostTables::build(&cdfs);
        let mut state = 0x2545F4914F6CDD1Du64;
        let mut rng = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for _ in 0..1000 {
            let (tf, cf) = random_block(&mut rng);
            let mut opt = cf;
            let prefix = trellis_optimize_ctx(
                &mut opt,
                &tf,
                200.0,
                220.0,
                &SCAN_16X16,
                0.05,
                16,
                16,
                &cdfs,
                &tables,
                2,
                0,
                &cdfs.eob_bin_256_l,
                0,
                15,
                60,
            );
            let mut flat = cf;
            let flat_prefix = trellis_optimize(&mut flat, &tf, 200.0, 220.0, &SCAN_16X16, 0.05);
            for (coeffs, used) in [(&opt, prefix), (&flat, flat_prefix)] {
                assert_eq!(used.first(), Some(&0));
                assert_eq!(used, &SCAN_16X16[..used.len()]);
                for &r in &SCAN_16X16[used.len()..] {
                    assert_eq!(coeffs[r as usize], 0);
                }
            }
            for rc in 0..256 {
                assert!(opt[rc].unsigned_abs() <= cf[rc].unsigned_abs());
                if opt[rc] != 0 {
                    assert_eq!(opt[rc].signum(), cf[rc].signum());
                }
            }
        }
    }
}
