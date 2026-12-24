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

//! Entropy-accurate block rate for R-D decisions.

use crate::coder::Cdfs;
use crate::coeffs::coef_positions;
#[cfg(test)]
use crate::cost::cdf_cost;
use crate::cost::{
    br_cum_row_with_table, cdf_cost_with_table, cost_q_table, golomb_cost, hi_tok_cost,
};
use crate::tables::{COEFF_BASE_RANGE, NUM_BASE_LEVELS, level_byte};

/// Per-symbol costs of the coefficient token CDFs of one immutable decision
/// snapshot, flattened so the rate walk indexes `[cls][plane][ctx][tok]`
/// directly instead of hashing the CDF contents per coefficient (the walk is
/// ~17% of a 4:4:4 Slow encode; the keyed cache it replaces was a good third
/// of that). Values are exactly `cdf_cost_with_table` /
/// `br_cum_row_with_table` of the same CDFs, so decisions are byte-identical.
/// Rebuilt whenever the tile switches its decision snapshot.
pub(crate) struct CoefCostTables {
    /// `base_tok` costs: `[cls][plane][ctx][tok]` (ctx 0..42).
    pub(crate) bt: Box<[[[[f32; 4]; 42]; 2]; 5]>,
    /// Terminal coefficient token costs, indexed by class, plane, position context and token.
    pub(crate) eob_base: [[[[f32; 3]; 4]; 2]; 5],
    /// High bit of the EOB offset, indexed by class, plane, bin and bit.
    pub(crate) eob_hi: [[[[f32; 2]; 11]; 2]; 5],
    /// Cumulative base-range ladder costs: `[cls][plane][br ctx][total_br]`.
    pub(crate) br: Box<[[[[f32; 13]; 21]; 2]; 4]>,
}

impl CoefCostTables {
    pub(crate) fn build(cdfs: &Cdfs) -> Self {
        let table = cost_q_table();
        let mut bt = Box::new([[[[0f32; 4]; 42]; 2]; 5]);
        let mut br = Box::new([[[[0f32; 13]; 21]; 2]; 4]);
        let mut eob_base = [[[[0.0; 3]; 4]; 2]; 5];
        let mut eob_hi = [[[[0.0; 2]; 11]; 2]; 5];
        for cls in 0..5 {
            for pl in 0..2 {
                for (ctx, cdf) in cdfs.base_tok[cls][pl].iter().enumerate().take(42) {
                    for (tok, slot) in bt[cls][pl][ctx].iter_mut().enumerate() {
                        *slot = cdf_cost_with_table(cdf, tok, table);
                    }
                }
                for (row, cdf) in eob_base[cls][pl].iter_mut().zip(&cdfs.eob_base[cls][pl]) {
                    *row = std::array::from_fn(|tok| cdf_cost_with_table(cdf, tok, table));
                }
                for (row, cdf) in eob_hi[cls][pl].iter_mut().zip(&cdfs.eob_hi[cls][pl]) {
                    *row = std::array::from_fn(|bit| cdf_cost_with_table(cdf, bit, table));
                }
                if cls == 4 {
                    continue; // TX_64X64 shares the class-3 br CDFs
                }
                for (bc, cdf) in cdfs.br_tok[cls][pl].iter().enumerate().take(21) {
                    br[cls][pl][bc] = br_cum_row_with_table(cdf, table);
                }
            }
        }
        CoefCostTables {
            bt,
            br,
            eob_base,
            eob_hi,
        }
    }
}

/// Everything the real coefficient coder consults for one transform
/// block, gathered so [`real_block_bits`] can mirror it symbol for symbol.
pub(crate) struct RateCtx<'a> {
    pub(crate) cdfs: &'a Cdfs,
    /// Token costs of `cdfs` (see [`CoefCostTables`]).
    pub(crate) tables: &'a CoefCostTables,
    /// Coefficient class: 0 = TX_4X4, 1 = TX_8X8, 2 = TX_16X16, 3 = TX_32X32,
    /// 4 = TX_64X64 (coded as its top-left 32x32; br shares class 3).
    pub(crate) cls: usize,
    /// 0 = luma, 1 = chroma.
    pub(crate) plane: usize,
    /// Transform dimensions. Coefficients are stored column-major by the AV1
    /// transform helpers (`cf[x * h + y]`), so `h` is the levels stride.
    pub(crate) w: usize,
    pub(crate) h: usize,
    /// `eob_bin_*` CDF for this size/plane (the coder picks it by size).
    pub(crate) eob_bin: &'a [u16],
    /// `txb_skip` context (neighbor coded-ness) for the all-zero flag.
    pub(crate) skip_ctx: usize,
    /// `dc_sign` context for the DC sign symbol.
    pub(crate) dcs_ctx: usize,
    /// Luma only: the per-intra-mode txtp CDF and the chosen type. Chroma codes
    /// no transform-type symbol, so it passes `None`.
    pub(crate) txtp: Option<(&'a [u16], usize)>,
    /// Adaptive all-zero pricing (`LossyTile::skip_bits`): `(cost of all_zero=1,
    /// cost of all_zero=0)` in bits, replacing the frozen-snapshot `txb_skip` CDF.
    pub(crate) skip_bits: Option<(f32, f32)>,
}

// The native-stride rate walk reads up to two columns past the
// coefficient at rc. A maximum of 32×32 coefficients is coded.
const LEVELS_LEN: usize = 32 * (32 + 2);

#[inline]
fn with_levels<R>(w: usize, h: usize, f: impl FnOnce(&mut [u8; LEVELS_LEN]) -> R) -> R {
    thread_local! {
        static LEVELS: std::cell::RefCell<[u8; LEVELS_LEN]> =
            const { std::cell::RefCell::new([0; LEVELS_LEN]) };
    }
    LEVELS.with_borrow_mut(|buf| {
        buf[..(w + 2) * h].fill(0);
        f(buf)
    })
}

/// Add a bypass bit for every nonzero AC, preserving the result of the
/// original left-to-right f32 sum. If count <= bits we can cross at most
/// one power of two. Below 2^23, each subsequent +1 advances an even number
/// of ULPs, so rounding the crossing once preserves even tie breaking.
#[inline]
fn add_ac_signs(mut bits: f32, count: usize) -> f32 {
    if bits >= count as f32 && bits < (1 << 22) as f32 {
        return bits + count as f32;
    }
    for _ in 0..count {
        bits += 1.0;
    }
    bits
}

/// Rate, in bits, that the coefficient coder will spend on `cf` — the same
/// symbols `encode_tx*_coeffs_adapt` would emit, costed against the live CDFs.
pub(crate) fn real_block_bits(cf: &[i32], scan: &[u32], c: &RateCtx) -> f32 {
    real_block_bits_bounded(cf, scan, c, f32::INFINITY)
}

/// As [`real_block_bits`], but ABORTS (returning `f32::INFINITY`) as soon as
/// the accumulated bits exceed `bound`. Bits only ever accumulate, so an
/// abort is EXACT: the true rate is >= the partial sum > bound, and a caller
/// that only compares `rd_cost(sse, lam, bits)` against a best already below
/// the bound rejects the candidate either way — byte-identical decisions,
/// less CDF walking (the exact-rate twin family is ~17% of encode
/// self-time; trial losers pay most of it).
pub(crate) fn real_block_bits_bounded(cf: &[i32], scan: &[u32], c: &RateCtx, bound: f32) -> f32 {
    let cost_table = cost_q_table();
    let (cls, pl, w, h) = (c.cls, c.plane, c.w, c.h);
    let skip_cdf = &c.cdfs.txb_skip[cls][c.skip_ctx];

    let Some(eob) = scan.iter().rposition(|&rc| cf[rc as usize] != 0) else {
        // All-zero: the block costs exactly one `all_zero = 1` symbol.
        return match c.skip_bits {
            Some((one, _)) => one,
            None => cdf_cost_with_table(skip_cdf, 1, cost_table),
        };
    };

    let br_c = &c.tables.br[cls.min(3)][pl];
    let eob_base = &c.tables.eob_base[cls][pl];
    let eob_hi = &c.tables.eob_hi[cls][pl];
    let dc_sign = &c.cdfs.dc_sign[pl][c.dcs_ctx];

    let mut bits = match c.skip_bits {
        Some((_, zero)) => zero,
        None => cdf_cost_with_table(skip_cdf, 0, cost_table),
    };
    if let Some((txtp_cdf, txtp)) = c.txtp {
        bits += cdf_cost_with_table(txtp_cdf, txtp, cost_table);
    }

    // eob == 0 is the DC-only tail: eob_pt(0), the DC base token off `eob_base`,
    // its base-range ladder, and the DC sign.
    if eob == 0 {
        let m = cf[0].unsigned_abs();
        bits += cdf_cost_with_table(c.eob_bin, 0, cost_table);
        bits += eob_base[0][m.min(3) as usize - 1];
        if m.min(3) == 3 {
            bits += hi_tok_cost(m, &br_c[0]);
        }
        bits += cdf_cost_with_table(dc_sign, (cf[0] < 0) as usize, cost_table);
        return bits;
    }

    // eob_pt: the bin, then the hi bit and the remaining bypass bits that pin
    // the exact position. This is the term the proxy charges a flat 2 bits for.
    let eob_bin = (usize::BITS - eob.leading_zeros()) as usize;
    bits += cdf_cost_with_table(c.eob_bin, eob_bin, cost_table);
    if eob_bin > 1 {
        let nbits = eob_bin - 2;
        bits += eob_hi[eob_bin][(eob >> nbits) & 1];
        bits += nbits as f32; // equiprobable extra bits
    }

    if bits > bound {
        return f32::INFINITY;
    }
    // The trellis may already have trimmed a known-zero suffix. The
    // terminal context thresholds always use the full transform area.
    let n = w * h;
    debug_assert!(scan.len() <= n);
    let stride = h;
    let positions = coef_positions(w, h);
    let bt_c = &c.tables.bt[cls][pl];
    {
        with_levels(w, h, move |levels| {
            // Keep these checks inside the TLS closure. Checking positions[rc]
            // then proves the same index fits cf and all five neighbor offsets
            // fit levels, without extra checks in the inner coefficient loop.
            assert!(stride <= 32 && positions.len() <= 32 * 32);
            let cf = &cf[..positions.len()];
            let mut bits = bits;
            // The eob coefficient uses the eob_base CDF (not base_tok) and a br
            // context that depends only on its own position.
            let ctx_e = 1 + (eob > (n >> 3)) as usize + (eob > (n >> 2)) as usize;
            let rc = scan[eob] as usize;
            let m = cf[rc].unsigned_abs();
            let eob_tok = m.min(3) - 1;
            bits += eob_base[ctx_e][eob_tok as usize];
            if eob_tok == 2 {
                let bc = positions[rc].br as usize;
                bits += hi_tok_cost(m, &br_c[bc]);
            }
            levels[rc] = level_byte(m);

            // Interior coefficients, reverse scan — each token's context comes from
            // the neighbors already written into `levels`.
            let mut ac_nonzero = 1usize; // the nonzero EOB coefficient
            // Group from index 1 so the first token of each full group
            // in reverse order is exactly the original i % 16 == 0 check.
            for group in scan[1..eob].chunks(16).rev() {
                if group.len() == 16 && bits > bound {
                    return f32::INFINITY;
                }
                for &rc in group.iter().rev() {
                    let rc_i = rc as usize;
                    let pos = positions[rc_i];
                    let (ctx, hi_mag) = pos.base_context(levels, rc_i, stride);
                    let m = cf[rc_i].unsigned_abs();
                    let tok = m.min(3);
                    bits += bt_c[ctx][tok as usize];
                    if tok == 3 {
                        let bc = pos.br_context(hi_mag);
                        let total_br =
                            (m as i32 - (NUM_BASE_LEVELS + 1)).min(COEFF_BASE_RANGE) as usize;
                        bits += br_c[bc][total_br];
                        if m >= 15 {
                            bits += golomb_cost(m - 15);
                        }
                    }
                    // The rate walk's stride is h, so rc is already a level offset.
                    levels[rc_i] = level_byte(m);
                    ac_nonzero += usize::from(m != 0);
                }
            }

            // DC token (context 0) and its base-range ladder.
            let dm = cf[0].unsigned_abs();
            let dc_tok = dm.min(3);
            bits += bt_c[0][dc_tok as usize];
            if dc_tok == 3 {
                let mag =
                    (levels[1] as u32 + levels[stride] as u32 + levels[stride + 1] as u32) & 63;
                let bc = if mag > 12 { 6 } else { (mag + 1) >> 1 };
                bits += hi_tok_cost(dm, &br_c[bc as usize]);
            }
            if cf[0] != 0 {
                bits += cdf_cost_with_table(dc_sign, (cf[0] < 0) as usize, cost_table);
            }

            add_ac_signs(bits, ac_nonzero)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tables::{SCAN_4X8, SCAN_8X4, SCAN_8X8};

    #[test]
    fn trimmed_scan_keeps_full_transform_rate_context() {
        let cdfs = Cdfs::new(0);
        let tables = CoefCostTables::build(&cdfs);
        let c = ctx(&cdfs, &tables);
        for last in [0, 1, 7, 8, 9, 15, 16, 17, 31, 32, 63] {
            for dc in [-1, 0, 1] {
                let mut cf = [0; 64];
                cf[SCAN_8X8[last] as usize] = 3;
                cf[0] = dc;
                let prefix = &SCAN_8X8[..=last];
                let full = real_block_bits(&cf, &SCAN_8X8, &c);
                for bound in [full * 0.5, full, f32::INFINITY] {
                    assert_eq!(
                        real_block_bits_bounded(&cf, prefix, &c, bound).to_bits(),
                        real_block_bits_bounded(&cf, &SCAN_8X8, &c, bound).to_bits(),
                        "last={last} dc={dc} bound={bound}",
                    );
                }
            }
        }
    }

    #[test]
    fn bounded_rate_checks_before_each_sixteenth_interior_token() {
        let cdfs = Cdfs::new(0);
        let tables = CoefCostTables::build(&cdfs);
        let c = ctx(&cdfs, &tables);
        for eob in [15usize, 16, 17, 31, 32, 33] {
            let mut cf = [0; 64];
            cf[SCAN_8X8[eob] as usize] = 127;
            let full = real_block_bits(&cf, &SCAN_8X8, &c);
            assert_eq!(real_block_bits_bounded(&cf, &SCAN_8X8, &c, full), full);
            // Allow the EOB position header, but not the large terminal.
            // An EOB at 16 has only 15 interiors, so no check follows it.
            let bin = (usize::BITS - eob.leading_zeros()) as usize;
            let extra = bin - 2;
            let header = cdf_cost(&cdfs.txb_skip[1][0], 0)
                + cdf_cost(c.eob_bin, bin)
                + tables.eob_hi[1][0][bin][(eob >> extra) & 1]
                + extra as f32;
            let limited = real_block_bits_bounded(&cf, &SCAN_8X8, &c, header);
            assert_eq!(limited, if eob <= 16 { full } else { f32::INFINITY });
        }
    }

    #[test]
    fn ac_sign_cost_matches_sequential_rounding() {
        for exp in 0..=23 {
            let boundary = (1u32 << exp) as f32;
            for count in [1, 2, 3, 7, 15, 63, 255, 511, 1023] {
                let start = (boundary - count as f32 * 0.5).max(1.0);
                for offset in -3..=3 {
                    let bits = f32::from_bits(start.to_bits().wrapping_add_signed(offset));
                    let expected = (0..count).fold(bits, |v, _| v + 1.0);
                    assert_eq!(add_ac_signs(bits, count).to_bits(), expected.to_bits());
                }
            }
        }
    }

    #[test]
    fn cached_terminal_costs_match_the_symbol_walk() {
        for q in 0..4 {
            let cdfs = Cdfs::new(q);
            let tables = CoefCostTables::build(&cdfs);
            for cls in 0..5 {
                for pl in 0..2 {
                    for (ctx, cdf) in cdfs.eob_base[cls][pl].iter().enumerate() {
                        for sym in 0..3 {
                            assert_eq!(tables.eob_base[cls][pl][ctx][sym], cdf_cost(cdf, sym));
                        }
                    }
                    for (bin, cdf) in cdfs.eob_hi[cls][pl].iter().enumerate() {
                        for bit in 0..2 {
                            assert_eq!(tables.eob_hi[cls][pl][bin][bit], cdf_cost(cdf, bit));
                        }
                    }
                    for (ctx, cdf) in cdfs.br_tok[cls.min(3)][pl].iter().enumerate() {
                        for level in (3..=32).chain([63, 255, 1024]) {
                            assert_eq!(
                                hi_tok_cost(level, &tables.br[cls.min(3)][pl][ctx]),
                                crate::cost::hi_tok_cost_with_table(level, cdf, cost_q_table())
                            );
                        }
                    }
                }
            }
        }
    }

    fn ctx<'a>(cdfs: &'a Cdfs, tables: &'a CoefCostTables) -> RateCtx<'a> {
        RateCtx {
            cdfs,
            tables,
            cls: 1,
            plane: 0,
            w: 8,
            h: 8,
            eob_bin: &cdfs.eob_bin_64_l,
            skip_ctx: 0,
            dcs_ctx: 0,
            txtp: None,
            skip_bits: None,
        }
    }

    /// An all-zero block costs exactly the `all_zero = 1` flag — not the proxy's
    /// flat 1.0.
    #[test]
    fn all_zero_is_the_skip_flag() {
        let cdfs = Cdfs::new(0);
        let tables = CoefCostTables::build(&cdfs);
        let c = ctx(&cdfs, &tables);
        let got = real_block_bits(&[0i32; 64], &SCAN_8X8, &c);
        assert_eq!(got, cdf_cost(&cdfs.txb_skip[1][0], 1));
    }

    /// The whole point of the model: a lone coefficient far out in the scan must
    /// cost materially more than the same coefficient at DC, because eob_pt has
    /// to encode the position. The proxy prices these within 0.1 bits.
    #[test]
    fn far_eob_costs_more_than_dc() {
        let cdfs = Cdfs::new(0);
        let tables = CoefCostTables::build(&cdfs);
        let c = ctx(&cdfs, &tables);
        let mut dc_only = [0i32; 64];
        dc_only[0] = 3;
        let mut far = [0i32; 64];
        far[SCAN_8X8[40] as usize] = 3;

        let dc_bits = real_block_bits(&dc_only, &SCAN_8X8, &c);
        let far_bits = real_block_bits(&far, &SCAN_8X8, &c);
        assert!(
            far_bits > dc_bits + 4.0,
            "far eob {far_bits} should dwarf DC-only {dc_bits}"
        );
    }

    /// Clustered low-frequency energy is cheaper than the same number of levels
    /// scattered across the block — the neighbor-context effect the proxy is
    /// blind to.
    #[test]
    fn clustered_beats_scattered() {
        let cdfs = Cdfs::new(0);
        let tables = CoefCostTables::build(&cdfs);
        let c = ctx(&cdfs, &tables);
        let mut clustered = [0i32; 64];
        for &i in &[0usize, 1, 2, 3] {
            clustered[SCAN_8X8[i] as usize] = 2;
        }
        let mut scattered = [0i32; 64];
        for &i in &[0usize, 12, 24, 36] {
            scattered[SCAN_8X8[i] as usize] = 2;
        }
        assert!(
            real_block_bits(&clustered, &SCAN_8X8, &c) < real_block_bits(&scattered, &SCAN_8X8, &c)
        );
    }

    /// The two orientations use different raster strides and normative
    /// lo-context offset tables. Keep golden costs for both so neither silently
    /// falls back to the square table.
    #[test]
    fn rectangular_orientations_use_their_own_contexts() {
        let cdfs = Cdfs::new(0);
        let tables = CoefCostTables::build(&cdfs);
        let mut a = [0i32; 32];
        let mut b = [0i32; 32];
        for &(i, level) in &[(0usize, 3), (1, -2), (4, 1), (17, 4)] {
            a[SCAN_4X8[i] as usize] = level;
            b[SCAN_8X4[i] as usize] = level;
        }
        let mk = |w, h| RateCtx {
            cdfs: &cdfs,
            tables: &tables,
            cls: 1,
            plane: 1,
            w,
            h,
            eob_bin: &cdfs.eob_bin_32_c,
            skip_ctx: 7,
            dcs_ctx: 0,
            txtp: None,
            skip_bits: None,
        };
        let ar = real_block_bits(&a, &SCAN_4X8, &mk(4, 8));
        let br = real_block_bits(&b, &SCAN_8X4, &mk(8, 4));
        assert!((ar - 38.532_284).abs() < 1e-5, "4x8 rate changed: {ar}");
        assert!((br - 38.220_8).abs() < 1e-5, "8x4 rate changed: {br}");
        assert_ne!(ar, br);
    }
}
