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

//! Multi-Hypothesis Cross-Component Prediction (MHCCP)

pub(crate) const MHCCP_NUM_PARAMS: usize = 3;
pub(crate) const MHCCP_DECIM_BITS: i32 = 16;
pub(crate) const MHCCP_MODE_NUM: usize = 3; // number of filter directions (mh_dir)

const DIV_PREC_BITS: i32 = 14;
const DIV_PREC_BITS_POW2: i32 = 8;
const DIV_SLOT_BITS: i32 = 3;
const DIV_INTR_BITS: i32 = DIV_PREC_BITS - DIV_SLOT_BITS;

/// avm `size_group_lookup[BLOCK_SIZES_ALL]` — selects the `filter_dir_cdf`
/// context group. Indexed by block-size enum. Kept here so the RD/entropy code
/// can obtain the mh_dir context without pulling in the full block-size tables.
pub(crate) static SIZE_GROUP_LOOKUP: [u8; 29] = [
    0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 0, 0, 1, 1, 2, 2, 1, 1, 2, 2,
];

/// avm default `cfl_mhccp_switch_cdf` split point (probability of the "use
/// MHCCP" symbol). The entropy-side ICDF/PARA live in `cfl.rs`.
pub(crate) const _CFL_MHCCP_SWITCH_CDF: u16 = 15499;

/// avm `NON_LINEAR(V, M, BD) = (V*V + M) >> BD`. `v` is a Q0 luma value.
#[inline(always)]
pub(crate) fn non_linear(v: i32, mid: i32, bd: i32) -> i32 {
    (v.wrapping_mul(v) + mid) >> bd
}

/// avm `ilog2_32`: index of the highest set bit (`31 - clz(x|1)`).
#[inline(always)]
fn ilog2_32(x: u32) -> i32 {
    31 - (x | 1).leading_zeros() as i32
}

/// avm `avm_ceil_log2(n)`: `n < 2 -> 0`, else `msb(n-1) + 1`.
#[inline(always)]
fn ceil_log2(n: i32) -> i32 {
    if n < 2 {
        0
    } else {
        // get_msb(n-1) = 31 ^ clz(n-1)
        let m = (n - 1) as u32;
        (31 - m.leading_zeros() as i32) + 1
    }
}

/// Floor log2 for the 32-bit regression denominator.
#[inline(always)]
fn floor_log2_u32(x: u32) -> i32 {
    if x == 0 {
        return 0;
    }
    31 - x.leading_zeros() as i32
}

/// avm `mul_fixed32_adapt`: overflow-safe fixed-point multiply `(a*b) >> shift`
/// with symmetric rounding, dropping bits from the wider operand first.
#[inline(always)]
pub(crate) fn mul_fixed32_adapt(a: i32, b: i32, shift: i32) -> i32 {
    let ua = a.unsigned_abs();
    let ub = b.unsigned_abs();
    let bits_a = ilog2_32(ua) + 1;
    let bits_b = ilog2_32(ub) + 1;
    let bits_limit = 29;

    let mut need = bits_a + bits_b - bits_limit;
    if need < 0 {
        need = 0;
    }
    let s1 = need >> 1;
    let s2 = need - s1;
    let adj = shift - (s1 + s2);
    let a_sh = if s1 != 0 { a >> s1 } else { a };
    let b_sh = if s2 != 0 { b >> s2 } else { b };
    let prod = a_sh.wrapping_mul(b_sh);
    if adj <= 0 {
        return prod;
    }
    let bias: u32 = if adj <= bits_limit {
        1u32 << (adj - 1)
    } else {
        0
    };
    if prod >= 0 {
        if adj <= bits_limit {
            (((prod as u32).wrapping_add(bias)) >> adj) as i32
        } else {
            0
        }
    } else if adj <= bits_limit {
        -((((-prod) as u32).wrapping_add(bias) >> adj) as i32)
    } else {
        0
    }
}

/// avm `get_division_scale_shift`: piecewise-quadratic reciprocal approximation.
/// Returns `(scale, round, shift)`; only `scale`/`shift` are used downstream.
fn division_scale_shift(denom: u32) -> (i32, i32, i32) {
    static POW2W: [i32; 8] = [214, 153, 113, 86, 67, 53, 43, 35];
    static POW2O: [i32; 8] = [4822, 5952, 6624, 6792, 6408, 5424, 3792, 1466];
    static POW2B: [i32; 8] = [12784, 12054, 11670, 11583, 11764, 12195, 12870, 13782];

    let shift = floor_log2_u32(denom);
    let round = if shift == 0 {
        0
    } else {
        ((1u32 << shift) >> 1) as i32
    };

    let delta = shift - DIV_PREC_BITS;
    let norm_diff_tmp: i32 = if delta >= 0 {
        let bias: u32 = if delta > 0 { 1u32 << (delta - 1) } else { 0 };
        ((denom.wrapping_add(bias)) >> delta) as i32
    } else {
        let s = -delta;
        (denom << s) as i32
    };

    let hi = (1i32 << (DIV_PREC_BITS + 1)) - 1;
    let norm_diff_clip = norm_diff_tmp.clamp(1, hi);
    let norm_diff = norm_diff_clip & ((1 << DIV_PREC_BITS) - 1);
    let index = (norm_diff >> DIV_INTR_BITS) as usize;
    let norm_diff2 = norm_diff - POW2O[index];

    let mut scale = ((POW2W[index] * ((norm_diff2 * norm_diff2) >> DIV_PREC_BITS))
        >> DIV_PREC_BITS_POW2)
        - (norm_diff2 >> 1)
        + POW2B[index];
    scale <<= MHCCP_DECIM_BITS - DIV_PREC_BITS;
    (scale, round, shift)
}

/// avm `gauss_back_substitute`.
fn gauss_back_substitute(
    x: &mut [i32; MHCCP_NUM_PARAMS],
    c: &[[i32; MHCCP_NUM_PARAMS + 1]; MHCCP_NUM_PARAMS],
    num_eq: usize,
    col: usize,
    bits: i32,
) {
    x[num_eq - 1] = c[num_eq - 1][col];
    for i in (0..num_eq - 1).rev() {
        x[i] = c[i][col];
        for j in i + 1..num_eq {
            x[i] -= mul_fixed32_adapt(c[i][j], x[j], bits);
        }
    }
}

/// avm `gauss_elimination_mhccp`: solve `(A + reg*I) p = y` in fixed point.
/// `a` is the upper-triangular auto-correlation (as filled by the caller),
/// `y` the cross-correlation, `bd` the bit depth. Writes params into `out`.
pub(crate) fn gauss_elimination(
    a: &[[i32; MHCCP_NUM_PARAMS]; MHCCP_NUM_PARAMS],
    y: &[i32; MHCCP_NUM_PARAMS],
    bd: i32,
    out: &mut [i32; MHCCP_NUM_PARAMS],
) {
    let num_eq = MHCCP_NUM_PARAMS;
    let col_chr0 = num_eq;
    let reg = 2 << (bd - 8);
    let decim_bits = MHCCP_DECIM_BITS;

    let mut c = [[0i32; MHCCP_NUM_PARAMS + 1]; MHCCP_NUM_PARAMS];
    for i in 0..num_eq {
        for j in 0..num_eq {
            c[i][j] = if j >= i { a[i][j] } else { a[j][i] };
        }
        c[i][i] += reg;
        c[i][col_chr0] = y[i];
    }

    for i in 0..num_eq {
        let diag = {
            let d = c[i][i].unsigned_abs();
            if d < 1 { 1 } else { d }
        };
        let (scale, _round, shift) = division_scale_shift(diag);
        #[allow(clippy::needless_range_loop)]
        for j in i + 1..num_eq + 1 {
            c[i][j] = mul_fixed32_adapt(c[i][j], scale, shift);
        }
        for j in i + 1..num_eq {
            let scale_factor = c[j][i];
            #[allow(clippy::needless_range_loop)]
            for k in i + 1..num_eq + 1 {
                let delta = mul_fixed32_adapt(scale_factor, c[i][k], decim_bits);
                c[j][k] -= delta;
            }
        }
    }

    gauss_back_substitute(out, &c, num_eq, col_chr0, decim_bits);
}

/// avm `convolve`: `sum_i mul_fixed32_adapt(params[i], vector[i], DECIM)`,
/// clamped to i16. `vector` holds the three Q0 predictor terms.
#[inline]
#[cfg(test)]
pub(crate) fn convolve(params: &[i32; MHCCP_NUM_PARAMS], vector: &[i32; MHCCP_NUM_PARAMS]) -> i32 {
    let mut sum = 0i32;
    for i in 0..MHCCP_NUM_PARAMS {
        sum += mul_fixed32_adapt(params[i], vector[i], MHCCP_DECIM_BITS);
    }
    sum.clamp(i16::MIN as i32, i16::MAX as i32)
}

#[inline(always)]
fn clip_pixel_highbd(v: i32, bd: i32) -> i32 {
    let m = (1 << bd) - 1;
    v.clamp(0, m)
}

/// avm `LINE_NUM`.
pub(crate) const LINE_NUM: usize = 1;

/// All MHCCP consumers use Q0 luma. Keep just the actual reference rectangle,
/// with one contiguous row of `ref_width` samples per scanline.
pub(crate) struct MhccpRefBuf {
    pub(crate) data: Vec<i32>,
    pub(crate) ref_width: usize,
    pub(crate) ref_height: usize,
    pub(crate) above_lines: usize,
    pub(crate) left_lines: usize,
    pub(crate) width: usize,
    pub(crate) height: usize,
}

impl MhccpRefBuf {
    /// Interior of the L-shaped reference border, in AVM regression order.
    pub(crate) fn fit_positions(&self) -> impl Iterator<Item = (usize, usize)> + '_ {
        (1..self.ref_height.saturating_sub(1)).flat_map(move |j| {
            let end = self.ref_width.saturating_sub(1);
            let end = if j < self.above_lines {
                end
            } else {
                self.left_lines.min(end)
            };
            (1..end).map(move |i| (i, j))
        })
    }
}

/// Fit all three directions over the same border. Only the first predictor
/// (center, top or left) changes. Accumulate its row of A^T A and both A^T y
/// terms per direction, sharing the nonlinear and constant terms.
pub(crate) fn derive_params(
    l: &MhccpRefBuf,
    bd: i32,
    mut chroma: impl FnMut(usize, usize) -> [i32; 2],
) -> [[[i32; MHCCP_NUM_PARAMS]; 2]; MHCCP_MODE_NUM] {
    let mid = 1 << (bd - 1);
    let m = mid as i16 as i32;
    let mut first_rows = [[0i32; 5]; MHCCP_MODE_NUM];
    let (mut bb, mut bm, mut mm) = (0, 0, 0);
    let (mut bu, mut bv, mut mu, mut mv) = (0, 0, 0, 0);
    let mut count = 0;
    for (i, j) in l.fit_positions() {
        let pos = j * l.ref_width + i;
        let center = l.data[pos];
        let taps = [center, l.data[pos - l.ref_width], l.data[pos - 1]];
        let b = non_linear(center, mid, bd) as i16 as i32;
        let [u, v] = chroma(i, j);
        for (row, tap) in first_rows.iter_mut().zip(taps) {
            let a = tap as i16 as i32;
            row[0] += a * a;
            row[1] += a * b;
            row[2] += a * m;
            row[3] += a * u;
            row[4] += a * v;
        }
        bb += b * b;
        bm += b * m;
        mm += m * m;
        bu += b * u;
        bv += b * v;
        mu += m * u;
        mv += m * v;
        count += 1;
    }
    if count == 0 {
        let mut out = [0i32; MHCCP_NUM_PARAMS];
        out[MHCCP_NUM_PARAMS - 1] = 1 << MHCCP_DECIM_BITS;
        return [[out; 2]; MHCCP_MODE_NUM];
    }

    let matrix_shift = (MHCCP_DECIM_BITS + 6) - 2 * bd - ceil_log2(count);
    first_rows.map(|[aa, ab, am, au, av]| {
        let ata = [[aa, ab, am], [0, bb, bm], [0, 0, mm]];
        let ty = [[au, bu, mu], [av, bv, mv]];
        solve_params(ata, ty, bd, matrix_shift)
    })
}

fn solve_params(
    mut ata: [[i32; MHCCP_NUM_PARAMS]; MHCCP_NUM_PARAMS],
    mut ty: [[i32; MHCCP_NUM_PARAMS]; 2],
    bd: i32,
    matrix_shift: i32,
) -> [[i32; MHCCP_NUM_PARAMS]; 2] {
    if matrix_shift > 0 {
        #[allow(clippy::needless_range_loop)]
        for c0 in 0..MHCCP_NUM_PARAMS {
            #[allow(clippy::needless_range_loop)]
            for c1 in c0..MHCCP_NUM_PARAMS {
                ata[c0][c1] <<= matrix_shift;
            }
        }
        for t in ty.iter_mut().flatten() {
            *t <<= matrix_shift;
        }
    } else if matrix_shift < 0 {
        let ms = -matrix_shift;
        #[allow(clippy::needless_range_loop)]
        for c0 in 0..MHCCP_NUM_PARAMS {
            for c1 in c0..MHCCP_NUM_PARAMS {
                ata[c0][c1] >>= ms;
            }
        }
        for t in ty.iter_mut().flatten() {
            *t >>= ms;
        }
    }

    ty.map(|rhs| {
        let mut out = [0i32; MHCCP_NUM_PARAMS];
        gauss_elimination(&ata, &rhs, bd, &mut out);
        out
    })
}

/// Shift-free product for a nonnegative sample within `mul_fixed32_fits(a)`.
/// For negative products subtract one from the rounding bias so ties round
/// away from zero. If b is zero either bias still yields zero.
#[inline(always)]
fn rounded_product(a: i32, b: i32) -> i32 {
    (a * b + (1 << (MHCCP_DECIM_BITS - 1)) + (a >> 31)) >> MHCCP_DECIM_BITS
}

/// AVM `mhccp_predict_hv_hbd_c`. Select the horizontal or vertical neighbor
/// once per row and use contiguous slices for both prediction terms.
pub(crate) fn predict_block(
    l: &MhccpRefBuf,
    params: &[i32; MHCCP_NUM_PARAMS],
    dir: u8,
    bd: i32,
    out: &mut [i32],
) {
    let mid = 1 << (bd - 1);
    let [a, b, c] = *params;
    let bias = mul_fixed32_adapt(c, mid, MHCCP_DECIM_BITS);
    let (lim0, lim1) = (mul_fixed32_fits(a), mul_fixed32_fits(b));
    // Both the reconstructed luma and its rounded square are in [0, 2^bd).
    // When both products fit for the entire range the hot loop has no
    // sample-dependent branches, allowing vectorization across columns.
    let all_fit = lim0.min(lim1) >= 1 << bd;
    let term = |p: i32, v: i32, lim: u32| {
        if (v as u32) < lim {
            rounded_product(p, v)
        } else {
            mul_fixed32_adapt(p, v, MHCCP_DECIM_BITS)
        }
    };
    let scalar = |center: i32, tap: i32| {
        let sum = term(a, tap, lim0) + term(b, non_linear(center, mid, bd), lim1) + bias;
        clip_pixel_highbd(sum.clamp(i16::MIN as i32, i16::MAX as i32), bd)
    };
    for (j, row) in out[..l.width * l.height]
        .chunks_exact_mut(l.width)
        .enumerate()
    {
        let y = l.above_lines + j;
        let start = y * l.ref_width + l.left_lines;
        let first = if dir == 2 && l.left_lines == 0 {
            row[0] = scalar(l.data[start], l.data[start]);
            1
        } else {
            0
        };
        let tap = match dir {
            1 if y != 0 => start + first - l.ref_width,
            2 => start + first - 1,
            _ => start + first,
        };
        let centers = &l.data[start + first..start + l.width];
        let taps = &l.data[tap..tap + centers.len()];
        let pixels = row[first..].iter_mut().zip(centers).zip(taps);
        if all_fit {
            for ((dst, &center), &tap) in pixels {
                let sum = rounded_product(a, tap)
                    + rounded_product(b, non_linear(center, mid, bd))
                    + bias;
                *dst = clip_pixel_highbd(sum.clamp(i16::MIN as i32, i16::MAX as i32), bd);
            }
        } else {
            for ((dst, &center), &tap) in pixels {
                *dst = scalar(center, tap);
            }
        }
    }
}

/// The bound `b < lim` (for `b >= 0`) under which `mul_fixed32_adapt(a, b, 16)`
/// needs no operand pre-shift (`bits(a) + bits(b) <= 29`) and so reduces to the
/// sign-magnitude rounded `(|a| * b + 2^15) >> 16`; 0 when `a` alone is too wide.
fn mul_fixed32_fits(a: i32) -> u32 {
    let bits_a = ilog2_32(a.unsigned_abs()) + 1;
    if bits_a <= 28 {
        1u32 << (29 - bits_a)
    } else {
        0
    }
}

#[cfg(test)]
mod tests {
    /// The shift-free product used by `predict_block` matches `mul_fixed32_adapt`
    /// everywhere below its bound.
    #[test]
    fn mul_fixed32_fits_matches_adapt() {
        let mut x = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = |m: u64| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x % m
        };
        for _ in 0..200_000 {
            let bits = 1 + next(30) as u32;
            let a = (next(1 << bits) as i64 - (1i64 << (bits - 1))) as i32;
            let lim = mul_fixed32_fits(a);
            if lim == 0 {
                continue;
            }
            let b = next(lim as u64) as i32;
            let fast = rounded_product(a, b);
            assert_eq!(
                fast,
                mul_fixed32_adapt(a, b, MHCCP_DECIM_BITS),
                "a {a} b {b}"
            );
        }
    }

    use super::*;

    // Reproduce the standalone golden-vector driver deterministically so the
    // Rust port is checked against values emitted by the AVM C reference.
    struct Rng(u32);
    impl Rng {
        fn next10(&mut self) -> i32 {
            self.0 = self.0.wrapping_mul(1103515245).wrapping_add(12345);
            ((self.0 >> 16) & 0x3ff) as i32
        }
    }

    #[test]
    fn predict_rows_match_adaptive_convolution() {
        let mut rng = Rng(0x1234567);
        for bd in [8, 10, 12] {
            let mid = 1 << (bd - 1);
            for (above_lines, left_lines) in [(0, 2), (2, 0), (2, 2)] {
                let mut l = MhccpRefBuf {
                    data: vec![0; 24 * 12],
                    ref_width: 24,
                    ref_height: 12,
                    above_lines,
                    left_lines,
                    width: 16,
                    height: 8,
                };
                for v in &mut l.data {
                    *v = ((rng.next10() << 2) | 3) >> (12 - bd);
                }
                for dir in 0..3 {
                    // Exercise the shift-free and adaptive paths, including negative ties.
                    for params in [[-32768, 65536, 32768], [450001, -528000, 70000]] {
                        let mut out = [0; 16 * 8];
                        predict_block(&l, &params, dir, bd, &mut out);
                        for (k, &actual) in out.iter().enumerate() {
                            let x = k % l.width + left_lines;
                            let y = k / l.width + above_lines;
                            let p = y * l.ref_width + x;
                            let tap = match dir {
                                1 if y > 0 => l.data[p - l.ref_width],
                                2 if x > 0 => l.data[p - 1],
                                _ => l.data[p],
                            };
                            let v = [tap, non_linear(l.data[p], mid, bd), mid];
                            assert_eq!(actual, clip_pixel_highbd(convolve(&params, &v), bd));
                        }
                    }
                }
            }
        }
    }

    fn solve_config(dir: u8, count: usize, rng: &mut Rng, bd: i32) -> [i32; 3] {
        let mid = 1 << (bd - 1);
        let mut a = vec![[0i16; 3]; count];
        let mut y = vec![0i32; count];
        for r in 0..count {
            let lc = rng.next10();
            let lt = rng.next10();
            let ll = rng.next10();
            let chroma = rng.next10();
            let h_tap = match dir {
                1 => lt,
                2 => ll,
                _ => lc,
            };
            a[r] = [h_tap as i16, non_linear(lc, mid, bd) as i16, mid as i16];
            y[r] = chroma;
        }
        let mut ata = [[0i32; 3]; 3];
        let mut ty = [0i32; 3];
        for (c0, row) in ata.iter_mut().enumerate() {
            for (c1, cell) in row.iter_mut().enumerate().skip(c0) {
                let mut acc = 0i32;
                for values in a.iter().take(count) {
                    acc += values[c0] as i32 * values[c1] as i32;
                }
                *cell = acc;
            }
        }
        for c in 0..3 {
            let mut acc = 0i32;
            for r in 0..count {
                acc += a[r][c] as i32 * y[r];
            }
            ty[c] = acc;
        }
        let ms = (MHCCP_DECIM_BITS + 6) - 2 * bd - ceil_log2(count as i32);
        if ms > 0 {
            for (c0, row) in ata.iter_mut().enumerate() {
                for value in row.iter_mut().skip(c0) {
                    *value <<= ms;
                }
            }
            for t in ty.iter_mut() {
                *t <<= ms;
            }
        } else if ms < 0 {
            let m = -ms;
            for (c0, row) in ata.iter_mut().enumerate() {
                for value in row.iter_mut().skip(c0) {
                    *value >>= m;
                }
            }
            for t in ty.iter_mut() {
                *t >>= m;
            }
        }
        let mut out = [0i32; 3];
        gauss_elimination(&ata, &ty, bd, &mut out);
        out
    }

    #[test]
    fn golden_vectors() {
        let bd = 10;
        let mid = 1 << (bd - 1);
        let mut rng = Rng(0x1234567);
        // Expected values captured from the AVM C reference (mhccp_ref.c).
        let expect_params: [[i32; 3]; 4] = [
            [-55821, 57209, 86247],
            [-855, 14286, 67922],
            [4834, -23298, 73277],
            [-49638, 34766, 96399],
        ];
        let expect_pred: [[i32; 6]; 4] = [
            [533, 461, 462, 465, 534, 461],
            [526, 630, 547, 597, 531, 701],
            [463, 503, 371, 573, 584, 464],
            [685, 496, 477, 477, 604, 482],
        ];
        for cfg in 0..4 {
            let dir = (cfg % 3) as u8;
            let count = 20 + cfg * 7;
            let params = solve_config(dir, count, &mut rng, bd);
            assert_eq!(params, expect_params[cfg], "params cfg {cfg}");
            for (t, &expected) in expect_pred[cfg].iter().enumerate() {
                let c = rng.next10();
                let a = rng.next10();
                let l = rng.next10();
                let h_tap = match dir {
                    1 => a,
                    2 => l,
                    _ => c,
                };
                let vector = [h_tap, non_linear(c, mid, bd), mid];
                let pred = clip_pixel_highbd(convolve(&params, &vector), bd);
                assert_eq!(pred, expected, "pred cfg {cfg} t {t}");
            }
        }
    }
}
