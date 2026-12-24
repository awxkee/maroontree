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
#[rustfmt::skip]
static DR: [i32; 90] = [
    0,4096,2048,1365,1024,819,682,585,512,455,409,409,409,372,341,292,273,256,
    227,215,204,186,178,170,157,151,146,136,132,128,117,110,107,99,97,97,93,87,
    83,81,77,74,73,69,66,64,62,59,56,55,53,50,49,47,44,42,42,41,38,37,35,32,
    31,30,28,27,26,24,23,22,20,19,18,16,15,14,12,11,10,10,10,9,8,7,6,5,4,3,2,1,
];

// 4-tap luma directional sub-pixel filter (DR_INTERP_FILTER), 32 phases.
#[rustfmt::skip]
static F4: [[i32;4];32] = [
    [0,128,0,0],[-2,127,4,-1],[-3,125,8,-2],[-5,123,13,-3],[-6,121,17,-4],[-7,118,22,-5],
    [-9,116,27,-6],[-9,112,32,-7],[-10,109,37,-8],[-11,106,41,-8],[-11,102,46,-9],[-12,98,52,-10],
    [-12,94,56,-10],[-12,90,61,-11],[-12,85,66,-11],[-12,81,71,-12],[-12,76,76,-12],[-12,71,81,-12],
    [-11,66,85,-12],[-11,61,90,-12],[-10,56,94,-12],[-10,52,98,-12],[-9,46,102,-11],[-8,41,106,-11],
    [-8,37,109,-10],[-7,32,112,-9],[-6,27,116,-9],[-5,22,118,-7],[-4,17,121,-6],[-3,13,123,-5],
    [-2,8,125,-3],[-1,4,127,-2],
];

#[inline]
fn clip_px(v: i32, max_pixel: i32) -> i32 {
    v.clamp(0, max_pixel)
}

/// Intra-edge reference filter strength (AVM `intra_edge_filter_strength`,
/// reconintra.c:958). `smooth` = filter type 1: the above or left block uses a
/// SMOOTH / SMOOTH_V / SMOOTH_H mode (`get_filt_type`).
fn filter_strength(wh: i32, angle: i32, smooth: bool) -> i32 {
    let d = angle.abs();
    if smooth {
        return if wh <= 8 {
            if d >= 64 { 2 } else { (d >= 40) as i32 }
        } else if wh <= 16 {
            if d >= 48 { 2 } else { (d >= 20) as i32 }
        } else if wh <= 24 {
            if d >= 4 { 3 } else { 0 }
        } else if d >= 1 {
            3
        } else {
            0
        };
    }
    if wh <= 8 {
        if d >= 56 {
            return 1;
        }
    } else if wh <= 16 {
        if d >= 40 {
            return 1;
        }
    } else if wh <= 24 {
        if d >= 32 {
            return 3;
        }
        if d >= 16 {
            return 2;
        }
        if d >= 8 {
            return 1;
        }
    } else if wh <= 32 {
        if d >= 32 {
            return 3;
        }
        if d >= 4 {
            return 2;
        }
        if d >= 1 {
            return 1;
        }
    } else if d >= 1 {
        return 3;
    }
    0
}

/// Prepare either edge in decoder order, starting at the corner. The outer
/// samples are repeated for the interpolation taps at positions -2 and n..n+1.
/// The corner participates in filtering but is never filtered itself.
#[inline(always)]
fn prepare_edge<const N: usize>(
    out: &mut [i32; N],
    edge: &[i32],
    corner: i32,
    strength: i32,
    extra: i32,
) {
    let n = edge.len();
    out[..2].fill(corner);
    if strength == 0 {
        out[2..n + 2].copy_from_slice(edge);
    } else {
        let mut pad = [0i32; N];
        pad[..2].fill(corner);
        pad[2..n + 2].copy_from_slice(edge);
        pad[n + 2..n + 4].fill(edge[n - 1]);
        let [a, b, c] = [[0, 4, 8], [0, 5, 6], [2, 4, 4]][strength as usize - 1];
        // Filter the full known-size edge. Only clipped edges have an
        // unfiltered tail, copied back below.
        for (d, w) in out[2..2 + n].iter_mut().zip(pad[..n + 4].windows(5)) {
            *d = (a * (w[0] + w[4]) + b * (w[1] + w[3]) + c * w[2] + 8) >> 4;
        }
        if extra < 0 {
            let end = (n as i32 + extra).max(0) as usize;
            out[2 + end..2 + n].copy_from_slice(&edge[end..]);
        }
    }
    let last = out[n + 1];
    out[n + 2..n + 4].fill(last);
}

/// Interpolate a contiguous row or column. A phase is constant across the
/// entire run. Convert to f32 only after the decoder's integer rounding and clip.
#[inline(always)]
fn interpolate(out: &mut [f32], edge: &[i32], pos: i32, spec: &DirectionalSpec) {
    let shift = (pos & 63) >> 1;
    let s = (2 + (pos >> 6)) as usize;
    let n = out.len();
    if spec.is_luma {
        let f = &F4[shift as usize];
        let edge = &edge[s - 1..s + n + 2];
        for (d, w) in out.iter_mut().zip(edge.windows(4)) {
            let v = f[0] * w[0] + f[1] * w[1] + f[2] * w[2] + f[3] * w[3];
            *d = clip_px((v + 64) >> 7, spec.max_pixel) as f32;
        }
    } else {
        let edge = &edge[s..s + n + 1];
        for (d, w) in out.iter_mut().zip(edge.windows(2)) {
            let v = (32 - shift) * w[0] + shift * w[1];
            *d = clip_px((v + 16) >> 5, spec.max_pixel) as f32;
        }
    }
}

/// At 45 and 135 degrees the phase is always zero. Convert each reference
/// once, then copy successive overlapping windows into the block.
#[inline(always)]
fn diagonal(dst: &mut [f32], bs: usize, above: &[i32], left: &[i32], max_pixel: i32) {
    let mut strip = [0f32; 2 * 64];
    let (prefix, suffix) = strip.split_at_mut(left.len());
    for (d, &v) in prefix.iter_mut().zip(left.iter().rev()) {
        *d = clip_px(v, max_pixel) as f32;
    }
    for (d, &v) in suffix.iter_mut().zip(above) {
        *d = clip_px(v, max_pixel) as f32;
    }
    for (y, row) in dst.chunks_exact_mut(bs).enumerate() {
        let start = if left.is_empty() { y } else { bs - 1 - y };
        row.copy_from_slice(&strip[start..start + bs]);
    }
}

/// Zone 1 uses the top edge. Zone 3 is the same prediction transposed,
/// with the left edge in top-to-bottom order and the angle reflected.
#[inline(always)]
fn single_edge<const TRANSPOSE: bool, const N: usize>(
    bs: usize,
    dst: &mut [f32],
    edge: &[i32],
    corner: i32,
    angle: i32,
    spec: &DirectionalSpec,
) {
    let len = 2 * bs;
    let step = DR[angle as usize];
    let strength = if spec.edge_filter {
        filter_strength(len as i32, 90 - angle, spec.smooth_neighbour)
    } else {
        0
    };
    let limit = if TRANSPOSE {
        spec.max_height
    } else {
        spec.max_width
    };
    let mut filt = [0i32; N];
    prepare_edge(&mut filt, &edge[..len], corner, strength, limit - bs as i32);
    if angle == 45 {
        // The diagonal is symmetric under transposition.
        diagonal(dst, bs, &filt[3..len + 2], &[], spec.max_pixel);
        return;
    }
    // With step <= 64 every column has a full block of valid taps.
    // Interpolate four at once, then store four adjacent samples per row.
    if TRANSPOSE && bs >= 16 && bs.is_multiple_of(4) && step <= 64 {
        let mut cols = [[0f32; 64]; 4];
        for x in (0..bs).step_by(4) {
            for (k, col) in cols.iter_mut().enumerate() {
                let pos = ((x + k) as i32 + 1) * step;
                interpolate(&mut col[..bs], &filt, pos, spec);
            }
            for (y, row) in dst.chunks_exact_mut(bs).enumerate() {
                row[x..x + 4].copy_from_slice(&[cols[0][y], cols[1][y], cols[2][y], cols[3][y]]);
            }
        }
        return;
    }
    let mut col = [0f32; N];
    for i in 0..bs {
        let pos = (i as i32 + 1) * step;
        let line = if TRANSPOSE {
            &mut col[..bs]
        } else {
            &mut dst[i * bs..(i + 1) * bs]
        };
        if step <= 64 {
            interpolate(line, &filt, pos, spec);
        } else {
            let n = len.saturating_sub((pos >> 6) as usize).min(bs);
            if n > 0 {
                interpolate(&mut line[..n], &filt, pos, spec);
            }
            line[n..].fill(filt[len + 1] as f32);
        }
        if TRANSPOSE {
            for (y, &v) in col[..bs].iter().enumerate() {
                dst[y * bs + i] = v;
            }
        }
    }
}

/// Zone 2 uses both edges (angles 90..180), port of `ipred_z2`.
#[inline(always)]
fn z2<const N: usize>(
    bs: usize,
    dst: &mut [f32],
    above: &[i32],
    left: &[i32],
    corner: i32,
    angle: i32,
    spec: &DirectionalSpec,
) {
    let wh = (2 * bs) as i32;
    // AVM smooths the shared corner before the per-edge filters, even if
    // either edge was synthesized or its filter strength is zero.
    let corner = if spec.edge_filter && wh >= 24 {
        (left[0] * 5 + corner * 6 + above[0] * 5 + 8) >> 4
    } else {
        corner
    };
    let strength = |have, delta| {
        if spec.edge_filter && have {
            filter_strength(wh, delta, spec.smooth_neighbour)
        } else {
            0
        }
    };
    let mut top = [0i32; N];
    let mut side = [0i32; N];
    prepare_edge(
        &mut top,
        &above[..bs],
        corner,
        strength(spec.have_top, angle - 90),
        spec.max_width - bs as i32,
    );
    prepare_edge(
        &mut side,
        &left[..bs],
        corner,
        strength(spec.have_left, 180 - angle),
        spec.max_height - bs as i32,
    );
    if angle == 135 {
        diagonal(dst, bs, &top[1..bs + 1], &side[2..bs + 1], spec.max_pixel);
        return;
    }

    z2_interpolate(dst, &top, &side, angle, spec)
}

// The two runs in each row or column have variable length. Share this
// loop across block sizes instead of specializing the interpolation twice.
#[inline(never)]
fn z2_interpolate(dst: &mut [f32], top: &[i32], side: &[i32], angle: i32, spec: &DirectionalSpec) {
    let bs = spec.block_size;
    let dy = DR[(angle - 90) as usize];
    let dx = DR[(180 - angle) as usize];
    // (x + 1) * 64 < (y + 1) * dx selects the left edge, so the first
    // contributing row is floor((x + 1) * 64 / dx). Since dx*dy <= 4096,
    // the first base sample is at or beyond the corner (index -1).
    let mut col = [0f32; 64];
    for x in 0..bs {
        let col_num = x as i32 + 1;
        let y0 = (col_num * 64 / dx) as usize;
        if y0 >= bs {
            break;
        }
        let pos = y0 as i32 * 64 - col_num * dy;
        interpolate(&mut col[y0..bs], side, pos, spec);
        for y in y0..bs {
            dst[y * bs + x] = col[y];
        }
    }
    // The remaining pixels of each row use the top edge. Strict inequality
    // above puts the equality case (the corner) on this side.
    for (y, row) in dst.chunks_exact_mut(bs).enumerate() {
        let delta = (y as i32 + 1) * dx;
        let x = ((delta - 1) >> 6) as usize;
        if x < bs {
            interpolate(&mut row[x..], top, x as i32 * 64 - delta, spec);
        }
    }
}

/// Nominal directional luma intra modes (angle_delta = 0).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum Dir {
    V,
    H,
    D45,
    D135,
    D113,
    D157,
    D203,
    D67,
}

impl Dir {
    pub(crate) fn angle(self) -> i32 {
        match self {
            Dir::V => 90,
            Dir::H => 180,
            Dir::D45 => 45,
            Dir::D135 => 135,
            Dir::D113 => 113,
            Dir::D157 => 157,
            Dir::D203 => 203,
            Dir::D67 => 67,
        }
    }
}

/// Geometry, angle delta and edge availability for one directional prediction.
#[derive(Clone, Copy)]
pub(crate) struct DirectionalSpec {
    pub(crate) angle_delta: i32,
    pub(crate) block_size: usize,
    pub(crate) is_luma: bool,
    pub(crate) have_top: bool,
    pub(crate) have_left: bool,
    pub(crate) edge_filter: bool,
    pub(crate) max_width: i32,
    pub(crate) max_height: i32,
    /// Largest sample value, `(1 << bit_depth) - 1`; AVM clips every directional
    /// output to it (an 8-bit clip mispredicts every 10/12-bit block).
    pub(crate) max_pixel: i32,
    /// Edge-filter type 1: the above or left block is SMOOTH/SMOOTH_V/SMOOTH_H.
    /// Only changes the strength when the TX width + height is <= 32.
    pub(crate) smooth_neighbour: bool,
}

/// Directional predictor for a square block, conformant to the decoder.
pub(crate) fn directional(
    dir: Dir,
    above: &[i32],
    left: &[i32],
    corner: i32,
    spec: &DirectionalSpec,
) -> Vec<f32> {
    let bs = spec.block_size;
    let mut out = vec![0f32; bs * bs];
    directional_into(dir, above, left, corner, spec, &mut out);
    out
}

/// [`directional`] into `dst[..bs*bs]`.
pub(crate) fn directional_into(
    dir: Dir,
    above: &[i32],
    left: &[i32],
    corner: i32,
    spec: &DirectionalSpec,
    dst: &mut [f32],
) {
    let bs = spec.block_size;
    assert!(bs <= 64);
    let dst = &mut dst[..bs * bs];
    let ang = dir.angle() + spec.angle_delta * 3;
    // Specialize the common block sizes, including the padded reference
    // ring (2 * bs + 4), so the full rows and edge filters vectorize.
    match bs {
        4 => predict::<12>(dst, 4, ang, above, left, corner, spec),
        8 => predict::<20>(dst, 8, ang, above, left, corner, spec),
        16 => predict::<36>(dst, 16, ang, above, left, corner, spec),
        32 => predict::<68>(dst, 32, ang, above, left, corner, spec),
        _ => predict::<132>(dst, bs, ang, above, left, corner, spec),
    }
}

fn predict<const N: usize>(
    dst: &mut [f32],
    bs: usize,
    ang: i32,
    above: &[i32],
    left: &[i32],
    corner: i32,
    spec: &DirectionalSpec,
) {
    if ang == 90 || (ang < 90 && !spec.have_top) {
        let (first, rest) = dst.split_at_mut(bs);
        for (d, &v) in first.iter_mut().zip(&above[..bs]) {
            *d = v as f32;
        }
        for row in rest.chunks_exact_mut(bs) {
            row.copy_from_slice(first);
        }
    } else if ang == 180 || (ang > 180 && !spec.have_left) {
        for (row, &v) in dst.chunks_exact_mut(bs).zip(&left[..bs]) {
            row.fill(v as f32);
        }
    } else if ang < 90 {
        single_edge::<false, N>(bs, dst, above, corner, ang, spec);
    } else if ang < 180 {
        z2::<N>(bs, dst, above, left, corner, ang, spec);
    } else {
        single_edge::<true, N>(bs, dst, left, corner, 270 - ang, spec);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn refs(bs: usize, seed: u64) -> (Vec<i32>, Vec<i32>, i32) {
        let mut s = seed;
        let mut nx = || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((s >> 33) % 256) as i32
        };
        (
            (0..2 * bs).map(|_| nx()).collect(),
            (0..2 * bs).map(|_| nx()).collect(),
            nx(),
        )
    }

    #[test]
    fn v_h_are_copies() {
        let (a, l, c) = refs(8, 1);
        let v = directional(
            Dir::V,
            &a,
            &l,
            c,
            &DirectionalSpec {
                angle_delta: 0,
                block_size: 8,
                is_luma: true,
                have_top: true,
                have_left: true,
                edge_filter: true,
                max_width: 8,
                max_height: 8,
                max_pixel: 255,
                smooth_neighbour: false,
            },
        );
        let h = directional(
            Dir::H,
            &a,
            &l,
            c,
            &DirectionalSpec {
                angle_delta: 0,
                block_size: 8,
                is_luma: true,
                have_top: true,
                have_left: true,
                edge_filter: true,
                max_width: 8,
                max_height: 8,
                max_pixel: 255,
                smooth_neighbour: false,
            },
        );
        for r in 0..8 {
            for x in 0..8 {
                assert_eq!(v[r * 8 + x], a[x] as f32);
                assert_eq!(h[r * 8 + x], l[r] as f32);
            }
        }
    }

    #[test]
    fn d45_no_edge_filter_is_exact_diagonal() {
        let (a, l, c) = refs(8, 3);
        let p = directional(
            Dir::D45,
            &a,
            &l,
            c,
            &DirectionalSpec {
                angle_delta: 0,
                block_size: 8,
                is_luma: true,
                have_top: true,
                have_left: false,
                edge_filter: false,
                max_width: 8,
                max_height: 8,
                max_pixel: 255,
                smooth_neighbour: false,
            },
        );
        for r in 0..8 {
            for x in 0..8 {
                assert_eq!(p[r * 8 + x], a[x + r + 1] as f32);
            }
        }
    }

    #[test]
    fn high_bit_depth_prediction_is_not_clipped_to_8_bit() {
        // 10-bit neighbours far above 255: every directional mode must keep them.
        let a = vec![900i32; 16];
        let l = vec![700i32; 16];
        for dir in [Dir::D45, Dir::D135, Dir::D203, Dir::D67] {
            let p = directional(
                dir,
                &a,
                &l,
                800,
                &DirectionalSpec {
                    angle_delta: 0,
                    block_size: 8,
                    is_luma: false,
                    have_top: true,
                    have_left: true,
                    edge_filter: true,
                    max_width: 16,
                    max_height: 16,
                    max_pixel: 1023,
                    smooth_neighbour: false,
                },
            );
            assert!(
                p.iter().all(|&v| (700.0..=900.0).contains(&v)),
                "{dir:?}: {p:?}"
            );
        }
    }
}
