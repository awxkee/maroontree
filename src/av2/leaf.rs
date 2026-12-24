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

use super::*;
use crate::Speed;

#[allow(clippy::too_many_arguments)]
fn fill_scaled_residual(
    dst: &mut [f32],
    src: &[f32],
    src_stride: usize,
    src_y: usize,
    src_x: usize,
    pred: &[f32],
    width: usize,
    height: usize,
    scale: f32,
) {
    let dst_rows = dst.chunks_exact_mut(width);
    let src_rows = rect_rows(src, src_stride, src_y, src_x, width, height);
    let pred_rows = pred.chunks_exact(width);
    for ((dst_row, src_row), pred_row) in dst_rows.zip(src_rows).zip(pred_rows) {
        for ((dst, &src), &pred) in dst_row.iter_mut().zip(src_row).zip(pred_row) {
            *dst = (src - pred) * scale;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn dispatch_intra_pred(
    max_pixel: i32,
    m: usize,
    adelta: i32,
    ab: &[i32],
    lf: &[i32],
    corner: i32,
    have_top: bool,
    have_left: bool,
    max_w: i32,
    max_h: i32,
) -> Vec<f32> {
    let mut out = vec![0f32; 1024];
    dispatch_intra_pred_into(
        max_pixel, m, adelta, ab, lf, corner, have_top, have_left, max_w, max_h, &mut out,
    );
    out
}

/// [`dispatch_intra_pred`] into `out[..1024]`.
#[allow(clippy::too_many_arguments)]
fn dispatch_intra_pred_into(
    max_pixel: i32,
    m: usize,
    adelta: i32,
    ab: &[i32],
    lf: &[i32],
    corner: i32,
    have_top: bool,
    have_left: bool,
    max_w: i32,
    max_h: i32,
    out: &mut [f32],
) {
    use directional::Dir::*;
    let dir = match m {
        1 => return intrapred::smooth_into(32, ab, lf, out),
        2 => return intrapred::smooth_v_into(32, ab, lf, out),
        3 => return intrapred::smooth_h_into(32, ab, lf, out),
        4 => return intrapred::paeth_into(32, ab, lf, corner, out),
        5 => V,
        6 => H,
        7 => D45,
        8 => D135,
        9 => D113,
        10 => D157,
        11 => D203,
        _ => D67,
    };
    directional::directional_into(
        dir,
        ab,
        lf,
        corner,
        &directional::DirectionalSpec {
            angle_delta: adelta,
            block_size: 32,
            is_luma: true,
            have_top,
            have_left,
            edge_filter: true,
            max_width: max_w,
            max_height: max_h,
            max_pixel,
            smooth_neighbour: false,
        },
        out,
    )
}

/// `midx_above` / `midx_left` entry of a leaf coded SMOOTH / SMOOTH_V / SMOOTH_H:
/// no mode-set midx (reads as non-directional), but it selects intra edge-filter
/// type 1 for a directional neighbour (avm `get_filt_type`).
pub(crate) const MIDX_SMOOTH: i32 = -2;

/// Neighbour-array class of a non-directional internal luma mode (0..=4).
pub(crate) fn midx_class(mode: usize) -> i32 {
    if (1..=3).contains(&mode) {
        MIDX_SMOOTH
    } else {
        -1
    }
}

/// A square luma block coded as a single TU (8x8 / 16x16 leaves).
#[derive(Clone, Copy)]
pub(super) struct SquareLumaBlock {
    pub(super) stride: usize,
    pub(super) frame_width: usize,
    pub(super) frame_height: usize,
    pub(super) y: usize,
    pub(super) x: usize,
    pub(super) size: usize,
}

/// A luma intra mode for [`predict_luma_square`]: internal mode index (1 = SMOOTH,
/// 2 = SMOOTH_V, 3 = SMOOTH_H, 4 = PAETH, 5..=12 directional as in
/// `dispatch_intra_pred`), angle delta (directional only) and whether the above or
/// left block is a SMOOTH mode (edge-filter type 1).
#[derive(Clone, Copy)]
pub(super) struct SquareLumaMode {
    pub(super) mode: usize,
    pub(super) angle_delta: i32,
    pub(super) smooth_neighbour: bool,
}

impl SquareLumaMode {
    pub(super) fn nondir(mode: usize) -> Self {
        Self {
            mode,
            angle_delta: 0,
            smooth_neighbour: false,
        }
    }
}

/// Map an internal directional mode index (5..=12) to its direction.
fn dir_of(m: usize) -> directional::Dir {
    use directional::Dir::*;
    match m {
        5 => V,
        6 => H,
        7 => D45,
        8 => D135,
        9 => D113,
        10 => D157,
        11 => D203,
        _ => D67,
    }
}

/// Directional SATD screen for the coded leaves and the probe: rank the 8 nominal
/// angles, then try the angle deltas only around the best few, and return the
/// SATD-best `keep` (mode, angle_delta) pairs, best first. `satd` predicts one
/// candidate and scores it against the source.
pub(crate) fn screen_directional(
    keep: usize,
    deltas: bool,
    refine: usize,
    satd: impl FnMut(usize, i32) -> u64,
) -> Vec<(usize, i32)> {
    ranked_directions(keep, deltas, refine, satd)
        .into_iter()
        .map(|(_, md)| md)
        .collect()
}

/// Preserve the SATDs for callers that merge these finalists with other modes.
fn ranked_directions(
    keep: usize,
    deltas: bool,
    refine: usize,
    satd: impl FnMut(usize, i32) -> u64,
) -> Vec<(u64, (usize, i32))> {
    let mut ranked = Vec::with_capacity(keep);
    rank_directions_into(keep, deltas, refine, satd, &mut ranked);
    ranked
}

fn rank_directions_into(
    keep: usize,
    deltas: bool,
    refine: usize,
    mut satd: impl FnMut(usize, i32) -> u64,
    ranked: &mut Vec<(u64, (usize, i32))>,
) {
    let mut roots = std::array::from_fn::<_, 8, _>(|i| (satd(5 + i, 0), (5 + i, 0)));
    roots.sort_by_key(|&(s, _)| s);
    ranked.clear();
    ranked.extend_from_slice(&roots[..keep.min(8)]);
    if deltas {
        for &(_, (m, _)) in roots.iter().take(refine) {
            for d in [-1, 1, -2, 2, -3, 3] {
                let score = satd(m, d);
                // Equal scores stay in original visit order, just as in a stable sort.
                let i = ranked.partition_point(|&(s, _)| s <= score);
                if i < keep {
                    if ranked.len() == keep {
                        ranked.pop();
                    }
                    ranked.insert(i, (score, (m, d)));
                }
            }
        }
    }
}

#[test]
fn directional_shortlist_preserves_stable_ties() {
    for modulus in [1, 2, 5, 31] {
        let score = |m: usize, d: i32| ((m as i32 * 7 + d * 5).rem_euclid(modulus)) as u64;
        for refine in [0, 2, 8] {
            let mut full: Vec<_> = (5..=12).map(|m| (score(m, 0), (m, 0))).collect();
            full.sort_by_key(|e| e.0);
            for k in 0..refine {
                let (_, (m, _)) = full[k];
                for d in [-1, 1, -2, 2, -3, 3] {
                    full.push((score(m, d), (m, d)));
                }
            }
            full.sort_by_key(|e| e.0);
            assert_eq!(ranked_directions(3, true, refine, score), full[..3]);
        }
    }
}

/// Pack up to three (mode 5..=12, delta -3..=3) picks: count in bits 0-1, then 6
/// bits per pick. 0 = nothing screened.
fn dir8_pack(picks: &[(u64, (usize, i32))]) -> u32 {
    let mut v = picks.len().min(3) as u32;
    for (i, &(_, (m, d))) in picks.iter().take(3).enumerate() {
        v |= ((((m - 5) as u32) << 3) | (d + 3) as u32) << (2 + 6 * i);
    }
    v | 1 << 31
}

fn dir8_unpack(v: u32) -> Option<Vec<(usize, i32)>> {
    (v != 0).then(|| {
        (0..(v & 3) as usize)
            .map(|i| {
                let f = (v >> (2 + 6 * i)) & 63;
                (5 + (f >> 3) as usize, (f & 7) as i32 - 3)
            })
            .collect()
    })
}

/// Top-right / bottom-left reference pixels available to a square block: limited
/// by the tile extent and by this superblock's coded-mi mask (AVM coding order).
pub(super) fn square_edge_px(
    b: &SquareLumaBlock,
    coded: &[u8; 256],
    need_tr: bool,
    need_bl: bool,
) -> (usize, usize) {
    let n = b.size;
    let (mi_row, mi_col, mi_n) = ((b.y >> 2) as i64, (b.x >> 2) as i64, (n >> 2) as i64);
    // Tile extent in mi: ALIGN(dim, 8) >> 2, as the decoder's mi_col_end/mi_row_end.
    let mi_col_end = (((b.frame_width + 7) & !7) >> 2) as i64;
    let mi_row_end = (((b.frame_height + 7) & !7) >> 2) as i64;
    let have_top = b.y > 0;
    let have_left = b.x > 0;
    let xr = (mi_col_end - mi_col - mi_n) << 2;
    let yd = (mi_row_end - mi_row - mi_n) << 2;
    let right_available = mi_col + mi_n < mi_col_end;
    let bottom_available = yd > 0 && mi_row + mi_n < mi_row_end;
    let (r_sb, c_sb) = (mi_row & 15, mi_col & 15);
    let coded_at = |r: i64, c: i64| coded[(r * 16 + c) as usize] != 0;
    let tr_px = if !(need_tr && have_top && right_available) || xr.min(n as i64) <= 0 {
        0
    } else {
        let common = xr.min(n as i64);
        let (tr_row, tr_col) = (r_sb - 1, c_sb + mi_n);
        if tr_row < 0 {
            common
        } else if tr_col >= 16 || !coded_at(tr_row, tr_col) {
            0
        } else {
            let run = (0..mi_n)
                .take_while(|&i| tr_col + i < 16 && coded_at(tr_row, tr_col + i))
                .count();
            ((run as i64) << 2).min(common)
        }
    } as usize;
    let bl_px = if !(need_bl && have_left && bottom_available) || yd.min(n as i64) <= 0 {
        0
    } else {
        let common = yd.min(n as i64);
        let (bl_row, bl_col) = (r_sb + mi_n, c_sb - 1);
        if bl_col < 0 {
            (64 - ((r_sb << 2) + n as i64)).min(common).max(0)
        } else if bl_row >= 16 || !coded_at(bl_row, bl_col) {
            0
        } else {
            let run = (0..mi_n)
                .take_while(|&i| bl_row + i < 16 && coded_at(bl_row + i, bl_col))
                .count();
            ((run as i64) << 2).min(common)
        }
    } as usize;
    (tr_px, bl_px)
}

/// Intra prediction (every mode but DC) for a square block whose TU equals the
/// block. Top-right / bottom-left availability follows avm `has_top_right` /
/// `has_bottom_left` (row_off = col_off = 0) against `coded`, the superblock's
/// coded-mi mask (16x16, row-major). DC is not handled here; callers keep their
/// existing DC predictor.
pub(super) fn predict_luma_square(
    recy: &[f32],
    b: &SquareLumaBlock,
    coded: &[u8; 256],
    lm: SquareLumaMode,
    neutral: f32,
    bit_depth: i32,
) -> Vec<f32> {
    let mut out = vec![0f32; b.size * b.size];
    predict_luma_square_into(recy, b, coded, lm, neutral, bit_depth, &mut out);
    out
}

/// [`predict_luma_square`] into `out[..size*size]`.
pub(super) fn predict_luma_square_into(
    recy: &[f32],
    b: &SquareLumaBlock,
    coded: &[u8; 256],
    lm: SquareLumaMode,
    neutral: f32,
    bit_depth: i32,
    out: &mut [f32],
) {
    let mut refs = SquareRefCache::default();
    predict_luma_square_cached(recy, b, coded, lm, neutral, bit_depth, &mut refs, out);
}

/// A single reference ring serves every mode of a square block. Extensions
/// only change samples beyond the block. SMOOTH reads both, SMOOTH_V and
/// zone 3 only bottom-left, SMOOTH_H and zone 1 only top-right. PAETH and
/// zone 2 use only the unextended edges and the common corner.
#[derive(Default)]
pub(super) struct SquareRefCache {
    refs: Option<SquareRefs>,
}

type SquareRefs = (
    [i32; intrapred::REF_CAP],
    [i32; intrapred::REF_CAP],
    i32,
    usize,
    usize,
);

fn square_refs(recy: &[f32], b: &SquareLumaBlock, coded: &[u8; 256], neutral: f32) -> SquareRefs {
    let n = b.size;
    let have_top = b.y > 0;
    let have_left = b.x > 0;
    let mi_col_end = (((b.frame_width + 7) & !7) >> 2) as i64;
    let mi_row_end = (((b.frame_height + 7) & !7) >> 2) as i64;
    let (tr_px, bl_px) = square_edge_px(b, coded, true, true);
    let avail_above = ((mi_col_end << 2) as usize).saturating_sub(b.x).clamp(1, n);
    let avail_left = ((mi_row_end << 2) as usize).saturating_sub(b.y).clamp(1, n);
    let (ab, lf, corner) = intrapred::build_refs(
        recy,
        &intrapred::IntraRefSpec {
            stride: b.stride,
            y: b.y,
            x: b.x,
            block_size: n,
            have_above: have_top,
            have_left,
            top_right: tr_px,
            bottom_left: bl_px,
            neutral,
            available_above: avail_above,
            available_left: avail_left,
        },
    );
    (ab, lf, corner, tr_px, bl_px)
}

/// [`predict_luma_square_into`] reusing `refs` (only valid for one block and an
/// unchanged `recy` / `coded`).
#[allow(clippy::too_many_arguments)]
pub(super) fn predict_luma_square_cached(
    recy: &[f32],
    b: &SquareLumaBlock,
    coded: &[u8; 256],
    lm: SquareLumaMode,
    neutral: f32,
    bit_depth: i32,
    refs: &mut SquareRefCache,
    out: &mut [f32],
) {
    let mode = lm.mode;
    debug_assert!((1..=12).contains(&mode));
    let n = b.size;
    let have_top = b.y > 0;
    let have_left = b.x > 0;
    let (ab, lf, corner, tr_px, bl_px) = refs
        .refs
        .get_or_insert_with(|| square_refs(recy, b, coded, neutral));
    let (ab, lf): (&[i32], &[i32]) = (&ab[..], &lf[..]);
    let (corner, tr_px, bl_px) = (*corner, *tr_px, *bl_px);
    match mode {
        1 => intrapred::smooth_into(n, ab, lf, out),
        2 => intrapred::smooth_v_into(n, ab, lf, out),
        3 => intrapred::smooth_h_into(n, ab, lf, out),
        4 => intrapred::paeth_into(n, ab, lf, corner, out),
        _ => directional::directional_into(
            dir_of(mode),
            ab,
            lf,
            corner,
            &directional::DirectionalSpec {
                angle_delta: lm.angle_delta,
                block_size: n,
                is_luma: true,
                have_top,
                have_left,
                edge_filter: true,
                max_width: (n + tr_px) as i32,
                max_height: (n + bl_px) as i32,
                max_pixel: (1 << bit_depth) - 1,
                smooth_neighbour: lm.smooth_neighbour,
            },
            out,
        ),
    }
}

/// Source luma plane and its row stride.
#[derive(Clone, Copy)]
pub(super) struct LumaSource<'a> {
    pub(super) plane: &'a [f32],
    pub(super) stride: usize,
}

/// Frame-bounded location of one superblock-sized luma coding region.
#[derive(Clone, Copy)]
pub(super) struct LumaFrameBlock {
    pub(super) frame_width: usize,
    pub(super) frame_height: usize,
    pub(super) y: usize,
    pub(super) x: usize,
}

/// MI-grid-bounded location shared by the split luma-leaf encoders.
#[derive(Clone, Copy)]
pub(super) struct LumaGridBlock {
    pub(super) mi_cols: i64,
    pub(super) mi_rows: i64,
    pub(super) y: usize,
    pub(super) x: usize,
}

/// Transform, quantization and speed state shared by luma mode searches.
#[derive(Clone, Copy)]
pub(super) struct LumaQuantSpec<'a> {
    pub(super) basis: &'a Basis,
    pub(super) qstep: i32,
    pub(super) scan: &'a [u16],
    pub(super) neutral: f32,
    pub(super) quant_context: usize,
    pub(super) rdoq_lambda: f32,
    /// Price luma mode/partition bits in pixel SSE (stills). Video keeps the
    /// historical QTX-scaled lambda until its inter paths are re-tuned.
    pub(super) pixel_lambda: bool,
    pub(super) speed: Speed,
    pub(super) bit_depth: i32,
    /// Candidate pruning enabled for this format: [`PRUNE_PROBE`] (the 8/16
    /// probe codes only the SATD-best candidates), [`PRUNE_LARGE`] (likewise the
    /// 32x32 leaf and the whole-64 search).
    pub(super) prune: u8,
}

pub(super) const PRUNE_PROBE: u8 = 1;
pub(super) const PRUNE_LARGE: u8 = 2;

/// Search options specific to a full 64x64 luma superblock.
#[derive(Clone, Copy)]
pub(super) struct LumaSbSearch {
    pub(super) residual_scale: f32,
    pub(super) allow_directional: bool,
}

/// Geometry and mode state for a frame-bounded 32x32 luma prediction.
#[derive(Clone, Copy)]
pub(super) struct LumaPredictSpec {
    pub(super) stride: usize,
    pub(super) frame_width: usize,
    pub(super) frame_height: usize,
    pub(super) tx_index: usize,
    pub(super) y: usize,
    pub(super) x: usize,
    pub(super) mode: usize,
    pub(super) angle_delta: i32,
    pub(super) neutral: f32,
}

/// Geometry and mode state for one TX_32X32 within a split luma leaf.
#[derive(Clone, Copy)]
pub(super) struct LumaLeafPredictSpec {
    pub(super) stride: usize,
    pub(super) mi_cols: i64,
    pub(super) mi_rows: i64,
    pub(super) block_y: usize,
    pub(super) block_x: usize,
    pub(super) tx_y: usize,
    pub(super) tx_x: usize,
    pub(super) tx_index: usize,
    pub(super) mode: usize,
    pub(super) neutral: f32,
    pub(super) split_leaf: bool,
}

/// Build the prediction block for luma candidate `m` (0=DC, 1=SMOOTH, 4=PAETH)
/// at TX index `i` (raster within the 64x64 SB) and pixel origin `(y0,x0)`.
pub(super) fn predict_luma_into(recy: &[f32], spec: &LumaPredictSpec, out: &mut [f32]) {
    let &LumaPredictSpec {
        stride: pw,
        frame_width: width,
        frame_height: height,
        tx_index: i,
        y: y0,
        x: x0,
        mode: m,
        angle_delta: adelta,
        neutral,
    } = spec;
    if m == 0 {
        out[..1024].fill(crate::av2::helpers::dc_pred_bounded(
            recy, pw, y0, x0, 32, neutral, width, height,
        ));
        return;
    }
    let have_above = y0 > 0;
    let have_left = x0 > 0;
    // Match the decoder's mi grid: mi_cols/mi_rows = ALIGN(dim, 8) >> MI_SIZE_LOG2
    // (av2 aligns the frame to 8 luma px for CDEF, not to the 64-px superblock),
    // so reference-sample availability at partial edge SBs matches tile.mi_col_end.
    let mi_col_end = (((width + 7) & !7) >> 2) as i64;
    let mi_row_end = (((height + 7) & !7) >> 2) as i64;
    let sb_y0 = (y0 / 64) * 64;
    let sb_x0 = (x0 / 64) * 64;
    let mi_row = (sb_y0 >> 2) as i64;
    let mi_col = (sb_x0 >> 2) as i64;
    let (row_off, col_off) = ((y0 - sb_y0) as i64 / 4, (x0 - sb_x0) as i64 / 4);
    let (lx, ly) = ((x0 - sb_x0) as i64, (y0 - sb_y0) as i64); // TX offset px within SB
    let xr = ((mi_col_end - mi_col - 16) << 2) + 32 - lx;
    let yd = ((mi_row_end - mi_row - 16) << 2) + 32 - ly;
    let right_available = (mi_col + col_off + 8) < mi_col_end;
    let bottom_available = (yd > 0) && ((mi_row + row_off + 8) < mi_row_end);
    // top-right: needed by TX 0/1/2 (TX 3 has col_off+txw==block width -> none)
    let tr_ok = matches!(i, 0..=2) && have_above && right_available && xr > 0;
    let tr_px = if tr_ok { xr.min(32).max(0) as usize } else { 0 };
    // bottom-left: only TX 0 (others sit at/under the block's bottom-left edge)
    let bl_ok = i == 0 && have_left && bottom_available && yd > 0;
    let bl_px = if bl_ok {
        (yd.min(32)).max(0) as usize
    } else {
        0
    };
    let avail_above = (((mi_col_end << 2) as usize).saturating_sub(x0))
        .min(32)
        .max(1);
    let avail_left = (((mi_row_end << 2) as usize).saturating_sub(y0))
        .min(32)
        .max(1);
    let (ab, lf, corner) = intrapred::build_refs(
        recy,
        &intrapred::IntraRefSpec {
            stride: pw,
            y: y0,
            x: x0,
            block_size: 32,
            have_above,
            have_left,
            top_right: tr_px,
            bottom_left: bl_px,
            neutral,
            available_above: avail_above,
            available_left: avail_left,
        },
    );
    dispatch_intra_pred_into(
        2 * neutral as i32 - 1,
        m,
        adelta,
        &ab,
        &lf,
        corner,
        have_above,
        have_left,
        32 + tr_px as i32,
        32 + bl_px as i32,
        out,
    )
}

pub(crate) fn part_lambda(qstep: i32, c: f32) -> f32 {
    c * (qstep as f32) * (qstep as f32)
}

#[inline]
fn luma_mode_lambda(rdoq_lambda: f32, qstep: i32, pixel_lambda: bool) -> f32 {
    let level_lambda = rdoq_lambda.max(proj::DEFAULT_RDOQ_LAMBDA);
    if pixel_lambda {
        crate::av2::rd::lambda_from_level(level_lambda, qstep)
    } else {
        level_lambda * (qstep as f32) * (qstep as f32)
    }
}

/// The palette candidate of a `w` x `h` luma block for the leaf coders that
/// price with `quant`'s mode lambda: None when palettes are off for this SB, the
/// block crosses the frame edge or is flat. Deterministic in the source, so a
/// leaf that picked [`palette::PAL_MODE`] re-derives the same palette to emit it.
pub(crate) fn luma_palette(
    source: &LumaSource<'_>,
    frame: (usize, usize),
    y: usize,
    x: usize,
    w: usize,
    h: usize,
    quant: &LumaQuantSpec<'_>,
) -> Option<palette::Palette> {
    if w.max(h) < 16 || !palette::enabled() || y + h > frame.1 || x + w > frame.0 {
        return None;
    }
    let mut src = [0f32; 64 * 64];
    for (d, &v) in src
        .iter_mut()
        .zip(rect_rows(source.plane, source.stride, y, x, w, h).flatten())
    {
        *d = v;
    }
    palette::search(
        &src[..w * h],
        w,
        h,
        quant.bit_depth as u32,
        luma_mode_lambda(quant.rdoq_lambda, quant.qstep, quant.pixel_lambda),
    )
}

fn project_luma_rdoq(
    luma: &Basis,
    resid: &[f32],
    scan: &[u16],
    qc: usize,
    cost: &mut f32,
    lambda: f32,
) -> Vec<f32> {
    if lambda > 0.0 {
        let (l, c) = luma.project_scan_rdoq(resid, scan, |prm, l| {
            coder::rdoq_luma(prm, l, qc, scan, 1024, lambda)
        });
        *cost += c;
        l
    } else {
        let l = luma.project(resid, 0.0);
        *cost += coeff_rate_f32(&l);
        l
    }
}

/// Keep the dense winner until the caller actually needs sparse coefficients.
struct LumaSbResult {
    levels: [Vec<f32>; 4],
    mode: usize,
    delta: i8,
    bits: f32,
}

impl LumaSbResult {
    fn into_coeffs(self) -> ([Vec<Coeff>; 4], usize, i8, f32) {
        (
            self.levels.each_ref().map(|lev| levels_to_coeffs(lev)),
            self.mode,
            self.delta,
            self.bits,
        )
    }
}

/// Whole-block winner of a partition probe with matching coding parameters.
/// The caller must use the same neighbourhood, quantizer and mode search.
pub(super) struct CachedLumaSb {
    result: LumaSbResult,
    recon: Vec<f32>,
}

impl CachedLumaSb {
    pub(super) fn apply(
        self,
        recy: &mut [f32],
        stride: usize,
        y: usize,
        x: usize,
    ) -> ([Vec<Coeff>; 4], usize, i8, f32) {
        put_block(recy, stride, y, x, 64, &self.recon);
        self.result.into_coeffs()
    }
}

pub(super) fn encode_luma_sb(
    recy: &mut [f32],
    source: &LumaSource<'_>,
    block: &LumaFrameBlock,
    quant: &LumaQuantSpec<'_>,
    search: &LumaSbSearch,
) -> ([Vec<Coeff>; 4], usize, i8, f32) {
    search_luma_sb(recy, source, block, quant, search, true).into_coeffs()
}

fn search_luma_sb(
    recy: &mut [f32],
    source: &LumaSource<'_>,
    block: &LumaFrameBlock,
    quant: &LumaQuantSpec<'_>,
    search: &LumaSbSearch,
    keep_levels: bool,
) -> LumaSbResult {
    let &LumaSource {
        plane: yp,
        stride: pw,
    } = source;
    let &LumaFrameBlock {
        frame_width: width,
        frame_height: height,
        y: sb_y,
        x: sb_x,
    } = block;
    let &LumaQuantSpec {
        basis: luma,
        qstep,
        scan,
        neutral,
        quant_context: qc,
        rdoq_lambda,
        pixel_lambda,
        speed,
        bit_depth: bd,
        ..
    } = quant;
    let &LumaSbSearch {
        residual_scale: resid_scale,
        allow_directional: allow_dir,
    } = search;
    static POS: [(usize, usize); 4] = [(0, 0), (0, 32), (32, 0), (32, 32)];
    let mut best_cost = f32::INFINITY;
    let mut best_mode = 0usize;
    let mut best_delta = 0i32;
    let mut best_levels: [Vec<f32>; 4] = Default::default();
    let mut trial_levels: [Vec<f32>; 4] = Default::default();
    let mut best_region = [0f32; 64 * 64];
    // Fast reduces the intra candidate set; non-Full tiers rank candidates with a
    // cheap coeff cost (RDOQ disabled) and re-RDOQ the winner only.
    let base_modes: &[usize] = if speed.reduced_modes() {
        if allow_dir {
            &[0usize, 1, 2, 5, 6, 7, 8, 9, 10, 11, 12]
        } else {
            &[0usize, 1, 2]
        }
    } else if allow_dir {
        &[0usize, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
    } else {
        &[0usize, 1, 2, 3, 4]
    };
    // Nominal angles come first within each mode. Only directional modes
    // can refine the angle in three-degree increments.
    let dir_deltas: &[i32] = if speed.try_angle_deltas() {
        &[0, -1, 1, -2, 2, -3, 3]
    } else {
        &[0]
    };

    let recode = !(speed.per_candidate_rdoq() || rdoq_lambda <= 0.0);
    let search_lambda = if speed.per_candidate_rdoq() {
        rdoq_lambda
    } else {
        0.0
    };
    let mode_lambda = luma_mode_lambda(rdoq_lambda, qstep, pixel_lambda);
    let pal = luma_palette(source, (width, height), sb_y, sb_x, 64, 64, quant)
        .map(|p| (p.pred(), p.bits));
    let mut pblk = [0f32; 1024];
    let mut resid = [0f32; 1024];
    // Basis::project always uses plain EOB truncation, irrespective of any
    // small-block RDOQ setting. Use the same operation with a reused buffer.
    let mut plain = luma.clone();
    plain.rdoq = None;
    let mut encode_mode = |recy: &mut [f32],
                           m: usize,
                           adelta: i32,
                           bound: Option<f32>,
                           levels: &mut [Vec<f32>; 4]|
     -> Option<(f32, f32)> {
        // The final winner-only RDOQ pass needs bits and recon, never SSE.
        let lambda = if bound.is_some() {
            search_lambda
        } else {
            rdoq_lambda
        };
        let save_levels = keep_levels && (!recode || bound.is_none());
        let signal = if m == palette::PAL_MODE {
            pal.as_ref().expect("palette candidate").1
        } else if m >= 5 {
            9.0
        } else if m != 0 {
            6.0
        } else {
            0.0
        };
        let mut cost = 0f32;
        let mut sse = 0f32;
        for (i, &(ty, tx)) in POS.iter().enumerate() {
            let (y0, x0) = (sb_y + ty, sb_x + tx);
            if m == palette::PAL_MODE {
                let pp = &pal.as_ref().expect("palette candidate").0;
                for (dst, src) in pblk
                    .as_chunks_mut::<32>()
                    .0
                    .iter_mut()
                    .zip(rect_rows(pp, 64, ty, tx, 32, 32))
                {
                    dst.copy_from_slice(src);
                }
            } else {
                predict_luma_into(
                    recy,
                    &LumaPredictSpec {
                        stride: pw,
                        frame_width: width,
                        frame_height: height,
                        tx_index: i,
                        y: y0,
                        x: x0,
                        mode: m,
                        angle_delta: adelta,
                        neutral,
                    },
                    &mut pblk,
                );
            }
            fill_scaled_residual(&mut resid, yp, pw, y0, x0, &pblk, 32, 32, resid_scale);
            let lev = &mut levels[if save_levels { i } else { 0 }];
            if lambda > 0.0 {
                cost += luma.project_scan_rdoq_into(&resid, &tables::SCAN, lev, |prm, l| {
                    coder::rdoq_luma(prm, l, qc, scan, 1024, lambda)
                });
            } else {
                plain.project_scan_into(&resid, 0.0, &tables::SCAN, lev);
                cost += coeff_rate_f32(lev);
            }
            // Proxy rates and remaining distortion are nonnegative. The
            // trellis subtracts EOB prices, so wait for its complete rate.
            // Ties retain the incumbent. The next mode overwrites all its
            // intra-block references before reading them.
            if (lambda <= 0.0 || i == 3)
                && mode_lambda.is_finite()
                && mode_lambda >= 0.0
                && bound.is_some_and(|best| {
                    best.is_finite()
                        && crate::av2::rd::rd_cost(sse, cost + signal, mode_lambda) >= best
                })
            {
                return None;
            }
            let rb = reconstruct_luma(&pblk, lev, qstep, scan, bd);
            if bound.is_some() {
                sse += rect_sse_f32(
                    &PlaneRect {
                        plane: yp,
                        stride: pw,
                        y: y0,
                        x: x0,
                    },
                    &PlaneRect {
                        plane: &rb,
                        stride: 32,
                        y: 0,
                        x: 0,
                    },
                    32,
                    32,
                );
            }
            put_block(recy, pw, y0, x0, 32, &rb);
        }
        Some((cost + signal, sse))
    };
    // Screen with SATD in coding order. TU[0] reads only neighbours outside
    // this SB. Each later TU reads edges written by this same candidate.
    let satd_of_mode = |recy: &mut [f32], m: usize, adelta: i32, cutoff: u64| -> u64 {
        let mut satd = 0u64;
        let mut pred = [0f32; 1024];
        for (i, &(ty, tx)) in POS.iter().enumerate() {
            let (y0, x0) = (sb_y + ty, sb_x + tx);
            predict_luma_into(
                recy,
                &LumaPredictSpec {
                    stride: pw,
                    frame_width: width,
                    frame_height: height,
                    tx_index: i,
                    y: y0,
                    x: x0,
                    mode: m,
                    angle_delta: adelta,
                    neutral,
                },
                &mut pred,
            );
            satd += crate::av2::metrics::satd_f32(&yp[y0 * pw + x0..], pw, &pred, 32, 32, 32);
            if satd >= cutoff {
                break;
            }
            // Only the bottom row and right column feed later predictions.
            if ty == 0 {
                let start = (y0 + 31) * pw + x0;
                recy[start..start + 32].copy_from_slice(&pred[31 * 32..]);
            }
            if tx == 0 {
                for (y, row) in pred.as_chunks::<32>().0.iter().enumerate() {
                    recy[(y0 + y) * pw + x0 + 31] = row[31];
                }
            }
        }
        satd
    };
    let keep = if quant.prune & PRUNE_LARGE != 0 || !speed.try_angle_deltas() {
        4
    } else {
        8
    };
    let cands = shortlist_sb_modes(
        base_modes,
        dir_deltas,
        keep,
        quant.prune & PRUNE_PROBE != 0,
        |m, d, cutoff| satd_of_mode(recy, m, d, cutoff),
    );
    let mut best_bits = 0f32;
    for (m, d) in cands
        .into_iter()
        .chain(pal.as_ref().map(|_| (palette::PAL_MODE, 0)))
    {
        let Some((cost, sse)) = encode_mode(recy, m, d, Some(best_cost), &mut trial_levels) else {
            continue;
        };
        let j = crate::av2::rd::rd_cost(sse, cost, mode_lambda);
        if j < best_cost {
            best_cost = j;
            best_bits = cost;
            best_mode = m;
            best_delta = d;
            if !recode {
                if keep_levels {
                    std::mem::swap(&mut trial_levels, &mut best_levels);
                }
                for (dst_row, src_row) in best_region
                    .as_chunks_mut::<64>()
                    .0
                    .iter_mut()
                    .zip(rect_rows(recy, pw, sb_y, sb_x, 64, 64))
                {
                    dst_row.copy_from_slice(src_row);
                }
            }
        }
    }
    if recode {
        (best_bits, _) = encode_mode(recy, best_mode, best_delta, None, &mut trial_levels)
            .expect("unbounded winner pass");
        best_levels = trial_levels;
    } else {
        put_block(recy, pw, sb_y, sb_x, 64, &best_region);
    }
    LumaSbResult {
        levels: best_levels,
        mode: best_mode,
        delta: best_delta as i8,
        bits: best_bits,
    }
}

/// Maintain the same stable top K as a full SATD sort. A nominal direction
/// can be discarded only if it loses both the global and refinement rankings.
fn shortlist_sb_modes(
    modes: &[usize],
    deltas: &[i32],
    keep: usize,
    refine: bool,
    mut score: impl FnMut(usize, i32, u64) -> u64,
) -> Vec<(usize, i32)> {
    let count = modes
        .iter()
        .map(|&m| if m >= 5 { deltas.len() } else { 1 })
        .sum::<usize>();
    let all = || {
        modes.iter().flat_map(|&m| {
            let ds = if m >= 5 { deltas } else { &deltas[..1] };
            ds.iter().map(move |&d| (m, d))
        })
    };
    if count <= keep {
        return all().collect();
    }
    let mut ranked: Vec<(u64, (usize, i32))> = Vec::with_capacity(keep + 1);
    let mut visit = |m, d, root_cutoff| {
        let cutoff = if ranked.len() == keep {
            u64::max(ranked[keep - 1].0, root_cutoff)
        } else {
            u64::MAX
        };
        let s = score(m, d, cutoff);
        let i = ranked.partition_point(|&(v, _)| v <= s);
        if i < keep {
            ranked.insert(i, (s, (m, d)));
            ranked.truncate(keep);
        }
        s
    };
    if refine && deltas.len() > 1 {
        let mut roots = [(u64::MAX, 0usize); 2];
        for &m in modes {
            let s = visit(m, 0, if m >= 5 { roots[1].0 } else { 0 });
            if m >= 5 && s < roots[1].0 {
                roots[1] = (s, m);
                if s < roots[0].0 {
                    roots.swap(0, 1);
                }
            }
        }
        for (_, m) in roots {
            if m >= 5 {
                for &d in &deltas[1..] {
                    visit(m, d, 0);
                }
            }
        }
    } else {
        for (m, d) in all() {
            visit(m, d, 0);
        }
    }
    ranked.into_iter().map(|(_, md)| md).collect()
}

#[test]
fn sb_shortlist_matches_stable_sort_with_ties_and_refinement() {
    let modes: Vec<_> = (0..=12).collect();
    let deltas = [0, -1, 1, -2, 2, -3, 3];
    for refine in [false, true] {
        for keep in [4, 8] {
            for modulus in [1, 3, 7, 31] {
                let satd = |m: usize, d: i32| (m as i32 * 13 + d * 7).rem_euclid(modulus) as u64;
                let mut full = Vec::new();
                for &m in &modes {
                    full.push((m, 0));
                    if !refine && m >= 5 {
                        full.extend(deltas[1..].iter().map(|&d| (m, d)));
                    }
                }
                if refine {
                    let mut roots: Vec<_> = (5..=12).collect();
                    roots.sort_by_key(|&m| satd(m, 0));
                    for &m in &roots[..2] {
                        full.extend(deltas[1..].iter().map(|&d| (m, d)));
                    }
                }
                full.sort_by_key(|&(m, d)| satd(m, d));
                let got = shortlist_sb_modes(&modes, &deltas, keep, refine, |m, d, cutoff| {
                    satd(m, d).min(cutoff)
                });
                assert_eq!(got, full[..keep]);
            }
        }
    }
    let unscreened = shortlist_sb_modes(&[0, 1, 2], &deltas, 4, true, |_, _, _| unreachable!());
    assert_eq!(unscreened, [(0, 0), (1, 0), (2, 0)]);
}

#[allow(clippy::too_many_arguments)]
pub(super) fn predict_luma_leaf32(
    recy: &[f32],
    pw: usize,
    mi_cols: i64,
    _mi_rows: i64,
    sb_y: usize,
    sb_x: usize,
    ti: usize,
    m: usize,
    neutral: f32,
) -> Vec<f32> {
    let (y0, x0) = (sb_y, sb_x + ti * 32);
    if m == 0 {
        return vec![dc_pred(recy, pw, y0, x0, 32, neutral); 1024];
    }
    let have_above = y0 > 0;
    let have_left = x0 > 0;
    let mi_col = (sb_x >> 2) as i64;
    let lx = (ti * 32) as i64;
    let col_off = lx / 4;
    // top-right reference width (px), clamped to 32. Same geometry as predict_luma
    // but with the native column bound.
    let xr = ((mi_cols - mi_col - 16) << 2) + 32 - lx;
    let right_available = (mi_col + col_off + 8) < mi_cols;
    let tr_ok = have_above && right_available && xr > 0;
    let tr_px = if tr_ok { xr.min(32).max(0) as usize } else { 0 };
    let avail_above = ((mi_cols << 2) as usize).saturating_sub(x0).min(32).max(1);
    let avail_left = ((_mi_rows << 2) as usize).saturating_sub(y0).min(32).max(1);
    let (ab, lf, corner) = intrapred::build_refs(
        recy,
        &intrapred::IntraRefSpec {
            stride: pw,
            y: y0,
            x: x0,
            block_size: 32,
            have_above,
            have_left,
            top_right: tr_px,
            bottom_left: 0,
            neutral,
            available_above: avail_above,
            available_left: avail_left,
        },
    );
    dispatch_intra_pred(
        2 * neutral as i32 - 1,
        m,
        0,
        &ab,
        &lf,
        corner,
        have_above,
        have_left,
        32 + tr_px as i32,
        32,
    )
}

pub(super) fn encode_luma_leaf32(
    recy: &mut [f32],
    source: &LumaSource<'_>,
    block: &LumaGridBlock,
    quant: &LumaQuantSpec<'_>,
    dir: Option<LeafDirSearch<'_>>,
) -> ([Vec<Coeff>; 2], usize, i8) {
    let &LumaSource {
        plane: yp,
        stride: pw,
    } = source;
    let &LumaGridBlock {
        mi_cols,
        mi_rows,
        y: sb_y,
        x: sb_x,
    } = block;
    let &LumaQuantSpec {
        basis: luma,
        qstep,
        scan,
        neutral,
        quant_context: qc,
        rdoq_lambda,
        pixel_lambda,
        speed,
        bit_depth: bd,
        ..
    } = quant;
    let mut best_cost = f32::INFINITY;
    let mut best_mode = (0usize, 0i32);
    let mut best_tus: [Vec<Coeff>; 2] = [Vec::new(), Vec::new()];
    let mut best_region = [0f32; 64 * 32];
    let nm = 5;
    let cands: &[usize] = if speed.reduced_modes() {
        &[0usize, 1, 2][..nm.min(3)]
    } else {
        &[0usize, 1, 2, 3, 4][..nm.min(5)]
    };
    let search_lambda = if speed.per_candidate_rdoq() {
        rdoq_lambda
    } else {
        0.0
    };
    // Each TX_32X32 of the leaf predicts as a square 32x32 (directional modes
    // too: no wide-angle remap for square TUs), from the coded-mi mask. Every
    // non-DC mode goes through it: AVM's SMOOTH reads left[bh] / above[bw], one
    // sample past the TU, so the true bottom-left / top-right availability matters
    // (the legacy TU predictor assumes none, right only at the frame's bottom edge).
    let predict_tu = |recy: &[f32], ti: usize, (m, d): (usize, i32)| -> Vec<f32> {
        match dir {
            Some(ds) if m >= 1 => predict_luma_square(
                recy,
                &SquareLumaBlock {
                    stride: pw,
                    frame_width: ds.frame_width,
                    frame_height: ds.frame_height,
                    y: sb_y,
                    x: sb_x + ti * 32,
                    size: 32,
                },
                ds.coded,
                SquareLumaMode {
                    mode: m,
                    angle_delta: d,
                    smooth_neighbour: false,
                },
                neutral,
                bd,
            ),
            _ => predict_luma_leaf32(recy, pw, mi_cols, mi_rows, sb_y, sb_x, ti, m, neutral),
        }
    };
    let encode_mode =
        |recy: &mut [f32], (m, d): (usize, i32), lambda: f32| -> ([Vec<Coeff>; 2], f32, f32) {
            let mut resid = [0f32; 1024];
            let mut cost = 0f32;
            let mut sse = 0f32;
            let mut tus: [Vec<Coeff>; 2] = [Vec::new(), Vec::new()];
            for (ti, tu) in tus.iter_mut().enumerate() {
                let (y0, x0) = (sb_y, sb_x + ti * 32);
                let pblk = predict_tu(recy, ti, (m, d));
                fill_scaled_residual(
                    &mut resid,
                    yp,
                    pw,
                    y0,
                    x0,
                    &pblk,
                    32,
                    32,
                    luma.qstep as f32 / qstep as f32,
                );
                let lev = project_luma_rdoq(luma, &resid, scan, qc, &mut cost, lambda);
                let rb = reconstruct_luma(&pblk, &lev, qstep, scan, bd);
                sse += rect_sse_f32(
                    &PlaneRect {
                        plane: yp,
                        stride: pw,
                        y: y0,
                        x: x0,
                    },
                    &PlaneRect {
                        plane: &rb,
                        stride: 32,
                        y: 0,
                        x: 0,
                    },
                    32,
                    32,
                );
                put_block(recy, pw, y0, x0, 32, &rb);
                *tu = levels_to_coeffs(&lev);
            }
            if m >= 5 {
                cost += 9.0;
            } else if m != 0 {
                cost += 6.0;
            }
            (tus, cost, sse)
        };
    let mut cands: Vec<(usize, i32)> = cands.iter().map(|&m| (m, 0)).collect();
    if let Some(ds) = dir.filter(|_| speed.try_directional()) {
        cands.extend(screen_directional(
            3,
            speed.try_angle_deltas(),
            ds.refine,
            |m, d| {
                (0..2)
                    .map(|ti| {
                        let p = predict_tu(recy, ti, (m, d));
                        crate::av2::metrics::satd_f32(
                            &yp[sb_y * pw + sb_x + ti * 32..],
                            pw,
                            &p,
                            32,
                            32,
                            32,
                        )
                    })
                    .sum()
            },
        ));
    }
    let mode_lambda = luma_mode_lambda(rdoq_lambda, qstep, pixel_lambda);
    for &m in &cands {
        let (tus, rate, sse) = encode_mode(recy, m, search_lambda);
        let j = crate::av2::rd::rd_cost(sse, rate, mode_lambda);
        if j < best_cost {
            best_cost = j;
            best_mode = m;
            best_tus = tus;
            for (dst_row, src_row) in best_region
                .as_chunks_mut::<64>()
                .0
                .iter_mut()
                .zip(rect_rows(recy, pw, sb_y, sb_x, 64, 32))
            {
                dst_row.copy_from_slice(src_row);
            }
        }
    }
    if speed.per_candidate_rdoq() || rdoq_lambda <= 0.0 {
        for (dst_row, src_row) in
            rect_rows_mut(recy, pw, sb_y, sb_x, 64, 32).zip(best_region.as_chunks::<64>().0.iter())
        {
            dst_row.copy_from_slice(src_row);
        }
    } else {
        let (tus, _, _) = encode_mode(recy, best_mode, rdoq_lambda);
        best_tus = tus;
    }
    (best_tus, best_mode.0, best_mode.1 as i8)
}

pub(crate) fn predict_luma_leaf_tu(recy: &[f32], spec: &LumaLeafPredictSpec) -> Vec<f32> {
    let mut out = vec![0.; 1024];
    predict_luma_leaf_tu_into(recy, spec, &mut out);
    out
}

fn predict_luma_leaf_tu_into(recy: &[f32], spec: &LumaLeafPredictSpec, out: &mut [f32]) {
    let &LumaLeafPredictSpec {
        stride: pw,
        mi_cols: mc,
        mi_rows: mr,
        block_y: sb_y,
        block_x: sb_x,
        tx_y: ty,
        tx_x: tx,
        tx_index: i,
        mode: m,
        neutral,
        split_leaf,
    } = spec;
    let (y0, x0) = (sb_y + ty, sb_x + tx);
    if m == 0 {
        return out.fill(dc_pred(recy, pw, y0, x0, 32, neutral));
    }
    let have_above = y0 > 0;
    let have_left = x0 > 0;
    let sb_x0 = (x0 / 64) * 64;
    let sb_y0 = (y0 / 64) * 64;
    let is_right = (x0 - sb_x0) >= 32;
    let is_bottom = (y0 - sb_y0) >= 32;
    let mi_col = (sb_x >> 2) as i64;
    let mi_row = (sb_y >> 2) as i64;
    let (lx, ly) = (tx as i64, ty as i64);
    let (col_off, row_off) = (lx / 4, ly / 4);
    let xr = ((mc - mi_col - 16) << 2) + 32 - lx;
    let yd = ((mr - mi_row - 16) << 2) + 32 - ly;
    // top-right unavailable for the bottom-right leaf; bottom-left only for the top-left leaf.
    // avm has_top_right: top-row leaves (tr_mask_row<0) read above-right from the
    // coded SB row above, so TL and TR both qualify; only bottom-row leaves don't.
    #[allow(clippy::overly_complex_bool_expr)]
    let tr_avail = !(is_right && is_bottom) && !is_bottom && (mi_col + col_off + 8) < mc;
    #[allow(clippy::overly_complex_bool_expr)]
    let bl_avail = !is_right && !is_bottom && (mi_row + row_off + 8) < mr;
    // SMOOTH/SMOOTH_H/D45/D67 need above-right; SMOOTH/SMOOTH_V/D203 need bottom-left.
    let need_tr = matches!(m, 1 | 3 | 7) || m >= 12;
    let need_bl = matches!(m, 1 | 2 | 11);
    let tr_ok = need_tr && matches!(i, 0..=2) && have_above && tr_avail && xr > 0;
    let tr_px = if tr_ok { xr.min(32).max(0) as usize } else { 0 };
    let bl_ok = need_bl
        && i == 0
        && have_left
        && (bl_avail || (split_leaf && is_right && !is_bottom))
        && yd > 0;
    let bl_px = if bl_ok { yd.min(32).max(0) as usize } else { 0 };
    let avail_above = (((mc << 2) as usize).saturating_sub(x0)).min(32).max(1);
    let avail_left = (((mr << 2) as usize).saturating_sub(y0)).min(32).max(1);
    let (ab, lf, corner) = intrapred::build_refs(
        recy,
        &intrapred::IntraRefSpec {
            stride: pw,
            y: y0,
            x: x0,
            block_size: 32,
            have_above,
            have_left,
            top_right: tr_px,
            bottom_left: bl_px,
            neutral,
            available_above: avail_above,
            available_left: avail_left,
        },
    );
    dispatch_intra_pred_into(
        2 * neutral as i32 - 1,
        m,
        0,
        &ab,
        &lf,
        corner,
        have_above,
        have_left,
        32 + tr_px as i32,
        32 + bl_px as i32,
        out,
    )
}

/// Project + trial-code a right-edge 32x64 luma leaf as two stacked TX_32X32
/// (top i=0, bottom i=2). Mirrors `encode_luma_leaf32` but vertical.
pub(super) fn encode_luma_leaf_v32x64(
    recy: &mut [f32],
    source: &LumaSource<'_>,
    block: &LumaGridBlock,
    quant: &LumaQuantSpec<'_>,
    dir: Option<LeafDirSearch<'_>>,
) -> ([Vec<Coeff>; 2], usize, i8) {
    let &LumaSource {
        plane: yp,
        stride: pw,
    } = source;
    let &LumaGridBlock {
        mi_cols: mc,
        mi_rows: mr,
        y: sb_y,
        x: sb_x,
    } = block;
    let &LumaQuantSpec {
        basis: luma,
        qstep,
        scan,
        neutral,
        quant_context: qc,
        rdoq_lambda,
        pixel_lambda,
        speed,
        bit_depth: bd,
        ..
    } = quant;
    let tu_i = [(0usize, 0usize), (32usize, 2usize)]; // (ty, raster-i)
    let mut best_cost = f32::INFINITY;
    let mut best_mode = (0usize, 0i32);
    let mut best_tus: [Vec<Coeff>; 2] = [Vec::new(), Vec::new()];
    let mut best_region = [0f32; 32 * 64];
    let nm = 5;
    let cands: &[usize] = if speed.reduced_modes() {
        &[0usize, 1, 2][..nm.min(3)]
    } else {
        &[0usize, 1, 2, 3, 4][..nm.min(5)]
    };
    let search_lambda = if speed.per_candidate_rdoq() {
        rdoq_lambda
    } else {
        0.0
    };
    // Each TX_32X32 predicts as a square 32x32 (see encode_luma_leaf32).
    let predict_tu = |recy: &[f32], ty: usize, i: usize, (m, d): (usize, i32)| -> Vec<f32> {
        match dir {
            Some(ds) if m >= 1 => predict_luma_square(
                recy,
                &SquareLumaBlock {
                    stride: pw,
                    frame_width: ds.frame_width,
                    frame_height: ds.frame_height,
                    y: sb_y + ty,
                    x: sb_x,
                    size: 32,
                },
                ds.coded,
                SquareLumaMode {
                    mode: m,
                    angle_delta: d,
                    smooth_neighbour: false,
                },
                neutral,
                bd,
            ),
            _ => predict_luma_leaf_tu(
                recy,
                &LumaLeafPredictSpec {
                    stride: pw,
                    mi_cols: mc,
                    mi_rows: mr,
                    block_y: sb_y,
                    block_x: sb_x,
                    tx_y: ty,
                    tx_x: 0,
                    tx_index: i,
                    mode: m,
                    neutral,
                    split_leaf: false,
                },
            ),
        }
    };
    let encode_mode =
        |recy: &mut [f32], (m, d): (usize, i32), lambda: f32| -> ([Vec<Coeff>; 2], f32, f32) {
            let mut resid = [0f32; 1024];
            let mut cost = 0f32;
            let mut sse = 0f32;
            let mut tus: [Vec<Coeff>; 2] = [Vec::new(), Vec::new()];
            for (k, &(ty, i)) in tu_i.iter().enumerate() {
                let (y0, x0) = (sb_y + ty, sb_x);
                let pblk = predict_tu(recy, ty, i, (m, d));
                fill_scaled_residual(
                    &mut resid,
                    yp,
                    pw,
                    y0,
                    x0,
                    &pblk,
                    32,
                    32,
                    luma.qstep as f32 / qstep as f32,
                );
                let lev = project_luma_rdoq(luma, &resid, scan, qc, &mut cost, lambda);
                let rb = reconstruct_luma(&pblk, &lev, qstep, scan, bd);
                sse += rect_sse_f32(
                    &PlaneRect {
                        plane: yp,
                        stride: pw,
                        y: y0,
                        x: x0,
                    },
                    &PlaneRect {
                        plane: &rb,
                        stride: 32,
                        y: 0,
                        x: 0,
                    },
                    32,
                    32,
                );
                put_block(recy, pw, y0, x0, 32, &rb);
                tus[k] = levels_to_coeffs(&lev);
            }
            if m >= 5 {
                cost += 9.0;
            } else if m != 0 {
                cost += 6.0;
            }
            (tus, cost, sse)
        };
    let mut cands: Vec<(usize, i32)> = cands.iter().map(|&m| (m, 0)).collect();
    if let Some(ds) = dir.filter(|_| speed.try_directional()) {
        cands.extend(screen_directional(
            3,
            speed.try_angle_deltas(),
            ds.refine,
            |m, d| {
                tu_i.iter()
                    .map(|&(ty, i)| {
                        let p = predict_tu(recy, ty, i, (m, d));
                        crate::av2::metrics::satd_f32(
                            &yp[(sb_y + ty) * pw + sb_x..],
                            pw,
                            &p,
                            32,
                            32,
                            32,
                        )
                    })
                    .sum()
            },
        ));
    }
    let mode_lambda = luma_mode_lambda(rdoq_lambda, qstep, pixel_lambda);
    for &m in &cands {
        let (tus, rate, sse) = encode_mode(recy, m, search_lambda);
        let j = crate::av2::rd::rd_cost(sse, rate, mode_lambda);
        if j < best_cost {
            best_cost = j;
            best_mode = m;
            best_tus = tus;
            for (dst_row, src_row) in best_region
                .as_chunks_mut::<32>()
                .0
                .iter_mut()
                .zip(rect_rows(recy, pw, sb_y, sb_x, 32, 64))
            {
                dst_row.copy_from_slice(src_row);
            }
        }
    }
    if speed.per_candidate_rdoq() || rdoq_lambda <= 0.0 {
        for (dst_row, src_row) in
            rect_rows_mut(recy, pw, sb_y, sb_x, 32, 64).zip(best_region.as_chunks::<32>().0.iter())
        {
            dst_row.copy_from_slice(src_row);
        }
    } else {
        let (tus, _, _) = encode_mode(recy, best_mode, rdoq_lambda);
        best_tus = tus;
    }
    (best_tus, best_mode.0, best_mode.1 as i8)
}

/// Directional candidates for a coded 32x32 leaf: the superblock's coded-mi mask
/// (top-right / bottom-left availability) and the frame (tile) extent.
#[derive(Clone, Copy)]
pub(super) struct LeafDirSearch<'a> {
    /// Nominal angles whose angle deltas the SATD screen also tries.
    pub(super) refine: usize,
    pub(super) coded: &'a [u8; 256],
    pub(super) frame_width: usize,
    pub(super) frame_height: usize,
}

/// Project + trial-code a corner 32x32 luma leaf as a single TX_32X32 (i=0).
/// With `dir`, the SATD-best directional (mode, angle delta) pairs also get the
/// full RD; returns (coeffs, internal mode, angle delta).
pub(super) fn encode_luma_leaf_s32x32(
    recy: &mut [f32],
    source: &LumaSource<'_>,
    block: &LumaGridBlock,
    quant: &LumaQuantSpec<'_>,
    dir: Option<LeafDirSearch<'_>>,
    forced: Option<(usize, i32)>,
) -> (Vec<Coeff>, usize, i8) {
    let (lev, mode, delta) = search_luma_leaf_s32x32(recy, source, block, quant, dir, forced);
    (levels_to_coeffs(&lev), mode, delta)
}

// A partition probe needs only the rate. Preserve the original sparse
// packing, including the 32-entry reductions and the padded final group.
fn probe_rate32(lev: &[f32]) -> f32 {
    let mut packed = [0.0; 32];
    let mut n = 0;
    let mut bits = 0.0;
    for &v in helpers::active_levels(lev) {
        if v != 0.0 {
            packed[n] = (v as i32).unsigned_abs() as f32;
            n += 1;
            if n == 32 {
                bits += coeff_rate_f32(&packed);
                n = 0;
            }
        }
    }
    if n > 0 {
        packed[n..].fill(0.0);
        bits += coeff_rate_f32(&packed);
    }
    bits
}

#[test]
fn probe_rate32_preserves_sparse_groups() {
    let mut lev = [0f32; 1024];
    for i in 0..=1024 {
        if i > 0 {
            lev[((i - 1) * 283) % 1024] = (i as i32 * 503 % 617 - 308) as f32;
        }
        assert_eq!(
            probe_rate32(&lev).to_bits(),
            coeff_tu_rate_proxy_f32(&levels_to_coeffs(&lev)).to_bits()
        );
    }
}

fn search_luma_leaf_s32x32(
    recy: &mut [f32],
    source: &LumaSource<'_>,
    block: &LumaGridBlock,
    quant: &LumaQuantSpec<'_>,
    dir: Option<LeafDirSearch<'_>>,
    forced: Option<(usize, i32)>,
) -> (Vec<f32>, usize, i8) {
    let &LumaSource {
        plane: yp,
        stride: pw,
    } = source;
    let &LumaGridBlock {
        mi_cols: mc,
        mi_rows: mr,
        y: sb_y,
        x: sb_x,
    } = block;
    let &LumaQuantSpec {
        basis: luma,
        qstep,
        scan,
        neutral,
        quant_context: qc,
        rdoq_lambda,
        pixel_lambda,
        speed,
        bit_depth: bd,
        ..
    } = quant;
    let cands_base: &[usize] = if speed.reduced_modes() {
        &[0usize, 1, 2]
    } else {
        &[0usize, 1, 2, 3, 4]
    };
    let search_lambda = if speed.per_candidate_rdoq() {
        rdoq_lambda
    } else {
        0.0
    };
    // Every candidate predicts from the same neighbourhood: share its edges.
    let square = |ds: LeafDirSearch<'_>| SquareLumaBlock {
        stride: pw,
        frame_width: ds.frame_width,
        frame_height: ds.frame_height,
        y: sb_y,
        x: sb_x,
        size: 32,
    };
    let mut refs = SquareRefCache::default();
    // With unified pruning DC is guaranteed a trial. If every coded reference
    // (including extensions and corner) equals DC, all other intra modes
    // reconstruct identically and cost at least as much. Palette is separate.
    let dc_only = forced.is_none()
        && quant.prune & PRUNE_LARGE != 0
        && dir.is_some_and(|ds| {
            let (top, left, corner, _, _) =
                refs.refs
                    .insert(square_refs(recy, &square(ds), ds.coded, neutral));
            *corner >= 0
                && *corner < 1 << bd
                && top[..64].iter().chain(&left[..64]).all(|v| *v == *corner)
                && dc_pred(recy, pw, sb_y, sb_x, 32, neutral) == *corner as f32
        });
    let mut predict_dir = |recy: &[f32], m: usize, d: i32, out: &mut [f32]| {
        let ds = dir.expect("directional candidate without a dir search");
        predict_luma_square_cached(
            recy,
            &square(ds),
            ds.coded,
            SquareLumaMode {
                mode: m,
                angle_delta: d,
                // TX_32X32: both edge-filter types give the same strengths.
                smooth_neighbour: false,
            },
            neutral,
            bd,
            &mut refs,
            out,
        )
    };
    let pal = if forced.is_none_or(|(m, _)| m == palette::PAL_MODE) {
        luma_palette(
            source,
            (mc as usize * 4, mr as usize * 4),
            sb_y,
            sb_x,
            32,
            32,
            quant,
        )
        .map(|p| (p.pred(), p.bits))
    } else {
        None
    };
    let predict_base = |m, out: &mut [f32]| {
        predict_luma_leaf_tu_into(
            recy,
            &LumaLeafPredictSpec {
                stride: pw,
                mi_cols: mc,
                mi_rows: mr,
                block_y: sb_y,
                block_x: sb_x,
                tx_y: 0,
                tx_x: 0,
                tx_index: 0,
                mode: m,
                neutral,
                split_leaf: true,
            },
            out,
        )
    };
    let mut p = [0f32; 1024];
    // SATD prune (same as encode_luma_sb): this is a single 32x32 TU with no
    // intra-leaf feedback, so every mode's prediction is independent — SATD-rank
    // them (predict-only) and full-encode just the top-K.
    // Unified prune (`prk32` = K): every non-DC candidate, directional ones
    // included, is SATD-ranked together and only the best K are coded.
    let prk32 = if quant.prune & PRUNE_LARGE != 0 { 2 } else { 0 };
    let keep = if prk32 > 0 {
        usize::MAX
    } else if speed.reduced_modes() {
        2
    } else {
        3
    };
    let mut cands = Vec::with_capacity(9);
    if let Some(md) = forced {
        cands.push(md);
    } else if dc_only {
        cands.push((0, 0));
    } else {
        // The unified screen always keeps DC. Score each other mode once,
        // retaining the original nondirectional-before-directional tie order.
        let mut ranked = Vec::with_capacity(8);
        let rank_nondir = prk32 > 0 || cands_base.len() > keep;
        for &m in cands_base {
            if !rank_nondir || (m == 0 && prk32 > 0) {
                cands.push((m, 0));
                continue;
            }
            predict_base(m, &mut p);
            let score = crate::av2::metrics::satd_f32(&yp[sb_y * pw + sb_x..], pw, &p, 32, 32, 32);
            ranked.push((score, (m, 0)));
        }
        if prk32 == 0 {
            ranked.sort_by_key(|&(s, _)| s);
            ranked.truncate(keep);
        }
        if let Some(ds) = dir.filter(|_| speed.try_directional()) {
            ranked.extend(ranked_directions(
                3,
                speed.try_angle_deltas(),
                ds.refine,
                |m, d| {
                    predict_dir(recy, m, d, &mut p);
                    crate::av2::metrics::satd_f32(&yp[sb_y * pw + sb_x..], pw, &p, 32, 32, 32)
                },
            ));
        }
        if prk32 > 0 {
            ranked.sort_by_key(|&(s, _)| s);
            ranked.truncate(prk32);
        }
        cands.extend(ranked.into_iter().map(|(_, md)| md));
    }
    if forced.is_none() && pal.is_some() {
        cands.push((palette::PAL_MODE, 0));
    }
    let mut best_cost = f32::INFINITY;
    let mut best_mode = (0usize, 0i32);
    let mut best_levels = Vec::new();
    let mut best_region = [0f32; 32 * 32];
    let mode_lambda = luma_mode_lambda(rdoq_lambda, qstep, pixel_lambda);
    let recode = !speed.per_candidate_rdoq() && rdoq_lambda > 0.0;
    let scale = luma.qstep as f32 / qstep as f32;
    let mut levels = Vec::new();
    let mut best_prm = [0f32; 1024];
    let mut trimmed = [0f32; 1024];
    let mut resid = [0f32; 1024];
    for &(m, d) in &cands {
        // SATD uses the legacy leaf edges for smooth modes. RD uses the
        // coded-mi mask instead, so those predictions can differ.
        let signal = if m == palette::PAL_MODE {
            let (pred, bits) = pal.as_ref().expect("palette candidate");
            p.copy_from_slice(pred);
            *bits
        } else {
            if m >= 5 || (m >= 1 && dir.is_some()) {
                predict_dir(recy, m, d, &mut p);
            } else {
                predict_base(m, &mut p);
            }
            if m >= 5 {
                9.0
            } else if m != 0 {
                6.0
            } else {
                0.0
            }
        };
        fill_scaled_residual(&mut resid, yp, pw, sb_y, sb_x, &p, 32, 32, scale);
        // Fast and Medium score EOB-trimmed levels but trellis the raw
        // winner. Keep the untrimmed projection and magnitudes, avoiding
        // a second prediction, forward transform and quantization.
        let forward_scan = if search_lambda > 0.0 {
            scan
        } else {
            &tables::SCAN
        };
        let won = luma.project_scan_rdoq_into(&resid, forward_scan, &mut levels, |prm, raw| {
            let (lev, rate): (&[f32], f32) = if search_lambda > 0.0 {
                let r = coder::rdoq_luma(prm, raw, qc, scan, 1024, search_lambda);
                (raw, r)
            } else {
                let trial = if recode {
                    trimmed.copy_from_slice(raw);
                    &mut trimmed[..]
                } else {
                    raw
                };
                proj::rdoq_truncate_eob(trial, prm, proj::RDOQ_EOB_T);
                (&*trial, coeff_rate_f32(trial))
            };
            let rate = rate + signal;
            // The final rate is known, even after negative EOB adjustments.
            // Distortion cannot improve a losing or tied candidate.
            if mode_lambda * rate >= best_cost {
                return false;
            }
            let rb = reconstruct_luma(&p, lev, qstep, scan, bd);
            let sse = rect_sse_f32(
                &PlaneRect {
                    plane: yp,
                    stride: pw,
                    y: sb_y,
                    x: sb_x,
                },
                &PlaneRect {
                    plane: &rb,
                    stride: 32,
                    y: 0,
                    x: 0,
                },
                32,
                32,
            );
            let j = crate::av2::rd::rd_cost(sse, rate, mode_lambda);
            if j < best_cost {
                best_cost = j;
                if recode {
                    best_prm.copy_from_slice(prm);
                    best_region.copy_from_slice(&p);
                } else {
                    best_region.copy_from_slice(&rb);
                }
                true
            } else {
                false
            }
        });
        if won {
            best_mode = (m, d);
            std::mem::swap(&mut levels, &mut best_levels);
        }
    }
    if recode {
        // The proxy uses the canonical 32x32 scan. Preserve the original
        // winner pass for a different scan, or the default DC fallback
        // if an extreme tuning value left no finite winner.
        if best_levels.is_empty() || !std::ptr::eq(scan, tables::SCAN.as_slice()) {
            if best_levels.is_empty() {
                predict_base(0, &mut best_region);
            }
            fill_scaled_residual(&mut resid, yp, pw, sb_y, sb_x, &best_region, 32, 32, scale);
            luma.project_scan_rdoq_into(&resid, scan, &mut best_levels, |prm, raw| {
                coder::rdoq_luma(prm, raw, qc, scan, 1024, rdoq_lambda)
            });
        } else {
            coder::rdoq_luma(&best_prm, &mut best_levels, qc, scan, 1024, rdoq_lambda);
        }
        best_region = reconstruct_luma(&best_region, &best_levels, qstep, scan, bd);
    }
    put_block(recy, pw, sb_y, sb_x, 32, &best_region);
    (best_levels, best_mode.0, best_mode.1 as i8)
}

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct LumaPartitionDecision {
    pub(super) split64: bool,
    pub(super) split32: [bool; 4],
    pub(super) split16: [bool; 16],
    /// Rect leaves of an unsplit node: 0 = NONE, 1 = HORZ pair, 2 = VERT pair.
    /// `rect64` applies when `!split64` (64x32 / 32x64 leaves), `rect32[k]` to an
    /// unsplit 32x32 quadrant (32x16 / 16x32), `rect16[i]` to an unsplit 16x16
    /// (16x8 / 8x16). The partition probe never sets them; real-RD trials do.
    pub(super) rect64: u8,
    pub(super) rect32: [u8; 4],
    pub(super) rect16: [u8; 16],
    /// A free binary partition tree (overrides the fields above when set).
    pub(crate) gtree: Option<GTree>,
    /// The probe's packed directional picks per 8x8 (raster within the SB), reused
    /// by the 8x8 leaf coder; 0 where the probe did not screen.
    pub(crate) dir8: [[u32; 32]; 2],
}

/// A 64x64 luma partition tree in pre-order: 0 = leaf, 1 = HORZ, 2 = VERT (each
/// split node is followed by its two subtrees).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct GTree {
    pub(crate) len: u8,
    pub(crate) codes: [u8; 128],
}

impl GTree {
    pub(crate) fn from_codes(codes: &[u8]) -> Self {
        let mut c = [0u8; 128];
        c[..codes.len()].copy_from_slice(codes);
        GTree {
            len: codes.len() as u8,
            codes: c,
        }
    }

    pub(crate) fn codes(&self) -> &[u8] {
        &self.codes[..self.len as usize]
    }
}

impl LumaPartitionDecision {
    /// The probe's directional picks for the 8x8 at (`dy`, `dx`) within the SB.
    pub(crate) fn dir8_at(&self, dy: usize, dx: usize) -> Option<Vec<(usize, i32)>> {
        let i = (dy / 8) * 8 + dx / 8;
        dir8_unpack(self.dir8[i / 32][i % 32])
    }

    /// Whether the SB codes anything but one whole-64 leaf.
    pub(crate) fn is_tree(&self) -> bool {
        self.split64 || self.rect64 != 0 || self.gtree.is_some_and(|g| g.len > 1)
    }
}

#[derive(Clone, Copy)]
pub(super) struct LumaPartitionSearch<'a> {
    pub(super) quant: LumaQuantSpec<'a>,
    pub(super) sb: LumaSbSearch,
    pub(super) basis16: &'a Basis,
    pub(super) basis8: &'a Basis,
    /// Subsampled leaf coders currently support 16x16 only for boundary residue,
    /// not as a regular interior chroma-reference leaf.
    pub(super) allow_16x16: bool,
    /// 8x8 luma leaves require chroma-reference sharing in subsampled formats.
    /// Keep them out of the search until that syntax is emitted by the leaf coder.
    pub(super) allow_8x8: bool,
    /// The coded 16x16 / 8x8 leaves search the non-directional luma modes (4:2:0),
    /// so the probe's candidates may too; DC-only leaf coders must keep it off.
    pub(super) leaf_modes: bool,
    /// The coded 8x8 leaves also search those modes (4:2:0 only so far); else the
    /// probe's 8x8 candidates stay DC like the leaves they stand for.
    pub(super) leaf_modes8: bool,
    /// Weight on the 8x8 candidates' chroma SSE in the 16x16 split decision.
    pub(super) split8_chroma_weight: f32,
}

/// 4:2:0 chroma state for the partition probe: each candidate leaf size is also
/// charged its chroma cost (DC prediction + projected residual, U+V SSE and
/// heuristic coefficient bits), so the luma-driven tree does not pick shapes whose
/// chroma is expensive. Chroma recon is written as the probe goes (neighbours for
/// later blocks) and restored afterwards.
pub(super) struct ChromaProbe<'a> {
    pub(super) src_u: &'a [f32],
    pub(super) src_v: &'a [f32],
    pub(super) rec_u: &'a mut [f32],
    pub(super) rec_v: &'a mut [f32],
    pub(super) stride: usize,
    /// Bases for 32x32, 16x16, 8x8 and 4x4 chroma TUs (the ones the leaves code with).
    pub(super) bases: [&'a Basis; 4],
    /// 4:4:4: chroma is full resolution. The probe still addresses it in 4:2:0
    /// units (luma / 2); positions and sizes are doubled here, and the whole-64
    /// block is coded as four 32x32 TUs.
    pub(super) full: bool,
}

/// Reused for every luma and chroma candidate of one partition search.
/// Each projection overwrites every scan position, including the zeros.
struct ProbeScratch {
    levels: Vec<f32>,
    ranked: Vec<(u64, (usize, i32))>,
    residual: [f32; 1024],
    reconstruction: [f32; 1024],
}

impl ChromaProbe<'_> {
    /// Code a chroma TU on both planes. Coordinates are in 4:2:0 units.
    fn code(
        &mut self,
        cy: usize,
        cx: usize,
        n: usize,
        quant: &LumaQuantSpec<'_>,
        scratch: &mut ProbeScratch,
    ) -> (f32, f32) {
        let _qm = crate::av2::qm::ChromaScope::new();
        let (cy, cx, n) = self.plane_rect(cy, cx, n);
        debug_assert!(n <= 32);
        let (basis, scan): (&Basis, &[u16]) = match n {
            32 => (self.bases[0], &tables::SCAN),
            16 => (self.bases[1], &SCAN16),
            8 => (self.bases[2], &SCAN8X8),
            _ => (self.bases[3], &crate::av2::coder::SCAN4X4_LOSSY_PACKED),
        };
        let scale = basis.qstep as f32 / quant.qstep as f32;
        let (mut sse, mut bits) = (0.0, 0.0);
        for (src, rec) in [
            (self.src_u, &mut *self.rec_u),
            (self.src_v, &mut *self.rec_v),
        ] {
            let pred = dc_pred_rect(
                rec,
                self.stride,
                cy,
                cx,
                n,
                n,
                quant.neutral,
                quant.bit_depth,
            );
            let resid = &mut scratch.residual[..n * n];
            for (dst, row) in
                resid
                    .chunks_exact_mut(n)
                    .zip(rect_rows(src, self.stride, cy, cx, n, n))
            {
                for (d, &v) in dst.iter_mut().zip(row) {
                    *d = (v - pred) * scale;
                }
            }
            let lev = &mut scratch.levels;
            basis.project_scan_into(resid, 0.0, scan, lev);
            let out = &mut scratch.reconstruction[..n * n];
            itx422::reconstruct_chroma_into(
                pred,
                lev,
                quant.qstep,
                scan,
                n,
                n,
                quant.bit_depth,
                out,
            );
            put_block_rect(rec, self.stride, cy, cx, n, n, out);
            sse += pixel_sse_rounded_block(
                src,
                self.stride,
                cy,
                cx,
                &rec[cy * self.stride + cx..],
                self.stride,
                n,
                n,
            );
            bits += coeff_rate_f32(lev);
        }
        (sse, bits)
    }

    /// Plane position and size of a probe chroma block given in 4:2:0 units.
    fn plane_rect(&self, cy: usize, cx: usize, n: usize) -> (usize, usize, usize) {
        if self.full {
            (2 * cy, 2 * cx, 2 * n)
        } else {
            (cy, cx, n)
        }
    }

    fn save(&self, cy: usize, cx: usize, n: usize, saved: &mut [Vec<f32>; 2]) {
        let (cy, cx, n) = self.plane_rect(cy, cx, n);
        for (dst, plane) in saved.iter_mut().zip([&*self.rec_u, &*self.rec_v]) {
            dst.clear();
            dst.reserve(n * n);
            for row in rect_rows(plane, self.stride, cy, cx, n, n) {
                dst.extend_from_slice(row);
            }
        }
    }

    fn restore(&mut self, cy: usize, cx: usize, n: usize, saved: &[Vec<f32>; 2]) {
        let (cy, cx, n) = self.plane_rect(cy, cx, n);
        put_block_rect(self.rec_u, self.stride, cy, cx, n, n, &saved[0]);
        put_block_rect(self.rec_v, self.stride, cy, cx, n, n, &saved[1]);
    }
}

/// Probe one 8x8 or 16x16 DCT leaf. Within-SB extensions are treated as
/// unavailable. Keep the original scalar-predictor DC reconstruction and the
/// stable mode order (DC wins ties).
#[allow(clippy::too_many_arguments)]
fn probe_square_luma<const AREA: usize>(
    recy: &mut [f32],
    source: &LumaSource<'_>,
    frame: (usize, usize),
    y: usize,
    x: usize,
    basis: &Basis,
    quant: &LumaQuantSpec<'_>,
    lambda: f32,
    leaf_modes: bool,
    dir8: Option<&mut u32>,
    scratch: &mut ProbeScratch,
) -> (f32, f32) {
    let pw = source.stride;
    let n = AREA.isqrt();
    debug_assert!(matches!(AREA, 64 | 256));
    let scan: &[u16] = if n == 16 { &SCAN16 } else { &SCAN8X8 };
    let scale = basis.qstep as f32 / quant.qstep as f32;
    let mut src = [0f32; AREA];
    for (dst, row) in src
        .chunks_exact_mut(n)
        .zip(rect_rows(source.plane, pw, y, x, n, n))
    {
        dst.copy_from_slice(row);
    }
    let sse = |rec: &[f32]| crate::av2::helpers::dist_rounded(&src, n, rec, n, n, n);
    let dc = dc_pred_rect(recy, pw, y, x, n, n, quant.neutral, quant.bit_depth);
    let resid = &mut scratch.residual[..AREA];
    let lev = &mut scratch.levels;
    for (r, &s) in resid.iter_mut().zip(&src) {
        *r = (s - dc) * scale;
    }
    basis.project_scan_into(resid, 0.0, scan, lev);
    let mut dc_rec = [0f32; AREA];
    if n == 16 {
        dc_rec.copy_from_slice(&itx422::reconstruct_luma16(
            &[dc; 256],
            lev,
            quant.qstep,
            &SCAN16,
            quant.bit_depth,
        ));
    } else {
        itx422::reconstruct_chroma_into(
            dc,
            lev,
            quant.qstep,
            scan,
            n,
            n,
            quant.bit_depth,
            &mut dc_rec,
        );
    }
    let mut best = &mut dc_rec[..];
    let mut candidate = &mut scratch.reconstruction[..AREA];
    let mut best_dist = sse(best);
    let mut best_rate = coeff_rate_f32(lev);
    let mut best_cost = crate::av2::rd::rd_cost(best_dist, best_rate, lambda);
    // All distortion terms are nonnegative. Bound first by the mode rate,
    // then by the exact projected rate before paying for the inverse transform.
    let mut code = |pred: &[i32], bits: f32, best_cost: &mut f32| {
        for ((r, &s), &p) in resid.iter_mut().zip(&src).zip(pred) {
            *r = (s - p as f32) * scale;
        }
        basis.project_scan_into(resid, 0.0, scan, lev);
        let r = coeff_rate_f32(lev) + bits;
        if lambda * r >= *best_cost {
            return;
        }
        itx422::reconstruct_chroma_pred_tx_into(
            pred,
            lev,
            quant.qstep,
            scan,
            n,
            n,
            quant.bit_depth,
            0,
            candidate,
        );
        let d = sse(candidate);
        let c = crate::av2::rd::rd_cost(d, r, lambda);
        if c < *best_cost {
            *best_cost = c;
            std::mem::swap(&mut best, &mut candidate);
            best_dist = d;
            best_rate = r;
        }
    };
    // Subsampled callers still need the 8x8 directional picks even if DC wins.
    if leaf_modes && (dir8.is_some() || best_cost > 6.0 * lambda) {
        let block = SquareLumaBlock {
            stride: pw,
            frame_width: frame.0,
            frame_height: frame.1,
            y,
            x,
            size: n,
        };
        let no_coded = [0u8; 256];
        let mut pbuf = [0f32; AREA];
        let mut refs = SquareRefCache::default();
        let mut predict = |lm, out: &mut [f32]| {
            predict_luma_square_cached(
                recy,
                &block,
                &no_coded,
                lm,
                quant.neutral,
                quant.bit_depth,
                &mut refs,
                out,
            )
        };
        let mut nondir_pred = [[0f32; AREA]; 4];
        let prune = quant.prune & PRUNE_PROBE != 0;
        let mut ranked = [(0.0f32, SquareLumaMode::nondir(0)); 7];
        let mut count = 0;
        if best_cost > 6.0 * lambda {
            for (i, (score, lm)) in ranked[..4].iter_mut().enumerate() {
                *lm = SquareLumaMode::nondir(i + 1);
                let pred = &mut nondir_pred[i];
                predict(*lm, pred);
                if prune {
                    *score = crate::av2::metrics::satd_f32(&src, n, pred, n, n, n) as f32;
                }
            }
            count = 4;
        }
        if quant.speed.try_directional() {
            let dir_lm = |mode, angle_delta| SquareLumaMode {
                mode,
                angle_delta,
                smooth_neighbour: false,
            };
            let picked = &mut scratch.ranked;
            rank_directions_into(
                3,
                quant.speed.try_angle_deltas(),
                2,
                |m, d| {
                    predict(dir_lm(m, d), &mut pbuf);
                    crate::av2::metrics::satd_f32(&src, n, &pbuf, n, n, n)
                },
                picked,
            );
            if let Some(out) = dir8 {
                *out = dir8_pack(picked);
            }
            if count > 0 {
                for &(score, (m, d)) in picked.iter() {
                    ranked[count] = (score as f32, dir_lm(m, d));
                    count += 1;
                }
            }
        }
        if prune {
            ranked[..count].sort_by(|a, b| a.0.total_cmp(&b.0));
            count = count.min(2);
        }
        for &(_, lm) in &ranked[..count] {
            let m = lm.mode;
            let bits = if m >= 5 { 9.0 } else { 6.0 };
            if best_cost <= lambda * bits {
                continue;
            }
            let pf = if m <= 4 {
                &nondir_pred[m - 1]
            } else {
                predict(lm, &mut pbuf);
                &pbuf
            };
            let p = pf.map(|v| v as i32);
            code(&p, bits, &mut best_cost);
        }
    }
    // The probe already gathered this block for prediction and scoring.
    if n >= 16
        && palette::enabled()
        && y + n <= frame.1
        && x + n <= frame.0
        && let Some(pal) = palette::search(&src, n, n, quant.bit_depth as u32, lambda)
        && best_cost > lambda * pal.bits
    {
        let p: [i32; AREA] = std::array::from_fn(|i| pal.colors[pal.map[i] as usize] as i32);
        code(&p, pal.bits, &mut best_cost);
    }
    put_block_rect(recy, pw, y, x, n, n, best);
    // Only 16x16 needs the partition metric. The caller scores all four
    // 8x8 children together, using the original row-wise SSE reduction.
    let d = if n == 16 {
        pixel_sse_rounded_block(source.plane, pw, y, x, &recy[y * pw + x..], pw, n, n)
    } else {
        best_dist
    };
    (d, best_rate)
}

pub(super) fn choose_luma_64x64_partition(
    recy: &mut [f32],
    source: &LumaSource<'_>,
    block: &LumaFrameBlock,
    grid: &LumaGridBlock,
    search: &LumaPartitionSearch<'_>,
    chroma: Option<&mut ChromaProbe<'_>>,
) -> LumaPartitionDecision {
    choose_luma_64x64_partition_cached(recy, source, block, grid, search, chroma, false).0
}

pub(super) fn choose_luma_64x64_partition_cached(
    recy: &mut [f32],
    source: &LumaSource<'_>,
    block: &LumaFrameBlock,
    grid: &LumaGridBlock,
    search: &LumaPartitionSearch<'_>,
    mut chroma: Option<&mut ChromaProbe<'_>>,
    cache_whole: bool,
) -> (LumaPartitionDecision, Option<CachedLumaSb>) {
    let quant = &search.quant;
    let pw = source.stride;
    // Flat split-signalling cost. With chroma priced the probe needs none (4:2:0:
    // 5 -> 0 bits is -0.43% SS2 luma-only, -1.26% with chroma); luma-only callers
    // keep 5 (0 bits costs 4:0:0 +0.83%).
    let split_bits = if chroma.is_some() { 0.0 } else { 5.0 };
    // Full-resolution chroma probes never consume the cached 8x8 picks.
    let save_dir8 = !chroma.as_deref().is_some_and(|c| c.full);
    let mut dir8 = [[0u32; 32]; 2];
    let mut saved = [0f32; 64 * 64];
    for (dst, src) in saved
        .as_chunks_mut::<64>()
        .0
        .iter_mut()
        .zip(rect_rows(recy, pw, block.y, block.x, 64, 64))
    {
        dst.copy_from_slice(src);
    }
    let restore = |recy: &mut [f32]| {
        for (dst, src) in
            rect_rows_mut(recy, pw, block.y, block.x, 64, 64).zip(saved.as_chunks::<64>().0.iter())
        {
            dst.copy_from_slice(src);
        }
    };

    let whole = search_luma_sb(recy, source, block, quant, &search.sb, cache_whole);
    let whole_rate = whole.bits;
    let cached = cache_whole.then(|| CachedLumaSb {
        result: whole,
        recon: helpers::copy_rect(recy, pw, block.y, block.x, 64, 64),
    });
    let whole_sse = pixel_sse_rounded_block(
        source.plane,
        pw,
        block.y,
        block.x,
        &recy[block.y * pw + block.x..],
        pw,
        64,
        64,
    );
    restore(recy);
    let mut scratch = ProbeScratch {
        levels: Vec::with_capacity(1024),
        ranked: Vec::with_capacity(3),
        residual: [0.0; 1024],
        reconstruction: [0.0; 1024],
    };
    let mut chroma_saved = [Vec::new(), Vec::new()];
    let mut chroma32_recon = [Vec::new(), Vec::new()];
    let mut chroma16_recon = [Vec::new(), Vec::new()];
    let mut leaf16_recon = [0f32; 16 * 16];
    let mut leaf32_recon = [0f32; 32 * 32];
    let (cy0, cx0) = (block.y / 2, block.x / 2);
    let (mut whole_sse, mut whole_rate) = (whole_sse, whole_rate);
    let mut whole_quads = None;
    if let Some(c) = chroma.as_deref_mut() {
        c.save(cy0, cx0, 32, &mut chroma_saved);
        let (d, r) = if c.full {
            // Whole-64 4:4:4 already codes the four 32x32 chroma TUs in
            // split order. Keep their recon and costs until a split wins
            // and can change a later TU's top or left DC references.
            let mut quads = [(0.0, 0.0); 4];
            let (mut d, mut r) = (0.0, 0.0);
            for (i, cost) in quads.iter_mut().enumerate() {
                *cost = c.code(cy0 + i / 2 * 16, cx0 + i % 2 * 16, 16, quant, &mut scratch);
                d += cost.0;
                r += cost.1;
            }
            whole_quads = Some(quads);
            (d, r)
        } else {
            c.code(cy0, cx0, 32, quant, &mut scratch)
        };
        whole_sse += d;
        whole_rate += r;
    }

    let mut split_rate = 0.0f32;
    let mut split_chroma_sse = 0.0f32;
    let mut split32 = [false; 4];
    let mut split16 = [false; 16];
    // Coded-mi mask of the probe's own decisions (whole quadrants, in coding order)
    // for the 32x32 leaves' top-right / bottom-left availability.
    let mut probe_coded = [0u8; 256];
    for (child, (dy, dx)) in [(0usize, 0usize), (0, 32), (32, 0), (32, 32)]
        .into_iter()
        .enumerate()
    {
        // The 16x16 and 8x8 probes read only top/left references and
        // overwrite the parent in raster order. Save its candidate recon
        // for a possible win, never the untouched interior it replaced.
        let leaf = LumaGridBlock {
            mi_cols: grid.mi_cols,
            mi_rows: grid.mi_rows,
            y: block.y + dy,
            x: block.x + dx,
        };
        // The coded 32x32 leaf searches directional modes when the leaves are
        // equipped; the probe follows with its own coded-quadrant mask.
        let dir32 = (search.leaf_modes).then_some(LeafDirSearch {
            refine: 2,
            coded: &probe_coded,
            frame_width: block.frame_width,
            frame_height: block.frame_height,
        });
        let (levels, mode, _) = search_luma_leaf_s32x32(recy, source, &leaf, quant, dir32, None);
        let rate32 = probe_rate32(&levels);
        let rate32 = rate32
            + if mode == palette::PAL_MODE {
                let frame = (block.frame_width, block.frame_height);
                luma_palette(source, frame, leaf.y, leaf.x, 32, 32, quant).map_or(0.0, |p| p.bits)
            } else if mode >= 5 {
                9.0
            } else if mode != 0 {
                6.0
            } else {
                0.0
            };
        // Cache the 32x32 leaf reconstruction so the not-split branch can restore it
        // instead of re-encoding the identical leaf (rate32 already is its cost).
        for (dst, src) in leaf32_recon
            .as_chunks_mut::<32>()
            .0
            .iter_mut()
            .zip(rect_rows(recy, pw, block.y + dy, block.x + dx, 32, 32))
        {
            dst.copy_from_slice(src);
        }
        let sse32 = pixel_sse_rounded_block(
            source.plane,
            pw,
            block.y + dy,
            block.x + dx,
            &recy[(block.y + dy) * pw + block.x + dx..],
            pw,
            32,
            32,
        );
        let (ccy, ccx) = ((block.y + dy) / 2, (block.x + dx) / 2);
        let (mut sse32, mut rate32) = (sse32, rate32);
        let mut chroma32_sse = 0.0f32;
        if let Some(c) = chroma.as_deref_mut() {
            let (d, r) = if let Some(ref quads) = whole_quads {
                quads[child]
            } else {
                c.code(ccy, ccx, 16, quant, &mut scratch)
            };
            chroma32_sse = d;
            sse32 += d;
            rate32 += r;
            c.save(ccy, ccx, 16, &mut chroma32_recon);
        }

        let mut rate16 = 0.0;
        let mut chroma16_sse = 0.0f32;
        for (sy, sx) in [(0usize, 0usize), (0, 16), (16, 0), (16, 16)] {
            let (y, x) = (block.y + dy + sy, block.x + dx + sx);
            let lambda16 = luma_mode_lambda(quant.rdoq_lambda, quant.qstep, quant.pixel_lambda);
            let (sse16c, rate16c) = probe_square_luma::<256>(
                recy,
                source,
                (block.frame_width, block.frame_height),
                y,
                x,
                search.basis16,
                quant,
                lambda16,
                search.leaf_modes,
                None,
                &mut scratch,
            );
            let mut candidate16_rate = rate16c;
            let mut candidate16_sse = sse16c;
            let (c16y, c16x) = (y / 2, x / 2);
            let mut chroma16 = 0.0f32;
            if let Some(c) = chroma.as_deref_mut() {
                let (d, r) = c.code(c16y, c16x, 8, quant, &mut scratch);
                candidate16_rate += r;
                chroma16 = d;
            }
            candidate16_sse += chroma16;

            let index16 = ((dy + sy) / 16) * 4 + (dx + sx) / 16;
            let mut rate8 = 0.0;
            let mut chroma8_sse = 0.0f32;
            let cost16 = crate::av2::rd::rd_cost(candidate16_sse, candidate16_rate, lambda16);
            if !search.allow_8x8 || (!save_dir8 && cost16 <= 0.0) {
                rate16 += candidate16_rate;
                chroma16_sse += chroma16;
                continue;
            }
            for (dst, row) in leaf16_recon
                .as_chunks_mut::<16>()
                .0
                .iter_mut()
                .zip(rect_rows(recy, pw, y, x, 16, 16))
            {
                dst.copy_from_slice(row);
            }
            if let Some(c) = chroma.as_deref() {
                c.save(c16y, c16x, 8, &mut chroma16_recon);
            }
            'trial8: {
                let lambda8 = lambda16;
                for (ey, ex) in [(0usize, 0usize), (0, 8), (8, 0), (8, 8)] {
                    let i = ((y + ey - block.y) / 8) * 8 + (x + ex - block.x) / 8;
                    let (_, r8) = probe_square_luma::<64>(
                        recy,
                        source,
                        (block.frame_width, block.frame_height),
                        y + ey,
                        x + ex,
                        search.basis8,
                        quant,
                        lambda8,
                        search.leaf_modes8,
                        save_dir8.then_some(&mut dir8[i / 32][i % 32]),
                        &mut scratch,
                    );
                    rate8 += r8;
                    // The 4:4:4 probe returns no 8x8 directional picks.
                    // Once rate alone loses, restore the entire 16x16.
                    if !save_dir8 && lambda8 * (rate8 + split_bits) >= cost16 {
                        break 'trial8;
                    }
                }
                let mut sse8 = pixel_sse_rounded_block(
                    source.plane,
                    pw,
                    y,
                    x,
                    &recy[y * pw + x..],
                    pw,
                    16,
                    16,
                );
                if let Some(c) = chroma.as_deref_mut() {
                    for (ey, ex) in [(0usize, 0usize), (0, 4), (4, 0), (4, 4)] {
                        // Remaining rate and distortion are nonnegative. On
                        // ties the parent wins and replaces the entire region.
                        let d = sse8 + chroma8_sse * search.split8_chroma_weight;
                        if crate::av2::rd::rd_cost(d, rate8 + split_bits, lambda8) >= cost16 {
                            break;
                        }
                        let (d, r) = c.code(c16y + ey, c16x + ex, 4, quant, &mut scratch);
                        chroma8_sse += d;
                        rate8 += r;
                    }
                }
                sse8 += chroma8_sse * search.split8_chroma_weight;
                split16[index16] =
                    crate::av2::rd::rd_cost(sse8, rate8 + split_bits, lambda8) < cost16;
            }
            if split16[index16] {
                rate16 += rate8 + split_bits;
                chroma16_sse += chroma8_sse;
            } else {
                put_block_rect(recy, pw, y, x, 16, 16, &leaf16_recon);
                rate16 += candidate16_rate;
                if let Some(c) = chroma.as_deref_mut() {
                    c.restore(c16y, c16x, 8, &chroma16_recon);
                }
                chroma16_sse += chroma16;
            }
        }
        let sse16 = pixel_sse_rounded_block(
            source.plane,
            pw,
            block.y + dy,
            block.x + dx,
            &recy[(block.y + dy) * pw + block.x + dx..],
            pw,
            32,
            32,
        ) + chroma16_sse;
        let lambda = luma_mode_lambda(quant.rdoq_lambda, quant.qstep, quant.pixel_lambda);
        split32[child] = search.allow_16x16
            && crate::av2::rd::rd_cost(sse16, rate16 + split_bits, lambda)
                < crate::av2::rd::rd_cost(sse32, rate32, lambda);
        if split32[child] {
            whole_quads = None;
            split_rate += rate16 + split_bits;
            split_chroma_sse += chroma16_sse;
        } else {
            // Not split: restore the cached 32x32 leaf recon (no re-encode).
            put_block(recy, pw, block.y + dy, block.x + dx, 32, &leaf32_recon);
            split_rate += rate32;
            if let Some(c) = chroma.as_deref_mut() {
                c.restore(ccy, ccx, 16, &chroma32_recon);
            }
            split_chroma_sse += chroma32_sse;
        }
        for r in dy / 4..dy / 4 + 8 {
            probe_coded[r * 16 + dx / 4..r * 16 + dx / 4 + 8].fill(1);
        }
    }
    let split_sse = split_chroma_sse
        + pixel_sse_rounded_block(
            source.plane,
            pw,
            block.y,
            block.x,
            &recy[block.y * pw + block.x..],
            pw,
            64,
            64,
        );
    restore(recy);
    if let Some(c) = chroma {
        c.restore(cy0, cx0, 32, &chroma_saved);
    }

    split_rate += split_bits;
    let lambda = luma_mode_lambda(quant.rdoq_lambda, quant.qstep, quant.pixel_lambda);
    let decision = LumaPartitionDecision {
        split64: crate::av2::rd::rd_cost(split_sse, split_rate, lambda)
            < crate::av2::rd::rd_cost(whole_sse, whole_rate, lambda),
        split32,
        split16,
        dir8,
        ..Default::default()
    };
    (decision, if decision.split64 { None } else { cached })
}
