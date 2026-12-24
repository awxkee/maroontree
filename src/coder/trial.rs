/*
 * Copyright (c) Radzivon Bartoshyk 10/2026. All rights reserved.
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

// Real-R-D (trial-encode) partition decision.
//
// The proxy partition decisions (`choose_rect32`, `partition_choice_16`)
// price a SPLIT candidate's later children from reconstruction that is still
// zero-filled, so one big DC block swallows the hard edges of illustrations
// (see the 2026-10 partition-proxy audits). This module instead CODES both
// legs of a NONE-vs-SPLIT node for real — children included, each with its
// own lower-level decision — into scratch state, measures the real symbol
// stream and the real reconstruction error, keeps the cheaper leg's state and
// commits its symbols to the live entropy coder.
//
// Determinism contract (`-t1 == -tN`): the legs encode into a semantic-token
// sink keyed by a slot-tagged CDF copy (exactly what the wavefront workers
// do), rate is priced against the immutable decision snapshot `dec_cdfs`,
// and the winner's tokens are replayed into the range coder or appended to
// an enclosing capture. Nothing here reads adaptive CDF probabilities.
//
// State contract: everything `decode_sb` mutates for one square node is
// region-local (the block's own recon rectangle, its own above/left context
// segments, its own map cells) plus a few scalars; `CodingCtx::snapshot_region` captures
// exactly that and debug builds assert the restore against a full clone.
// The epoch-stamped R-D memos are kept valid by rewinding the emit epoch to
// its pre-trial value after a restore and purging every entry stamped later.

/// Placement of the square node a trial snapshot covers.
#[derive(Clone, Copy)]
struct SnapRegion {
    x8: usize,
    y8: usize,
    sz8: usize,
    /// Luma plane width (stride of the luma-grid maps).
    w: usize,
    /// Chroma plane width.
    cw: usize,
    /// Chroma (horizontal, vertical) subsampling shifts.
    sub: (usize, usize),
}

impl SnapRegion {
    /// Plane `p`'s (x, y, width, height) of the node, in that plane's samples.
    #[inline]
    fn plane_rect(&self, p: usize) -> (usize, usize, usize, usize) {
        let (sx, sy) = if p == 0 { (0, 0) } else { self.sub };
        let (px, py, dim) = (self.x8 * 8, self.y8 * 8, self.sz8 * 8);
        (px >> sx, py >> sy, dim >> sx, dim >> sy)
    }
}

#[inline]
fn region_1d<T: Clone>(dst: &mut Vec<T>, src: &[T], a: usize, n: usize) {
    let row = &src[a.min(src.len())..(a + n).min(src.len())];
    if dst.len() == row.len() {
        dst.clone_from_slice(row);
    } else {
        dst.clear();
        dst.extend_from_slice(row);
    }
}

#[inline]
fn restore_1d<T: Clone>(v: &mut [T], a: usize, saved: &[T]) {
    if !saved.is_empty() {
        v[a..a + saved.len()].clone_from_slice(saved);
    }
}

#[inline]
fn region_2d<T: Copy>(dst: &mut Vec<T>, src: &[T], stride: usize, x: usize, y: usize, w: usize, h: usize) {
    dst.clear();
    dst.reserve(w * h);
    for r in 0..h {
        dst.extend_from_slice(&src[(y + r) * stride + x..][..w]);
    }
}

#[inline]
fn restore_2d<T: Clone>(v: &mut [T], stride: usize, x: usize, y: usize, w: usize, saved: &[T]) {
    if w == 0 {
        return;
    }
    for (r, row) in saved.chunks_exact(w).enumerate() {
        v[(y + r) * stride + x..][..w].clone_from_slice(row);
    }
}

impl CodingCtx {
    /// An empty snapshot has storage for the same fields as a live
    /// context. Keep the buffers when a trial finishes, including the
    /// nested palette storage on consecutive trials of the same size.
    fn empty_snapshot(&self) -> Box<Self> {
        Box::new(Self {
            quant: self.quant,
            cquant: self.cquant,
            cdef_point_marked: self.cdef_point_marked,
            aq: self.aq.clone(),
            lr_ref_h: self.lr_ref_h,
            lr_ref_v: self.lr_ref_v,
            recon: Default::default(),
            a_coef: Default::default(),
            l_coef: Default::default(),
            a_tx: Vec::new(),
            l_tx: Vec::new(),
            a_skip: Vec::new(),
            l_skip: Vec::new(),
            a_mode: Vec::new(),
            l_mode: Vec::new(),
            a_uv_mode: Vec::new(),
            l_uv_mode: Vec::new(),
            a_palette: Vec::new(),
            l_palette: Vec::new(),
            a_palette_uv: Vec::new(),
            l_palette_uv: Vec::new(),
            a_part: Vec::new(),
            l_part: Vec::new(),
            ibc_mv: Vec::new(),
            maps: BlockMaps::default(),
        })
    }

    fn snapshot_region(&self, r: &SnapRegion, dst: &mut Self) {
        let (x8, y8, sz8) = (r.x8, r.y8, r.sz8);
        let (x4, y4, n4) = (x8 * 2, y8 * 2, sz8 * 2);
        dst.quant = self.quant;
        dst.cquant = self.cquant;
        dst.cdef_point_marked = self.cdef_point_marked;
        dst.aq = self.aq.clone();
        dst.lr_ref_h = self.lr_ref_h;
        dst.lr_ref_v = self.lr_ref_v;
        for p in 0..3 {
            let (bx, by, bw, bh) = r.plane_rect(p);
            if self.recon[p].is_empty() {
                dst.recon[p].clear();
            } else {
                let pw = if p == 0 { r.w } else { r.cw };
                let ph = self.recon[p].len() / pw;
                region_2d(&mut dst.recon[p], &self.recon[p], pw, bx, by, bw.min(pw - bx), bh.min(ph - by));
            }
            region_1d(&mut dst.a_coef[p], &self.a_coef[p], bx / 4, bw / 4);
            region_1d(&mut dst.l_coef[p], &self.l_coef[p], by / 4, bh / 4);
        }
        region_1d(&mut dst.a_tx, &self.a_tx, x4, n4);
        region_1d(&mut dst.l_tx, &self.l_tx, y4, n4);
        region_1d(&mut dst.a_skip, &self.a_skip, x4, n4);
        region_1d(&mut dst.l_skip, &self.l_skip, y4, n4);
        region_1d(&mut dst.a_mode, &self.a_mode, x4, n4);
        region_1d(&mut dst.l_mode, &self.l_mode, y4, n4);
        region_1d(&mut dst.a_uv_mode, &self.a_uv_mode, x4, n4);
        region_1d(&mut dst.l_uv_mode, &self.l_uv_mode, y4, n4);
        region_1d(&mut dst.a_palette, &self.a_palette, x4, n4);
        region_1d(&mut dst.l_palette, &self.l_palette, y4, n4);
        region_1d(&mut dst.a_palette_uv, &self.a_palette_uv, x4, n4);
        region_1d(&mut dst.l_palette_uv, &self.l_palette_uv, y4, n4);
        region_1d(&mut dst.a_part, &self.a_part, x8, sz8);
        region_1d(&mut dst.l_part, &self.l_part, y8, sz8);
        let s4 = r.w / 4;
        let s8 = r.w.div_ceil(8);
        if self.ibc_mv.is_empty() {
            dst.ibc_mv.clear();
        } else {
            region_2d(&mut dst.ibc_mv, &self.ibc_mv, s4, x4, y4, n4, n4);
        }
        let (a, b) = (&mut dst.maps, &self.maps);
        region_2d(&mut a.blk4, &b.blk4, s4, x4, y4, n4, n4);
        region_2d(&mut a.blk4h, &b.blk4h, s4, x4, y4, n4, n4);
        region_2d(&mut a.blk4v, &b.blk4v, s4, x4, y4, n4, n4);
        region_2d(&mut a.blk4t, &b.blk4t, s4, x4, y4, n4, n4);
        region_2d(&mut a.pblk4, &b.pblk4, s4, x4, y4, n4, n4);
        region_2d(&mut a.pblk4h, &b.pblk4h, s4, x4, y4, n4, n4);
        region_2d(&mut a.pblk4v, &b.pblk4v, s4, x4, y4, n4, n4);
        region_2d(&mut a.pblk4t, &b.pblk4t, s4, x4, y4, n4, n4);
        region_2d(&mut a.skip8, &b.skip8, s8, x8, y8, sz8, sz8);
    }

    /// Write a [`CodingCtx::snapshot_region`] of the same region back.
    fn restore_region(&mut self, r: &SnapRegion, s: &CodingCtx) {
        // Exhaustive on purpose: see `snapshot_region`.
        let CodingCtx {
            quant,
            cquant,
            cdef_point_marked,
            aq,
            lr_ref_h,
            lr_ref_v,
            recon,
            a_coef,
            l_coef,
            a_tx,
            l_tx,
            a_skip,
            l_skip,
            a_mode,
            l_mode,
            a_uv_mode,
            l_uv_mode,
            a_palette,
            a_palette_uv,
            l_palette,
            l_palette_uv,
            a_part,
            l_part,
            ibc_mv,
            maps:
                BlockMaps {
                    blk4,
                    blk4h,
                    blk4v,
                    blk4t,
                    pblk4,
                    pblk4h,
                    pblk4v,
                    pblk4t,
                    skip8,
                },
        } = s;
        let (x8, y8, sz8) = (r.x8, r.y8, r.sz8);
        let (x4, y4, n4) = (x8 * 2, y8 * 2, sz8 * 2);
        self.quant = *quant;
        self.cquant = *cquant;
        self.cdef_point_marked = *cdef_point_marked;
        self.aq = aq.clone();
        self.lr_ref_h = *lr_ref_h;
        self.lr_ref_v = *lr_ref_v;
        for p in 0..3 {
            let (bx, by, bw, _) = r.plane_rect(p);
            if !self.recon[p].is_empty() {
                let pw = if p == 0 { r.w } else { r.cw };
                restore_2d(&mut self.recon[p], pw, bx, by, bw.min(pw - bx), &recon[p]);
            }
            restore_1d(&mut self.a_coef[p], bx / 4, &a_coef[p]);
            restore_1d(&mut self.l_coef[p], by / 4, &l_coef[p]);
        }
        restore_1d(&mut self.a_tx, x4, a_tx);
        restore_1d(&mut self.l_tx, y4, l_tx);
        restore_1d(&mut self.a_skip, x4, a_skip);
        restore_1d(&mut self.l_skip, y4, l_skip);
        restore_1d(&mut self.a_mode, x4, a_mode);
        restore_1d(&mut self.l_mode, y4, l_mode);
        restore_1d(&mut self.a_uv_mode, x4, a_uv_mode);
        restore_1d(&mut self.l_uv_mode, y4, l_uv_mode);
        restore_1d(&mut self.a_palette, x4, a_palette);
        restore_1d(&mut self.a_palette_uv, x4, a_palette_uv);
        restore_1d(&mut self.l_palette, y4, l_palette);
        restore_1d(&mut self.l_palette_uv, y4, l_palette_uv);
        restore_1d(&mut self.a_part, x8, a_part);
        restore_1d(&mut self.l_part, y8, l_part);
        let s4 = r.w / 4;
        let s8 = r.w.div_ceil(8);
        if !self.ibc_mv.is_empty() {
            restore_2d(&mut self.ibc_mv, s4, x4, y4, n4, ibc_mv);
        }
        let m = &mut self.maps;
        restore_2d(&mut m.blk4, s4, x4, y4, n4, blk4);
        restore_2d(&mut m.blk4h, s4, x4, y4, n4, blk4h);
        restore_2d(&mut m.blk4v, s4, x4, y4, n4, blk4v);
        restore_2d(&mut m.blk4t, s4, x4, y4, n4, blk4t);
        restore_2d(&mut m.pblk4, s4, x4, y4, n4, pblk4);
        restore_2d(&mut m.pblk4h, s4, x4, y4, n4, pblk4h);
        restore_2d(&mut m.pblk4v, s4, x4, y4, n4, pblk4v);
        restore_2d(&mut m.pblk4t, s4, x4, y4, n4, pblk4t);
        restore_2d(&mut m.skip8, s8, x8, y8, sz8, skip8);
    }
}

impl<'a> LossyTile<'a> {
    /// Bitmask of square-node sizes (in 8px units: 8 = 64x64, 4 = 32x32,
    /// 2 = 16x16) whose NONE-vs-SPLIT choice is made by trial encoding.
    #[inline]
    fn trial_levels(&self) -> u32 {
        let t = crate::tuning::get();
        let mut m = t.trial_part;
        if self.cfg.speed == Speed::ExtraSlow {
            m |= t.trial_part_xslow;
        } else if self.cfg.refine_edges() {
            // The variance proxy misses the cost of quantizing a thin
            // contour across an otherwise smooth block. Compare real coding
            // of NONE vs SPLIT at 16x16, and at 32x32 on Slow.
            m |= match self.cfg.speed {
                Speed::Medium => 2,
                Speed::Slow => 2 | 4,
                _ => 0,
            };
        }
        m
    }

    /// Rect legs in the 16x16 trial: the study knob, or the ExtraSlow package.
    #[inline]
    fn trial_rect_on(&self) -> bool {
        let t = crate::tuning::get();
        t.trial_rect || (self.cfg.speed == Speed::ExtraSlow && t.trial_rect_xslow)
    }

    /// Effective `trial_rect_sse_gate` (study knob first, else the ExtraSlow
    /// package value at that tier).
    #[inline]
    fn trial_sse_gate(&self) -> u32 {
        let t = crate::tuning::get();
        if t.trial_rect_sse_gate != 0 {
            t.trial_rect_sse_gate
        } else if self.cfg.speed == Speed::ExtraSlow && t.trial_rect_xslow {
            t.trial_rect_sse_gate_xslow
        } else {
            0
        }
    }

    /// Effective `trial_struct_k` (same precedence).
    #[inline]
    fn trial_struct_k(&self) -> f64 {
        let t = crate::tuning::get();
        if t.trial_struct_k > 0.0 {
            t.trial_struct_k as f64
        } else if self.cfg.speed == Speed::ExtraSlow && t.trial_rect_xslow {
            t.trial_struct_k_xslow as f64
        } else {
            0.0
        }
    }

    /// Whether the node of size `sz8` at this call takes the trial path:
    /// enabled for the level, chroma present (mono has no whole-32/16
    /// emitters), and no fixed-size short circuit. The caller additionally skips a node whose partition is
    /// already forced.
    #[inline]
    fn trial_level_on(&self, sz8: usize) -> bool {
        self.trial_levels() & sz8 as u32 != 0
            && !self.cfg.is_mono()
            && crate::tuning::fixed_size(self.cfg.speed) == 0
    }

    /// Whether a proxy verdict is one the trial re-decides under `trial_gate`
    /// (non-square and IntraBC verdicts always stand).
    #[inline]
    fn trial_may_overturn(proxy: Part16, gate: u32) -> bool {
        match proxy {
            Part16::None => gate != 2,
            Part16::Split => gate != 1 && gate != 3,
            _ => false,
        }
    }

    /// Gate 3 at the 16x16 node: a proxy SPLIT verdict is re-decided against
    /// the rect legs only (NONE was already rejected by the proxy).
    #[inline]
    fn trial_rect_vs_split(&self, proxy: Part16, gate: u32, sz8: usize) -> bool {
        gate == 3 && sz8 == 2 && proxy == Part16::Split && self.trial_rect_on()
    }

    /// Relative margin between two proxy leg costs (`trial_margin` axis);
    /// INFINITY when either leg is pruned, so the proxy verdict stands.
    #[inline]
    fn proxy_margin(a: f32, b: f32) -> f32 {
        if a.is_finite() && b.is_finite() {
            (a - b).abs() / a.min(b).max(f32::EPSILON)
        } else {
            f32::INFINITY
        }
    }

    /// Proxy-margin gate (`trial_margin`, 0 = off): trial only where the
    /// proxy's relative NONE-vs-SPLIT margin is below the knob.
    #[inline]
    fn trial_margin_ok(&self, margin: f32, px: usize, py: usize, dim: usize) -> bool {
        let t = crate::tuning::get();
        let m = t.trial_margin;
        if m <= 0.0 || margin < m {
            return true;
        }
        if margin.is_finite() {
            return false;
        }
        match t.trial_margin_pruned {
            0 => true,
            1 => false,
            _ => self.trial_src_gate_std(px, py, dim, t.trial_margin_edge, 0.0),
        }
    }

    /// At fine quantization an abrupt step is expensive to code across a
    /// whole 32x32. At 16x16 keep both squares, but omit the axis-aligned
    /// rectangles on oblique contours in 4:2:0. Full-resolution chroma
    /// still benefits from separate rectangular predictions.
    #[inline]
    fn prune_contour_trial(&self, px: usize, py: usize, dim: usize) -> bool {
        debug_assert!(dim == 16 || dim == 32);
        if self.cfg.speed != Speed::ExtraSlow || !self.cfg.refine_edges() || !self.top_band()
            || !(self.cfg.is_420() || (dim == 32 && self.cfg.is_444()))
        {
            return false;
        }
        // Count interior samples with contrast in both directions. Straight
        // edges and isolated corners retain the full rectangle search.
        let mut oblique = 0;
        let scale = 1u16 << (self.cfg.bd - 8);
        let stride = self.cfg.w;
        let src = &self.cfg.src[0];
        for y in py + 1..py + dim - 1 {
            let start = y * stride + px;
            let row = &src[start..start + dim];
            let above = &src[start - stride..start - stride + dim];
            for x in 1..dim - 1 {
                let dx = row[x].abs_diff(row[x - 1]);
                let dy = row[x].abs_diff(above[x]);
                if dim == 32 {
                    if dx.max(dy) >= 96 * scale {
                        return true;
                    }
                } else if dx.min(dy) > 16 * scale {
                    oblique += 1;
                    if oblique == 4 {
                        return true;
                    }
                }
            }
        }
        false
    }

    /// On sparse-edge artwork, a 32x32 transform rarely wins if at least
    /// half the 8x8 cells have strong contrast. Use the frame classifier's
    /// standard deviation threshold of 20 in 8-bit units. This is a search
    /// heuristic, unlike the exact bound used after each split child.
    fn dense_contours32(&self, px: usize, py: usize) -> bool {
        let cutoff = (64 * 64 * 20 * 20i64) << (2 * (self.cfg.bd - 8));
        let mut strong = 0;
        for i in 0..16 {
            let x = px + (i % 4) * 8;
            let y = py + (i / 4) * 8;
            let (sum, sq) = block_moments_i32(&self.cfg.src[0], self.cfg.w, x, y, 8, 8);
            if 64 * sq - sum * sum >= cutoff {
                strong += 1;
                if strong == 8 {
                    return true;
                }
            }
        }
        false
    }

    /// Source gate (`trial_edge_hi` / `trial_edge_lo`): see the knobs.
    fn trial_src_gate(&self, px: usize, py: usize, dim: usize) -> bool {
        let t = crate::tuning::get();
        let mut hi = t.trial_edge_hi;
        if self.cfg.refine_edges() {
            let scale = match self.cfg.speed {
                Speed::Fast => 1.0,
                Speed::Medium => 1.5,
                Speed::Slow => 0.75,
                Speed::ExtraSlow => 0.375,
            };
            hi *= scale * (1 << (self.cfg.bd - 8)) as f32;
        }
        self.trial_src_gate_std(px, py, dim, hi, t.trial_edge_lo)
    }

    /// [`Self::trial_src_gate`] with explicit std thresholds.
    fn trial_src_gate_std(&self, px: usize, py: usize, dim: usize, edge_hi: f32, edge_lo: f32) -> bool {
        if edge_hi <= 0.0 {
            return true;
        }
        let (hi, lo) = (edge_hi * edge_hi, edge_lo * edge_lo);
        let (bw, bh) = (dim.min(self.cfg.w.saturating_sub(px)), dim.min(self.cfg.h.saturating_sub(py)));
        let (mut any_hi, mut any_lo) = (false, edge_lo <= 0.0);
        for y in (0..bh).step_by(8) {
            for x in (0..bw).step_by(8) {
                let (w, h) = ((bw - x).min(8), (bh - y).min(8));
                let (sum, sum_sq) = block_moments_i32(&self.cfg.src[0], self.cfg.w, px + x, py + y, w, h);
                let cnt = (w * h) as f32;
                let mean = sum as f32 / cnt;
                let var = (sum_sq as f32 / cnt - mean * mean).max(0.0);
                any_hi |= var >= hi;
                any_lo |= var <= lo;
                if any_hi && any_lo {
                    return true;
                }
            }
        }
        false
    }

    #[inline]
    fn plane_shift(&self, p: usize) -> (usize, usize) {
        if p == 0 {
            (0, 0)
        } else {
            (self.cfg.chroma.sub_x(), self.cfg.chroma.sub_y())
        }
    }

    #[inline]
    fn snap_region(&self, x8: usize, y8: usize, sz8: usize) -> SnapRegion {
        SnapRegion {
            x8,
            y8,
            sz8,
            w: self.cfg.w,
            cw: self.cfg.cw,
            sub: (self.cfg.chroma.sub_x(), self.cfg.chroma.sub_y()),
        }
    }

    fn trial_snapshot(&mut self, x8: usize, y8: usize, sz8: usize) -> Box<CodingCtx> {
        let mut dst = self.run.snapshots.pop().unwrap_or_else(|| self.ctx.empty_snapshot());
        self.ctx.snapshot_region(&self.snap_region(x8, y8, sz8), &mut dst);
        dst
    }

    fn trial_restore(&mut self, x8: usize, y8: usize, sz8: usize, s: &CodingCtx) {
        let r = self.snap_region(x8, y8, sz8);
        self.ctx.restore_region(&r, s);
    }

    /// Drop every epoch-stamped R-D memo entry computed after `epoch`: after a
    /// restore to the state of `epoch`, those were computed against a
    /// reconstruction that no longer exists, while entries at or before it
    /// are exact for the restored state.
    fn trial_purge_caches(&self, epoch: u64) {
        self.memo.chroma_rd_cache.borrow_mut().retain(|_, v| v.0 <= epoch);
        self.memo.rd16_cache.borrow_mut().retain(|_, v| v.0 <= epoch);
        self.memo.rect_leaf_cache.borrow_mut().retain(|_, v| v.0 <= epoch);
        self.memo.split4_rd_cache.borrow_mut().retain(|_, v| v.0 <= epoch);
    }

    /// Luma and chroma distortion of one completed quadrant, visible pixels only.
    fn trial_quadrant(&self, px: usize, py: usize, half: usize, qi: usize) -> (i64, i64) {
        let (qx, qy) = (px + (qi & 1) * half, py + (qi >> 1) * half);
        let y = self.k.rd.sse_u16(
            self.src_blk(0, qx, qy, half, half), &self.ctx.recon[0], self.cfg.w, qx, qy,
        );
        let (sx, sy) = self.plane_shift(1);
        let (cx, cy, cw, ch) = (qx >> sx, qy >> sy, half >> sx, half >> sy);
        let mut c = 0;
        for p in 1..3 {
            c += self.k.rd.sse_u16(
                self.src_blk(p, cx, cy, cw, ch), &self.ctx.recon[p], self.cfg.cw, cx, cy,
            );
        }
        (y, c)
    }

    /// Per-slot copies of the decision CDF tables (same order as
    /// `Cdfs::semantic_slots`), built lazily per decision snapshot.
    fn trial_cost_tables(&self) -> std::cell::Ref<'_, Vec<Vec<u16>>> {
        {
            let mut slot = self.model.trial_cost.borrow_mut();
            if slot.is_none() {
                let mut c = (*self.model.dec_cdfs).clone();
                let tables = c
                    .semantic_slots()
                    .iter()
                    .map(|&(ptr, len)| {
                        // SAFETY: `c` is alive and unresized for the whole
                        // mapping; the slots point into its own tables.
                        unsafe { std::slice::from_raw_parts(ptr, len) }.to_vec()
                    })
                    .collect();
                *slot = Some(tables);
            }
        }
        std::cell::Ref::map(self.model.trial_cost.borrow(), |o| {
            o.as_ref().expect("initialized above")
        })
    }

    /// Structural penalty of the current reconstruction over the node
    /// (`trial_struct_k`): per visible 8x8 luma cell, the squared difference
    /// of source and reconstruction standard deviation times the cell area,
    /// i.e. lost (blurred) or invented (ringing) local contrast in SSE units.
    fn trial_struct_penalty(&self, px: usize, py: usize, dim: usize) -> f64 {
        let (bw, bh) = (dim.min(self.cfg.w.saturating_sub(px)), dim.min(self.cfg.h.saturating_sub(py)));
        let mut pen = 0f64;
        for y in (0..bh).step_by(8) {
            for x in (0..bw).step_by(8) {
                let (w, h) = ((bw - x).min(8), (bh - y).min(8));
                let n = (w * h) as f64;
                let sd = |plane: &[u16]| {
                    let (sum, sq) = block_moments_i32(plane, self.cfg.w, px + x, py + y, w, h);
                    let mean = sum as f64 / n;
                    (sq as f64 / n - mean * mean).max(0.0).sqrt()
                };
                let d = sd(&self.cfg.src[0]) - sd(&self.ctx.recon[0]);
                pen += d * d * n;
            }
        }
        pen
    }

    /// Luma SSE of a leg summed over the node's quadrants.
    fn trial_luma_sse(d: &[(i64, i64); 4]) -> i64 {
        d.iter().map(|&(dy, _)| dy).sum()
    }

    /// All legs use the same node rate scale and per-quadrant distortion
    /// divisors. The default shares the node's divisors across all quadrants.
    fn trial_lambdas(&self, px: usize, py: usize, dim: usize) -> (f64, [(f64, f64); 4]) {
        let prdo = self.perceptual_rd_scale(px, py, dim);
        let lam = (self.mlam() * prdo) as f64;
        let ly = self.lambda_d();
        let planes = if crate::tuning::get().trial_child_prdo {
            let half = dim / 2;
            std::array::from_fn(|qi| {
                let (qx, qy) = (px + (qi & 1) * half, py + (qi >> 1) * half);
                (
                    (ly * self.perceptual_rd_scale(qx, qy, half)) as f64,
                    self.emit_mlam_c(qx, qy, half) as f64,
                )
            })
        } else {
            [((ly * prdo) as f64, self.emit_mlam_c(px, py, dim) as f64); 4]
        };
        (lam, planes)
    }

    /// Combined luma+chroma cost of one leg on the node's partition axis.
    fn trial_cost(
        &self,
        d: &[(i64, i64); 4],
        bits: f32,
        lam: f64,
        planes: &[(f64, f64); 4],
        dy_w: f64,
        extra_dy: f64,
    ) -> f64 {
        let mut j = 0f64;
        for (&(dy, dc), &(ly, lc)) in d.iter().zip(planes) {
            j += lam * (dy_w * dy as f64 / ly + if self.cfg.is_mono() { 0.0 } else { dc as f64 / lc });
        }
        // Extra luma-SSE-unit distortion (structural penalty), on the node's
        // own luma axis.
        j += extra_dy;
        j + lam * bits as f64
    }

    /// Sum per 8x8 quadrant, exactly matching the rounding and crop used
    /// by trial_quadrant. A whole 16x8 wSSE could round differently.
    fn trial_rect_error(&self, px: usize, py: usize, vert: bool, leaf: &Rect16Luma) -> i64 {
        let mut error = 0;
        for i in 0..2 {
            let (dx, dy) = rect_half_offset(vert, i);
            error += self.k.rd.sse_u16(
                self.src_blk(0, px + dx, py + dy, 8, 8),
                &leaf.recon, if vert { 8 } else { 16 }, dx, dy,
            );
        }
        error
    }

    /// Resolve both luma halves before searching either chroma half. Only
    /// the shared 16-pixel edge can carry luma contexts from first to second.
    /// Exchange it temporarily, then let normal emission set all contexts.
    /// Trial rollback discards the partial reconstruction on rejection.
    fn trial_rect16(&mut self, n: &Node, vert: bool, limit: i64) -> bool {
        let (px, py) = (n.x8 * 8, n.y8 * 8);
        let first = self.rect16_luma_half(n, vert, 0);
        let remaining = limit - self.trial_rect_error(px, py, vert, &first.0);
        if remaining < 0 {
            return false;
        }
        let luma = &first.0;
        let split = luma.ltxtp == RECT_SPLIT_TXTP;
        let mut mode = [luma.y_mode as u8; 4];
        let mut tx = [if split { 1 } else { 2 }; 4];
        let mut coef = if split {
            let a = Self::coef_res_ctx(&luma.split_cf[0]);
            let b = Self::coef_res_ctx(&luma.split_cf[1]);
            [a, a, b, b]
        } else {
            [Self::coef_res_ctx(&luma.lcf); 4]
        };
        let mut palette: [Vec<i32>; 4] = std::array::from_fn(|_| {
            luma.rpal.as_ref().map_or_else(Vec::new, |p| p.colors.clone())
        });
        let mut swap_edge = |ctx: &mut CodingCtx| {
            let (i, modes, txs, coefs, palettes) = if vert {
                (py / 4, &mut ctx.l_mode, &mut ctx.l_tx, &mut ctx.l_coef[0], &mut ctx.l_palette)
            } else {
                (px / 4, &mut ctx.a_mode, &mut ctx.a_tx, &mut ctx.a_coef[0], &mut ctx.a_palette)
            };
            modes[i..i + 4].swap_with_slice(&mut mode);
            txs[i..i + 4].swap_with_slice(&mut tx);
            coefs[i..i + 4].swap_with_slice(&mut coef);
            palettes[i..i + 4].swap_with_slice(&mut palette);
        };
        swap_edge(&mut self.ctx);
        let second = self.rect16_luma_half(n, vert, 1);
        swap_edge(&mut self.ctx);
        let (dx, dy) = if vert { (8, 0) } else { (0, 8) };
        if self.trial_rect_error(px + dx, py + dy, vert, &second.0) > remaining {
            return false;
        }
        self.finish_rect16_half(n, vert, 0, first);
        self.finish_rect16_half(n, vert, 1, second);
        true
    }

    /// Trial-encode NONE-vs-SPLIT decision for the square node of `sz8` 8px
    /// units at (x8, y8): codes both legs for real into scratch state, keeps
    /// the cheaper leg's reconstruction/contexts and commits its symbols to
    /// the live entropy coder. On return the node is fully emitted.
    #[allow(clippy::too_many_arguments)]
    fn trial_partition(
        &mut self,
        bl: usize,
        x8: usize,
        y8: usize,
        sz8: usize,
        thr: bool,
        lhb: bool,
        skip_none: bool,
    ) {
        let (px, py, dim) = (x8 * 8, y8 * 8, sz8 * 8);
        let e0 = self.memo.emit_epoch.get();
        let snap0 = self.trial_snapshot(x8, y8, sz8);
        #[cfg(debug_assertions)]
        let full0 = self.ctx.clone();

        // Wavefront workers and enclosing trials already have slot-tagged
        // CDFs. Capture never adapts them, so only a live range coder needs
        // a separate CDF bank. Keep the parent token stream in `enc`.
        let mut enc = self.run.trial_enc.take().unwrap_or_default();
        let live_cdfs = if self.ent.enc.is_semantic_sink() {
            None
        } else {
            let mut cdfs = self.run.trial_cdfs.take().unwrap_or_else(|| {
                let mut c = Box::new(self.ent.cdfs.clone());
                let slots = c.semantic_slots();
                enc.set_semantic_cdfs(&slots);
                c
            });
            std::mem::swap(&mut self.ent.cdfs, &mut *cdfs);
            Some(cdfs)
        };
        enc.begin_semantic_sink();
        std::mem::swap(&mut self.ent.enc, &mut enc);
        let stats0 = self.ent.cdfs.skip_stats;

        // Score each leg immediately. The square winner supplies the
        // rectangle error budget. Only a new winner needs a state snapshot.
        let n = Node { bl, x8, y8, sz8, thr, lhb };
        let legs = self.trial_legs(&n, skip_none);
        let tune = crate::tuning::get();
        let struct_k = self.trial_struct_k();
        let unit = if tune.trial_struct_wsse { f64::from(K_PART_LAMBDA) } else { 1.0 };
        let sse_gate = self.trial_sse_gate();
        let (lam, planes) = self.trial_lambdas(px, py, dim);
        // All remaining terms must be nonnegative. Gate 2 also needs
        // the losing square's final luma error, so it cannot stop early.
        let bound_split = sse_gate <= 1 && !skip_none && tune.trial_split_bias >= 0.0
            && lam >= 0.0 && planes.iter().all(|&(ly, lc)| ly > 0.0 && lc > 0.0);
        let mut square_sse = i64::MAX;
        let mut best_cost = f64::INFINITY;
        let mut winner = None;
        let mut e_max = e0;
        for (i, &leg) in legs.iter().enumerate() {
            if i > 0 {
                // Back to the pre-trial state, memos included.
                self.trial_restore(x8, y8, sz8, &snap0);
                #[cfg(debug_assertions)]
                debug_assert!(
                    full0 == self.ctx,
                    "trial snapshot does not cover everything the {:?} leg mutated",
                    legs[i - 1]
                );
                self.trial_purge_caches(e0);
                self.memo.emit_epoch.set(e0);
                self.ent.cdfs.skip_stats = stats0;
                self.ent.enc.begin_semantic_sink();
            }
            let rect = matches!(leg, Part16::Horz | Part16::Vert);
            let mut dist = [(0, 0); 4];
            let mut bits = 0.0;
            let partial = leg == Part16::Split && bound_split;
            let complete = if partial {
                let mut cursor = 0;
                self.code_split_while(&n, |tile, qi| {
                    dist[qi] = tile.trial_quadrant(px, py, dim / 2, qi);
                    bits = tile.ent.enc.semantic_bits_since(&tile.trial_cost_tables(), &mut cursor, bits);
                    let floor = tile.trial_cost(&dist, bits, lam, &planes, 1.0, 0.0);
                    floor * (tune.trial_split_bias as f64) < best_cost
                })
            } else if rect && sse_gate != 0 {
                self.emit_partition(&n, leg.symbol());
                if self.trial_rect16(&n, leg == Part16::Vert, square_sse) {
                    self.set_partition_ctx(&n, part_ctx_bytes(sz8, leg).unwrap());
                    true
                } else {
                    false
                }
            } else {
                self.decode_sb(bl, x8, y8, sz8, thr, lhb, Some(leg));
                true
            };
            e_max = e_max.max(self.memo.emit_epoch.get());
            let tokens = self.ent.enc.take_semantic();
            if !complete {
                continue;
            }
            if !partial {
                dist = std::array::from_fn(|qi| self.trial_quadrant(px, py, dim / 2, qi));
                bits = tokens.estimate_bits(&self.trial_cost_tables());
            }
            let penalty = if struct_k > 0.0 {
                struct_k * unit * self.trial_struct_penalty(px, py, dim)
            } else {
                0.0
            };
            let weight = if rect { tune.trial_rect_dy_w as f64 } else { 1.0 };
            let bias = match leg {
                Part16::Split => tune.trial_split_bias as f64,
                Part16::Horz | Part16::Vert => tune.trial_rect_bias as f64,
                _ => 1.0,
            };
            let cost = self.trial_cost(&dist, bits, lam, &planes, weight, penalty) * bias;
            // Gate 1 uses the best-cost square's error. Gate 2 uses the
            // minimum square error, even if the lower-error square lost.
            if !rect && sse_gate != 0 {
                if sse_gate != 1 {
                    square_sse = square_sse.min(Self::trial_luma_sse(&dist));
                } else if i == 0 || cost.total_cmp(&best_cost).is_lt() {
                    square_sse = Self::trial_luma_sse(&dist);
                }
            }
            if i == 0 || cost < best_cost {
                best_cost = cost;
                let stats = skip_stats_sub(&self.ent.cdfs.skip_stats, &stats0);
                if let Some((_, _, Some(old))) = winner.take() {
                    self.run.snapshots.push(old);
                }
                let snap = (i + 1 < legs.len()).then(|| self.trial_snapshot(x8, y8, sz8));
                winner = Some((tokens, stats, snap));
            }
        }
        let (tokens, stats, snap) = winner.expect("first square always finishes");
        if let Some(snap) = snap {
            self.trial_restore(x8, y8, sz8, &snap);
            self.run.snapshots.push(snap);
        }
        self.run.snapshots.push(snap0);
        // Every memo entry now refers to a superseded reconstruction, exactly
        // as after any emitted block.
        self.memo.emit_epoch.set(e_max + 1);

        // Commit the winner once. With a shared CDF bank the last leg's
        // skip counts are still present, so first restore the parent's counts.
        std::mem::swap(&mut self.ent.enc, &mut enc);
        self.run.trial_enc = Some(enc);
        if let Some(mut cdfs) = live_cdfs {
            std::mem::swap(&mut self.ent.cdfs, &mut *cdfs);
            self.run.trial_cdfs = Some(cdfs);
            let mut slots = self.ent.cdfs.semantic_slots();
            self.ent.enc.replay_semantic(&tokens, &mut slots);
        } else {
            self.ent.cdfs.skip_stats = stats0;
            self.ent.enc.append_semantic(&tokens);
        }
        skip_stats_add(&mut self.ent.cdfs.skip_stats, &stats);
    }

    /// Square legs precede the optional rectangles. VERT is forbidden
    /// for 4:2:2. The proxy may already have ruled out NONE.
    fn trial_legs(&self, n: &Node, skip_none: bool) -> &'static [Part16] {
        const LEGS: [Part16; 4] = [Part16::None, Part16::Split, Part16::Horz, Part16::Vert];
        let end = if n.sz8 != 2 || !self.trial_rect_on()
            || (!skip_none && self.prune_contour_trial(n.x8 * 8, n.y8 * 8, 16))
        {
            2
        } else if self.cfg.is_422() {
            3
        } else {
            4
        };
        &LEGS[usize::from(skip_none)..end]
    }
}
