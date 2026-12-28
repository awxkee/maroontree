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

#[test]
fn skip_cones_match_direct_dependency_sum() {
    for (rows, cols) in [(1, 1), (1, 7), (8, 1), (4, 2), (13, 9)] {
        let grid = SkipCones::new(rows, cols);
        let own = |r: usize, c: usize| -> SkipStats {
            std::array::from_fn(|i| {
                std::array::from_fn(|j| {
                    std::array::from_fn(|k| ((r * 73 + c * 17 + i * 7 + j * 3 + k) % 29) as u32)
                })
            })
        };
        for row in 0..rows {
            for col in 0..cols {
                let mut expected = [[[0; 2]; 13]; 5];
                for r in 0..=row {
                    let end = if r == row {
                        col
                    } else {
                        cols.min(col + row - r + 1)
                    };
                    for c in 0..end {
                        skip_stats_add(&mut expected, &own(r, c));
                    }
                }
                let mut actual = grid.before(row, col);
                assert_eq!(actual, expected, "{rows}x{cols} at ({row},{col})");
                skip_stats_add(&mut actual, &own(row, col));
                grid.publish(row, col, actual);
            }
        }
    }
}

#[test]
fn medium_mono_keeps_8x8_leaves_despite_partition_floor() {
    let src = [vec![128; 32 * 32], vec![], vec![]];
    let tile = LossyTile::new(Chroma::Mono, 120, 8, 32, 32, &src, QmLevels::FLAT)
        .with_speed(Speed::Medium);
    let n = Node {
        bl: 3,
        x8: 0,
        y8: 0,
        sz8: 2,
        thr: false,
        lhb: false,
    };
    assert!(matches!(
        tile.decide_node(&n, tile.node_kind(&n), None),
        NodeChoice::Part(Part16::Split)
    ));
}

#[test]
fn screen_color_limits_match_palette_histogram() {
    for bd in [8, 10, 12] {
        let threshold = 64u16 << (bd - 8);
        let max = (1u16 << bd) - 1;
        for dim in [8, 16] {
            for n in 1..=17 {
                for span in [threshold - 1, threshold, threshold + 1, max] {
                    let mut src = [0u16; 32 * 32];
                    for i in 0..dim * dim {
                        let offset = (i % n) as u16 * span / (n as u16 - 1).max(1);
                        src[(3 + i / dim) * 32 + 5 + i % dim] = max - offset;
                    }
                    let hist = block_color_histogram(&src, 32, 5, 3, dim, dim);
                    for limit in [8, 12, 16] {
                        let expected = hist.as_ref().and_then(|h| {
                            let range = h[h.len() - 1].0 - h[0].0;
                            (range >= i32::from(threshold) && h.len() <= limit)
                                .then_some(h.len() as u32)
                        });
                        assert_eq!(
                            screen_color_count(&src, 32, 5, 3, dim, bd, limit as u32),
                            expected
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn chroma_shortlist_matches_exhaustive_ranking_including_ties() {
    for (flat, fixed) in [(true, 0), (false, 0), (false, 1), (false, 2), (false, 3)] {
        let src = [4096, 1024, 1024].map(|len| {
            (0..len)
                .map(|i| {
                    if flat {
                        128
                    } else {
                        ((i * 53 + i / 7) % 256) as u16
                    }
                })
                .collect::<Vec<u16>>()
        });
        let mut tile = LossyTile::new(Chroma::I420, 120, 8, 64, 64, &src, QmLevels::FLAT)
            .with_speed(Speed::Slow);
        tile.ctx.recon.clone_from(&src);
        for plane in 1..=2 {
            if fixed & (1 << (plane - 1)) != 0 {
                tile.ctx.recon[plane].fill(71 * plane as u16);
            }
        }
        for w in [4, 8] {
            let mut all = Vec::new();
            for mode in V_PRED..=PAETH_PRED {
                let radius = if (V_PRED..=VERT_LEFT_PRED).contains(&mode) {
                    3
                } else {
                    0
                };
                for delta in -radius..=radius {
                    let mut cost = 0u64;
                    for plane in 1..=2 {
                        let mut pred = [0i32; 64];
                        tile.k.intrapred.predict_nd_ad(
                            mode,
                            delta,
                            &tile.ctx.recon[plane],
                            32,
                            8,
                            8,
                            w,
                            w,
                            true,
                            false,
                            32,
                            32,
                            tile.chroma_filter_type(16, 16),
                            &mut pred[..w * w],
                            8,
                        );
                        let block = tile.src_blk(plane, 8, 8, w, w);
                        cost += tile.k.rd.satd_sad_proxy(block, &pred, w);
                    }
                    all.push((cost, mode, delta));
                }
            }
            all.sort_unstable();
            all.truncate((crate::tuning::get().uv8_joint_k as usize).clamp(1, 12));
            let top = match w {
                4 => tile.rank_chroma_angles_420::<16>(16, 16, w, 32, true, false),
                _ => tile.rank_chroma_angles_420::<64>(16, 16, w, 32, true, false),
            };
            assert_eq!(top.as_slice(), all);
        }
    }
}

#[test]
fn cdef_all_candidate_tables_match_per_candidate() {
    use crate::cdef;
    let pool = Pool::new(3);
    for bd in [8u8, 10] {
        let maxv = (1u32 << bd) - 1;
        for (w, h, vis_w, vis_h) in [(72usize, 136usize, 69usize, 133usize), (128, 64, 128, 64)] {
            let px = |i: usize, k: usize| {
                ((i * k + (i * i) % 97 + (i / w) * 7) as u32 % (maxv + 1)) as u16
            };
            let src: Vec<u16> = (0..w * h).map(|i| px(i, 31)).collect();
            // Recon close to the source, sometimes above and sometimes
            // below it, so the SSE sees errors of both signs.
            let recon: Vec<u16> = (0..w * h)
                .map(|i| (src[i] as i32 + (i % 11) as i32 - 5).clamp(0, maxv as i32) as u16)
                .collect();
            let (nbx, nby) = (w / 8, h / 8);
            let uc = w.div_ceil(64);
            let n_units = uc * h.div_ceil(64);
            let dirs: Vec<usize> = (0..nbx * nby).map(|i| (i * 5) % 8).collect();
            let vars: Vec<i32> = (0..nbx * nby).map(|i| [0, 40, 900, 70000][i % 4]).collect();
            let skip: Vec<bool> = (0..nbx * nby).map(|i| i % 9 == 0).collect();
            let damping = 3 + i32::from(bd - 8);
            for perceptual in [false, true] {
                let all = cdef_luma_unit_dists_all(
                    &crate::cdef::CdefDispatch::selected(),
                    &crate::rd_sse::RdDispatch::selected(),
                    &recon,
                    &src,
                    w,
                    h,
                    vis_w,
                    vis_h,
                    &dirs,
                    &vars,
                    &skip,
                    nbx,
                    uc,
                    damping,
                    bd,
                    if perceptual {
                        CdefMetric::CdefDist
                    } else {
                        CdefMetric::Sse
                    },
                    &pool,
                );
                for c in 0..cdef::N_CAND {
                    let (pri, sec) = (cdef::CAND_PRI[c % 4], cdef::CAND_SEC[c / 4]);
                    let want = cdef_luma_unit_dists(
                        &recon, &src, w, h, vis_w, vis_h, &dirs, &vars, &skip, nbx, uc, n_units,
                        pri, sec, damping, bd, perceptual,
                    );
                    let got: Vec<i64> = all.iter().map(|u| u[c]).collect();
                    assert_eq!(
                        got, want,
                        "luma {w}x{h} bd={bd} ({pri},{sec}) p={perceptual}"
                    );
                }
            }
            for (sub_x, sub_y) in [(0, 0), (1, 0), (1, 1)] {
                let (cw, ch) = (w >> sub_x, h >> sub_y);
                let (cw_vis, ch_vis) = (vis_w.div_ceil(1 << sub_x), vis_h.div_ceil(1 << sub_y));
                let uv_dir = if (sub_x, sub_y) == (1, 0) {
                    [7, 0, 2, 4, 5, 6, 6, 6]
                } else {
                    [0, 1, 2, 3, 4, 5, 6, 7]
                };
                let csrc: Vec<u16> = (0..cw * ch).map(|i| px(i, 17)).collect();
                let crec: Vec<u16> = (0..cw * ch)
                    .map(|i| (csrc[i] as i32 + (i % 7) as i32 - 3).clamp(0, maxv as i32) as u16)
                    .collect();
                let all = cdef_chroma_unit_sse_all(
                    &crate::cdef::CdefDispatch::selected(),
                    &crate::rd_sse::RdDispatch::selected(),
                    &crec,
                    &csrc,
                    cw,
                    cw_vis,
                    ch_vis,
                    &dirs,
                    &uv_dir,
                    &skip,
                    nbx,
                    nby,
                    uc,
                    sub_x,
                    sub_y,
                    damping - 1,
                    bd,
                    CdefMetric::Sse,
                    &pool,
                );
                for c in 0..cdef::N_CAND {
                    let (pri, sec) = (cdef::CAND_PRI[c % 4], cdef::CAND_SEC[c / 4]);
                    let want = cdef_chroma_unit_sse(
                        &crec,
                        &csrc,
                        cw,
                        ch,
                        cw_vis,
                        ch_vis,
                        &dirs,
                        &uv_dir,
                        &skip,
                        nbx,
                        nby,
                        uc,
                        n_units,
                        sub_x,
                        sub_y,
                        pri,
                        sec,
                        damping - 1,
                        bd,
                    );
                    let got: Vec<i64> = all.iter().map(|u| u[c]).collect();
                    assert_eq!(got, want, "chroma {sub_x}{sub_y} bd={bd} ({pri},{sec})");
                }
            }
        }
    }
}

#[test]
fn cdef_row_scratch_matches_full_plane_scores() {
    use crate::cdef;
    for bd in [8u8, 10, 12] {
        for (w, h, vis_w, vis_h) in [(16usize, 24usize, 13usize, 21usize), (72, 80, 69, 77)] {
            let scale = 1u16 << (bd - 8);
            let src: Vec<u16> = (0..w * h).map(|i| (i % 8) as u16 * scale).collect();
            let recon: Vec<u16> = (0..w * h)
                .map(|i| {
                    if i % w >= vis_w || i / w >= vis_h {
                        cdef::CDEF_VERY_LARGE as u16
                    } else {
                        (64 + (i * 13 % 128) as u16) * scale
                    }
                })
                .collect();
            let nbx = w / 8;
            let nby = h / 8;
            let uc = w.div_ceil(64);
            let n_units = uc * h.div_ceil(64);
            let dirs: Vec<usize> = (0..nbx * nby).map(|i| i % 8).collect();
            let vars: Vec<i32> = (0..nbx * nby)
                .map(|i| if i % 3 == 0 { 0 } else { 12345 })
                .collect();
            let skip: Vec<bool> = (0..nbx * nby).map(|i| i % 7 == 0).collect();
            let damping = 3 + i32::from(bd - 8);
            for (pri, sec) in [(0, 0), (1, 0), (0, 2), (4, 2)] {
                let mut full = recon.clone();
                for y in (0..h).step_by(8) {
                    for x in (0..w).step_by(8) {
                        let bi = y / 8 * nbx + x / 8;
                        if skip[bi] || x >= vis_w || y >= vis_h {
                            continue;
                        }
                        if pri != 0 || sec != 0 {
                            cdef::cdef_filter_block(
                                &mut full,
                                0,
                                &recon,
                                w,
                                x,
                                y,
                                8,
                                8,
                                cdef::adjust_pri(pri << (bd - 8), vars[bi]),
                                sec << (bd - 8),
                                if pri == 0 { 0 } else { dirs[bi] },
                                damping,
                                bd,
                            );
                        }
                    }
                }
                for perceptual in [false, true] {
                    let mut expected = vec![0i64; n_units];
                    for y in (0..h).step_by(8) {
                        for x in (0..w).step_by(8) {
                            if skip[y / 8 * nbx + x / 8] || x >= vis_w || y >= vis_h {
                                continue;
                            }
                            expected[y / 64 * uc + x / 64] += cdef_block_dist_vis(
                                &src,
                                &full,
                                w,
                                vis_w,
                                vis_h,
                                x,
                                y,
                                u32::from(bd - 8),
                                perceptual,
                            );
                        }
                    }
                    assert_eq!(
                        cdef_luma_unit_dists(
                            &recon, &src, w, h, vis_w, vis_h, &dirs, &vars, &skip, nbx, uc,
                            n_units, pri, sec, damping, bd, perceptual,
                        ),
                        expected,
                        "luma {w}x{h} bd={bd} strength={pri},{sec} perceptual={perceptual}",
                    );
                }
                for (sub_x, sub_y) in [(0, 0), (1, 0), (1, 1)] {
                    let (cw, ch) = (w >> sub_x, h >> sub_y);
                    let (cw_vis, ch_vis) = (vis_w.div_ceil(1 << sub_x), vis_h.div_ceil(1 << sub_y));
                    let (bw, bh) = (8 >> sub_x, 8 >> sub_y);
                    let uv_dir = if (sub_x, sub_y) == (1, 0) {
                        [7, 0, 2, 4, 5, 6, 6, 6]
                    } else {
                        [0, 1, 2, 3, 4, 5, 6, 7]
                    };
                    let csrc: Vec<u16> = (0..cw * ch).map(|i| (i % 8) as u16 * scale).collect();
                    let crecon: Vec<u16> = (0..cw * ch)
                        .map(|i| {
                            if i % cw >= cw_vis || i / cw >= ch_vis {
                                cdef::CDEF_VERY_LARGE as u16
                            } else {
                                (64 + (i * 17 % 128) as u16) * scale
                            }
                        })
                        .collect();
                    let mut full = crecon.clone();
                    let mut expected = vec![0i64; n_units];
                    for by in 0..nby {
                        for bx in 0..nbx {
                            let bi = by * nbx + bx;
                            let (x, y) = (bx * bw, by * bh);
                            if skip[bi] || x >= cw_vis || y >= ch_vis {
                                continue;
                            }
                            if pri != 0 || sec != 0 {
                                cdef::cdef_filter_block(
                                    &mut full,
                                    0,
                                    &crecon,
                                    cw,
                                    x,
                                    y,
                                    bw,
                                    bh,
                                    pri << (bd - 8),
                                    sec << (bd - 8),
                                    if pri == 0 { 0 } else { uv_dir[dirs[bi]] },
                                    damping,
                                    bd,
                                );
                            }
                            for yy in y..(y + bh).min(ch_vis) {
                                for xx in x..(x + bw).min(cw_vis) {
                                    let d = full[yy * cw + xx] as i64 - csrc[yy * cw + xx] as i64;
                                    expected[by / 8 * uc + bx / 8] += d * d;
                                }
                            }
                        }
                    }
                    assert_eq!(
                        cdef_chroma_unit_sse(
                            &crecon, &csrc, cw, ch, cw_vis, ch_vis, &dirs, &uv_dir, &skip, nbx,
                            nby, uc, n_units, sub_x, sub_y, pri, sec, damping, bd,
                        ),
                        expected,
                        "chroma {w}x{h} bd={bd} sub={sub_x},{sub_y} strength={pri},{sec}",
                    );
                }
            }
        }
    }
}

#[test]
fn decision_snapshot_preserves_filter_intra_priors_except_422() {
    let live = Cdfs::new(crate::coef_q::qcat(140));
    let decision = Cdfs::decision_snapshot(crate::coef_q::qcat(140));
    assert_eq!(decision.filter_intra, live.filter_intra);
    let decision_422 = Cdfs::decision_snapshot_422(crate::coef_q::qcat(140));
    assert!(decision_422.filter_intra.iter().all(|cdf| cdf[0] == 16384));
}

fn emit_semantic_fixture(enc: &mut OdEcEncoder, cdfs: &mut Cdfs) {
    for i in 0..64 {
        let skip_ctx = i % cdfs.skip.len();
        enc.encode_symbol(i & 1, &mut cdfs.skip[skip_ctx]);
        enc.encode_bool(i & 2 != 0, 4096 + (i as u16 * 257));

        let part_ctx = i % cdfs.part_split[0].len();
        let part_n = cdfs.part_split[0][part_ctx].len() - 1;
        enc.encode_symbol(i % part_n, &mut cdfs.part_split[0][part_ctx]);
        enc.encode_gathered_partition(i & 4 != 0, i & 8 == 0, &cdfs.part_split[0][part_ctx]);

        enc.encode_symbol_noupdate(i & 1, &cdfs.intrabc);
    }
}

#[test]
fn semantic_tokens_match_live_entropy_coding() {
    for updating_cdf in [false, true] {
        let mut capture_cdfs = Cdfs::new(crate::coef_q::qcat(140));
        let capture_slots = capture_cdfs.semantic_slots();
        let mut capture = OdEcEncoder::new().with_updating_cdf(false);
        capture.set_semantic_cdfs(&capture_slots);
        capture.begin_semantic_sink();
        emit_semantic_fixture(&mut capture, &mut capture_cdfs);
        let tokens = capture.take_semantic();

        let mut reference_cdfs = Cdfs::new(crate::coef_q::qcat(140));
        let mut reference = OdEcEncoder::new().with_updating_cdf(updating_cdf);
        emit_semantic_fixture(&mut reference, &mut reference_cdfs);
        let expected = reference.done();

        let mut packed_cdfs = Cdfs::new(crate::coef_q::qcat(140));
        let mut packed_slots = packed_cdfs.semantic_slots();
        let mut packed = OdEcEncoder::new().with_updating_cdf(updating_cdf);
        packed.replay_semantic(&tokens, &mut packed_slots);

        assert_eq!(packed.done(), expected, "updating_cdf={updating_cdf}");
        assert_eq!(packed_cdfs.skip, reference_cdfs.skip);
        assert_eq!(packed_cdfs.part_split, reference_cdfs.part_split);
    }
}

#[test]
fn angle_shortlist_keeps_predictions_paired_with_deltas() {
    fn check<const N: usize>(dim: usize) {
        let w = 64;
        let src = std::array::from_fn(|p| {
            (0..w * w)
                .map(|i| ((i * 37 + i / w * 53 + p * 17) & 1023) as u16)
                .collect()
        });
        let mut tile = LossyTile::new(Chroma::I444, 140, 10, w, w, &src, QmLevels::FLAT);
        tile.ctx.recon.clone_from(&src);
        for mode in V_PRED..=VERT_LEFT_PRED {
            for budget in 0..=2 {
                let (mut a, mut b, mut scratch) = ([0; N], [0; N], [0; N]);
                let mut preds = [&mut a, &mut b, &mut scratch];
                let deltas = tile
                    .rank_angle_deltas::<N>(mode, 8, 8, dim, dim, true, true, budget, &mut preds);
                assert_eq!(deltas.len(), budget);
                let mut previous = 0;
                for (i, &delta) in deltas.iter().enumerate() {
                    let mut expected = [0; N];
                    tile.k.intrapred.predict_nd_ad(
                        mode,
                        delta,
                        &tile.ctx.recon[0],
                        w,
                        8,
                        8,
                        dim,
                        dim,
                        true,
                        true,
                        w,
                        w,
                        tile.luma_filter_type(8, 8),
                        &mut expected,
                        10,
                    );
                    assert_eq!(
                        *preds[i], expected,
                        "{dim} mode={mode} budget={budget} delta={delta}"
                    );
                    let score =
                        tile.k
                            .rd
                            .satd_sad_proxy(tile.src_blk(0, 8, 8, dim, dim), &expected, dim);
                    assert!(score >= previous);
                    previous = score;
                }
            }
        }
    }
    check::<64>(8);
    check::<256>(16);
    check::<1024>(32);
}

#[test]
fn ordinary_luma_syntax_includes_directional_zero_delta() {
    let src = std::array::from_fn(|_| vec![128; 64 * 64]);
    let tile = LossyTile::new(Chroma::I444, 140, 8, 64, 64, &src, QmLevels::FLAT);
    for dim in [8, 16, 32] {
        for mode in V_PRED..=VERT_LEFT_PRED {
            for delta in -3..=3 {
                let expected = tile.mode_bits(8, 8, mode)
                    + cdf_cost(
                        &tile.dcdf().angle_delta[mode - V_PRED],
                        (delta + 3) as usize,
                    );
                assert_eq!(
                    tile.luma_intra_syntax_bits(8, 8, dim, dim, mode, delta),
                    expected
                );
            }
        }
        let dc = tile.mode_bits(8, 8, DC_PRED)
            + cdf_cost(&tile.dcdf().filter_intra[av1_block_size_index(dim, dim)], 0);
        assert_eq!(tile.luma_intra_syntax_bits(8, 8, dim, dim, DC_PRED, 0), dc);
        assert_eq!(
            tile.luma_intra_syntax_bits(8, 8, dim, dim, PAETH_PRED, 0),
            tile.mode_bits(8, 8, PAETH_PRED)
        );
    }
    assert_eq!(
        tile.luma_intra_syntax_bits(8, 8, 4, 4, V_PRED, 0),
        tile.mode_bits(8, 8, V_PRED)
    );
}

#[test]
fn uniform_luma_shortlist_keeps_ties_and_speed_rules() {
    let src = std::array::from_fn(|_| vec![215u16; 32 * 32]);
    let mut tile =
        LossyTile::new(Chroma::I444, 120, 8, 32, 32, &src, QmLevels::FLAT).with_speed(Speed::Fast);
    tile.ctx.recon[0].fill(215);
    let modes = [PAETH_PRED, V_PRED, DC_PRED];
    let rank = |tile: &LossyTile| tile.rank_luma_modes::<64>(&modes, 8, 8, 8, 8, true, true, 2);
    tile.cfg.sparse_edges = true;
    assert_eq!(rank(&tile).modes.as_slice(), &[DC_PRED]);
    tile.cfg.sparse_edges = false;
    let result = rank(&tile);
    assert_eq!(result.modes.as_slice(), &[DC_PRED, V_PRED]);
    assert_eq!(result.groups(true).count(), 1);
    assert_eq!(result.groups(false).count(), 2);
    let group = result.groups(true).next().unwrap();
    assert_eq!(cheapest_luma_mode(group, |_| 1.0), (1.0, DC_PRED));
    assert_eq!(
        cheapest_luma_mode(group, |m| if m == DC_PRED { 3.0 } else { 2.0 }),
        (2.0, V_PRED)
    );
    tile.cfg.speed = Speed::ExtraSlow;
    let fixed = tile.proxy_mode_beam(8, 8, 8, true, true, &mut [0; 64]);
    assert_eq!(fixed.modes.as_slice(), &[DC_PRED, PAETH_PRED]);
    for (x, y, extended) in [
        (7, 7, false),
        (15, 7, false),
        (7, 15, false),
        (23, 7, true),
        (7, 23, true),
    ] {
        tile.ctx.recon[0][y * 32 + x] += 1;
        assert!(!rank(&tile).flat);
        assert_eq!(
            tile.uniform_luma_reference(8, 8, 8, 8, false, false)
                .is_some(),
            extended
        );
        tile.ctx.recon[0][y * 32 + x] -= 1;
    }
}

#[test]
fn chroma_mode_ranking_matches_full_search_on_constant_edges() {
    let src = std::array::from_fn(|_| (0..64 * 64).map(|i| (i * 37 % 256) as u16).collect());
    let mut tile = LossyTile::new(Chroma::I444, 120, 8, 64, 64, &src, QmLevels::FLAT)
        .with_speed(Speed::ExtraSlow);
    let modes: Vec<_> = nd_modes()
        .iter()
        .copied()
        .filter(|&m| m != DC_PRED)
        .collect();
    // A single changed corner or extension sample can break the tie.
    for changed in [None, Some(7 * 64 + 7), Some(7 * 64 + 23), Some(23 * 64 + 7)] {
        for plane in 1..=2 {
            tile.ctx.recon[1].fill(71);
            tile.ctx.recon[2].fill(142);
            if let Some(i) = changed {
                tile.ctx.recon[plane][i] = 250;
            }
            let mut expected = DirectionalTopK::new();
            for &mode in &modes {
                let mut cost = 0;
                for p in 1..=2 {
                    let mut pred = [0; 64];
                    tile.k.intrapred.predict_nd(
                        mode,
                        &tile.ctx.recon[p],
                        64,
                        8,
                        8,
                        8,
                        8,
                        true,
                        true,
                        64,
                        64,
                        tile.chroma_filter_type(8, 8),
                        &mut pred,
                        8,
                    );
                    cost += tile
                        .k
                        .rd
                        .satd_sad_proxy(tile.src_blk(p, 8, 8, 8, 8), &pred, 8);
                }
                expected.insert(mode, cost);
            }
            let top = tile.rank_chroma_modes::<64>(&modes, 8, 8, 8, 8, 8, 8, true, true);
            assert_eq!(top.len, expected.len);
            assert_eq!(top.modes, expected.modes);
            assert_eq!(top.costs, expected.costs);
        }
    }
}

#[test]
fn uniform_reference_matches_every_angle_prediction() {
    for bd in [8, 10, 12] {
        let value = (1 << bd) - 1;
        let src = std::array::from_fn(|_| vec![value; 64 * 64]);
        let mut tile = LossyTile::new(Chroma::I444, 120, bd, 64, 64, &src, QmLevels::FLAT);
        tile.ctx.recon[0].fill(value);
        for (w, h) in [(4, 4), (8, 8), (16, 16), (32, 32), (8, 16), (16, 4)] {
            let dc = tile.uniform_luma_reference(8, 8, w, h, true, true).unwrap();
            assert_eq!(
                dc,
                tile.k
                    .intrapred
                    .dc_pred(&src[0], 64, 8, 8, w, h, i32::from(bd))
            );
            let mut pred = vec![0; w * h];
            for &mode in nd_modes().iter().filter(|&&m| m != DC_PRED) {
                for filter in [true, false] {
                    let radius = if is_directional_mode(mode) { 3 } else { 0 };
                    for delta in -radius..=radius {
                        pred.fill(0);
                        tile.k.intrapred.predict_nd_ad(
                            mode, delta, &src[0], 64, 8, 8, w, h, true, true, 64, 64, filter,
                            &mut pred, bd,
                        );
                        assert!(
                            pred.iter().all(|&v| v == dc),
                            "mode {mode}, delta {delta}, {w}x{h}, {bd} bits"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn global_angles_recover_a_family_pruned_at_delta_zero() {
    fn check<const N: usize>(dim: usize) {
        let w = 64;
        let recon: Vec<u16> = (0..w * w)
            .map(|i| ((i * 37 + i / w * 53 + (i ^ (i / w)) * 11) & 255) as u16)
            .collect();
        let dispatch = IntraPredDispatch::selected();
        let mut recovered = false;
        for mode in V_PRED..=VERT_LEFT_PRED {
            for delta in [-3, -2, -1, 1, 2, 3] {
                let mut target = [0; N];
                dispatch.predict_nd_ad(
                    mode,
                    delta,
                    &recon,
                    w,
                    8,
                    8,
                    dim,
                    dim,
                    true,
                    true,
                    w,
                    w,
                    false,
                    &mut target,
                    8,
                );
                let mut src = std::array::from_fn(|_| recon.clone());
                for y in 0..dim {
                    for x in 0..dim {
                        src[0][(8 + y) * w + 8 + x] = target[y * dim + x] as u16;
                    }
                }
                let mut tile = LossyTile::new(Chroma::I444, 140, 8, w, w, &src, QmLevels::FLAT)
                    .with_speed(Speed::ExtraSlow);
                tile.ctx.recon[0].clone_from(&recon);
                let nominal = tile.rank_luma_modes::<N>(nd_modes(), 8, 8, dim, dim, true, true, 1);
                if nominal.modes.contains(&mode) {
                    continue;
                }
                let candidates =
                    tile.rank_luma_candidates::<N>(nd_modes(), 8, 8, dim, dim, true, true, 1);
                assert_eq!(candidates.len(), 3);
                assert_eq!(candidates[0], (nominal.modes[0], 0));
                if candidates.contains(&(mode, delta)) {
                    recovered = true;
                    break;
                }
            }
            if recovered {
                break;
            }
        }
        assert!(
            recovered,
            "no pruned angular family recovered for {dim}x{dim}"
        );
    }
    check::<64>(8);
    check::<256>(16);
    check::<1024>(32);
}

#[test]
fn directional_top_k_keeps_three_lowest_costs() {
    let mut top = DirectionalTopK::new();
    for (mode, cost) in [(1, 50), (2, 10), (3, 30), (4, 20), (5, 40)] {
        top.insert(mode, cost);
    }
    assert!(top.contains(2));
    assert!(top.contains(3));
    assert!(top.contains(4));
    assert!(!top.contains(1));
    assert!(!top.contains(5));
}

#[test]
fn satd_sad_proxy_is_zero_only_for_equal_blocks() {
    let rd = crate::rd_sse::RdDispatch::selected();
    let src = [7u16; 16];
    let blk = crate::rd_sse::SrcBlock::new(&src, 4, 0, 0, 4, 4, 4, 4);
    let pred = [7i32; 16];
    assert_eq!(rd.satd_sad_proxy(blk, &pred, 4), 0);
    let mut pred2 = pred;
    pred2[5] += 3;
    assert!(rd.satd_sad_proxy(blk, &pred2, 4) > 0);
}

#[test]
fn moment_grid_matches_independent_4x4_blocks() {
    const STRIDE: usize = 23;
    let plane: Vec<i32> = (0..STRIDE * 19)
        .map(|i| ((i * 37 + i / STRIDE * 11) & 1023) as i32)
        .collect();
    let (px, py) = (3, 2);
    let cells = block_moment_grid_16x16(&plane, STRIDE, px, py);
    for cy in 0..4 {
        for cx in 0..4 {
            assert_eq!(
                cells[cy * 4 + cx],
                block_moments_i32(&plane, STRIDE, px + cx * 4, py + cy * 4, 4, 4),
            );
        }
    }
}

/// `precompute_aq_grid` must reproduce the serial `aq_begin_sb` accumulator
/// walk bit-exactly — every cell's qindex, signaled steps, and the resulting
/// quantizer state — on a padded (non-64-aligned) frame with mixed
/// dark/flat/textured content, with and without Variance Boost, so the
/// wavefront can consume cells out of raster order.
#[test]
fn aq_grid_matches_serial() {
    // 200x136 luma: 4x3 SB grid with 8px right / bottom partial SBs.
    let (w, h) = (200usize, 136usize);
    let mut y = vec![0u16; w * h];
    for r in 0..h {
        for c in 0..w {
            // dark gradient + texture patches + flat bands
            let base = ((r * 255) / h) as i32 / 3;
            let tex = if (r / 32 + c / 32) % 3 == 0 {
                (((r * 7 + c * 13) % 53) as i32) - 26
            } else {
                0
            };
            y[r * w + c] = (base + tex).clamp(0, 255) as u16;
        }
    }
    let src = [y, vec![128; w * h], vec![128; w * h]];
    for vb_enabled in [false, true] {
        for base_q in [60u8, 140, 220] {
            let mk = || {
                let mut t = LossyTile::new(Chroma::I444, base_q, 8, w, h, &src, QmLevels::FLAT);
                let ref_act = tile_ref_activity(&t.cfg.src[0], t.cfg.w, t.cfg.w, t.cfg.h, t.cfg.bd);
                let vb = VarianceBoost {
                    enabled: vb_enabled,
                    octile: 6,
                    strength: 1.0,
                    boost_only: false,
                    dark: DarkAq::on(),
                    base_shift: 0,
                    qm: QmLevels::FLAT,
                    mono_large: false,
                    mono_alpha: false,
                };
                t.enable_aq(base_q, ref_act, &vb);
                t
            };
            let mut serial = mk();
            let grid_tile = mk();
            let grid = grid_tile.precompute_aq_grid();
            let (rows, cols) = (h.div_ceil(64), w.div_ceil(64));
            assert_eq!(grid.len(), rows * cols);
            let mut i = 0;
            for sb_y in (0..h).step_by(64) {
                for sb_x in (0..w).step_by(64) {
                    serial.aq_begin_sb(sb_x, sb_y);
                    let cell = grid[i];
                    assert_eq!(
                        cell.newq as i32, serial.ctx.aq.cur_qidx,
                        "qidx sb {i} vb {vb_enabled} q {base_q}"
                    );
                    assert_eq!(
                        cell.steps, serial.ctx.aq.pending,
                        "steps sb {i} vb {vb_enabled} q {base_q}"
                    );
                    i += 1;
                }
            }
        }
    }
}

#[test]
fn skipped_whole_64_does_not_consume_delta_q() {
    let src = [
        vec![128u16; 64 * 64],
        vec![128u16; 32 * 32],
        vec![128u16; 32 * 32],
    ];
    let make_tile = || {
        let mut tile = LossyTile::new(Chroma::I420, 100, 8, 64, 64, &src, QmLevels::FLAT);
        tile.ctx.aq.enabled = true;
        tile.ctx.aq.prev_qidx = 100;
        tile.ctx.aq.cur_qidx = 98;
        tile.ctx.aq.read_deltas = true;
        tile.ctx.aq.pending = -2;
        tile
    };

    let mut skipped = make_tile();
    skipped.code_skip_and_sb_tokens_64(true, 0);
    assert!(
        skipped.ctx.aq.read_deltas,
        "a skipped whole superblock must return before read_delta_qindex"
    );
    assert_eq!(skipped.ctx.aq.cur_qidx, 100, "skipped SB must roll AQ back");

    let mut coded = make_tile();
    coded.code_skip_and_sb_tokens_64(false, 0);
    assert!(
        !coded.ctx.aq.read_deltas,
        "a non-skipped whole superblock must consume its delta-Q"
    );
    assert_eq!(
        coded.ctx.aq.cur_qidx, 98,
        "coded SB keeps its signaled AQ qindex"
    );
}

/// Dark protection over a full 64×64 SB of the given i32 plane, with the AV1
/// 8-bit normalization scale for bit depth `bd`.
fn dark_prot(d: &DarkAq, base_q: i32, yp: &[i32], bd: u8) -> i32 {
    let scale = 1.0 / (1u32 << (bd - 8)) as f32;
    crate::aq_common::dark_protection(d, base_q, yp, 64, 0, 0, 64, 64, scale)
}

#[test]
fn dark_protection_targets_dark_structure_only() {
    // 64x64 SBs at three luma levels, each with a coherent striped texture (survives
    // the 2x downsample, so it registers as structure not noise). Ported from
    // `av2/aq.rs`, on the i32 luma plane the AV1 encoder uses.
    let build = |mean: i32| -> Vec<i32> {
        let mut p = vec![0i32; 64 * 64];
        for r in 0..64 {
            for c in 0..64 {
                // 4px-wide stripes: strong at both scales.
                p[r * 64 + c] = mean + if (c / 4) % 2 == 0 { 12 } else { -12 };
            }
        }
        p
    };
    let d = DarkAq::on(); // enabled, min_q = 90 (2026-07-24 gate ship)
    let dark = build(36);
    let bright = build(180);
    let flat_dark = vec![24i32; 64 * 64]; // dark but no structure

    let base_q = 190; // in the gated range (>= 150)
    let d_dark = dark_prot(&d, base_q, &dark, 8);
    let d_bright = dark_prot(&d, base_q, &bright, 8);
    let d_flat = dark_prot(&d, base_q, &flat_dark, 8);
    assert!(
        d_dark > 0,
        "dark structured SB should be protected, got {d_dark}"
    );
    assert_eq!(d_bright, 0, "bright structured SB must not be protected");
    assert_eq!(
        d_flat, 0,
        "dark flat SB (no structure) must not be protected"
    );

    // Gate: disabled below min_q (high quality / low qindex).
    assert_eq!(dark_prot(&d, 60, &dark, 8), 0, "gated out below min_q");
    // Disabled config is always inert.
    assert_eq!(
        dark_prot(&DarkAq::off(), base_q, &dark, 8),
        0,
        "disabled dark AQ must not protect"
    );
}

#[test]
fn dark_protection_bitdepth_normalized() {
    // A 10-bit dark structured SB (all values << 2) must score the SAME protection
    // as its 8-bit counterpart: the stats normalize native depth to 8-bit range.
    let build = |mean: i32, shift: u32| -> Vec<i32> {
        let mut p = vec![0i32; 64 * 64];
        for r in 0..64 {
            for c in 0..64 {
                p[r * 64 + c] = (mean + if (c / 4) % 2 == 0 { 12 } else { -12 }) << shift;
            }
        }
        p
    };
    let d = DarkAq::on();
    let base_q = 190;
    let p8 = build(36, 0);
    let p10 = build(36, 2);
    let d8 = dark_prot(&d, base_q, &p8, 8);
    let d10 = dark_prot(&d, base_q, &p10, 10);
    assert!(d8 > 0);
    assert_eq!(d8, d10, "dark protection must be bit-depth invariant");
}

#[test]
fn chroma_rd_can_favor_a_split_on_color_detail() {
    let mut src = [
        vec![128u16; 32 * 32],
        vec![128u16; 32 * 32],
        vec![128u16; 32 * 32],
    ];
    for y in 0..16 {
        for x in 0..16 {
            let quadrant = (x >= 8) as usize + 2 * (y >= 8) as usize;
            src[1][y * 32 + x] = [24, 232, 216, 40][quadrant];
            src[2][y * 32 + x] = [224, 48, 32, 240][quadrant];
        }
    }
    let tile = LossyTile::new(Chroma::I444, 160, 8, 32, 32, &src, QmLevels::FLAT);
    let none = tile.rd_cost_chroma_partition(0, 0, 16, Part16::None, 1.0, false);
    let split = tile.rd_cost_chroma_partition(0, 0, 16, Part16::Split, 1.0, false);
    assert!(
        split < none,
        "four color-homogeneous chroma blocks should beat one mixed block: split={split}, none={none}"
    );
}

#[test]
fn uv_rate_matches_emitted_cdf_transaction() {
    let src = [
        vec![128u16; 16 * 16],
        vec![128u16; 16 * 16],
        vec![128u16; 16 * 16],
    ];
    let tile = LossyTile::new(Chroma::I444, 120, 8, 16, 16, &src, QmLevels::FLAT);
    let y_mode = PAETH_PRED;
    assert_eq!(
        tile.uv_mode_bits(y_mode, DC_PRED, None),
        cdf_cost(&tile.dcdf().uv_mode[13 + y_mode], DC_PRED)
    );
    let a = [2, -3];
    let expected = cdf_cost(&tile.dcdf().uv_mode[13 + y_mode], CFL_PRED)
        + cdf_cost(&tile.dcdf().cfl_sign, 6)
        + cdf_cost(&tile.dcdf().cfl_alpha[4], 1)
        + cdf_cost(&tile.dcdf().cfl_alpha[2], 2);
    assert_eq!(tile.uv_mode_bits(y_mode, CFL_PRED, Some(a)), expected);
}

#[test]
fn local_chroma_weight_responds_to_local_color_detail() {
    let flat = [
        vec![128u16; 16 * 16],
        vec![128u16; 16 * 16],
        vec![128u16; 16 * 16],
    ];
    let mut color = flat.clone();
    for y in 0..16 {
        for x in 0..16 {
            color[1][y * 16 + x] = if x < 8 { 24 } else { 232 };
            color[2][y * 16 + x] = if y < 8 { 224 } else { 32 };
        }
    }
    let flat_tile = LossyTile::new(Chroma::I444, 120, 8, 16, 16, &flat, QmLevels::FLAT);
    let color_tile = LossyTile::new(Chroma::I444, 120, 8, 16, 16, &color, QmLevels::FLAT);
    assert!(
        color_tile.chroma_partition_weight_at(0, 0, 16, 16)
            > flat_tile.chroma_partition_weight_at(0, 0, 16, 16)
    );
}

#[test]
fn block64_mode_trial_restores_reconstruction() {
    let mut src = [
        vec![0u16; 64 * 64],
        vec![128u16; 64 * 64],
        vec![128u16; 64 * 64],
    ];
    for y in 0..64 {
        for x in 0..64 {
            src[0][y * 64 + x] = ((x * 5 + y * 3 + (x ^ y)) & 255) as u16;
        }
    }
    let mut tile = LossyTile::new(Chroma::I444, 160, 8, 64, 64, &src, QmLevels::FLAT)
        .with_speed(Speed::Medium);
    let before = tile.ctx.recon[0].clone();
    let (_, _, cost, _, _) = tile.rd_pick_luma64(0, 0, true, false, 1.0);
    assert!(cost.is_finite());
    assert_eq!(tile.ctx.recon[0], before);
}

#[test]
fn coefficient_costs_follow_decision_snapshot_switches() {
    let src = std::array::from_fn(|_| vec![128; 16 * 16]);
    let mut tile = LossyTile::new(Chroma::I444, 120, 8, 16, 16, &src, QmLevels::FLAT);
    let prior = tile.model.dec_cdfs.clone();
    let mut updated = (*prior).clone();
    updated.base_tok[1][0][0][..3].copy_from_slice(&[24576, 16384, 8192]);
    updated.br_tok[1][0][0][..3].copy_from_slice(&[28672, 24576, 20480]);
    let updated = std::sync::Arc::new(updated);
    for (snapshot, warmed) in [(prior.clone(), false), (updated, true), (prior, false)] {
        tile.switch_decision_cdfs(snapshot.clone(), warmed);
        let costs = tile.coef_cost_tables();
        let base = &snapshot.base_tok[1][0][0];
        let br = &snapshot.br_tok[1][0][0];
        assert_eq!(costs.bt[1][0][0][0], cdf_cost(base, 0));
        assert_eq!(costs.br[1][0][0][0], cdf_cost(br, 0));
    }
}

#[test]
fn chroma_proxy_matches_full_dc_transform_and_local_weight() {
    for chroma in [Chroma::I420, Chroma::I422, Chroma::I444] {
        let (sx, sy) = (chroma.sub_x(), chroma.sub_y());
        for bd in [8, 10, 12] {
            let mid = 1u16 << (bd - 1);
            let mut src = [
                (0..32 * 32).map(|i| (i % 127) as u16).collect(),
                vec![mid; (32 * 32) >> (sx + sy)],
                vec![mid; (32 * 32) >> (sx + sy)],
            ];
            // U is predicted exactly. A one-sample V error survives in
            // distortion even if the whole quantized transform is zero.
            src[2][0] += 1;
            let tile = LossyTile::new(chroma, 180, bd, 32, 32, &src, QmLevels::FLAT)
                .with_speed(Speed::ExtraSlow);
            let score = tile.chroma_proxy(0, 0, 8, 8, 1.0, false);
            for plane in 1..=2 {
                let mut resid = [0; 64];
                tile.k.rd.residual_dc(
                    &mut resid,
                    &src[plane],
                    tile.cfg.cw,
                    0,
                    0,
                    8,
                    8,
                    i32::from(mid),
                );
                let q = &tile.ctx.cquant;
                let (mut cf, tf) = tile.k.dct.dct8x8_t(&resid, q);
                trellis_optimize(
                    &mut cf,
                    &tf,
                    q.dc_q() as f32,
                    q.ac_q() as f32,
                    &SCAN_8X8,
                    tile.trellis_lambda(),
                );
                assert_eq!(cf, [0; 64]);
                let rr = tile.k.idct.idct_dequant_8x8(&cf, q);
                let distortion = tile.k.rd.chroma_sse(
                    tile.src_blk(plane, 0, 0, 8, 8),
                    bd,
                    &[],
                    i32::from(mid),
                    &rr,
                );
                let expected = crate::partition_rd::rd_cost(
                    tile.proxy_chroma_wsse(distortion),
                    tile.mlam_c(),
                    tile.chroma_rect_bits(&cf, &SCAN_8X8, 8, 8, plane, 0, 0),
                );
                assert_eq!(score.planes[plane - 1].to_bits(), expected.to_bits());
            }
            let (w, h) = (8 << sx, 8 << sy);
            let weight = tile.chroma_partition_weight_at(0, 0, w, h);
            for refine in [false, true] {
                let expected = weight * tile.rd_cost_chroma_block(0, 0, 8, 8, 1.0, refine);
                assert_eq!(
                    tile.weighted_chroma_block(0, 0, w, h, 1.0, refine)
                        .to_bits(),
                    expected.to_bits()
                );
            }
        }
    }
}

#[test]
fn chroma_proxy_refinement_preserves_dc_and_respects_reconstruction_epoch() {
    let mut src = [vec![0; 32 * 32], vec![0; 32 * 32], vec![127; 32 * 32]];
    for i in 0..32 * 32 {
        let luma = ((i * 17 + i / 32) & 255) as u16;
        src[0][i] = luma;
        src[1][i] = 32 + luma / 2;
    }
    let mut tile = LossyTile::new(Chroma::I444, 120, 8, 32, 32, &src, QmLevels::FLAT);
    let cost = |t: &LossyTile<'_>, refine| t.rd_cost_chroma_block(16, 16, 16, 16, 1.0, refine);
    let dc = cost(&tile, false);
    let refined = cost(&tile, true);
    assert!(refined <= dc);
    assert_eq!(dc.to_bits(), cost(&tile, false).to_bits());
    assert_eq!(tile.memo.chroma_rd_cache.borrow().len(), 1);
    tile.clear_sb_rd_caches();
    assert_eq!(refined.to_bits(), cost(&tile, true).to_bits());
    assert_eq!(dc.to_bits(), cost(&tile, false).to_bits());

    tile.ctx.recon[1].fill(96);
    tile.memo.emit_epoch.set(1);
    let after = cost(&tile, true);
    assert_ne!(after.to_bits(), refined.to_bits());
    tile.clear_sb_rd_caches();
    assert_eq!(after.to_bits(), cost(&tile, true).to_bits());
}

#[test]
fn chroma64_reuses_children_in_plane_order_at_display_edge() {
    let src = std::array::from_fn(|plane| {
        (0..64 * 64)
            .map(|i| {
                let (x, y) = (i % 64, i / 64);
                let quadrant = x / 32 + 2 * (y / 32);
                ((x * (plane + 1) + y * (quadrant + 5) + plane * x * y) % 256) as u16
            })
            .collect()
    });
    let mut tile = LossyTile::new(Chroma::I444, 120, 8, 64, 64, &src, QmLevels::FLAT);
    tile.cfg.vis = [(61, 59); 3];
    let prdo = 1.125;
    let expected = tile.rd_cost_chroma64_uncached(0, 0, prdo);
    assert_eq!(
        tile.rd_cost_chroma64(0, 0, prdo).to_bits(),
        expected.to_bits()
    );
    assert_eq!(tile.memo.chroma_rd_cache.borrow().len(), 4);
    for (x, y) in [(0, 0), (32, 0), (0, 32), (32, 32)] {
        tile.rd_cost_chroma_block(x, y, 32, 32, prdo, false);
    }
    assert_eq!(tile.memo.chroma_rd_cache.borrow().len(), 4);
}

#[test]
fn fast_screen_palette_codes_a_bilevel_block_without_residual() {
    let mut src = std::array::from_fn(|_| vec![128u16; 256]);
    for (i, v) in src[0].iter_mut().enumerate() {
        *v = if (i * i + i / 16) % 7 < 3 { 0 } else { 255 };
    }
    let mut tile =
        LossyTile::new(Chroma::I444, 120, 8, 16, 16, &src, QmLevels::FLAT).with_speed(Speed::Fast);
    assert!(!tile.try_palette());
    tile.cfg.screen_frame = true;
    let pick = tile.pick_luma16(0, 0, false, false);
    assert!(pick.palette.is_some());
    assert!(pick.cf.iter().all(|&c| c == 0));
    for (&pixel, &prediction) in src[0].iter().zip(pick.pred.iter()) {
        assert_eq!(i32::from(pixel), prediction);
    }
    tile.cfg.screen_content = false;
    assert!(tile.pick_luma16(0, 0, false, false).palette.is_none());
}

#[test]
fn screen_dc_rounds_outward_on_solid_black_and_white() {
    // Both neighbouring edges have the opposite colour. At qindex 152
    // the nearest DC level reconstructs 1 or 254 across the whole block.
    for solid in [0u16, 255] {
        let src = [vec![solid; 32 * 32], vec![128; 16 * 16], vec![128; 16 * 16]];
        let mut tile = LossyTile::new(Chroma::I420, 152, 8, 32, 32, &src, QmLevels::FLAT)
            .with_speed(Speed::Fast);
        tile.cfg.screen_frame = true;
        tile.cfg.sparse_edges = true;
        tile.ctx.recon[0].fill(255 - solid);
        let pick = tile.pick_luma16(2, 2, false, false);
        assert_eq!(pick.txtp16, 0);
        let rr = tile.k.idct.idct_dequant_16x16(&pick.cf, &tile.ctx.quant);
        for (&p, r) in pick.pred.iter().zip(rr) {
            assert_eq!((p + r).clamp(0, 255), i32::from(solid));
        }
    }
}

#[test]
fn coarse_contour_filter_scales_chroma_with_sample_spacing() {
    for chroma in [Chroma::I420, Chroma::I444] {
        assert!(edge_cdef(15, 64, chroma).is_none());
        let mid = edge_cdef(95, 64, chroma).unwrap();
        assert_eq!(mid.params.strengths, [(8, 2, 6, 2)]);
        for q in [96, 103] {
            let transition = edge_cdef(q, 64, chroma).unwrap();
            assert_eq!(transition.params.strengths, [(15, 2, 12, 2)]);
        }
        let uv = if chroma == Chroma::I420 {
            (7, 1)
        } else {
            (15, 2)
        };
        for q in [104, 128, 255] {
            let coarse = edge_cdef(q, 64, chroma).unwrap();
            assert_eq!(coarse.params.strengths, [(15, 2, uv.0, uv.1)]);
            assert_eq!(coarse.params.bits, 0);
            assert!(coarse.grid.is_empty());
        }
    }
}

#[test]
fn contour_detection_requires_smooth_and_sharp_cells_at_each_depth() {
    for bd in [8, 10, 12] {
        let mut y = vec![0u16; 64 * 64];
        assert!(!has_sparse_edges(&y, 64, 64, bd));
        for (i, v) in y.iter_mut().enumerate() {
            *v = ((i % 2) as u16 * 48) << (bd - 8);
        }
        assert!(!has_sparse_edges(&y, 64, 64, bd));
        for row in y.chunks_exact_mut(64) {
            for block in row.chunks_exact_mut(16) {
                block[..8].fill(0);
            }
        }
        assert!(has_sparse_edges(&y, 64, 64, bd));
        assert!(!has_sparse_edges(&y, 64, 8, bd));
    }
}

#[test]
fn rect_trial_matches_sequential_emission_at_the_exact_error_limit() {
    let n = Node {
        bl: 3,
        x8: 2,
        y8: 2,
        sz8: 2,
        thr: false,
        lhb: false,
    };
    for chroma in [Chroma::I420, Chroma::I422, Chroma::I444] {
        for vert in [false, true] {
            if vert && chroma == Chroma::I422 {
                continue;
            }
            for screen in [false, true] {
                let src = std::array::from_fn(|p| {
                    let (w, h) = if p == 0 {
                        (32, 32)
                    } else {
                        (32 >> chroma.sub_x(), 32 >> chroma.sub_y())
                    };
                    (0..w * h)
                        .map(|i| {
                            let (x, y) = (i % w, i / w);
                            if screen {
                                [17, 192, 244][(x / 5 + y / 3 + p) % 3]
                            } else {
                                ((x * 13 + y * 7 + p * 11 + x * y / 7) % 251) as u16
                            }
                        })
                        .collect()
                });
                let fresh = || {
                    let mut t = LossyTile::new(chroma, 122, 8, 32, 32, &src, QmLevels::FLAT)
                        .with_visible(29, 31)
                        .with_speed(Speed::ExtraSlow)
                        .with_screen_content(screen);
                    t.cfg.screen_frame = screen;
                    t.ctx.recon.clone_from(&src);
                    t.ctx.a_mode[4..8].fill(V_PRED as u8);
                    t.ctx.l_mode[4..8].fill(H_PRED as u8);
                    if screen {
                        t.ctx.l_palette[4] = vec![17, 192];
                        t.ctx.a_palette[4] = vec![17, 244];
                    }
                    t.ent.enc.set_semantic_cdfs(&t.ent.cdfs.semantic_slots());
                    t.ent.enc.begin_semantic_sink();
                    t
                };
                let mut reference = fresh();
                reference.code_rect16(&n, vert, 2);
                let error: i64 = (0..4)
                    .map(|i| reference.trial_quadrant(16, 16, 8, i).0)
                    .sum();
                let mut trial = fresh();
                assert!(trial.trial_rect16(&n, vert, error));
                assert!(
                    trial.ctx == reference.ctx,
                    "{chroma:?} vert={vert} screen={screen}"
                );
                assert_eq!(trial.ent.cdfs.skip_stats, reference.ent.cdfs.skip_stats);
                let (a, b) = (
                    trial.ent.enc.take_semantic(),
                    reference.ent.enc.take_semantic(),
                );
                assert_eq!(a.ops, b.ops);
                assert_eq!(a.cdef_point, b.cdef_point);

                let mut losing = fresh();
                let before = losing.ctx.clone();
                let snap = losing.trial_snapshot(2, 2, 2);
                assert!(!losing.trial_rect16(&n, vert, error - 1));
                losing.trial_restore(2, 2, 2, &snap);
                assert!(before == losing.ctx);
            }
        }
    }
}

#[test]
fn trial_prefix_bits_match_single_pass_after_nested_captures() {
    let src = std::array::from_fn(|p| {
        (0..32 * 32)
            .map(|i| ((i * 19 + p * 13 + i / 32 * 5) % 247) as u16)
            .collect()
    });
    let mut tile = LossyTile::new(Chroma::I444, 122, 8, 32, 32, &src, QmLevels::FLAT)
        .with_speed(Speed::ExtraSlow);
    tile.ent
        .enc
        .set_semantic_cdfs(&tile.ent.cdfs.semantic_slots());
    tile.ent.enc.begin_semantic_sink();
    let n = Node {
        bl: 2,
        x8: 0,
        y8: 0,
        sz8: 4,
        thr: false,
        lhb: false,
    };
    let mut cursor = 0;
    let mut prefix = 0.0;
    let mut dist = [(0, 0); 4];
    assert!(tile.code_split_while(&n, |t, i| {
        dist[i] = t.trial_quadrant(0, 0, 16, i);
        let next = t
            .ent
            .enc
            .semantic_bits_since(&t.trial_cost_tables(), &mut cursor, prefix);
        assert!(next >= prefix);
        prefix = next;
        true
    }));
    let tokens = tile.ent.enc.take_semantic();
    assert_eq!(cursor, tokens.ops.len());
    assert_eq!(prefix, tokens.estimate_bits(&tile.trial_cost_tables()));
    assert_eq!(
        dist,
        std::array::from_fn(|i| tile.trial_quadrant(0, 0, 16, i))
    );
}

#[test]
fn losing_split_prefix_restores_the_unsplit_winner() {
    let src = std::array::from_fn(|_| vec![128u16; 32 * 32]);
    let fresh = || {
        let mut tile = LossyTile::new(Chroma::I444, 122, 8, 32, 32, &src, QmLevels::FLAT)
            .with_speed(Speed::ExtraSlow);
        tile.ent
            .enc
            .set_semantic_cdfs(&tile.ent.cdfs.semantic_slots());
        tile.ent.enc.begin_semantic_sink();
        tile
    };
    let n = Node {
        bl: 2,
        x8: 0,
        y8: 0,
        sz8: 4,
        thr: false,
        lhb: false,
    };
    let mut reference = fresh();
    reference.code_partition(&n, Part16::None);
    let expected = reference.ent.enc.take_semantic();
    let limit = expected.estimate_bits(&reference.trial_cost_tables());
    // The constant source has no distortion. Check that the split really
    // loses on syntax before its last child, then exercise full rollback.
    let mut split = fresh();
    let (mut cursor, mut bits, mut last) = (0, 0.0, 0);
    assert!(!split.code_split_while(&n, |tile, i| {
        bits = tile
            .ent
            .enc
            .semantic_bits_since(&tile.trial_cost_tables(), &mut cursor, bits);
        last = i;
        bits < limit
    }));
    assert!(last < 3);
    let mut trial = fresh();
    trial.trial_partition(n.bl, n.x8, n.y8, n.sz8, n.thr, n.lhb, false);
    let actual = trial.ent.enc.take_semantic();
    assert!(trial.ctx == reference.ctx);
    assert_eq!(trial.ent.cdfs.skip_stats, reference.ent.cdfs.skip_stats);
    assert_eq!(actual.ops, expected.ops);
    assert_eq!(actual.cdef_point, expected.cdef_point);
}

#[test]
fn whole32_trial_keeps_isolated_contours_and_respects_forced_partitions() {
    let node = Node {
        bl: 2,
        x8: 0,
        y8: 0,
        sz8: 4,
        thr: false,
        lhb: false,
    };
    for bd in [8, 10, 12] {
        // Alternating endpoints separated by 40 have standard deviation 20.
        for (cells, step, dense) in [(7, 40, false), (8, 39, false), (8, 40, true)] {
            let src = std::array::from_fn(|_| {
                (0..32 * 32)
                    .map(|i| {
                        let cell = (i / 256) * 4 + (i % 32) / 8;
                        if cell < cells && i % 2 == 1 {
                            (step as u16) << (bd - 8)
                        } else {
                            0
                        }
                    })
                    .collect()
            });
            let mut tile = LossyTile::new(Chroma::I444, 120, bd, 32, 32, &src, QmLevels::FLAT)
                .with_speed(Speed::ExtraSlow);
            tile.cfg.sparse_edges = true;
            assert_eq!(tile.dense_contours32(0, 0), dense);
            let choice = tile.decide_node(&node, NodeKind::Full, None);
            assert_eq!(
                choice,
                if dense {
                    NodeChoice::Part(Part16::Split)
                } else {
                    NodeChoice::Trial { skip_none: false }
                }
            );
            assert_eq!(
                tile.decide_node(&node, NodeKind::Full, Some(Part16::None)),
                NodeChoice::Part(Part16::None)
            );
        }
    }
}

#[test]
fn fine_contour_trials_preserve_straight_edges_and_chroma_choices() {
    let node = Node {
        bl: 3,
        x8: 2,
        y8: 2,
        sz8: 2,
        thr: false,
        lhb: false,
    };
    for bd in [8, 10, 12] {
        let scale = 1u16 << (bd - 8);
        for (count, step, prune) in [(3, 17, false), (4, 16, false), (4, 17, true)] {
            let mut src = std::array::from_fn(|_| vec![0u16; 32 * 32]);
            for i in 0..count {
                src[0][(18 + i) * 32 + 18 + i] = step * scale;
            }
            for chroma in [Chroma::I420, Chroma::I422, Chroma::I444] {
                let mut tile = LossyTile::new(chroma, 32, bd, 32, 32, &src, QmLevels::FLAT)
                    .with_speed(Speed::ExtraSlow);
                tile.cfg.sparse_edges = true;
                tile.ctx.aq.enabled = true;
                tile.ctx.aq.base_q = 32;
                let full = if chroma == Chroma::I422 { 3 } else { 4 };
                let n = if prune && chroma == Chroma::I420 {
                    2
                } else {
                    full
                };
                assert_eq!(tile.trial_legs(&node, false).len(), n);
                assert_eq!(tile.trial_legs(&node, true).len(), full - 1);
                tile.ctx.aq.base_q = 120;
                assert_eq!(tile.trial_legs(&node, false).len(), full);
            }
        }
        for step in [95, 96] {
            let mut src = std::array::from_fn(|_| vec![0u16; 32 * 32]);
            for row in src[0].chunks_exact_mut(32) {
                row[22..].fill(step * scale);
            }
            for chroma in [Chroma::I420, Chroma::I422, Chroma::I444] {
                let mut tile = LossyTile::new(chroma, 32, bd, 32, 32, &src, QmLevels::FLAT)
                    .with_speed(Speed::ExtraSlow);
                tile.cfg.sparse_edges = true;
                tile.ctx.aq.enabled = true;
                tile.ctx.aq.base_q = 32;
                assert!(!tile.prune_contour_trial(16, 16, 16));
                assert_eq!(
                    tile.prune_contour_trial(0, 0, 32),
                    step == 96 && chroma != Chroma::I422
                );
                tile.cfg.screen_frame = true;
                assert!(!tile.prune_contour_trial(0, 0, 32));
                tile.cfg.screen_frame = false;
                tile.cfg.speed = Speed::Slow;
                assert!(!tile.prune_contour_trial(0, 0, 32));
            }
        }
    }
}

#[test]
fn reused_snapshots_restore_nested_regions_and_palettes() {
    for chroma in [Chroma::I420, Chroma::I422, Chroma::I444] {
        let src = std::array::from_fn(|p| {
            let len = if p == 0 {
                1024
            } else {
                1024 >> (chroma.sub_x() + chroma.sub_y())
            };
            vec![128u16; len]
        });
        let mut tile = LossyTile::new(chroma, 120, 8, 32, 32, &src, QmLevels::FLAT)
            .with_speed(Speed::ExtraSlow);
        tile.ctx.a_palette[4] = vec![33, 51];
        tile.ctx.l_palette_uv[4] = vec![8, 41, 135];
        let original = tile.ctx.clone();
        let parent = tile.trial_snapshot(0, 0, 4);
        tile.ctx.a_palette[4].clear();
        tile.ctx.l_palette_uv[4] = vec![11, 89];
        tile.ctx.recon[0][16 * 32 + 16] = 57;
        let partial = tile.ctx.clone();
        let child = tile.trial_snapshot(2, 2, 2);
        tile.ctx.a_palette[4].push(72);
        tile.ctx.recon[0][16 * 32 + 16] = 77;
        tile.trial_restore(2, 2, 2, &child);
        assert!(tile.ctx == partial);
        tile.trial_restore(0, 0, 4, &parent);
        assert!(tile.ctx == original);
        tile.run.snapshots.extend([child, parent]);
        let small = tile.trial_snapshot(2, 2, 2);
        let large = tile.trial_snapshot(0, 0, 4);
        assert!(tile.run.snapshots.is_empty());
        for (x, n, snap) in [(2, 2, small), (0, 4, large)] {
            tile.ctx.a_palette[4].clear();
            tile.ctx.l_palette_uv[4].clear();
            for plane in &mut tile.ctx.recon {
                *plane.last_mut().unwrap() = 197;
            }
            tile.ctx.maps.skip8[15] ^= true;
            tile.trial_restore(x, x, n, &snap);
            assert!(tile.ctx == original);
        }
    }
}

#[test]
fn partition_rate_limit_keeps_every_winning_coefficient_price() {
    let src = std::array::from_fn(|_| vec![0; 64 * 64]);
    let tile = LossyTile::new(Chroma::I444, 80, 8, 64, 64, &src, QmLevels::FLAT)
        .with_speed(Speed::ExtraSlow);
    for lambda in [-1.0, 0.0, 0.013, 1.0, 2.775, 117.25, 8192.0] {
        if lambda <= 0.0 {
            assert_eq!(tile.partition_rate_limit(0.0, 1.0, lambda), f32::INFINITY);
        }
        for (dim, scan) in [
            (8, &SCAN_8X8[..]),
            (16, &SCAN_16X16[..]),
            (32, &SCAN_32X32[..]),
        ] {
            let mut cf = vec![0; dim * dim];
            for eob in [0, 1, 16, 17, 32, scan.len() - 1] {
                cf[scan[eob] as usize] = 1 + (eob % 27) as i32;
                let txtp = usize::from(dim != 32);
                let price =
                    |limit| tile.luma_bits_bounded(&cf, scan, dim, 0, 0, DC_PRED, txtp, limit);
                let full = price(f32::INFINITY);
                for d in [-0.75, 0.0, 137.13, 65535.0, 1.0e9] {
                    let cost = |bits| crate::partition_rd::rd_cost(d, lambda, bits);
                    let total = cost(full);
                    for best in [d, total.next_down(), total, total.next_up(), f32::INFINITY] {
                        let limit = tile.partition_rate_limit(best, d, lambda);
                        let bounded = if limit < 0.0 {
                            f32::INFINITY
                        } else {
                            cost(price(limit))
                        };
                        assert_eq!(bounded < best, total < best);
                        assert_eq!(bounded.min(best).to_bits(), total.min(best).to_bits());
                    }
                }
            }
        }
    }
}

#[test]
fn split4_all_modes_share_only_the_prediction_on_uniform_edges() {
    let src = std::array::from_fn(|_| (0..32 * 32).map(|i| (i * 37 % 256) as u16).collect());
    let mut tile = LossyTile::new(Chroma::I444, 32, 8, 32, 32, &src, QmLevels::FLAT)
        .with_speed(Speed::ExtraSlow);
    tile.ctx.aq.enabled = true;
    tile.ctx.aq.base_q = 32;
    tile.ctx.recon[0].fill(107);
    assert!(tile.top_band());
    let (lambda, mlam) = (0.05, 1.75);
    let (dc, ac) = (tile.ctx.quant.dc_q() as f32, tile.ctx.quant.ac_q() as f32);
    let mut expected = rate_cost(mlam, tile.part_bl8_rate(1, 1, 3));
    for (x, y) in [(8, 8), (12, 8), (8, 12), (12, 12)] {
        let pred = [107; 16];
        let mut resid = [0; 16];
        tile.k
            .rd
            .residual_pred(&mut resid, &pred, &src[0], 32, x, y, 4, 4);
        let (mut cf, tf) = tile.k.dct.dct4x4_t(&resid, &tile.ctx.quant);
        trellis_optimize(&mut cf, &tf, dc, ac, &SCAN_4X4, lambda);
        let rr = tile.k.idct.idct_dequant_4x4(&cf, &tile.ctx.quant);
        let dist = tile.luma_partition_distortion(x, y, 4, 4, ac, &pred, 0, &rr);
        let mut best = f32::INFINITY;
        for m in [DC_PRED, V_PRED, H_PRED, SMOOTH_PRED, PAETH_PRED] {
            let mode_bits = if crate::tuning::get().exact_8x8_mode_rate {
                tile.mode_bits(x, y, m)
            } else {
                4.0
            };
            let bits = tile.luma_bits(&cf, &SCAN_4X4, 4, x, y, m, 1) + mode_bits;
            best = best.min(crate::partition_rd::rd_cost(dist, mlam, bits));
        }
        expected += best;
    }
    let got = tile.rd_cost_split4_luma(8, 8, lambda, mlam, f32::INFINITY, 1.0);
    assert_eq!(got.to_bits(), expected.to_bits());
}

#[test]
fn losing_split4_prefix_does_not_poison_full_price_or_change_ties() {
    let src = std::array::from_fn(|_| {
        (0..32 * 32)
            .map(|i| if (i / 4 + i / 128) % 2 == 0 { 16 } else { 240 })
            .collect()
    });
    let tile = LossyTile::new(Chroma::I444, 120, 8, 32, 32, &src, QmLevels::FLAT)
        .with_speed(Speed::ExtraSlow);
    let price = |limit, bias| tile.rd_cost_split4_luma(0, 0, 0.05, 1.0, limit, bias);
    let signal = tile.part_bl8_rate(0, 0, 3);
    let bias = 1.125;
    assert_eq!(price(signal * bias, bias), f32::INFINITY);
    assert!(tile.memo.split4_rd_cache.borrow().is_empty());
    let full = price(f32::INFINITY, bias);
    assert!(full.is_finite() && full > signal);
    for limit in [
        signal,
        (full * bias).next_down(),
        full * bias,
        (full * bias).next_up(),
    ] {
        tile.clear_sb_rd_caches();
        assert_eq!(limit.min(price(limit, bias) * bias), limit.min(full * bias));
        assert_eq!(price(f32::INFINITY, bias).to_bits(), full.to_bits());
    }
    tile.clear_sb_rd_caches();
    assert_eq!(price(-1.0, -0.5).to_bits(), full.to_bits());
}

#[test]
fn rectangular_pair_bound_keeps_the_original_sum_and_ties() {
    let src = std::array::from_fn(|_| {
        (0..32 * 32)
            .map(|i| ((i * 13 + i / 32 * 31) % 251) as u16)
            .collect()
    });
    let tile = LossyTile::new(Chroma::I444, 120, 8, 32, 32, &src, QmLevels::FLAT)
        .with_speed(Speed::ExtraSlow);
    for vert in [false, true] {
        let (x, y) = if vert { (8, 0) } else { (0, 8) };
        let first = tile.rd_cost_rect16_leaf(0, 0, vert, false, false, 1.0);
        let second = tile.rd_cost_rect16_leaf(x, y, vert, false, false, 1.0);
        let signal = rate_cost(
            tile.mlam(),
            tile.part16_rate(0, 0, if vert { 2 } else { 1 }),
        );
        let bias = 1.125;
        let limit = (signal + first) * bias;
        let price = |best| tile.rd_cost_rect16_pair(0, 0, vert, false, false, 1.0, bias, best);
        tile.clear_sb_rd_caches();
        assert_eq!(price(limit), f32::INFINITY);
        assert_eq!(tile.memo.rect_leaf_cache.borrow().len(), 1);
        assert_eq!(
            price(limit.next_up()).to_bits(),
            (signal + first + second).to_bits()
        );
        assert_eq!(tile.memo.rect_leaf_cache.borrow().len(), 2);
    }
}

#[test]
fn retained_rectangular_transform_matches_fresh_reconstruction_and_price() {
    for pattern in 0..4 {
        let src = std::array::from_fn(|_| {
            (0..32 * 32)
                .map(|i| match pattern {
                    0 => 128,
                    1 => [0, 255][i / 3 % 2],
                    2 => ((i * 5 + i / 32 * 3) % 190) as u16,
                    _ => ((i * 13 + i / 32 * 31) % 251) as u16,
                })
                .collect()
        });
        let mut tile = LossyTile::new(Chroma::I444, 120, 8, 32, 32, &src, QmLevels::FLAT)
            .with_speed(Speed::ExtraSlow);
        tile.cfg.screen_frame = pattern < 2;
        let lam = tile.trellis_lambda();
        let mlam = tile.lambda_d();
        for vert in [false, true] {
            let (w, h, scan) = if vert {
                (8, 16, &SCAN_8X16)
            } else {
                (16, 8, &SCAN_16X8)
            };
            for refine in [false, true] {
                let win =
                    tile.rect16_luma_mode_search(0, 0, vert, false, false, 128, lam, mlam, refine);
                let mode = filter_intra_tx_mode(win.filter, win.mode);
                let verify = |tx: &RectTx| {
                    let rr =
                        inv_rect_luma_128(&tile.k.idct, &tx.cf, &tile.ctx.quant, vert, tx.txtp);
                    assert_eq!(tx.rr, rr);
                    let bits = match tx.txtp {
                        RECT_SPLIT_TXTP => tile.rect_split_bits(&tx.cf, vert, 0, 0, mode),
                        2 | 3 => tile.luma_rect_bits_1d(&tx.cf, w, tx.txtp == 2, 0, 0, mode),
                        t => tile.luma_rect_bits(&tx.cf, scan, w, h, 0, 0, mode, t),
                    };
                    assert_eq!(tx.bits.to_bits(), bits.to_bits());
                };
                verify(&win.dct);
                let tx = tile.rect_leaf_tx_trial(
                    &win.resid,
                    win.dct,
                    &win.pred,
                    0,
                    0,
                    vert,
                    mode,
                    lam,
                    mlam,
                    refine,
                    win.palette.is_some(),
                    win.filter.is_none(),
                );
                verify(&tx);
                verify(&tile.rect_split_try(&win.resid, &win.pred, 0, 0, vert, mode, lam));
            }
        }
    }
}

#[test]
fn square_trial_shortcut_keeps_every_winning_rectangle() {
    for pattern in 0..4 {
        let src = std::array::from_fn(|p| {
            (0..32 * 32)
                .map(|i| {
                    let (x, y) = (i % 32, i / 32);
                    match pattern {
                        0 => 128,
                        1 => (x / 8 * 60 + p * 3) as u16,
                        2 => (y / 8 * 60 + p * 3) as u16,
                        _ => ((x * 17 + y * 31 + p * 41) % 251) as u16,
                    }
                })
                .collect()
        });
        let tile = LossyTile::new(Chroma::I444, 120, 8, 32, 32, &src, QmLevels::FLAT)
            .with_speed(Speed::ExtraSlow);
        let equivalent = |p| if p == Part16::Split { Part16::None } else { p };
        for (x, y) in [(0, 0), (2, 0), (0, 2), (2, 2)] {
            let pick = |shortcut| tile.rd_choice_16_inner(x, y, y == 0, x == 0, shortcut).0;
            assert_eq!(equivalent(pick(true)), equivalent(pick(false)));
        }
    }
}

#[test]
fn contour_trials_respect_speed_and_screen_tools() {
    let src = std::array::from_fn(|_| vec![128u16; 32 * 32]);
    let mut tile = LossyTile::new(Chroma::I444, 120, 8, 32, 32, &src, QmLevels::FLAT);
    tile.cfg.sparse_edges = true;
    tile.cfg.speed = Speed::Fast;
    assert!(!tile.trial_level_on(2));
    tile.cfg.speed = Speed::Medium;
    assert!(tile.trial_level_on(2));
    assert!(!tile.trial_level_on(4));
    assert!(!tile.trial_src_gate(0, 0, 16));
    tile.cfg.speed = Speed::Slow;
    assert!(tile.trial_level_on(4));
    tile.cfg.screen_frame = true;
    assert!(!tile.trial_level_on(2));
    tile.cfg.screen_frame = false;
    tile.cfg.allow_intrabc = true;
    assert!(!tile.trial_level_on(2));
}

#[test]
fn tx4_trials_price_progressive_contexts_and_restore_them_even_on_early_exit() {
    // A flat source at the origin produces zero residuals. Start with
    // nonzero coefficient neighbours so each coded zero changes the next
    // TX's skip context: 6 at the corner, 3 on the edges, 1 inside.
    let src = std::array::from_fn(|_| vec![128; 16 * 16]);
    let mut tile = LossyTile::new(Chroma::I444, 120, 8, 16, 16, &src, QmLevels::FLAT);
    tile.ctx.recon[0].fill(23);
    tile.ctx.a_coef[0].fill(0x84);
    tile.ctx.l_coef[0].fill(4);
    let before = tile.ctx.recon[0].clone();
    let lam = tile.trellis_lambda();
    let mlam = tile.mlam();
    let [inside, edge, corner] = [1, 3, 6].map(|ctx| {
        let bits = cdf_cost(&tile.dcdf().txb_skip[0][ctx], 1);
        assert_eq!(tile.luma_bits_1d_4x4(&[0; 16], true, ctx, 0, DC_PRED), bits);
        bits
    });
    let bits = corner + edge + edge + inside;
    let depth = tile.tx_depth_bits(0, 0, 8, 8, 1);
    let tie = rd_cost_i64(0, mlam, bits + depth);
    for bound in [
        0.0,
        rd_cost_i64(0, mlam, corner + edge + depth),
        tie,
        tie.next_up(),
    ] {
        let result = tile.split4tx_try(0, 0, DC_PRED, 0, false, false, lam, mlam, bound);
        assert_eq!(result.is_some(), bound > tie);
        if let Some((_, _, sse, rate, _)) = result {
            assert_eq!((sse, rate), (0, bits));
        }
        assert_eq!(tile.ctx.recon[0], before);
        assert_eq!(tile.ctx.a_coef[0], [0x84; 4]);
        assert_eq!(tile.ctx.l_coef[0], [4; 4]);
    }

    let depth = tile.tx_depth_bits(0, 0, 16, 16, 2);
    let cost = |n| {
        let bits = (0..n).fold(0.0, |sum, i| {
            sum + match (i % 4, i / 4) {
                (0, 0) => corner,
                (0, _) | (_, 0) => edge,
                _ => inside,
            }
        });
        rd_cost_i64(0, mlam, bits + depth)
    };
    let tie = cost(16);
    for bound in [0.0, cost(4), tie, tie.next_up()] {
        let result = tile.split16_depth2_try(0, 0, DC_PRED, 0, false, false, lam, mlam, bound);
        assert_eq!(result.is_some(), bound > tie);
        assert_eq!(tile.ctx.recon[0], before);
        assert_eq!(tile.ctx.a_coef[0], [0x84; 4]);
        assert_eq!(tile.ctx.l_coef[0], [4; 4]);
    }
}

#[test]
fn bounded_tx_splits_restore_recon_and_contexts() {
    let src = std::array::from_fn(|_| vec![128; 32 * 32]);
    let mut tile = LossyTile::new(Chroma::I444, 120, 8, 32, 32, &src, QmLevels::FLAT);
    tile.ctx.recon[0].fill(23);
    tile.ctx.a_coef[0].fill(0x80);
    tile.ctx.l_coef[0].fill(0);
    let before = tile.ctx.recon[0].clone();
    let lam = tile.trellis_lambda();
    let mlam = tile.mlam();
    let depth_bits = tile.tx_depth_bits(0, 0, 16, 16, 1);
    let mode_bits = tile.luma_intra_syntax_bits(0, 0, 16, 16, DC_PRED, 0);
    let full = tile
        .split16_luma_try(
            0,
            0,
            DC_PRED,
            0,
            false,
            false,
            lam,
            mlam,
            Split16Bound::Banding(0),
        )
        .unwrap();
    let tie = rd_cost_i64(full.sse, mlam, full.bits + depth_bits + mode_bits);
    for best in [0.0, 0.6 * tie, tie, tie.next_up()] {
        let bound = Split16Bound::Rd {
            best,
            depth_bits,
            mode_bits,
        };
        let trial = tile.split16_luma_try(0, 0, DC_PRED, 0, false, false, lam, mlam, bound);
        assert_eq!(trial.is_some(), best > tie);
        if let Some(result) = trial {
            assert_eq!(result, full);
        }
        assert_eq!(tile.ctx.recon[0], before);
        assert_eq!(tile.ctx.a_coef[0], [0x80; 8]);
        assert_eq!(tile.ctx.l_coef[0], [0; 8]);
    }
    // With a flat source all sixteen TX8s code only their skip bit.
    let skip = tile.luma_bits_ctx_bounded(
        &[0; 64],
        &SCAN_8X8,
        8,
        0,
        0,
        DC_PRED,
        1,
        1,
        0,
        f32::INFINITY,
    );
    assert_eq!(tile.luma_bits_1d_8x8(&[0; 64], true, 1, 0, DC_PRED), skip);
    let depth = tile.tx_depth_bits(0, 0, 32, 32, 2);
    let cost = |n| rd_cost_i64(0, mlam, (0..n).fold(0.0, |sum, _| sum + skip) + depth);
    let tie = cost(16);
    for best in [0.0, cost(4), tie, tie.next_up()] {
        let trial = tile.split32_depth2_try(0, 0, DC_PRED, 0, false, false, lam, mlam, best);
        assert_eq!(trial.is_some(), best > tie);
        assert_eq!(tile.ctx.recon[0], before);
        assert_eq!(tile.ctx.a_coef[0], [0x80; 8]);
        assert_eq!(tile.ctx.l_coef[0], [0; 8]);
    }
}
