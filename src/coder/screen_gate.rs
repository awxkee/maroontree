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

// Frame-level screen-content gate (IntraBC coverage / few-colour verdicts).

/// Sharp contours on smooth fields can contain too many antialiased shades
/// for the palette test. Look for both features within the same 16x16 block
/// so a photo with a flat sky and a textured foreground rarely qualifies.
fn has_sparse_edges(luma: &[u16], stride: usize, h: usize, bd: u8) -> bool {
    let (cols, rows) = (stride / 16, h / 16);
    let total = cols * rows;
    if total < 16 {
        return false;
    }
    // 16 * sum(x^2) - sum(x)^2 = 16^2 * variance. Use standard deviation
    // thresholds of 2 (smooth) and 20 (edge), both in 8-bit sample units.
    let scale = 256i64 << (2 * (bd - 8));
    let mut mixed = 0;
    for row in 0..rows {
        for col in 0..cols {
            let cells = block_moment_grid_16x16(luma, stride, col * 16, row * 16);
            let mut flat = 0;
            let mut edge = false;
            for (sum, sq) in cells {
                let var = 16 * sq - sum * sum;
                flat += usize::from(var <= 4 * scale);
                edge |= var >= 400 * scale;
            }
            if flat >= 4 && edge {
                mixed += 1;
                if mixed * 8 >= total {
                    return true;
                }
            }
        }
    }
    false
}

/// Frame-level screen-content verdicts from `screen_frame_gate`.
#[derive(Default)]
struct ScreenGate {
    /// Keep the index only if IntraBC pays for losing the loop filters.
    ibc_index: Option<LossyIbcIndex>,
    /// Enough few-colour (palette-exact) 16x16 blocks for the text palette
    /// tools (map Viterbi, colour-cache pricing) to be worth their time.
    few_colour: bool,
}

/// Count distinct luma values on a high-contrast block up to the caller's
/// limit. The screen gate needs neither the frequencies nor the sorted list.
/// Over-limit and low-contrast blocks both fail every test at this limit.
fn screen_color_count(
    src: &[u16],
    stride: usize,
    px: usize,
    py: usize,
    dim: usize,
    bd: u8,
    limit: u32,
) -> Option<u32> {
    debug_assert!(dim > 0);
    let mut seen = [0u64; 64];
    let mut count = 0;
    let (mut lo, mut hi) = (u16::MAX, 0u16);
    for y in py..py + dim {
        for &v in &src[y * stride + px..][..dim] {
            let word = &mut seen[usize::from(v >> 6)];
            let bit = 1u64 << (v & 63);
            if *word & bit == 0 {
                count += 1;
                if count > limit {
                    return None;
                }
                *word |= bit;
                lo = lo.min(v);
                hi = hi.max(v);
            }
        }
    }
    (hi - lo >= 64 << (bd - 8)).then_some(count)
}

/// Decide the two frame-level screen-content bits with a rate model instead
/// of a duplicate count.
///
/// IntraBC costs the whole frame its loop filters, so it has to pay for
/// itself: the saving is the texture mass of every aligned 8x8 luma block that
/// has an EXACT earlier copy anywhere in the frame (unaligned — periodic
/// screentones / UI patterns rarely sit on a 16-grid, which is why the old
/// aligned-16x16 duplicate count never fired on line art and left s_manga 40%
/// behind libaom), less a per-copy DV overhead; the loss is a fraction of the
/// texture mass of the photo-like area (neither few-colour nor copied) that
/// the deblocking filter would have cleaned. Texture mass = SAD to the block
/// mean, the same quantity on both sides, so the quantiser cancels except in
/// the DV overhead term. Exact copies come from the IntraBC hash index
/// (`LossyIbcIndex`, every 8x8 window), built only when the cheap few-colour
/// pre-screen says the frame could be screen content at all, so photos pay
/// only the preliminary colour and window-hash pass.
///
/// `few_colour` is libaom's screen-content test in our palette's terms: the
/// share of 16x16 blocks that are palette-exact (2..=8 luma values with a
/// span of at least 64): the text palette tools are priced for that content
/// and measured as noise on photos.
#[allow(clippy::too_many_arguments)]
fn screen_frame_gate(
    src: &[Vec<u16>; 3],
    w8: usize,
    h8: usize,
    sub_x: usize,
    sub_y: usize,
    bd: u8,
    base_q_idx: u8,
    pool: &crate::par::Pool,
) -> ScreenGate {
    let t = crate::tuning::get();
    let luma = &src[0];
    let (n8x, n8y) = (w8 / 8, h8 / 8);
    if n8x < 2 || n8y < 2 {
        return ScreenGate::default();
    }
    // Stage 1: per 16x16 block, is it palette-exact (few colours), and how
    // many colours does it hold at all (lenient pre-screen for stage 2).
    let (n16x, n16y) = (w8 / 16, h8 / 16);
    let bands = pool.map_indexed(pool.width(), n16y, |row| {
        let mut few = Vec::with_capacity(n16x);
        let mut lenient = 0u32;
        for col in 0..n16x {
            let colors = screen_color_count(luma, w8, col * 16, row * 16, 16, bd, 16);
            lenient += u32::from(colors.is_some());
            few.push(colors.is_some_and(|n| n <= 8));
        }
        (few, lenient)
    });
    let total16 = (n16x * n16y).max(1) as f32;
    let few16 = bands
        .iter()
        .map(|b| b.0.iter().filter(|&&f| f).count())
        .sum::<usize>() as u32;
    let lenient16: u32 = bands.iter().map(|b| b.1).sum();
    let few_share = few16 as f32 / total16;
    let few_colour = few_share >= t.screen_few_share;
    // Duplicates matter only when the lenient colour count fell short.
    // Test the same four aligned 8x8 windows per complete 16x16 block.
    let lenient_share = lenient16 as f32 / total16;
    if lenient_share < t.ibc_gate_prescreen {
        let hashes = pool.map_indexed(pool.width(), n16y * 2, |row| {
            let mut hashes = Vec::with_capacity(n16x * 2);
            let y = row * 8;
            for x in (0..n16x * 16).step_by(8) {
                let first = [luma[y * w8 + x]; 8];
                if (0..8).any(|j| luma[(y + j) * w8 + x..][..8] != first) {
                    hashes.push(LossyIbcIndex::hash8(luma, w8, x, y));
                }
            }
            hashes
        });
        let mut seen = HashSet::with_capacity(n16x * n16y * 4);
        let dup8 = hashes
            .iter()
            .flatten()
            .filter(|&&h| !seen.insert(h))
            .count() as f32
            / (4.0 * total16);
        if dup8 < t.ibc_gate_prescreen {
            return ScreenGate {
                ibc_index: None,
                few_colour,
            };
        }
    }
    // Stage 2: copy gain per 16x16 block. An exact earlier 8x8 window (the
    // IntraBC search's own anchor) proposes a DV; the block's gain is its
    // texture mass minus what copying the whole 16x16 along that DV leaves
    // as residual (text repeats exactly at the glyph and nearly around it),
    // minus the DV overhead. Blocks that gain nothing and are not palette
    // territory are the photo-like mass that pays for the lost loop filters;
    // that loss scales with the deblocking level the q-law would apply.
    let index = LossyIbcIndex::build(src, w8, h8, (sub_x, sub_y));
    let dv_cost = (t.ibc_gate_dv * f32::from(crate::quant::ac_q(base_q_idx, bd)).powi(2)) as u64;
    // Texture mass = gradient energy (squared neighbour differences): the
    // bit-cost proxy that prices a sharp edge above a smooth ramp of the same
    // swing, as the transform coder does, and is commensurate with the SSE
    // a copy leaves behind.
    let energy8 = |x: usize, y: usize| -> u64 {
        // At 12 bits, 112 differences contribute at most
        // 112 * 4095^2, which fits in u32.
        let mut e = 0u32;
        for j in 0..8 {
            let row = &luma[(y + j) * w8 + x..][..8];
            e += row
                .array_windows::<2>()
                .map(|p| u32::from(p[0].abs_diff(p[1])).pow(2))
                .sum::<u32>();
            if j > 0 {
                let up = &luma[(y + j - 1) * w8 + x..][..8];
                e += row
                    .iter()
                    .zip(up)
                    .map(|(&a, &b)| u32::from(a.abs_diff(b)).pow(2))
                    .sum::<u32>();
            }
        }
        u64::from(e)
    };
    let rows = pool.map_indexed(pool.width(), n16y, |row| -> (u64, u64, u32) {
        let py = row * 16;
        let (mut gain, mut photo, mut copied) = (0u64, 0u64, 0u32);
        for (col, &parent_few) in bands[row].0.iter().enumerate() {
            let px = col * 16;
            let subs = [(0usize, 0usize), (8, 0), (0, 8), (8, 8)];
            let energies = subs.map(|(ox, oy)| energy8(px + ox, py + oy));
            let mass: u64 = energies.iter().sum();
            if mass == 0 {
                continue;
            }
            // Best copy residual over the anchors' DVs (first few exact,
            // earlier hits per sub-block; the search itself ranks further).
            // A residual at or above the budget gives zero gain. Starting
            // there also skips the search if even a perfect copy cannot pay.
            let budget = mass.saturating_sub(dv_cost);
            let mut best_res = budget;
            for &(ox, oy) in &subs {
                if best_res == 0 {
                    break;
                }
                let (sx, sy) = (px + ox, py + oy);
                let exact = |ax: usize, ay: usize| {
                    (0..8)
                        .all(|j| luma[(ay + j) * w8 + ax..][..8] == luma[(sy + j) * w8 + sx..][..8])
                };
                let earlier = |ax: usize, ay: usize| ay + 8 <= sy || (ay <= sy && ax + 8 <= sx);
                for (ax, ay) in index
                    .candidates(luma, w8, sx, sy, 8, 0..=sy)
                    .filter(|&(ax, ay)| earlier(ax, ay) && exact(ax, ay))
                    .take(3)
                {
                    // DV of the whole 16x16 along this anchor's offset.
                    let (Some(rx), Some(ry)) =
                        ((px + ax).checked_sub(sx), (py + ay).checked_sub(sy))
                    else {
                        continue;
                    };
                    if rx + 16 > w8
                        || ry + 16 > h8
                        || (ry + 16 > py && rx + 16 > px && ry < py + 16 && rx < px + 16)
                    {
                        continue;
                    }
                    let mut res = 0u64;
                    for j in 0..16 {
                        let a = &luma[(py + j) * w8 + px..][..16];
                        let b = &luma[(ry + j) * w8 + rx..][..16];
                        res += u64::from(
                            a.iter()
                                .zip(b)
                                .map(|(&x, &y)| u32::from(x.abs_diff(y)).pow(2))
                                .sum::<u32>(),
                        );
                        if res >= best_res {
                            break;
                        }
                    }
                    best_res = best_res.min(res);
                    if best_res == 0 {
                        break;
                    }
                }
            }
            let g = budget - best_res;
            if g > 0 {
                gain += g;
                copied += 1;
            } else if !parent_few {
                // Photo-like = what the intra coder transform-codes and the
                // deblocker then cleans: not palette territory at 16x16, and
                // per 8x8 not a text fragment either (<= 12 values spanning
                // >= 64: glyph + background + antialiasing). Smooth gradients
                // (small range) stay in — that is where blocking shows.
                for ((ox, oy), energy) in subs.into_iter().zip(energies) {
                    if energy > 0
                        && screen_color_count(luma, w8, px + ox, py + oy, 8, bd, 12).is_none()
                    {
                        photo += 1;
                    }
                }
            }
        }
        (gain, photo, copied)
    });
    let gain: u64 = rows.iter().map(|r| r.0).sum();
    let photo: u64 = rows.iter().map(|r| r.1).sum();
    let copied: u32 = rows.iter().map(|r| r.2).sum();
    // Deblocking is worth roughly a fixed SSE per filtered block boundary
    // step, i.e. per photo-like block it scales with the quantizer step (not
    // its square: at coarse q the filter also costs detail), and nothing at
    // all once the q-law switches the filter off.
    let ac_q = f64::from(crate::quant::ac_q(base_q_idx, bd));
    let lvl_y = crate::obu::loop_filter_levels(base_q_idx, sub_x + sub_y).0;
    let loss = if lvl_y > 0 {
        f64::from(t.ibc_gate_beta) * photo as f64 * ac_q
    } else {
        0.0
    };
    let ibc_pays = copied >= 4 && gain as f64 > loss;
    ScreenGate {
        ibc_index: ibc_pays.then_some(index),
        few_colour,
    }
}

#[test]
fn screen_gate_handles_maximum_12bit_gradient() {
    let w = 64;
    let luma = (0..w * w)
        .map(|i| if (i + i / w) % 2 == 0 { 0 } else { 4095 })
        .collect();
    let src = [luma, vec![], vec![]];
    for threads in [1, 4] {
        let pool = crate::par::Pool::new(threads);
        let gate = screen_frame_gate(&src, w, w, 1, 1, 12, 80, &pool);
        assert!(gate.few_colour);
        assert!(gate.ibc_index.is_some());
    }
}
