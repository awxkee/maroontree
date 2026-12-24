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
#![allow(clippy::needless_range_loop)]

use super::fdct::transpose_store;
use crate::av2::itx::{
    ADST4_KERNEL, ADST8_KERNEL, ADST16_KERNEL, DCT8_KERNEL, DCT16_DENSE_KERNEL, DCT32_DENSE_KERNEL,
    DDT8_KERNEL, DDT16_KERNEL, DIM, FLIPADST4_KERNEL, FLIPADST16_KERNEL, TXSH,
};

#[cfg(target_arch = "x86")]
use std::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

#[inline]
#[target_feature(enable = "avx2")]
fn zero() -> __m256i {
    _mm256_setzero_si256()
}

#[inline]
#[target_feature(enable = "avx2")]
fn add(a: __m256i, b: __m256i) -> __m256i {
    _mm256_add_epi32(a, b)
}

#[inline]
#[target_feature(enable = "avx2")]
fn sub(a: __m256i, b: __m256i) -> __m256i {
    _mm256_sub_epi32(a, b)
}

#[inline]
#[target_feature(enable = "avx2")]
fn mul_n(a: __m256i, k: i32) -> __m256i {
    _mm256_mullo_epi32(a, _mm256_set1_epi32(k))
}

#[inline]
#[target_feature(enable = "avx2")]
fn mul_add_n(acc: __m256i, x: __m256i, k: i32) -> __m256i {
    add(acc, mul_n(x, k))
}

#[inline]
#[target_feature(enable = "avx2")]
fn load_lanes(row: &[i32], x: usize, lanes: usize) -> __m256i {
    if lanes == 8 {
        unsafe { _mm256_loadu_si256(row[x..x + 8].as_ptr().cast()) }
    } else {
        _mm256_zextsi128_si256(unsafe { _mm_loadu_si128(row[x..x + 4].as_ptr().cast()) })
    }
}

#[inline]
#[target_feature(enable = "avx2")]
fn store_lanes(row: &mut [i32], x: usize, lanes: usize, v: __m256i) {
    if lanes == 8 {
        unsafe { _mm256_storeu_si256(row[x..x + 8].as_mut_ptr().cast(), v) };
    } else {
        unsafe { _mm_storeu_si128(row[x..x + 4].as_mut_ptr().cast(), _mm256_castsi256_si128(v)) };
    }
}

#[inline]
#[target_feature(enable = "avx2")]
fn dot(mat: &[i8], v: &[__m256i]) -> __m256i {
    debug_assert!(!mat.is_empty() && mat.len() <= v.len());
    let mut acc = mul_n(v[0], mat[0] as i32);
    for i in 1..mat.len() {
        acc = mul_add_n(acc, v[i], mat[i] as i32);
    }
    acc
}

#[inline]
#[target_feature(enable = "avx2")]
fn dct4(c: &mut [__m256i]) {
    debug_assert!(c.len() >= 4);
    let c0 = c[0];
    let c1 = c[1];
    let c2 = c[2];
    let c3 = c[3];
    let a0 = add(mul_n(c0, 64), mul_n(c2, 64));
    let a1 = sub(mul_n(c0, 64), mul_n(c2, 64));
    let b0 = add(mul_n(c1, 83), mul_n(c3, 35));
    let b1 = sub(mul_n(c1, 35), mul_n(c3, 83));
    c[0] = add(a0, b0);
    c[1] = add(a1, b1);
    c[2] = sub(a1, b1);
    c[3] = sub(a0, b0);
}

#[inline]
#[target_feature(enable = "avx2")]
fn dct8(c: &mut [__m256i]) {
    let c = c.first_chunk_mut::<8>().expect("dct8 needs len 8");
    let mut even = [c[0], c[2], c[4], c[6]];
    let odd = [c[1], c[3], c[5], c[7]];
    dct4(&mut even);
    for (i, row) in DCT8_KERNEL.as_chunks::<4>().0.iter().enumerate() {
        let b = dot(row, &odd);
        c[i] = add(even[i], b);
        c[7 - i] = sub(even[i], b);
    }
}

// Accumulate independent outputs for each input coefficient. The kernel
// weights for those outputs are contiguous in the dense inverse matrix.
#[inline]
#[target_feature(enable = "avx2")]
fn odd_projection<const N: usize, const WIDTH: usize>(
    s: &[__m256i; WIDTH],
    kernel: &[i8],
    active: usize,
) -> [__m256i; N] {
    let step = WIDTH / (2 * N);
    let mut sums = [zero(); N];
    for j in (step..active).step_by(step * 2) {
        let weights = &kernel[j * WIDTH..][..N];
        for (acc, &weight) in sums.iter_mut().zip(weights) {
            *acc = mul_add_n(*acc, s[j], weight as i32);
        }
    }
    sums
}

#[inline]
#[target_feature(enable = "avx2")]
fn dct16(c: &mut [__m256i]) {
    let s = c.first_chunk::<16>().expect("dct16 needs len 16");
    let k = |j: usize, m: usize| DCT16_DENSE_KERNEL[j * 16 + m] as i32;
    let b = odd_projection::<8, _>(s, &DCT16_DENSE_KERNEL, 16);
    let d = odd_projection::<4, _>(s, &DCT16_DENSE_KERNEL, 16);
    let f = [
        mul_add_n(mul_n(s[4], k(4, 0)), s[12], k(12, 0)),
        mul_add_n(mul_n(s[4], k(4, 1)), s[12], k(12, 1)),
    ];
    let g = [
        mul_add_n(mul_n(s[0], k(0, 0)), s[8], k(8, 0)),
        mul_add_n(mul_n(s[0], k(0, 1)), s[8], k(8, 1)),
    ];
    let mut cc = [zero(); 4];
    for kk in 0..2 {
        cc[kk] = add(g[kk], f[kk]);
        cc[kk + 2] = sub(g[1 - kk], f[1 - kk]);
    }
    let mut a = [zero(); 8];
    for kk in 0..4 {
        a[kk] = add(cc[kk], d[kk]);
        a[kk + 4] = sub(cc[3 - kk], d[3 - kk]);
    }
    for kk in 0..8 {
        c[kk] = add(a[kk], b[kk]);
        c[kk + 8] = sub(a[7 - kk], b[7 - kk]);
    }
}

#[inline]
#[target_feature(enable = "avx2")]
fn dct32(c: &mut [__m256i]) {
    let s = c.first_chunk::<32>().expect("dct32 needs len 32");
    // A group is inactive only when every frequency in every lane is zero.
    let Some(last) = s.as_chunks::<4>().0.iter().rposition(|&[a, b, c, d]| {
        let any = _mm256_or_si256(_mm256_or_si256(a, b), _mm256_or_si256(c, d));
        _mm256_testz_si256(any, any) == 0
    }) else {
        return;
    };
    let active = (last + 1) * 4;
    let k = |j: usize, m: usize| DCT32_DENSE_KERNEL[j * 32 + m] as i32;
    let b = odd_projection::<16, _>(s, &DCT32_DENSE_KERNEL, active);
    let d = odd_projection::<8, _>(s, &DCT32_DENSE_KERNEL, active);
    let f = odd_projection::<4, _>(s, &DCT32_DENSE_KERNEL, active);
    let h = [
        mul_add_n(mul_n(s[8], k(8, 0)), s[24], k(24, 0)),
        mul_add_n(mul_n(s[8], k(8, 1)), s[24], k(24, 1)),
    ];
    let g = [
        mul_add_n(mul_n(s[0], k(0, 0)), s[16], k(16, 0)),
        mul_add_n(mul_n(s[0], k(0, 1)), s[16], k(16, 1)),
    ];
    let e = [
        add(g[0], h[0]),
        add(g[1], h[1]),
        sub(g[1], h[1]),
        sub(g[0], h[0]),
    ];
    let mut cc = [zero(); 8];
    for kk in 0..4 {
        cc[kk] = add(e[kk], f[kk]);
        cc[kk + 4] = sub(e[3 - kk], f[3 - kk]);
    }
    let mut a = [zero(); 16];
    for kk in 0..8 {
        a[kk] = add(cc[kk], d[kk]);
        a[kk + 8] = sub(cc[7 - kk], d[7 - kk]);
    }
    for kk in 0..16 {
        c[kk] = add(a[kk], b[kk]);
        c[kk + 16] = sub(a[15 - kk], b[15 - kk]);
    }
}

#[inline]
#[target_feature(enable = "avx2")]
fn dst(c: &mut [__m256i], mat: &[i8], flip: bool) {
    let n = c.len();
    debug_assert!(n <= 16);
    let mut sums = [zero(); 16];
    for i in 0..n {
        sums[i] = dot(&mat[i * n..i * n + n], c);
    }
    if flip {
        for i in 0..n {
            c[n - 1 - i] = sums[i];
        }
    } else {
        c[..n].copy_from_slice(&sums[..n]);
    }
}

#[inline]
#[target_feature(enable = "avx2")]
fn id4(c: &mut [__m256i]) {
    for v in c.iter_mut() {
        *v = mul_n(*v, 128);
    }
}

#[inline]
#[target_feature(enable = "avx2")]
fn id8(c: &mut [__m256i]) {
    for v in c.iter_mut() {
        *v = mul_n(*v, 181);
    }
}

#[inline]
#[target_feature(enable = "avx2")]
fn id16(c: &mut [__m256i]) {
    for v in c.iter_mut() {
        *v = mul_n(*v, 256);
    }
}

#[inline]
#[target_feature(enable = "avx2")]
fn id32(c: &mut [__m256i]) {
    for v in c.iter_mut() {
        *v = mul_n(*v, 362);
    }
}

#[inline]
#[target_feature(enable = "avx2")]
fn adst4(c: &mut [__m256i]) {
    dst(c, &ADST4_KERNEL, false);
}
#[inline]
#[target_feature(enable = "avx2")]
fn adst8(c: &mut [__m256i]) {
    dst(c, &ADST8_KERNEL, false);
}
#[inline]
#[target_feature(enable = "avx2")]
fn adst16(c: &mut [__m256i]) {
    dst(c, &ADST16_KERNEL, false);
}
#[inline]
#[target_feature(enable = "avx2")]
fn flipadst4(c: &mut [__m256i]) {
    dst(c, &FLIPADST4_KERNEL, false);
}
#[inline]
#[target_feature(enable = "avx2")]
fn flipadst8(c: &mut [__m256i]) {
    dst(c, &ADST8_KERNEL, true);
}
#[inline]
#[target_feature(enable = "avx2")]
fn flipadst16(c: &mut [__m256i]) {
    dst(c, &FLIPADST16_KERNEL, false);
}
#[inline]
#[target_feature(enable = "avx2")]
fn ddt8(c: &mut [__m256i]) {
    dst(c, &DDT8_KERNEL, false);
}
#[inline]
#[target_feature(enable = "avx2")]
fn ddt16(c: &mut [__m256i]) {
    dst(c, &DDT16_KERNEL, false);
}
#[inline]
#[target_feature(enable = "avx2")]
fn flipddt8(c: &mut [__m256i]) {
    dst(c, &DDT8_KERNEL, true);
}
#[inline]
#[target_feature(enable = "avx2")]
fn flipddt16(c: &mut [__m256i]) {
    dst(c, &DDT16_KERNEL, true);
}

#[inline]
#[target_feature(enable = "avx2")]
fn transform_1d(sz: usize, ty: usize, c: &mut [__m256i]) -> bool {
    match (sz, ty) {
        (0, 0) => dct4(c),
        (1, 0) => dct8(c),
        (2, 0) => dct16(c),
        (3, 0) | (4, 0) => dct32(c),
        (0, 1) => id4(c),
        (1, 1) => id8(c),
        (2, 1) => id16(c),
        (3, 1) => id32(c),
        (0, 2) => adst4(c),
        (1, 2) => adst8(c),
        (2, 2) => adst16(c),
        (0, 3) => flipadst4(c),
        (1, 3) => flipadst8(c),
        (2, 3) => flipadst16(c),
        (1, 4) => ddt8(c),
        (2, 4) => ddt16(c),
        (1, 5) => flipddt8(c),
        (2, 5) => flipddt16(c),
        _ => return false,
    }
    true
}

#[inline]
#[target_feature(enable = "avx2")]
fn lane_group(n: usize) -> usize {
    debug_assert!(n == 4 || n == 8 || n == 16 || n == 32);
    if n >= 8 { 8 } else { 4 }
}

#[target_feature(enable = "avx2")]
pub(crate) fn inv_txfm_passes_avx2(
    tmp_arr: &mut [i32; 32 * 32],
    coeff: &[i32],
    txtp: usize,
    tx: usize,
    bd: i32,
) -> (usize, usize, usize, usize, i32) {
    debug_assert!(tx < DIM.len());
    debug_assert!((1..=16).contains(&bd));

    let (tw, th, lw, lh) = DIM[tx];
    let (s0, s1) = TXSH[tx];
    let (w, h) = (4 * tw, 4 * th);
    let is_rect2 = (lw + lh) & 1 != 0;
    let lo = _mm256_set1_epi32(-(1 << (bd + 7)));
    let hi = _mm256_set1_epi32((1 << (bd + 7)) - 1);
    let clip = |v| _mm256_min_epi32(_mm256_max_epi32(v, lo), hi);
    let hor_ty = txtp & 7;
    let ver_ty = (txtp >> 5) & 7;
    let (sw, sh) = (w.min(32), h.min(32));
    let area = sw * sh;
    debug_assert!(area <= tmp_arr.len());
    debug_assert!(coeff.len() >= area);
    debug_assert!(sw == 4 || sw == 8 || sw == 16 || sw == 32);
    debug_assert!(sh == 4 || sh == 8 || sh == 16 || sh == 32);

    let coeff = &coeff[..area];
    let tmp = &mut tmp_arr[..area];

    let mut lanes = [zero(); 32];
    let row_lanes = lane_group(sh);
    let rnd0 = _mm256_set1_epi32((1 << s0) >> 1);
    let shift = _mm_cvtsi32_si128(s0);
    for row in (0..sh).step_by(row_lanes) {
        // Coefficients are column-major: adjacent values already supply
        // four or eight independent horizontal transforms.
        let group = &mut lanes[..sw];
        for (lane, col) in group.iter_mut().zip(coeff.chunks_exact(sh)) {
            let mut v = load_lanes(col, row, row_lanes);
            if is_rect2 {
                v = _mm256_srai_epi32::<8>(add(mul_n(v, 181), _mm256_set1_epi32(128)));
            }
            *lane = clip(v);
        }
        assert!(transform_1d(lw, hor_ty, group), "invalid horizontal tx");
        // Round and clip before transposing the tile into the column
        // pass's layout, avoiding separate scalar scatter and clip passes.
        for v in group.iter_mut() {
            *v = clip(_mm256_sra_epi32(add(*v, rnd0), shift));
        }
        if row_lanes == 8 {
            transpose_store::<8>(tmp, row, group);
        } else {
            transpose_store::<4>(tmp, row, group);
        }
    }

    let col_lanes = lane_group(sw);
    for x in (0..sw).step_by(col_lanes) {
        for (lane, row) in lanes[..sh].iter_mut().zip(tmp.chunks_exact(sw)) {
            *lane = load_lanes(row, x, col_lanes);
        }
        assert!(
            transform_1d(lh, ver_ty, &mut lanes[..sh]),
            "invalid vertical tx"
        );
        for (lane, row) in lanes[..sh].iter().zip(tmp.chunks_exact_mut(sw)) {
            store_lanes(row, x, col_lanes, *lane);
        }
    }

    (sw, sh, w, h, s1)
}
