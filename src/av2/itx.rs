/*
 * Copyright (c) Radzivon Bartoshyk 6/2026. All rights reserved.
 * Inverse-transform pipeline ported from dav2d (src/itx_1d.c, src/itx_tmpl.c),
 * © 2018-2026 VideoLAN and dav2d authors, © 2018-2026 Two Orioles, LLC,
 * under the BSD 2-Clause License.
 */

use std::sync::OnceLock;

#[allow(dead_code)]
#[derive(Clone, Copy)]
pub(crate) enum Tx1d {
    Dct = 0,
    Identity = 1,
    Adst = 2,
    FlipAdst = 3,
    Ddt = 4,
    FlipDdt = 5,
    Wht = 6,
}
#[allow(dead_code)]
#[derive(Clone, Copy)]
pub(crate) enum TxClass {
    TwoD = 0,
    TwoDInv = 1,
    H = 2,
    V = 3,
}

/// Pack a transform type. `hor`/`ver` are the row/column 1-D transforms.
#[allow(dead_code)]
pub(crate) const fn txtp(hor: Tx1d, ver: Tx1d, class: TxClass) -> usize {
    (hor as usize) | ((class as usize) << 3) | ((ver as usize) << 5)
}

/// RectTxfmSize indices (dav2d order). Pass one as `tx` to [`inv_txfm_add`].
#[allow(dead_code)]
pub(crate) mod tx_size {
    pub(crate) const TX_4X4: usize = 0;
    pub(crate) const TX_8X8: usize = 1;
    pub(crate) const TX_16X16: usize = 2;
    pub(crate) const TX_32X32: usize = 3;
    pub(crate) const TX_64X64: usize = 4;
    pub(crate) const RTX_4X8: usize = 5;
    pub(crate) const RTX_8X4: usize = 6;
    pub(crate) const RTX_8X16: usize = 7;
    pub(crate) const RTX_16X8: usize = 8;
    pub(crate) const RTX_16X32: usize = 9;
    pub(crate) const RTX_32X16: usize = 10;
    pub(crate) const RTX_32X64: usize = 11;
    pub(crate) const RTX_64X32: usize = 12;
    pub(crate) const RTX_4X16: usize = 13;
    pub(crate) const RTX_16X4: usize = 14;
    pub(crate) const RTX_8X32: usize = 15;
    pub(crate) const RTX_32X8: usize = 16;
    pub(crate) const RTX_16X64: usize = 17;
    pub(crate) const RTX_64X16: usize = 18;
    pub(crate) const RTX_4X32: usize = 19;
    pub(crate) const RTX_32X4: usize = 20;
    pub(crate) const RTX_8X64: usize = 21;
    pub(crate) const RTX_64X8: usize = 22;
    pub(crate) const RTX_4X64: usize = 23;
    pub(crate) const RTX_64X4: usize = 24;
}

pub(in crate::av2) static DCT8_KERNEL: [i8; 16] = [
    89, 75, 50, 18, 75, -18, -89, -50, 50, -89, 18, 75, 18, -50, 75, -89,
];
static DCT16_KERNEL: [i8; 64] = [
    90, 87, 80, 70, 57, 43, 26, 9, 87, 57, 9, -43, -80, -90, -70, -26, 80, 9, -70, -87, -26, 57,
    90, 43, 70, -43, -87, 9, 90, 26, -80, -57, 57, -80, -26, 90, -9, -87, 43, 70, 43, -90, 57, 26,
    -87, 70, 9, -80, 26, -70, 90, -80, 43, 9, -57, 87, 9, -26, 43, -57, 70, -80, 87, -90,
];

/// Full size-32 inverse DCT-II kernel `K32[in*32 + out]` (= transpose of the
/// dense DCT-32 matrix, avm `tx_kernel_dct2_size32`). Used by the flat
/// hand-unrolled [`inv_dct32`] butterfly (~2.3x faster than recursing).
#[rustfmt::skip]
pub(in crate::av2) static DCT32_DENSE_KERNEL: [i8; 1024] = [
      64,  64,  64,  64,  64,  64,  64,  64,  64,  64,  64,  64,  64,  64,  64,  64,  64,  64,  64,  64,  64,  64,  64,  64,  64,  64,  64,  64,  64,  64,  64,  64,
      90,  90,  88,  85,  82,  78,  73,  67,  61,  54,  47,  39,  30,  22,  13,   4,  -4, -13, -22, -30, -39, -47, -54, -61, -67, -73, -78, -82, -85, -88, -90, -90,
      90,  87,  80,  70,  57,  43,  26,   9,  -9, -26, -43, -57, -70, -80, -87, -90, -90, -87, -80, -70, -57, -43, -26,  -9,   9,  26,  43,  57,  70,  80,  87,  90,
      90,  82,  67,  47,  22,  -4, -30, -54, -73, -85, -90, -88, -78, -61, -39, -13,  13,  39,  61,  78,  88,  90,  85,  73,  54,  30,   4, -22, -47, -67, -82, -90,
      89,  75,  50,  18, -18, -50, -75, -89, -89, -75, -50, -18,  18,  50,  75,  89,  89,  75,  50,  18, -18, -50, -75, -89, -89, -75, -50, -18,  18,  50,  75,  89,
      88,  67,  30, -13, -54, -82, -90, -78, -47,  -4,  39,  73,  90,  85,  61,  22, -22, -61, -85, -90, -73, -39,   4,  47,  78,  90,  82,  54,  13, -30, -67, -88,
      87,  57,   9, -43, -80, -90, -70, -26,  26,  70,  90,  80,  43,  -9, -57, -87, -87, -57,  -9,  43,  80,  90,  70,  26, -26, -70, -90, -80, -43,   9,  57,  87,
      85,  47, -13, -67, -90, -73, -22,  39,  82,  88,  54,  -4, -61, -90, -78, -30,  30,  78,  90,  61,   4, -54, -88, -82, -39,  22,  73,  90,  67,  13, -47, -85,
      83,  35, -35, -83, -83, -35,  35,  83,  83,  35, -35, -83, -83, -35,  35,  83,  83,  35, -35, -83, -83, -35,  35,  83,  83,  35, -35, -83, -83, -35,  35,  83,
      82,  22, -54, -90, -61,  13,  78,  85,  30, -47, -90, -67,   4,  73,  88,  39, -39, -88, -73,  -4,  67,  90,  47, -30, -85, -78, -13,  61,  90,  54, -22, -82,
      80,   9, -70, -87, -26,  57,  90,  43, -43, -90, -57,  26,  87,  70,  -9, -80, -80,  -9,  70,  87,  26, -57, -90, -43,  43,  90,  57, -26, -87, -70,   9,  80,
      78,  -4, -82, -73,  13,  85,  67, -22, -88, -61,  30,  90,  54, -39, -90, -47,  47,  90,  39, -54, -90, -30,  61,  88,  22, -67, -85, -13,  73,  82,   4, -78,
      75, -18, -89, -50,  50,  89,  18, -75, -75,  18,  89,  50, -50, -89, -18,  75,  75, -18, -89, -50,  50,  89,  18, -75, -75,  18,  89,  50, -50, -89, -18,  75,
      73, -30, -90, -22,  78,  67, -39, -90, -13,  82,  61, -47, -88,  -4,  85,  54, -54, -85,   4,  88,  47, -61, -82,  13,  90,  39, -67, -78,  22,  90,  30, -73,
      70, -43, -87,   9,  90,  26, -80, -57,  57,  80, -26, -90,  -9,  87,  43, -70, -70,  43,  87,  -9, -90, -26,  80,  57, -57, -80,  26,  90,   9, -87, -43,  70,
      67, -54, -78,  39,  85, -22, -90,   4,  90,  13, -88, -30,  82,  47, -73, -61,  61,  73, -47, -82,  30,  88, -13, -90,  -4,  90,  22, -85, -39,  78,  54, -67,
      64, -64, -64,  64,  64, -64, -64,  64,  64, -64, -64,  64,  64, -64, -64,  64,  64, -64, -64,  64,  64, -64, -64,  64,  64, -64, -64,  64,  64, -64, -64,  64,
      61, -73, -47,  82,  30, -88, -13,  90,  -4, -90,  22,  85, -39, -78,  54,  67, -67, -54,  78,  39, -85, -22,  90,   4, -90,  13,  88, -30, -82,  47,  73, -61,
      57, -80, -26,  90,  -9, -87,  43,  70, -70, -43,  87,   9, -90,  26,  80, -57, -57,  80,  26, -90,   9,  87, -43, -70,  70,  43, -87,  -9,  90, -26, -80,  57,
      54, -85,  -4,  88, -47, -61,  82,  13, -90,  39,  67, -78, -22,  90, -30, -73,  73,  30, -90,  22,  78, -67, -39,  90, -13, -82,  61,  47, -88,   4,  85, -54,
      50, -89,  18,  75, -75, -18,  89, -50, -50,  89, -18, -75,  75,  18, -89,  50,  50, -89,  18,  75, -75, -18,  89, -50, -50,  89, -18, -75,  75,  18, -89,  50,
      47, -90,  39,  54, -90,  30,  61, -88,  22,  67, -85,  13,  73, -82,   4,  78, -78,  -4,  82, -73, -13,  85, -67, -22,  88, -61, -30,  90, -54, -39,  90, -47,
      43, -90,  57,  26, -87,  70,   9, -80,  80,  -9, -70,  87, -26, -57,  90, -43, -43,  90, -57, -26,  87, -70,  -9,  80, -80,   9,  70, -87,  26,  57, -90,  43,
      39, -88,  73,  -4, -67,  90, -47, -30,  85, -78,  13,  61, -90,  54,  22, -82,  82, -22, -54,  90, -61, -13,  78, -85,  30,  47, -90,  67,   4, -73,  88, -39,
      35, -83,  83, -35, -35,  83, -83,  35,  35, -83,  83, -35, -35,  83, -83,  35,  35, -83,  83, -35, -35,  83, -83,  35,  35, -83,  83, -35, -35,  83, -83,  35,
      30, -78,  90, -61,   4,  54, -88,  82, -39, -22,  73, -90,  67, -13, -47,  85, -85,  47,  13, -67,  90, -73,  22,  39, -82,  88, -54,  -4,  61, -90,  78, -30,
      26, -70,  90, -80,  43,   9, -57,  87, -87,  57,  -9, -43,  80, -90,  70, -26, -26,  70, -90,  80, -43,  -9,  57, -87,  87, -57,   9,  43, -80,  90, -70,  26,
      22, -61,  85, -90,  73, -39,  -4,  47, -78,  90, -82,  54, -13, -30,  67, -88,  88, -67,  30,  13, -54,  82, -90,  78, -47,   4,  39, -73,  90, -85,  61, -22,
      18, -50,  75, -89,  89, -75,  50, -18, -18,  50, -75,  89, -89,  75, -50,  18,  18, -50,  75, -89,  89, -75,  50, -18, -18,  50, -75,  89, -89,  75, -50,  18,
      13, -39,  61, -78,  88, -90,  85, -73,  54, -30,   4,  22, -47,  67, -82,  90, -90,  82, -67,  47, -22,  -4,  30, -54,  73, -85,  90, -88,  78, -61,  39, -13,
       9, -26,  43, -57,  70, -80,  87, -90,  90, -87,  80, -70,  57, -43,  26,  -9,  -9,  26, -43,  57, -70,  80, -87,  90, -90,  87, -80,  70, -57,  43, -26,   9,
       4, -13,  22, -30,  39, -47,  54, -61,  67, -73,  78, -82,  85, -88,  90, -90,  90, -90,  88, -85,  82, -78,  73, -67,  61, -54,  47, -39,  30, -22,  13,  -4,
];

/// Full size-16 inverse DCT-II kernel `K16[in*16 + out]` for the flat [`inv_dct16`].
#[rustfmt::skip]
pub(in crate::av2) static DCT16_DENSE_KERNEL: [i8; 256] = [
      64,  64,  64,  64,  64,  64,  64,  64,  64,  64,  64,  64,  64,  64,  64,  64,
      90,  87,  80,  70,  57,  43,  26,   9,  -9, -26, -43, -57, -70, -80, -87, -90,
      89,  75,  50,  18, -18, -50, -75, -89, -89, -75, -50, -18,  18,  50,  75,  89,
      87,  57,   9, -43, -80, -90, -70, -26,  26,  70,  90,  80,  43,  -9, -57, -87,
      83,  35, -35, -83, -83, -35,  35,  83,  83,  35, -35, -83, -83, -35,  35,  83,
      80,   9, -70, -87, -26,  57,  90,  43, -43, -90, -57,  26,  87,  70,  -9, -80,
      75, -18, -89, -50,  50,  89,  18, -75, -75,  18,  89,  50, -50, -89, -18,  75,
      70, -43, -87,   9,  90,  26, -80, -57,  57,  80, -26, -90,  -9,  87,  43, -70,
      64, -64, -64,  64,  64, -64, -64,  64,  64, -64, -64,  64,  64, -64, -64,  64,
      57, -80, -26,  90,  -9, -87,  43,  70, -70, -43,  87,   9, -90,  26,  80, -57,
      50, -89,  18,  75, -75, -18,  89, -50, -50,  89, -18, -75,  75,  18, -89,  50,
      43, -90,  57,  26, -87,  70,   9, -80,  80,  -9, -70,  87, -26, -57,  90, -43,
      35, -83,  83, -35, -35,  83, -83,  35,  35, -83,  83, -35, -35,  83, -83,  35,
      26, -70,  90, -80,  43,   9, -57,  87, -87,  57,  -9, -43,  80, -90,  70, -26,
      18, -50,  75, -89,  89, -75,  50, -18, -18,  50, -75,  89, -89,  75, -50,  18,
       9, -26,  43, -57,  70, -80,  87, -90,  90, -87,  80, -70,  57, -43,  26,  -9,
];
pub(in crate::av2) static ADST4_KERNEL: [i8; 16] = [
    18, 50, 75, 89, 50, 89, 18, -75, 75, 18, -89, 50, 89, -75, 50, -18,
];
pub(in crate::av2) static ADST8_KERNEL: [i8; 64] = [
    11, 34, 54, 71, 84, 88, 79, 50, 28, 74, 89, 68, 17, -44, -83, -69, 44, 89, 48, -41, -89, -44,
    50, 81, 58, 76, -34, -86, 10, 88, 6, -84, 70, 39, -87, 1, 86, -44, -59, 78, 79, -12, -66, 87,
    -35, -44, 86, -62, 86, -58, 12, 38, -75, 88, -74, 40, 89, -86, 79, -70, 58, -44, 29, -14,
];
pub(in crate::av2) static ADST16_KERNEL: [i8; 256] = [
    8, 25, 41, 55, 67, 77, 84, 88, 89, 87, 81, 73, 62, 48, 33, 17, 17, 48, 73, 87, 88, 77, 55, 25,
    -8, -41, -67, -84, -89, -81, -62, -33, 25, 67, 88, 81, 48, 0, -48, -81, -88, -67, -25, 25, 67,
    88, 81, 48, 33, 81, 84, 41, -25, -77, -87, -48, 17, 73, 88, 55, -8, -67, -89, -62, 41, 88, 62,
    -17, -81, -77, -8, 67, 87, 33, -48, -89, -55, 25, 84, 73, 48, 88, 25, -67, -81, 0, 81, 67, -25,
    -88, -48, 48, 88, 25, -67, -81, 55, 81, -17, -89, -25, 77, 62, -48, -84, 8, 88, 33, -73, -67,
    41, 87, 62, 67, -55, -73, 48, 77, -41, -81, 33, 84, -25, -87, 17, 88, -8, -89, 67, 48, -81,
    -25, 88, 0, -88, 25, 81, -48, -67, 67, 48, -81, -25, 88, 73, 25, -89, 33, 67, -77, -17, 88,
    -41, -62, 81, 8, -87, 48, 55, -84, 77, 0, -77, 77, 0, -77, 77, 0, -77, 77, 0, -77, 77, 0, -77,
    77, 81, -25, -48, 88, -67, 0, 67, -88, 48, 25, -81, 81, -25, -48, 88, -67, 84, -48, -8, 62,
    -88, 77, -33, -25, 73, -89, 67, -17, -41, 81, -87, 55, 87, -67, 33, 8, -48, 77, -89, 81, -55,
    17, 25, -62, 84, -88, 73, -41, 88, -81, 67, -48, 25, 0, -25, 48, -67, 81, -88, 88, -81, 67,
    -48, 25, 89, -88, 87, -84, 81, -77, 73, -67, 62, -55, 48, -41, 33, -25, 17, -8,
];
pub(in crate::av2) static FLIPADST4_KERNEL: [i8; 16] = [
    89, 75, 50, 18, 75, -18, -89, -50, 50, -89, 18, 75, 18, -50, 75, -89,
];
pub(in crate::av2) static FLIPADST16_KERNEL: [i8; 256] = [
    89, 88, 87, 84, 81, 77, 73, 67, 62, 55, 48, 41, 33, 25, 17, 8, 88, 81, 67, 48, 25, 0, -25, -48,
    -67, -81, -88, -88, -81, -67, -48, -25, 87, 67, 33, -8, -48, -77, -89, -81, -55, -17, 25, 62,
    84, 88, 73, 41, 84, 48, -8, -62, -88, -77, -33, 25, 73, 89, 67, 17, -41, -81, -87, -55, 81, 25,
    -48, -88, -67, 0, 67, 88, 48, -25, -81, -81, -25, 48, 88, 67, 77, 0, -77, -77, 0, 77, 77, 0,
    -77, -77, 0, 77, 77, 0, -77, -77, 73, -25, -89, -33, 67, 77, -17, -88, -41, 62, 81, -8, -87,
    -48, 55, 84, 67, -48, -81, 25, 88, 0, -88, -25, 81, 48, -67, -67, 48, 81, -25, -88, 62, -67,
    -55, 73, 48, -77, -41, 81, 33, -84, -25, 87, 17, -88, -8, 89, 55, -81, -17, 89, -25, -77, 62,
    48, -84, -8, 88, -33, -73, 67, 41, -87, 48, -88, 25, 67, -81, 0, 81, -67, -25, 88, -48, -48,
    88, -25, -67, 81, 41, -88, 62, 17, -81, 77, -8, -67, 87, -33, -48, 89, -55, -25, 84, -73, 33,
    -81, 84, -41, -25, 77, -87, 48, 17, -73, 88, -55, -8, 67, -89, 62, 25, -67, 88, -81, 48, 0,
    -48, 81, -88, 67, -25, -25, 67, -88, 81, -48, 17, -48, 73, -87, 88, -77, 55, -25, -8, 41, -67,
    84, -89, 81, -62, 33, 8, -25, 41, -55, 67, -77, 84, -88, 89, -87, 81, -73, 62, -48, 33, -17,
];
pub(in crate::av2) static DDT8_KERNEL: [i8; 64] = [
    4, 6, 22, 57, 96, 103, 78, 56, 7, 14, 48, 94, 73, -17, -79, -96, 15, 36, 85, 76, -43, -80, 7,
    98, 33, 77, 88, -26, -69, 56, 56, -77, 65, 100, 0, -73, 55, 15, -82, 54, 98, 45, -86, 34, 20,
    -66, 79, -33, 106, -57, -23, 54, -71, 75, -56, 19, 80, -98, 82, -66, 53, -41, 26, -6,
];
pub(in crate::av2) static DDT16_KERNEL: [i8; 256] = [
    12, 17, 37, 45, 47, 60, 64, 82, 89, 100, 92, 84, 69, 50, 51, 44, 15, 23, 49, 60, 60, 74, 70,
    73, 48, 9, -35, -71, -83, -79, -89, -95, 19, 30, 60, 69, 61, 64, 40, 3, -53, -99, -91, -46, 2,
    47, 73, 124, 23, 38, 69, 73, 49, 28, -19, -80, -96, -45, 42, 88, 75, 14, -17, -126, 30, 48, 75,
    66, 19, -31, -79, -91, -5, 84, 71, -16, -78, -60, -45, 108, 39, 61, 75, 40, -29, -87, -78, 10,
    89, 36, -69, -67, 18, 67, 89, -81, 51, 76, 61, -8, -77, -82, 11, 94, 16, -81, -22, 79, 50, -37,
    -103, 54, 66, 87, 29, -65, -83, 4, 92, 18, -83, 4, 85, -22, -85, -6, 97, -30, 78, 83, -18, -91,
    -16, 88, 28, -84, 12, 73, -60, -46, 81, 49, -83, 16, 88, 59, -67, -57, 75, 54, -85, -5, 75,
    -60, -17, 84, -43, -80, 71, -6, 94, 19, -96, 21, 93, -55, -41, 80, -51, -17, 77, -68, -6, 98,
    -56, 1, 97, -30, -83, 86, 3, -77, 82, -17, -43, 76, -70, 15, 53, -99, 44, 3, 93, -73, -28, 81,
    -92, 29, 39, -70, 81, -55, 11, 46, -81, 90, -31, -4, 83, -99, 40, 8, -74, 88, -83, 47, -14,
    -21, 56, -83, 88, -71, 22, 5, 68, -99, 84, -69, 32, 3, -37, 55, -75, 81, -83, 82, -69, 48, -11,
    -3, 50, -76, 83, -90, 97, -86, 83, -68, 67, -56, 49, -40, 32, -19, 5, 2,
];

/// Dot product of an `i8` kernel row with the inputs, widening to `i32`. Wrapping
/// matches dav2d's C (the values never overflow for valid coefficients, so the
/// result is identical to checked arithmetic in release).
#[inline(always)]
fn dot(mat: &[i8], v: &[i32]) -> i32 {
    mat.iter()
        .zip(v)
        .map(|(&m, &x)| (m as i32).wrapping_mul(x))
        .fold(0i32, i32::wrapping_add)
}

fn inv_dct4(c: &mut [i32]) {
    let c = &mut c[..4];
    let (c0, c1, c2, c3) = (c[0], c[1], c[2], c[3]);
    let a0 = c0 * 64 + c2 * 64;
    let a1 = c0 * 64 - c2 * 64;
    let b0 = c1 * 83 + c3 * 35;
    let b1 = c1 * 35 - c3 * 83;
    c[0] = a0 + b0;
    c[1] = a1 + b1;
    c[2] = a1 - b1;
    c[3] = a0 - b0;
}

/// Even/odd DCT butterfly: recurse on the even half, combine with the odd
/// projection. `n` is the half length, `c.len() == 2 * n`.
fn inv_dct_combine(c: &mut [i32], mat: &[i8], n: usize) {
    let mut even = [0i32; 16];
    let mut odd = [0i32; 16];
    for (i, (e, o)) in even[..n].iter_mut().zip(odd[..n].iter_mut()).enumerate() {
        *e = c[2 * i];
        *o = c[2 * i + 1];
    }
    dct_recurse(&mut even[..n]);
    let (lo, hi) = c.split_at_mut(n);
    for (i, e) in even[..n].iter().enumerate() {
        let b = dot(&mat[i * n..i * n + n], &odd[..n]);
        lo[i] = e.wrapping_add(b);
        hi[n - 1 - i] = e.wrapping_sub(b);
    }
}

fn dct_recurse(c: &mut [i32]) {
    match c.len() {
        4 => inv_dct4(c),
        8 => inv_dct_combine(c, &DCT8_KERNEL, 4),
        16 => inv_dct_combine(c, &DCT16_KERNEL, 8),
        _ => unreachable!("dct recurse size {}", c.len()),
    }
}

fn inv_dct8(c: &mut [i32]) {
    inv_dct_combine(c, &DCT8_KERNEL, 4);
}
fn inv_dct16(c: &mut [i32]) {
    // Flat even/odd factorization of the size-16 inverse DCT-II, bit-exact to the
    // recursive form but ~2.9x faster.
    let mut s = [0i32; 16];
    s.copy_from_slice(&c[..16]);
    let k = |j: usize, m: usize| DCT16_DENSE_KERNEL[j * 16 + m] as i32;
    let mut b = [0i32; 8];
    for (m, bm) in b.iter_mut().enumerate() {
        let mut acc = 0i32;
        let mut j = 1;
        while j < 16 {
            acc = acc.wrapping_add(k(j, m).wrapping_mul(s[j]));
            j += 2;
        }
        *bm = acc;
    }
    let mut d = [0i32; 4];
    for (m, dm) in d.iter_mut().enumerate() {
        let mut acc = 0i32;
        let mut j = 2;
        while j < 16 {
            acc = acc.wrapping_add(k(j, m).wrapping_mul(s[j]));
            j += 4;
        }
        *dm = acc;
    }
    let f = [
        k(4, 0)
            .wrapping_mul(s[4])
            .wrapping_add(k(12, 0).wrapping_mul(s[12])),
        k(4, 1)
            .wrapping_mul(s[4])
            .wrapping_add(k(12, 1).wrapping_mul(s[12])),
    ];
    let g = [
        k(0, 0)
            .wrapping_mul(s[0])
            .wrapping_add(k(8, 0).wrapping_mul(s[8])),
        k(0, 1)
            .wrapping_mul(s[0])
            .wrapping_add(k(8, 1).wrapping_mul(s[8])),
    ];
    let mut cc = [0i32; 4];
    for kk in 0..2 {
        cc[kk] = g[kk].wrapping_add(f[kk]);
        cc[kk + 2] = g[1 - kk].wrapping_sub(f[1 - kk]);
    }
    let mut a = [0i32; 8];
    for kk in 0..4 {
        a[kk] = cc[kk].wrapping_add(d[kk]);
        a[kk + 4] = cc[3 - kk].wrapping_sub(d[3 - kk]);
    }
    for kk in 0..8 {
        c[kk] = a[kk].wrapping_add(b[kk]);
        c[kk + 8] = a[7 - kk].wrapping_sub(b[7 - kk]);
    }
}
fn inv_dct32(c: &mut [i32]) {
    // Flat even/odd factorization of the size-32 inverse DCT-II, bit-exact to the
    // recursive `inv_dct_combine` but ~2.3x faster (no recursion / scratch zeroing /
    // de-interleave). Equivalent to the dense product `dst[m] = Σ_j K32[j*32+m]·s[j]`;
    // outputs 16..31 recover from the low half via `a[15-k] ∓ b[15-k]`.
    let mut s = [0i32; 32];
    s.copy_from_slice(&c[..32]);
    let k = |j: usize, m: usize| DCT32_DENSE_KERNEL[j * 32 + m] as i32;
    let mut b = [0i32; 16];
    for (m, bm) in b.iter_mut().enumerate() {
        let mut acc = 0i32;
        let mut j = 1;
        while j < 32 {
            acc = acc.wrapping_add(k(j, m).wrapping_mul(s[j]));
            j += 2;
        }
        *bm = acc;
    }
    let mut d = [0i32; 8];
    for (m, dm) in d.iter_mut().enumerate() {
        let mut acc = 0i32;
        let mut j = 2;
        while j < 32 {
            acc = acc.wrapping_add(k(j, m).wrapping_mul(s[j]));
            j += 4;
        }
        *dm = acc;
    }
    let mut f = [0i32; 4];
    for (m, fm) in f.iter_mut().enumerate() {
        *fm = k(4, m)
            .wrapping_mul(s[4])
            .wrapping_add(k(12, m).wrapping_mul(s[12]))
            .wrapping_add(k(20, m).wrapping_mul(s[20]))
            .wrapping_add(k(28, m).wrapping_mul(s[28]));
    }
    let h = [
        k(8, 0)
            .wrapping_mul(s[8])
            .wrapping_add(k(24, 0).wrapping_mul(s[24])),
        k(8, 1)
            .wrapping_mul(s[8])
            .wrapping_add(k(24, 1).wrapping_mul(s[24])),
    ];
    let g = [
        k(0, 0)
            .wrapping_mul(s[0])
            .wrapping_add(k(16, 0).wrapping_mul(s[16])),
        k(0, 1)
            .wrapping_mul(s[0])
            .wrapping_add(k(16, 1).wrapping_mul(s[16])),
    ];
    let e = [
        g[0].wrapping_add(h[0]),
        g[1].wrapping_add(h[1]),
        g[1].wrapping_sub(h[1]),
        g[0].wrapping_sub(h[0]),
    ];
    let mut cc = [0i32; 8];
    for kk in 0..4 {
        cc[kk] = e[kk].wrapping_add(f[kk]);
        cc[kk + 4] = e[3 - kk].wrapping_sub(f[3 - kk]);
    }
    let mut a = [0i32; 16];
    for kk in 0..8 {
        a[kk] = cc[kk].wrapping_add(d[kk]);
        a[kk + 8] = cc[7 - kk].wrapping_sub(d[7 - kk]);
    }
    for kk in 0..16 {
        c[kk] = a[kk].wrapping_add(b[kk]);
        c[kk + 16] = a[15 - kk].wrapping_sub(b[15 - kk]);
    }
}

/// Full matrix multiply `out[i] = Σ_j mat[i*n+j]·c[j]`, with optional output flip.
fn inv_dst(c: &mut [i32], mat: &[i8], flip: bool) {
    let n = c.len();
    let mut sums = [0i32; 16];
    for (i, s) in sums[..n].iter_mut().enumerate() {
        *s = dot(&mat[i * n..i * n + n], c);
    }
    if flip {
        for (dst, &s) in c.iter_mut().rev().zip(&sums[..n]) {
            *dst = s;
        }
    } else {
        c.copy_from_slice(&sums[..n]);
    }
}

fn inv_adst4(c: &mut [i32]) {
    inv_dst(c, &ADST4_KERNEL, false);
}
fn inv_adst8(c: &mut [i32]) {
    inv_dst(c, &ADST8_KERNEL, false);
}
fn inv_adst16(c: &mut [i32]) {
    inv_dst(c, &ADST16_KERNEL, false);
}
fn inv_flipadst4(c: &mut [i32]) {
    inv_dst(c, &FLIPADST4_KERNEL, false);
}
fn inv_flipadst8(c: &mut [i32]) {
    inv_dst(c, &ADST8_KERNEL, true);
}
fn inv_flipadst16(c: &mut [i32]) {
    inv_dst(c, &FLIPADST16_KERNEL, false);
}
fn inv_ddt8(c: &mut [i32]) {
    inv_dst(c, &DDT8_KERNEL, false);
}
fn inv_ddt16(c: &mut [i32]) {
    inv_dst(c, &DDT16_KERNEL, false);
}
fn inv_flipddt8(c: &mut [i32]) {
    inv_dst(c, &DDT8_KERNEL, true);
}
fn inv_flipddt16(c: &mut [i32]) {
    inv_dst(c, &DDT16_KERNEL, true);
}

fn inv_identity4(c: &mut [i32]) {
    for v in c.iter_mut() {
        *v = v.wrapping_mul(128);
    }
}
fn inv_identity8(c: &mut [i32]) {
    for v in c.iter_mut() {
        *v = v.wrapping_mul(181);
    }
}
fn inv_identity16(c: &mut [i32]) {
    for v in c.iter_mut() {
        *v = v.wrapping_mul(256);
    }
}
fn inv_identity32(c: &mut [i32]) {
    for v in c.iter_mut() {
        *v = v.wrapping_mul(362);
    }
}

type Fn1d = fn(&mut [i32]);
static TX1D: [[Option<Fn1d>; 6]; 5] = [
    [
        Some(inv_dct4),
        Some(inv_identity4),
        Some(inv_adst4),
        Some(inv_flipadst4),
        None,
        None,
    ],
    [
        Some(inv_dct8),
        Some(inv_identity8),
        Some(inv_adst8),
        Some(inv_flipadst8),
        Some(inv_ddt8),
        Some(inv_flipddt8),
    ],
    [
        Some(inv_dct16),
        Some(inv_identity16),
        Some(inv_adst16),
        Some(inv_flipadst16),
        Some(inv_ddt16),
        Some(inv_flipddt16),
    ],
    [
        Some(inv_dct32),
        Some(inv_identity32),
        None,
        None,
        None,
        None,
    ],
    [Some(inv_dct32), None, None, None, None, None],
];
pub(in crate::av2) static DIM: [(usize, usize, usize, usize); 25] = [
    (1, 1, 0, 0),
    (2, 2, 1, 1),
    (4, 4, 2, 2),
    (8, 8, 3, 3),
    (16, 16, 4, 4),
    (1, 2, 0, 1),
    (2, 1, 1, 0),
    (2, 4, 1, 2),
    (4, 2, 2, 1),
    (4, 8, 2, 3),
    (8, 4, 3, 2),
    (8, 16, 3, 4),
    (16, 8, 4, 3),
    (1, 4, 0, 2),
    (4, 1, 2, 0),
    (2, 8, 1, 3),
    (8, 2, 3, 1),
    (4, 16, 2, 4),
    (16, 4, 4, 2),
    (1, 8, 0, 3),
    (8, 1, 3, 0),
    (2, 16, 1, 4),
    (16, 2, 4, 1),
    (1, 16, 0, 4),
    (16, 1, 4, 0),
];
pub(in crate::av2) static TXSH: [(i32, i32); 25] = [
    (7, 10),
    (7, 11),
    (6, 13),
    (6, 13),
    (6, 13),
    (7, 10),
    (7, 10),
    (7, 11),
    (7, 11),
    (6, 12),
    (6, 12),
    (6, 12),
    (6, 12),
    (6, 12),
    (6, 12),
    (6, 13),
    (6, 13),
    (6, 13),
    (6, 13),
    (7, 11),
    (7, 11),
    (6, 12),
    (6, 12),
    (6, 13),
    (6, 13),
];

/// 2-D inverse transform, adding the residual to `dst` in place. `dst` is a
/// `bd`-bit image at element `stride`; `coeff` is the dequantized block in dav2d's
/// transposed layout (`coeff[col + x*sh]`, `sh = min(h,32)`). `txtp`/`tx` select
/// the transform; see [`txtp`] and [`tx_size`]. Mirrors dav2d `inv_txfm_add_c`
/// (every column processed — the eob skip is a decode-only optimization).
/// Shared row + column transform passes for [`inv_txfm_add`] and
/// [`inv_txfm_recon_f32`]. Leaves the post-column-pass coefficients in
/// `tmp[col * sw + x]` and returns `(sw, sh, w, h, s1)` for the output stage.
fn inv_txfm_passes(
    tmp: &mut [i32; 32 * 32],
    coeff: &[i32],
    txtp: usize,
    tx: usize,
    bd: i32,
) -> (usize, usize, usize, usize, i32) {
    let (tw, th, lw, lh) = DIM[tx];
    let (s0, s1) = TXSH[tx];
    let (w, h) = (4 * tw, 4 * th);
    let is_rect2 = (lw + lh) & 1 != 0;
    let row_clip_min = -(1 << (bd + 7));
    let row_clip_max = !row_clip_min;
    let first = TX1D[lw][txtp & 7].expect("invalid horizontal tx for size");
    let second = TX1D[lh][(txtp >> 5) & 7].expect("invalid vertical tx for size");
    let (sw, sh) = (w.min(32), h.min(32));
    let coeff = &coeff[..sw * sh];

    let coef_clip_max = (1 << (bd + 7)) - 1;
    let coef_clip_min = -(1 << (bd + 7));
    for (col, row) in tmp[..sw * sh].chunks_exact_mut(sw).enumerate() {
        for (x, slot) in row.iter_mut().enumerate() {
            let v = coeff[col + x * sh];
            let v = if is_rect2 { (v * 181 + 128) >> 8 } else { v };
            *slot = v.clamp(coef_clip_min, coef_clip_max);
        }
        first(row);
    }

    // Intermediate round + clip.
    let rnd0 = (1 << s0) >> 1;
    for v in tmp[..sw * sh].iter_mut() {
        *v = ((*v + rnd0) >> s0).clamp(row_clip_min, row_clip_max);
    }

    // Column pass: gather each column into a contiguous buffer, transform, scatter.
    let mut colbuf = [0i32; 32];
    for x in 0..sw {
        for (col, slot) in colbuf[..sh].iter_mut().enumerate() {
            *slot = tmp[col * sw + x];
        }
        second(&mut colbuf[..sh]);
        for (col, &v) in colbuf[..sh].iter().enumerate() {
            tmp[col * sw + x] = v;
        }
    }
    (sw, sh, w, h, s1)
}

/// Fused inverse-transform reconstruction straight into an f32 output buffer
/// (contiguous, row-major `w×h`, stride `w`). `pred_fn(i)` supplies the integer
/// prediction at output index `i`. The residual add, pixel clip and i32→f32 cast
/// all happen in this single output pass, so callers need no separate prediction
/// pre-fill, transpose, or cast pass (mirrors the old fused reconstruct path).
/// Run the inverse-transform row + column passes, dispatching through a
/// OnceLock-resolved SIMD backend when available (NEON on aarch64, AVX2 on x86).
/// Shared by [`inv_txfm_add`] and [`inv_txfm_recon_f32`] so both get SIMD on the
/// costly transform while their cheap output stages stay scalar.
pub(crate) type ItxPassesFn =
    unsafe fn(&mut [i32; 32 * 32], &[i32], usize, usize, i32) -> (usize, usize, usize, usize, i32);

static ITX_PASSES: OnceLock<ItxPassesFn> = OnceLock::new();

unsafe fn inv_txfm_passes_scalar_dispatch(
    tmp: &mut [i32; 32 * 32],
    coeff: &[i32],
    txtp: usize,
    tx: usize,
    bd: i32,
) -> (usize, usize, usize, usize, i32) {
    inv_txfm_passes(tmp, coeff, txtp, tx, bd)
}

#[inline]
fn resolve_txfm_passes() -> ItxPassesFn {
    *ITX_PASSES.get_or_init(|| {
        let mut _f = inv_txfm_passes_scalar_dispatch as ItxPassesFn;
        #[cfg(all(target_arch = "aarch64", feature = "neon"))]
        {
            _f = neon_lane::passes_neon as ItxPassesFn;
        }
        #[cfg(all(target_arch = "x86_64", feature = "avx"))]
        {
            if std::is_x86_feature_detected!("avx2") {
                _f = crate::av2::avx::inv_txfm_passes_avx2 as ItxPassesFn;
            }
        }
        _f
    })
}

#[inline]
fn txfm_passes(
    tmp: &mut [i32; 32 * 32],
    coeff: &[i32],
    txtp: usize,
    tx: usize,
    bd: i32,
) -> (usize, usize, usize, usize, i32) {
    let f = resolve_txfm_passes();
    unsafe { f(tmp, coeff, txtp, tx, bd) }
}

/// Pixel residual from a dequantized DCT DC coefficient. The DC basis is 64
/// on both axes, including the reduced TX64 grid. Preserve the rectangular
/// correction and both intermediate clips in full transform order.
#[inline]
pub(crate) fn dct_dc_residual(mut dc: i32, tx: usize, bd: i32) -> i32 {
    let (_, _, lw, lh) = DIM[tx];
    let (s0, s1) = TXSH[tx];
    let lim = 1 << (bd + 7);
    if (lw + lh) & 1 != 0 {
        dc = (dc * 181 + 128) >> 8;
    }
    let row = (dc.clamp(-lim, lim - 1) * 64 + (1 << (s0 - 1))) >> s0;
    let col = (row.clamp(-lim, lim - 1) * 64 + (1 << (s1 - 1))) >> s1;
    col.clamp(-(1 << bd), (1 << bd) - 1)
}

pub(crate) fn inv_txfm_recon_f32<F: Fn(usize) -> i32>(
    out: &mut [f32],
    coeff: &[i32],
    txtp: usize,
    tx: usize,
    bd: i32,
    pred_fn: F,
) {
    if coeff[1..].iter().fold(0, |mask, &v| mask | v) == 0 && (txtp == 0 || coeff[0] == 0) {
        let (tw, th, _, _) = DIM[tx];
        let pmax = (1 << bd) - 1;
        let residual = dct_dc_residual(coeff[0], tx, bd);
        for (i, o) in out[..16 * tw * th].iter_mut().enumerate() {
            *o = (pred_fn(i) + residual).clamp(0, pmax) as f32;
        }
        return;
    }
    inv_txfm_recon_ac_f32(out, coeff, txtp, tx, bd, pred_fn);
}

/// Full inverse for callers that already checked for an all-zero AC region.
pub(crate) fn inv_txfm_recon_ac_f32<F: Fn(usize) -> i32>(
    out: &mut [f32],
    coeff: &[i32],
    txtp: usize,
    tx: usize,
    bd: i32,
    pred_fn: F,
) {
    let pmax = (1 << bd) - 1;
    let mut tmp = [0i32; 32 * 32];
    let (sw, sh, w, h, s1) = txfm_passes(&mut tmp, coeff, txtp, tx, bd);
    let rnd1 = (1 << s1) >> 1;
    // AVM clamps each column-pass output (the residual) to [-2^bd, 2^bd-1]
    // (idct.c col_rng_min/max); required for enc/dec recon match at large qstep.
    let (res_min, res_max) = (-(1 << bd), (1 << bd) - 1);
    let cf = |t: i32| ((t + rnd1) >> s1).clamp(res_min, res_max);
    if w == sw && h == sh {
        for (i, (o, &v)) in out[..w * h].iter_mut().zip(&tmp).enumerate() {
            *o = (pred_fn(i) + cf(v)).clamp(0, pmax) as f32;
        }
        return;
    }
    // TX64 duplicates each residual, but the two pixels can have
    // different predictors. Keep consecutive writes in the same loop.
    let ys = if h > sh { 2 } else { 1 };
    for (y, row) in out[..w * h].chunks_exact_mut(w).enumerate() {
        let start = (y / ys) * sw;
        let trow = &tmp[start..start + sw];
        if w > sw {
            for (x, (pair, &t)) in row.as_chunks_mut::<2>().0.iter_mut().zip(trow).enumerate() {
                let v = cf(t);
                let i = y * w + 2 * x;
                pair[0] = (pred_fn(i) + v).clamp(0, pmax) as f32;
                pair[1] = (pred_fn(i + 1) + v).clamp(0, pmax) as f32;
            }
        } else {
            for (x, (o, &t)) in row.iter_mut().zip(trow).enumerate() {
                *o = (pred_fn(y * w + x) + cf(t)).clamp(0, pmax) as f32;
            }
        }
    }
}

#[allow(dead_code)]
pub(crate) fn inv_txfm_add(
    dst: &mut [i32],
    stride: isize,
    coeff: &[i32],
    txtp: usize,
    tx: usize,
    bd: i32,
) {
    let mut tmp = [0i32; 32 * 32];
    let (sw, sh, w, h, s1) = txfm_passes(&mut tmp, coeff, txtp, tx, bd);
    let pmax = (1 << bd) - 1;

    // Output: round/shift, add to dst, clip; nearest-duplicate for 64-wide/tall.
    let rnd1 = (1 << s1) >> 1;
    let (res_min, res_max) = (-(1 << bd), (1 << bd) - 1);
    let cf = |t: i32| ((t + rnd1) >> s1).clamp(res_min, res_max);
    match (w > sw, h > sh) {
        (false, false) => {
            for col in 0..sh {
                let trow = &tmp[col * sw..col * sw + sw];
                let base = (col as isize * stride) as usize;
                for (d, &t) in dst[base..base + w].iter_mut().zip(trow) {
                    *d = (*d + cf(t)).clamp(0, pmax);
                }
            }
        }
        (true, false) => {
            for col in 0..sh {
                let trow = &tmp[col * sw..col * sw + sw];
                let base = (col as isize * stride) as usize;
                for (pair, &t) in dst[base..base + w]
                    .as_chunks_mut::<2>()
                    .0
                    .iter_mut()
                    .zip(trow)
                {
                    let v = cf(t);
                    pair[0] = (pair[0] + v).clamp(0, pmax);
                    pair[1] = (pair[1] + v).clamp(0, pmax);
                }
            }
        }
        (false, true) => {
            for col in 0..sh {
                let trow = &tmp[col * sw..col * sw + sw];
                for dy in [2 * col, 2 * col + 1] {
                    let base = (dy as isize * stride) as usize;
                    for (d, &t) in dst[base..base + w].iter_mut().zip(trow) {
                        *d = (*d + cf(t)).clamp(0, pmax);
                    }
                }
            }
        }
        (true, true) => {
            for col in 0..sh {
                let trow = &tmp[col * sw..col * sw + sw];
                for dy in [2 * col, 2 * col + 1] {
                    let base = (dy as isize * stride) as usize;
                    for (pair, &t) in dst[base..base + w]
                        .as_chunks_mut::<2>()
                        .0
                        .iter_mut()
                        .zip(trow)
                    {
                        let v = cf(t);
                        pair[0] = (pair[0] + v).clamp(0, pmax);
                        pair[1] = (pair[1] + v).clamp(0, pmax);
                    }
                }
            }
        }
    }
}

/// Cross-component transform: rotate the (u, v) chroma residual pair by `angle`,
/// `angle = [sina, cosa, -sina]`. Applied to the dequantized coefficients before
/// the inverse transform. Mirrors dav2d `cctx_c`.
#[allow(dead_code)]
pub(crate) fn cctx(u: &mut [i32], v: &mut [i32], sina: i32, cosa: i32, bd: i32) {
    let (mn, mx) = (-(1 << (bd + 7)), (1 << (bd + 7)) - 1);
    for (uu, vv) in u.iter_mut().zip(v.iter_mut()) {
        let a = *uu * cosa - *vv * sina;
        let b = *uu * sina + *vv * cosa;
        *uu = ((a + 128 - (a < 0) as i32) >> 8).clamp(mn, mx);
        *vv = ((b + 128 - (b < 0) as i32) >> 8).clamp(mn, mx);
    }
}

#[allow(dead_code)]
pub(crate) trait Lane: Copy {
    fn add(self, o: Self) -> Self;
    fn sub(self, o: Self) -> Self;
    fn mul_n(self, k: i32) -> Self;
    /// Fused multiply-accumulate: `self + x * k`. Default routes through
    /// `mul_n`/`add`; the NEON lane overrides it with a single MLA instruction.
    #[inline]
    fn mul_add_n(self, x: Self, k: i32) -> Self {
        self.add(x.mul_n(k))
    }
    fn from4(a: [i32; 4]) -> Self;
    fn to4(self) -> [i32; 4];
    fn zero() -> Self;
    fn transpose4(block: [Self; 4]) -> [Self; 4];
    fn round_clip(self, shift: i32, lo: i32, hi: i32) -> Self;
    fn all_zero(block: &[Self]) -> bool;
}

/// Lane-wise dot product of an `i8` kernel row with `v` (no bounds checks).
#[inline]
#[allow(dead_code)]
fn g_dot<V: Lane>(mat: &[i8], v: &[V]) -> V {
    let mut it = mat.iter().zip(v);
    let (&m0, &x0) = it.next().expect("dot: empty row");
    let mut acc = x0.mul_n(m0 as i32);
    for (&m, &x) in it {
        acc = acc.mul_add_n(x, m as i32);
    }
    acc
}

#[allow(dead_code)]
fn g_dct4<V: Lane>(c: &mut [V]) {
    let c: &mut [V; 4] = c.first_chunk_mut().expect("dct4 needs len 4");
    let (c0, c1, c2, c3) = (c[0], c[1], c[2], c[3]);
    let a0 = c0.mul_n(64).add(c2.mul_n(64));
    let a1 = c0.mul_n(64).sub(c2.mul_n(64));
    let b0 = c1.mul_n(83).add(c3.mul_n(35));
    let b1 = c1.mul_n(35).sub(c3.mul_n(83));
    c[0] = a0.add(b0);
    c[1] = a1.add(b1);
    c[2] = a1.sub(b1);
    c[3] = a0.sub(b0);
}

/// Four-point DCT on even frequencies, then the odd projection.
#[allow(dead_code)]
fn g_dct8<V: Lane>(c: &mut [V]) {
    let c = c.first_chunk_mut::<8>().expect("dct8 needs len 8");
    let mut even = [c[0], c[2], c[4], c[6]];
    let odd = [c[1], c[3], c[5], c[7]];
    g_dct4(&mut even);
    for (i, row) in DCT8_KERNEL.as_chunks::<4>().0.iter().enumerate() {
        let b = g_dot(row, &odd);
        c[i] = even[i].add(b);
        c[7 - i] = even[i].sub(b);
    }
}

/// Accumulate across outputs so each coefficient feeds independent MLA
/// chains and all weights for a given coefficient are contiguous.
#[allow(dead_code)]
#[inline]
fn odd_projection<V: Lane, const N: usize, const WIDTH: usize>(
    s: &[V; WIDTH],
    kernel: &[i8],
    active: usize,
) -> [V; N] {
    let step = WIDTH / (2 * N);
    let mut sums = [V::zero(); N];
    for j in (step..active.min(WIDTH)).step_by(step * 2) {
        let weights = &kernel[j * WIDTH..][..N];
        for (a, &k) in sums.iter_mut().zip(weights) {
            *a = a.mul_add_n(s[j], k as i32);
        }
    }
    sums
}

/// Flat size-16 lane DCT — lane translation of the scalar [`inv_dct16`].
#[allow(dead_code)]
fn g_dct16<V: Lane>(c: &mut [V]) {
    let s = c.first_chunk::<16>().expect("dct16 needs len 16");
    let k = |j: usize, m: usize| DCT16_DENSE_KERNEL[j * 16 + m] as i32;
    let b = odd_projection::<V, 8, _>(s, &DCT16_DENSE_KERNEL, 16);
    let d = odd_projection::<V, 4, _>(s, &DCT16_DENSE_KERNEL, 16);
    let f = [
        s[4].mul_n(k(4, 0)).mul_add_n(s[12], k(12, 0)),
        s[4].mul_n(k(4, 1)).mul_add_n(s[12], k(12, 1)),
    ];
    let g = [
        s[0].mul_n(k(0, 0)).mul_add_n(s[8], k(8, 0)),
        s[0].mul_n(k(0, 1)).mul_add_n(s[8], k(8, 1)),
    ];
    let mut cc = [V::zero(); 4];
    for kk in 0..2 {
        cc[kk] = g[kk].add(f[kk]);
        cc[kk + 2] = g[1 - kk].sub(f[1 - kk]);
    }
    let mut a = [V::zero(); 8];
    for kk in 0..4 {
        a[kk] = cc[kk].add(d[kk]);
        a[kk + 4] = cc[3 - kk].sub(d[3 - kk]);
    }
    for kk in 0..8 {
        c[kk] = a[kk].add(b[kk]);
        c[kk + 8] = a[7 - kk].sub(b[7 - kk]);
    }
}

/// Flat size-32 lane DCT — lane translation of the scalar [`inv_dct32`].
#[allow(dead_code)]
fn g_dct32<V: Lane>(c: &mut [V]) {
    let s = c.first_chunk::<32>().expect("dct32 needs len 32");
    // A lane group covers four independent transforms. Skip trailing
    // frequency groups only if every one of their lanes is zero.
    let Some(last) = s.as_chunks::<4>().0.iter().rposition(|g| !V::all_zero(g)) else {
        return;
    };
    let active = (last + 1) * 4;
    let k = |j: usize, m: usize| DCT32_DENSE_KERNEL[j * 32 + m] as i32;
    let b = odd_projection::<V, 16, _>(s, &DCT32_DENSE_KERNEL, active);
    let d = odd_projection::<V, 8, _>(s, &DCT32_DENSE_KERNEL, active);
    let f = odd_projection::<V, 4, _>(s, &DCT32_DENSE_KERNEL, active);
    let h = [
        s[8].mul_n(k(8, 0)).mul_add_n(s[24], k(24, 0)),
        s[8].mul_n(k(8, 1)).mul_add_n(s[24], k(24, 1)),
    ];
    let g = [
        s[0].mul_n(k(0, 0)).mul_add_n(s[16], k(16, 0)),
        s[0].mul_n(k(0, 1)).mul_add_n(s[16], k(16, 1)),
    ];
    let e = [
        g[0].add(h[0]),
        g[1].add(h[1]),
        g[1].sub(h[1]),
        g[0].sub(h[0]),
    ];
    let mut cc = [V::zero(); 8];
    for kk in 0..4 {
        cc[kk] = e[kk].add(f[kk]);
        cc[kk + 4] = e[3 - kk].sub(f[3 - kk]);
    }
    let mut a = [V::zero(); 16];
    for kk in 0..8 {
        a[kk] = cc[kk].add(d[kk]);
        a[kk + 8] = cc[7 - kk].sub(d[7 - kk]);
    }
    for kk in 0..16 {
        c[kk] = a[kk].add(b[kk]);
        c[kk + 16] = a[15 - kk].sub(b[15 - kk]);
    }
}

#[allow(dead_code)]
fn g_dst<V: Lane>(c: &mut [V], mat: &[i8], flip: bool) {
    let n = c.len();
    assert!(n <= 16);
    let mut sums = [V::zero(); 16];
    for (s, row) in sums[..n].iter_mut().zip(mat.chunks_exact(n)) {
        *s = g_dot(row, c);
    }
    if flip {
        for (d, &s) in c.iter_mut().rev().zip(&sums[..n]) {
            *d = s;
        }
    } else {
        for (d, &s) in c.iter_mut().zip(&sums[..n]) {
            *d = s;
        }
    }
}
#[allow(dead_code)]
fn g_id<V: Lane>(c: &mut [V], k: i32) {
    for v in c.iter_mut() {
        *v = v.mul_n(k);
    }
}

/// Generic 1-D lane transform selector mirroring [`TX1D`]; DCT sizes 16/32 use
/// the flat butterflies.
#[allow(dead_code)]
fn pick_lane<V: Lane>(sz: usize, ty: usize) -> Option<fn(&mut [V])> {
    let f: fn(&mut [V]) = match (sz, ty) {
        (0, 0) => g_dct4,
        (1, 0) => g_dct8,
        (2, 0) => g_dct16,
        (3, 0) | (4, 0) => g_dct32,
        (0, 1) => |c| g_id(c, 128),
        (1, 1) => |c| g_id(c, 181),
        (2, 1) => |c| g_id(c, 256),
        (3, 1) => |c| g_id(c, 362),
        (0, 2) => |c| g_dst(c, &ADST4_KERNEL, false),
        (1, 2) => |c| g_dst(c, &ADST8_KERNEL, false),
        (2, 2) => |c| g_dst(c, &ADST16_KERNEL, false),
        (0, 3) => |c| g_dst(c, &FLIPADST4_KERNEL, false),
        (1, 3) => |c| g_dst(c, &ADST8_KERNEL, true),
        (2, 3) => |c| g_dst(c, &FLIPADST16_KERNEL, false),
        (1, 4) => |c| g_dst(c, &DDT8_KERNEL, false),
        (2, 4) => |c| g_dst(c, &DDT16_KERNEL, false),
        (1, 5) => |c| g_dst(c, &DDT8_KERNEL, true),
        (2, 5) => |c| g_dst(c, &DDT16_KERNEL, true),
        _ => return None,
    };
    Some(f)
}

/// Lane-parallel row+column transform passes (4 transforms per group). Leaves
/// the post-column-pass coefficients in `tmp[col*sw + x]`, identical layout and
/// values to the scalar [`inv_txfm_passes`]. Returns `(sw, sh, w, h, s1)`.
#[allow(dead_code)]
fn inv_txfm_passes_lanes<V: Lane>(
    tmp_arr: &mut [i32; 32 * 32],
    coeff: &[i32],
    txtp: usize,
    tx: usize,
    bd: i32,
) -> (usize, usize, usize, usize, i32) {
    let (tw, th, lw, lh) = DIM[tx];
    let (s0, s1) = TXSH[tx];
    let (w, h) = (4 * tw, 4 * th);
    let is_rect2 = (lw + lh) & 1 != 0;
    let coef_clip_min = -(1 << (bd + 7));
    let coef_clip_max = (1 << (bd + 7)) - 1;
    let row_clip_min = coef_clip_min;
    let row_clip_max = coef_clip_max;
    let first = pick_lane::<V>(lw, txtp & 7).expect("invalid horizontal tx");
    let second = pick_lane::<V>(lh, (txtp >> 5) & 7).expect("invalid vertical tx");
    let (sw, sh) = (w.min(32), h.min(32));
    let area = sw * sh;
    assert!(area <= tmp_arr.len() && sw % 4 == 0 && sh % 4 == 0);
    let cols = sw / 4;
    let rows = sh / 4;
    let coeff = coeff[..area].as_chunks::<4>().0;
    let tmp = tmp_arr[..area].as_chunks_mut::<4>().0;
    let mut lanes = [V::zero(); 32];
    // A vector holds one group of four rows. The input already has the
    // required column-major layout.
    for (g, group) in tmp.chunks_exact_mut(sw).enumerate() {
        for (lane, col) in lanes[..sw].iter_mut().zip(coeff.chunks_exact(rows)) {
            *lane = V::from4(col[g].map(|v| {
                let v = if is_rect2 { (v * 181 + 128) >> 8 } else { v };
                v.clamp(coef_clip_min, coef_clip_max)
            }));
        }
        first(&mut lanes[..sw]);
        // Round and clip while transposing each 4x4 tile into the vectors
        // consumed by the column pass.
        for (x, block) in lanes[..sw].as_chunks::<4>().0.iter().enumerate() {
            let a = block.map(|lane| lane.round_clip(s0, row_clip_min, row_clip_max));
            for (i, v) in V::transpose4(a).into_iter().enumerate() {
                group[i * cols + x] = v.to4();
            }
        }
    }
    // Column pass: 4 columns per group.
    for x in 0..cols {
        for (lane, row) in lanes[..sh].iter_mut().zip(tmp.chunks_exact(cols)) {
            *lane = V::from4(row[x]);
        }
        second(&mut lanes[..sh]);
        for (lane, row) in lanes[..sh].iter().zip(tmp.chunks_exact_mut(cols)) {
            row[x] = lane.to4();
        }
    }
    (sw, sh, w, h, s1)
}

/// NEON backend: a `Lane` over `int32x4_t`.
#[cfg(all(target_arch = "aarch64", feature = "neon"))]
mod neon_lane {
    use super::{Lane, inv_txfm_passes_lanes};
    use std::arch::aarch64::*;

    #[derive(Clone, Copy)]
    pub(super) struct N4(int32x4_t);
    impl Lane for N4 {
        #[inline]
        fn add(self, o: N4) -> N4 {
            unsafe { N4(vaddq_s32(self.0, o.0)) }
        }
        #[inline]
        fn sub(self, o: N4) -> N4 {
            unsafe { N4(vsubq_s32(self.0, o.0)) }
        }
        #[inline]
        fn mul_n(self, k: i32) -> N4 {
            unsafe { N4(vmulq_s32(self.0, vdupq_n_s32(k))) }
        }
        #[inline]
        fn mul_add_n(self, x: N4, k: i32) -> N4 {
            // Fused multiply-accumulate: self + x*k in a single MLA.
            unsafe { N4(vmlaq_s32(self.0, x.0, vdupq_n_s32(k))) }
        }
        #[inline]
        fn from4(a: [i32; 4]) -> N4 {
            unsafe { N4(vld1q_s32(a.as_ptr())) }
        }
        #[inline]
        fn to4(self) -> [i32; 4] {
            let mut a = [0i32; 4];
            unsafe { vst1q_s32(a.as_mut_ptr(), self.0) };
            a
        }
        #[inline]
        fn all_zero(block: &[Self]) -> bool {
            unsafe {
                let mask = block.iter().fold(vdupq_n_s32(0), |m, v| vorrq_s32(m, v.0));
                vmaxvq_u32(vreinterpretq_u32_s32(mask)) == 0
            }
        }
        #[inline]
        fn round_clip(self, shift: i32, lo: i32, hi: i32) -> Self {
            unsafe {
                let a = vrshlq_s32(self.0, vdupq_n_s32(-shift));
                N4(vminq_s32(vmaxq_s32(a, vdupq_n_s32(lo)), vdupq_n_s32(hi)))
            }
        }
        #[inline]
        fn transpose4([a, b, c, d]: [Self; 4]) -> [Self; 4] {
            unsafe {
                let p = vreinterpretq_s64_s32(vtrn1q_s32(a.0, b.0));
                let q = vreinterpretq_s64_s32(vtrn2q_s32(a.0, b.0));
                let r = vreinterpretq_s64_s32(vtrn1q_s32(c.0, d.0));
                let t = vreinterpretq_s64_s32(vtrn2q_s32(c.0, d.0));
                [
                    N4(vreinterpretq_s32_s64(vtrn1q_s64(p, r))),
                    N4(vreinterpretq_s32_s64(vtrn1q_s64(q, t))),
                    N4(vreinterpretq_s32_s64(vtrn2q_s64(p, r))),
                    N4(vreinterpretq_s32_s64(vtrn2q_s64(q, t))),
                ]
            }
        }
        #[inline]
        fn zero() -> N4 {
            unsafe { N4(vdupq_n_s32(0)) }
        }
    }

    /// # Safety
    /// Requires the `neon` feature (baseline on aarch64).
    #[target_feature(enable = "neon")]
    pub(super) fn passes_neon(
        tmp: &mut [i32; 32 * 32],
        coeff: &[i32],
        txtp: usize,
        tx: usize,
        bd: i32,
    ) -> (usize, usize, usize, usize, i32) {
        inv_txfm_passes_lanes::<N4>(tmp, coeff, txtp, tx, bd)
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn sparse_dct_reconstruction_matches_full_passes() {
        use super::{DIM, inv_txfm_passes, inv_txfm_recon_ac_f32};
        for (tx, &(tw, th, _, _)) in DIM.iter().enumerate() {
            let (w, h) = (4 * tw, 4 * th);
            let (sw, sh) = (w.min(32), h.min(32));
            if sw != 32 && sh != 32 {
                continue;
            }
            let mut coeff = [0; 1024];
            let mut tmp = [0; 1024];
            let mut out = vec![0.; w * h];
            let pred = |i: usize| (i as i32 * 137) & 1023;
            for k in 0..32 {
                // Exercise both sides of every SIMD group boundary with a
                // single live lane, including negative coefficients.
                let idx = k.min(sw - 1) * sh + k.min(sh - 1);
                coeff[idx] = if k % 2 == 0 { 1729 } else { -1729 };
                let (_, _, _, _, shift) = inv_txfm_passes(&mut tmp, &coeff, 0, tx, 10);
                inv_txfm_recon_ac_f32(&mut out, &coeff, 0, tx, 10, pred);
                for (i, &v) in out.iter().enumerate() {
                    let pos = (i / w * sh / h) * sw + (i % w * sw / w);
                    let r = (tmp[pos] + (1 << (shift - 1))) >> shift;
                    let expected = (pred(i) + r.clamp(-1024, 1023)).clamp(0, 1023);
                    assert_eq!(v, expected as f32, "tx={tx} k={k} i={i}");
                }
                coeff[idx] = 0;
            }
        }
    }

    #[test]
    fn dct_dc_reconstruction_matches_full_passes() {
        use super::{DIM, inv_txfm_passes, inv_txfm_recon_f32};
        for (tx, &(tw, th, _, _)) in DIM.iter().enumerate() {
            let (w, h) = (4 * tw, 4 * th);
            for bd in [8, 10, 12] {
                let lim = 1 << (bd + 7);
                let max = (1 << bd) - 1;
                let pred = |i: usize| (i as i32 * 137) & max;
                for dc in [
                    -lim - 33,
                    -lim,
                    -513,
                    -128,
                    -65,
                    -1,
                    0,
                    1,
                    31,
                    64,
                    129,
                    511,
                    lim - 1,
                    lim + 137,
                ] {
                    let mut coeff = [0; 1024];
                    coeff[0] = dc;
                    let mut tmp = [0; 1024];
                    let (sw, sh, _, _, shift) = inv_txfm_passes(&mut tmp, &coeff, 0, tx, bd);
                    let mut out = vec![0.; w * h];
                    inv_txfm_recon_f32(&mut out, &coeff, 0, tx, bd, pred);
                    for (i, &v) in out.iter().enumerate() {
                        let idx = (i / w * sh / h) * sw + (i % w * sw / w);
                        let residual = (tmp[idx] + (1 << (shift - 1))) >> shift;
                        let expected = (pred(i) + residual.clamp(!max, max)).clamp(0, max);
                        assert_eq!(v, expected as f32, "tx={tx} bd={bd} dc={dc} i={i}");
                    }
                }
            }
        }
    }

    #[cfg(any(
        all(target_arch = "aarch64", feature = "neon"),
        all(target_arch = "x86_64", feature = "avx")
    ))]
    use super::*;

    #[cfg(any(
        all(target_arch = "aarch64", feature = "neon"),
        all(target_arch = "x86_64", feature = "avx")
    ))]
    fn valid_1d_types(sz: usize) -> &'static [usize] {
        match sz {
            0 => &[0, 1, 2, 3],
            1 | 2 => &[0, 1, 2, 3, 4, 5],
            3 => &[0, 1],
            4 => &[0],
            _ => &[],
        }
    }

    #[cfg(any(
        all(target_arch = "aarch64", feature = "neon"),
        all(target_arch = "x86_64", feature = "avx")
    ))]
    fn coeff_case(sw: usize, sh: usize, tx: usize, hor: usize, ver: usize, seed: u32) -> Vec<i32> {
        let mut state = seed
            .wrapping_mul(747_796_405)
            .wrapping_add((tx as u32) << 24)
            .wrapping_add((hor as u32) << 12)
            .wrapping_add(ver as u32);
        let mut coeff = vec![0i32; sw * sh];
        for y in 0..sh {
            for x in 0..sw {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let noise = ((state >> 21) as i32) - 1024;
                let trend = (x as i32 * 17) - (y as i32 * 13) + ((x ^ y) as i32 * 5);
                coeff[y * sw + x] = (noise + trend).clamp(-2048, 2047);
            }
        }
        coeff
    }

    #[cfg(any(
        all(target_arch = "aarch64", feature = "neon"),
        all(target_arch = "x86_64", feature = "avx")
    ))]
    fn coeff_clip_case(sw: usize, sh: usize, bd: i32) -> Vec<i32> {
        let mut coeff = vec![0i32; sw * sh];
        let lim = 1 << (bd + 7);
        // Keep the vector sparse so every legal bit depth remains comfortably
        // inside i32 during the transform while still exercising both clamp ends.
        coeff[0] = lim + 257;
        if coeff.len() > 1 {
            coeff[1] = -lim - 193;
        }
        if coeff.len() > sw {
            coeff[sw] = lim + 65;
        }
        coeff
    }

    #[cfg(any(
        all(target_arch = "aarch64", feature = "neon"),
        all(target_arch = "x86_64", feature = "avx")
    ))]
    unsafe fn assert_itx_impl_matches_scalar(name: &str, simd: ItxPassesFn) {
        for (tx, &(tw, th, lw, lh)) in DIM.iter().enumerate() {
            let sw = (4 * tw).min(32);
            let sh = (4 * th).min(32);
            for &hor in valid_1d_types(lw) {
                for &ver in valid_1d_types(lh) {
                    let txtp = hor | (ver << 5);
                    for &bd in &[8, 10, 12] {
                        for case in 0..4u32 {
                            let coeff = if case < 3 {
                                coeff_case(sw, sh, tx, hor, ver, case)
                            } else {
                                coeff_clip_case(sw, sh, bd)
                            };
                            let mut expected = [0x5555_5555i32; 32 * 32];
                            let mut actual = [0x3333_3333i32; 32 * 32];

                            let expected_ret = inv_txfm_passes(&mut expected, &coeff, txtp, tx, bd);
                            let actual_ret = unsafe { simd(&mut actual, &coeff, txtp, tx, bd) };
                            assert_eq!(
                                actual_ret, expected_ret,
                                "{name} return mismatch tx={tx} hor={hor} ver={ver} bd={bd} case={case}"
                            );
                            let area = expected_ret.0 * expected_ret.1;
                            assert_eq!(
                                &actual[..area],
                                &expected[..area],
                                "{name} coeff mismatch tx={tx} hor={hor} ver={ver} bd={bd} case={case}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[cfg(all(target_arch = "aarch64", feature = "neon"))]
    #[test]
    fn itx_neon_passes_match_scalar() {
        unsafe { assert_itx_impl_matches_scalar("neon", neon_lane::passes_neon as ItxPassesFn) };
    }

    #[cfg(all(target_arch = "x86_64", feature = "avx"))]
    #[test]
    fn itx_avx2_passes_match_scalar() {
        if !std::is_x86_feature_detected!("avx2") {
            return;
        }
        unsafe {
            assert_itx_impl_matches_scalar(
                "avx2",
                crate::av2::avx::inv_txfm_passes_avx2 as ItxPassesFn,
            )
        };
    }
}

/// Replays AVM `inv_txfm_c` oracle output through the encoder's inverse transform.
/// Local debugging aid, ignored by default: build `tests/data/itx_oracle.c` against
/// `avm-main/build_dbg/libavm.a`, run it to a file and pass `MT_ITX_ORACLE=<file>`.
#[cfg(test)]
mod avm_oracle {
    use super::*;

    fn tx_index(w: usize, h: usize) -> Option<usize> {
        use tx_size::*;
        Some(match (w, h) {
            (4, 4) => TX_4X4,
            (8, 8) => TX_8X8,
            (16, 16) => TX_16X16,
            (32, 32) => TX_32X32,
            (64, 64) => TX_64X64,
            (4, 8) => RTX_4X8,
            (8, 4) => RTX_8X4,
            (8, 16) => RTX_8X16,
            (16, 8) => RTX_16X8,
            (16, 32) => RTX_16X32,
            (32, 16) => RTX_32X16,
            (32, 64) => RTX_32X64,
            (64, 32) => RTX_64X32,
            (4, 16) => RTX_4X16,
            (16, 4) => RTX_16X4,
            (8, 32) => RTX_8X32,
            (32, 8) => RTX_32X8,
            (16, 64) => RTX_16X64,
            (64, 16) => RTX_64X16,
            (4, 32) => RTX_4X32,
            (32, 4) => RTX_32X4,
            (8, 64) => RTX_8X64,
            (64, 8) => RTX_64X8,
            (4, 64) => RTX_4X64,
            (64, 4) => RTX_64X4,
            _ => return None,
        })
    }

    #[test]
    #[ignore]
    fn inverse_dct_matches_avm_oracle() {
        let Ok(path) = std::env::var("MT_ITX_ORACLE") else {
            return;
        };
        let text = std::fs::read_to_string(path).unwrap();
        let mut lines = text.lines();
        let (mut total, mut bad) = (0, 0);
        let mut bad_sizes = std::collections::BTreeMap::new();
        while let Some(hdr) = lines.next() {
            let f: Vec<usize> = hdr[5..].split(' ').map(|v| v.parse().unwrap()).collect();
            let (w, h, bd) = (f[1], f[2], f[3] as i32);
            let input: Vec<i32> = lines
                .next()
                .unwrap()
                .split_whitespace()
                .map(|v| v.parse().unwrap())
                .collect();
            let want: Vec<i32> = lines
                .next()
                .unwrap()
                .split_whitespace()
                .map(|v| v.parse().unwrap())
                .collect();
            let Some(tx) = tx_index(w, h) else { continue };
            let (cw, ch) = (w.min(32), h.min(32));
            // AVM: input[row*cw + col]; encoder: coeff[col*ch + row].
            let mut coeff = vec![0i32; cw * ch];
            for r in 0..ch {
                for c in 0..cw {
                    coeff[c * ch + r] = input[r * cw + c];
                }
            }
            let mid = 1 << (bd - 1);
            let mut out = vec![0f32; w * h];
            inv_txfm_recon_f32(&mut out, &coeff, 0, tx, bd, |_| mid);
            total += 1;
            let diff = out
                .iter()
                .zip(&want)
                .filter(|(a, b)| **a as i32 != **b)
                .count();
            if diff > 0 {
                bad += 1;
                let e = bad_sizes.entry((w, h, bd)).or_insert((0, 0));
                e.0 += 1;
                e.1 = e.1.max(diff);
            }
        }
        eprintln!(
            "ITX ORACLE: {bad}/{total} cases differ; by (w,h,bd) -> (cases, max px): {bad_sizes:?}"
        );
        assert_eq!(bad, 0);
    }
}
