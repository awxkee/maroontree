use crate::util::dirty_log2f;

#[derive(Clone, Debug, PartialEq, Eq)]
struct LossyLumaPalette {
    colors: Vec<i32>,
    map: Vec<u8>,
    width: usize,
    height: usize,
    /// Requested center count, +8 for the dominant-color family, BEFORE
    /// cache snapping. Snapping can merge centers, so the final color count
    /// cannot identify the search candidate for wavefront replay.
    sel: u8,
}

impl LossyLumaPalette {
    /// Search and replay already need the unpacked map to price and code
    /// its symbols. Expand it directly into the contiguous luma predictor.
    fn predict(&self, dst: &mut [i32]) {
        debug_assert_eq!(self.map.len(), self.width * self.height);
        for (pixel, &index) in dst[..self.map.len()].iter_mut().zip(&self.map) {
            *pixel = self.colors[index as usize];
        }
    }
}

/// Neighbor inputs to a palette estimate. Keep the exact colors and
/// lengths: cache snapping changes both the shortlist and its syntax cost.
#[derive(Clone, Copy, PartialEq, Eq)]
struct PaletteEstimateContext {
    colors: [u16; 18], // above[0..8], left[8..16], their lengths[16..18]
    modes: [u8; 2],
    mlam: u32,
}

fn palette_y_mode_cdfs() -> Vec<Vec<Vec<u16>>> {
    static RAW: [[u16; 3]; 7] = [
        [31676, 3419, 1261],
        [31912, 2859, 980],
        [31823, 3400, 781],
        [32030, 3561, 904],
        [32309, 7337, 1462],
        [32265, 4015, 1521],
        [32450, 7946, 129],
    ];
    RAW.iter()
        .map(|r| r.iter().map(|&v| icdf(&[v])).collect())
        .collect()
}

fn palette_y_size_cdfs() -> Vec<Vec<u16>> {
    static RAW: [[u16; 6]; 7] = [
        [7952, 13000, 18149, 21478, 25527, 29241],
        [7139, 11421, 16195, 19544, 23666, 28073],
        [7788, 12741, 17325, 20500, 24315, 28530],
        [8271, 14064, 18246, 21564, 25071, 28533],
        [12725, 19180, 21863, 24839, 27535, 30120],
        [9711, 14888, 16923, 21052, 25661, 27875],
        [14940, 20797, 21678, 24186, 27033, 28999],
    ];
    RAW.iter().map(|r| icdf(r)).collect()
}

fn palette_y_color_raw(size: usize, ctx: usize) -> &'static [u16] {
    match (size, ctx) {
        (2, 0) => &[28710],
        (2, 1) => &[16384],
        (2, 2) => &[10553],
        (2, 3) => &[27036],
        (2, 4) => &[31603],
        (3, 0) => &[27877, 30490],
        (3, 1) => &[11532, 25697],
        (3, 2) => &[6544, 30234],
        (3, 3) => &[23018, 28072],
        (3, 4) => &[31915, 32385],
        (4, 0) => &[25572, 28046, 30045],
        (4, 1) => &[9478, 21590, 27256],
        (4, 2) => &[7248, 26837, 29824],
        (4, 3) => &[19167, 24486, 28349],
        (4, 4) => &[31400, 31825, 32250],
        (5, 0) => &[24779, 26955, 28576, 30282],
        (5, 1) => &[8669, 20364, 24073, 28093],
        (5, 2) => &[4255, 27565, 29377, 31067],
        (5, 3) => &[19864, 23674, 26716, 29530],
        (5, 4) => &[31646, 31893, 32147, 32426],
        (6, 0) => &[23132, 25407, 26970, 28435, 30073],
        (6, 1) => &[7443, 17242, 20717, 24762, 27982],
        (6, 2) => &[6300, 24862, 26944, 28784, 30671],
        (6, 3) => &[18916, 22895, 25267, 27435, 29652],
        (6, 4) => &[31270, 31550, 31808, 32059, 32353],
        (7, 0) => &[23105, 25199, 26464, 27684, 28931, 30318],
        (7, 1) => &[6950, 15447, 18952, 22681, 25567, 28563],
        (7, 2) => &[7560, 23474, 25490, 27203, 28921, 30708],
        (7, 3) => &[18544, 22373, 24457, 26195, 28119, 30045],
        (7, 4) => &[31198, 31451, 31670, 31882, 32123, 32391],
        (8, 0) => &[21689, 23883, 25163, 26352, 27506, 28827, 30195],
        (8, 1) => &[6892, 15385, 17840, 21606, 24287, 26753, 29204],
        (8, 2) => &[5651, 23182, 25042, 26518, 27982, 29392, 30900],
        (8, 3) => &[19349, 22578, 24418, 25994, 27524, 29031, 30448],
        (8, 4) => &[31028, 31270, 31504, 31705, 31927, 32153, 32392],
        _ => unreachable!(),
    }
}

fn palette_y_color_cdfs() -> Vec<Vec<Vec<u16>>> {
    (2..=8)
        .map(|n| {
            (0..5)
                .map(|ctx| icdf(palette_y_color_raw(n, ctx)))
                .collect()
        })
        .collect()
}

fn palette_uv_size_cdfs() -> Vec<Vec<u16>> {
    // dav1d default pal_sz[1] (UV), 7 bsize contexts x 6-boundary CDFs.
    const RAW: [[u16; 6]; 7] = [
        [8713, 19979, 27128, 29609, 31331, 32272],
        [5839, 15573, 23581, 26947, 29848, 31700],
        [4426, 11260, 17999, 21483, 25863, 29430],
        [3228, 9464, 14993, 18089, 22523, 27420],
        [3768, 8886, 13091, 17852, 22495, 27207],
        [2464, 8451, 12861, 21632, 25525, 28555],
        [1269, 5435, 10433, 18963, 21700, 25865],
    ];
    RAW.iter().map(|r| icdf(r)).collect()
}

fn palette_uv_color_raw(size: usize, ctx: usize) -> &'static [u16] {
    // dav1d default color_map[1] (UV index map), [size-2][5 ctx].
    static S2: [[u16; 1]; 5] = [[29089], [16384], [8713], [29257], [31610]];
    static S3: [[u16; 2]; 5] = [
        [25257, 29145],
        [12287, 27293],
        [7033, 27960],
        [20145, 25405],
        [30608, 31639],
    ];
    static S4: [[u16; 3]; 5] = [
        [24210, 27175, 29903],
        [9888, 22386, 27214],
        [5901, 26053, 29293],
        [18318, 22152, 28333],
        [30459, 31136, 31926],
    ];
    static S5: [[u16; 4]; 5] = [
        [22980, 25479, 27781, 29986],
        [8413, 21408, 24859, 28874],
        [2257, 29449, 30594, 31598],
        [19189, 21202, 25915, 28620],
        [31844, 32044, 32281, 32518],
    ];
    static S6: [[u16; 5]; 5] = [
        [22217, 24567, 26637, 28683, 30548],
        [7307, 16406, 19636, 24632, 28424],
        [4441, 25064, 26879, 28942, 30919],
        [17210, 20528, 23319, 26750, 29582],
        [30674, 30953, 31396, 31735, 32207],
    ];
    static S7: [[u16; 6]; 5] = [
        [21239, 23168, 25044, 26962, 28705, 30506],
        [6545, 15012, 18004, 21817, 25503, 28701],
        [3448, 26295, 27437, 28704, 30126, 31442],
        [15889, 18323, 21704, 24698, 26976, 29690],
        [30988, 31204, 31479, 31734, 31983, 32325],
    ];
    static S8: [[u16; 7]; 5] = [
        [21442, 23288, 24758, 26246, 27649, 28980, 30563],
        [5863, 14933, 17552, 20668, 23683, 26411, 29273],
        [3415, 25810, 26877, 27990, 29223, 30394, 31618],
        [17965, 20084, 22232, 23974, 26274, 28402, 30390],
        [31190, 31329, 31516, 31679, 31825, 32026, 32322],
    ];
    match size {
        2 => &S2[ctx],
        3 => &S3[ctx],
        4 => &S4[ctx],
        5 => &S5[ctx],
        6 => &S6[ctx],
        7 => &S7[ctx],
        _ => &S8[ctx],
    }
}

fn palette_uv_color_cdfs() -> Vec<Vec<Vec<u16>>> {
    (2..=8usize)
        .map(|size| {
            (0..5)
                .map(|ctx| icdf(palette_uv_color_raw(size, ctx)))
                .collect()
        })
        .collect()
}

/// A chroma palette for one block: per-plane color lists of equal size (the
/// shared index map selects (u\[i\], v\[i\]) pairs). Pairs sorted by (u, v),
/// so the U list is non-decreasing as the U coding scheme requires.
#[derive(Clone)]
struct LossyUvPalette {
    u: Vec<i32>,
    v: Vec<i32>,
    map: Vec<u8>,
    width: usize,
    height: usize,
}

enum UvPaletteFit {
    Solid,
    Exact(LossyUvPalette),
    TooManyColors,
}

/// Count distinct (U, V) pairs up to the palette limit. Only overflow
/// needs the lossy clustering pass, which would reject a solid block.
fn exact_uv_palette(
    src_u: &[u16],
    src_v: &[u16],
    stride: usize,
    cx: usize,
    cy: usize,
    w: usize,
    h: usize,
) -> UvPaletteFit {
    // At most 8 distinct pairs by definition of the exact path, so the
    // candidate list is inline rather than a per-call allocation.
    let mut pairs = FixedList::<(i32, i32), 8>::new((0, 0));
    for (u_row, v_row) in src_u
        .chunks_exact(stride)
        .skip(cy)
        .take(h)
        .zip(src_v.chunks_exact(stride).skip(cy).take(h))
    {
        let u_slice = &u_row[cx..cx + w];
        let v_slice = &v_row[cx..cx + w];

        for (&u, &v) in u_slice.iter().zip(v_slice.iter()) {
            let p = (u as i32, v as i32);
            if !pairs.contains(&p) {
                if pairs.len() == 8 {
                    return UvPaletteFit::TooManyColors;
                }
                pairs.push(p);
            }
        }
    }
    if pairs.len() < 2 {
        return UvPaletteFit::Solid;
    }
    pairs.as_mut_slice().sort_unstable();
    let mut map = vec![0u8; w * h];

    for ((u_row, v_row), out_row) in src_u
        .chunks_exact(stride)
        .skip(cy)
        .take(h)
        .zip(src_v.chunks_exact(stride).skip(cy).take(h))
        .zip(map.chunks_exact_mut(w))
    {
        let u_slice = &u_row[cx..cx + w];
        let v_slice = &v_row[cx..cx + w];

        for ((&u, &v), out) in u_slice.iter().zip(v_slice.iter()).zip(out_row.iter_mut()) {
            let p = (u as i32, v as i32);
            *out = pairs.iter().position(|&q| q == p).unwrap_or(0) as u8;
        }
    }
    UvPaletteFit::Exact(LossyUvPalette {
        u: pairs.iter().map(|&(u, _)| u).collect(),
        v: pairs.iter().map(|&(_, v)| v).collect(),
        map,
        width: w,
        height: h,
    })
}

type UvCenters = FixedList<(i32, i32), 8>;

/// Weighted Lloyd clustering of lexicographically ordered chroma pairs.
fn uv_cluster_centers(hist: &[((i32, i32), u32)], total: usize, colors: usize) -> Option<UvCenters> {
    // Quantile targets are increasing, so one histogram walk finds all seeds.
    let mut init = UvCenters::new((0, 0));
    let mut i = 0;
    let mut acc = hist[0].1 as usize;
    for k in 0..colors {
        let target = (2 * k + 1) * total / (2 * colors);
        while acc <= target {
            i += 1;
            acc += hist[i].1 as usize;
        }
        if init.last() == Some(&hist[i].0) {
            return None;
        }
        init.push(hist[i].0);
    }
    for _ in 0..8 {
        let mut sums = [(0i64, 0i64, 0i64); 8];
        for &((u, v), count) in hist {
            // Two squared 12-bit differences fit i32. Strict comparison
            // keeps the first center for equidistant pairs.
            let mut best = 0;
            let mut distance = i32::MAX;
            for (k, &(uu, vv)) in init.iter().enumerate() {
                let (du, dv) = (u - uu, v - vv);
                let d = du * du + dv * dv;
                if d < distance {
                    (best, distance) = (k, d);
                }
            }
            let c = i64::from(count);
            sums[best].0 += i64::from(u) * c;
            sums[best].1 += i64::from(v) * c;
            sums[best].2 += c;
        }
        let mut changed = false;
        for (center, (su, sv, count)) in init.iter_mut().zip(sums) {
            if count != 0 {
                let next = (((su + count / 2) / count) as i32, ((sv + count / 2) / count) as i32);
                changed |= *center != next;
                *center = next;
            }
        }
        if !changed {
            break;
        }
        init.sort_unstable();
        init.dedup();
        if init.len() != colors {
            return None;
        }
    }
    Some(init)
}

/// Called after the exact palette trial. A constant block has no usable
/// palette, otherwise there are more than eight distinct pairs.
fn uv_center_sets(
    src_u: &[u16],
    src_v: &[u16],
    stride: usize,
    cx: usize,
    cy: usize,
    w: usize,
    h: usize,
) -> [Option<UvCenters>; 4] {
    LOSSY_UV_SCRATCH.with_borrow_mut(|scratch| {
        let LossyUvScratch { all, hist } = scratch;
        all.resize(w * h, (0, 0));
        for ((u_chunk, v_chunk), out_row) in src_u
            .chunks_exact(stride)
            .skip(cy)
            .take(h)
            .zip(src_v.chunks_exact(stride).skip(cy).take(h))
            .zip(all.chunks_exact_mut(w))
        {
            for ((&u, &v), out) in u_chunk[cx..cx + w]
                .iter()
                .zip(v_chunk[cx..cx + w].iter())
                .zip(out_row.iter_mut())
            {
                *out = (u as i32, v as i32);
            }
        }
        all.sort_unstable();
        hist.clear();
        for &p in all.iter() {
            match hist.last_mut() {
                Some((q, c)) if *q == p => *c += 1,
                _ => hist.push((p, 1)),
            }
        }
        debug_assert!(hist.len() > 8);
        let clustered8 = uv_cluster_centers(hist, w * h, 8);
        let clustered4 = uv_cluster_centers(hist, w * h, 4);

        // Both dominant-color candidates use the same frequency order.
        // The pair itself breaks ties, so partial selection is exact.
        let key = |&(pair, count): &((i32, i32), u32)| (core::cmp::Reverse(count), pair);
        hist.select_nth_unstable_by_key(7, key);
        hist[..8].sort_unstable_by_key(key);
        let top = |n| {
            let mut centers = UvCenters::new((0, 0));
            for &(pair, _) in &hist[..n] {
                centers.push(pair);
            }
            centers.sort_unstable();
            Some(centers)
        };
        [clustered8, clustered4, top(8), top(4)]
    })
}

/// UV index-map construction: `Some((palette_uv_color cost tables, lambda))`
/// runs [`viterbi_uv_palette_map`], None keeps the nearest-pair map. Built by
/// `uv_palette_map_opts`; quantiser-only lambda, so search and replay build
/// the same map.
type UvMapOpts<'a> = Option<(&'a PaletteMapCosts, f32)>;

impl LossyTile<'_> {
    /// Preserve the trial order for equal-cost palettes at every 4:4:4 size.
    fn uv_palette_candidates(&self, px: usize, py: usize, dim: usize) -> Vec<LossyUvPalette> {
        let (src_u, src_v, stride) = (&self.cfg.src[1], &self.cfg.src[2], self.cfg.w);
        let (w, h) = (dim, dim);
        match exact_uv_palette(src_u, src_v, stride, px, py, w, h) {
            UvPaletteFit::Solid => return Vec::new(),
            UvPaletteFit::Exact(exact) => return vec![exact],
            UvPaletteFit::TooManyColors => {}
        }
        let sets = uv_center_sets(src_u, src_v, stride, px, py, w, h);
        let opts = self.uv_palette_map_opts();
        sets.into_iter().flatten().map(|centers| {
            let mut map = vec![0u8; w * h];
            match &opts {
                Some((tables, lam)) => viterbi_uv_palette_map(
                    &mut map,
                    src_u,
                    src_v,
                    stride,
                    px,
                    py,
                    w,
                    h,
                    &centers,
                    &tables[centers.len() - 2],
                    *lam,
                ),
                None => (self.k.kmeans.uv_nearest_indices)(src_u, src_v, stride, px, py, w, h, &centers, &mut map),
            }
            LossyUvPalette {
                u: centers.iter().map(|&(u, _)| u).collect(),
                v: centers.iter().map(|&(_, v)| v).collect(),
                map,
                width: w,
                height: h,
            }
        }).collect()
    }
}

fn sum_sq(resid: &[i32]) -> i64 {
    resid.iter().map(|&r| i64::from(r) * i64::from(r)).sum()
}

fn palette_bsize_ctx(width: usize, height: usize) -> usize {
    (width.trailing_zeros() as usize + height.trailing_zeros() as usize - 6).min(6)
}

fn palette_cache(above: &[i32], left: &[i32], allow_above: bool) -> FixedList<i32, 16> {
    let mut cache = FixedList::new(0);
    if allow_above {
        for &color in above {
            cache.push(color);
        }
    }
    for &color in left {
        cache.push(color);
    }
    cache.as_mut_slice().sort_unstable();
    cache.dedup();
    cache
}

#[inline]
fn palette_interior_code(map: &[u8], stride: usize, i: usize) -> usize {
    // Each palette index fits in 3 bits. The rank of a valid symbol
    // depends only on these four indices, independent of palette size.
    static INTERIOR: [u8; 4096] = {
        let mut table = [0; 4096];
        let mut i = 0;
        while i < table.len() {
            let (ctx, symbol) = palette_color_ctx_nb(
                Some((i >> 3) & 7), Some((i >> 6) & 7), i >> 9, i & 7,
            );
            table[i] = ((ctx << 3) | symbol) as u8;
            i += 1;
        }
        table
    };
    let key = map[i] as usize
        | ((map[i - 1] as usize) << 3)
        | ((map[i - stride] as usize) << 6)
        | ((map[i - stride - 1] as usize) << 9);
    INTERIOR[key] as usize
}

fn palette_color_ctx(map: &[u8], stride: usize, y: usize, x: usize, size: usize) -> (usize, usize) {
    let i = y * stride + x;
    let current = map[i] as usize;
    if x == 0 && y == 0 {
        debug_assert!(false, "first map entry is coded uniformly");
        return (0, current);
    }
    if x == 0 || y == 0 {
        let v = if x > 0 { map[i - 1] } else { map[i - stride] };
        return palette_color_ctx_nb(Some(v as usize), None, 0, current);
    }
    let code = palette_interior_code(map, stride, i);
    debug_assert!(code & 7 < size);
    (code >> 3, code & 7)
}

#[cfg(test)]
fn palette_color_ctx_generic(
    map: &[u8],
    stride: usize,
    y: usize,
    x: usize,
    size: usize,
) -> (usize, usize) {
    let current = map[y * stride + x] as usize;
    let mut scores = [0u8; 8];
    if x > 0 {
        scores[map[y * stride + x - 1] as usize] += 2;
    }
    if y > 0 {
        scores[map[(y - 1) * stride + x] as usize] += 2;
    }
    if x > 0 && y > 0 {
        scores[map[(y - 1) * stride + x - 1] as usize] += 1;
    }
    let mut order = [0u8; 8];
    let mut n = 0usize;
    for (c, &score) in scores[..size].iter().enumerate() {
        if score == 0 {
            continue;
        }
        let mut i = n;
        while i > 0 && scores[order[i - 1] as usize] < score {
            order[i] = order[i - 1];
            i -= 1;
        }
        order[i] = c as u8;
        n += 1;
    }
    let ctx = if x == 0 || y == 0 {
        0
    } else {
        static MULT: [usize; 3] = [1, 2, 2];
        let mut hash = 0usize;
        for i in 0..n.min(3) {
            hash += scores[order[i] as usize] as usize * MULT[i];
        }
        9 - hash
    };
    for c in 0..size {
        if !order[..n].contains(&(c as u8)) {
            order[n] = c as u8;
            n += 1;
        }
    }
    let symbol = order[..n]
        .iter()
        .position(|&c| c as usize == current)
        .unwrap();
    (ctx, symbol)
}

struct PaletteHistogramScratch {
    seen: Box<[u64; 64]>,
    counts: Box<[u32; 4096]>,
}

impl PaletteHistogramScratch {
    fn new() -> Self {
        Self {
            seen: Box::new([0; 64]),
            counts: Box::new([0; 4096]),
        }
    }

    /// Visit only occupied words, emitting sorted values and clearing
    /// both levels of the histogram in the same pass.
    fn drain(&mut self, mut words: u64, mut visit: impl FnMut(i32, u32)) {
        while words != 0 {
            let word = words.trailing_zeros() as usize;
            words &= words - 1;
            let mut bits = std::mem::take(&mut self.seen[word]);
            while bits != 0 {
                let v = (word << 6) | bits.trailing_zeros() as usize;
                bits &= bits - 1;
                visit(v as i32, std::mem::take(&mut self.counts[v]));
            }
        }
    }
}

thread_local! {
    /// `block_color_histogram` is a free helper used by decision and replay
    /// paths, so it has no natural `LossyTile` owner. One lazily allocated
    /// table per worker thread avoids both a large repeated stack frame and
    /// global synchronization.
    static PALETTE_HISTOGRAM_SCRATCH: std::cell::RefCell<PaletteHistogramScratch> =
        std::cell::RefCell::new(PaletteHistogramScratch::new());
}

/// Reuse the pair list and histogram for all four candidates of a block.
#[derive(Default)]
struct LossyUvScratch {
    all: Vec<(i32, i32)>,
    hist: Vec<((i32, i32), u32)>,
}

thread_local! {
    static LOSSY_UV_SCRATCH: std::cell::RefCell<LossyUvScratch> =
        std::cell::RefCell::new(LossyUvScratch::default());
}

/// Distinct-value histogram of a `w`x`h` luma block as sorted (value, count)
/// pairs, or None when the block is flat (<2) or too color-rich (>64 — the
/// libaom palette admission gate). O(N) bitset scan + count table; this is the
/// fast gate that keeps photographic blocks nearly free.
fn block_color_histogram(
    src: &[u16],
    stride: usize,
    px: usize,
    py: usize,
    w: usize,
    h: usize,
) -> Option<FixedList<(i32, u32), 64>> {
    palette_histogram_up_to::<64>(src, stride, px, py, w, h)
}

/// An exact-only leaf can reject the ninth distinct value immediately.
fn palette_histogram_up_to<const LIMIT: usize>(
    src: &[u16],
    stride: usize,
    px: usize,
    py: usize,
    w: usize,
    h: usize,
) -> Option<FixedList<(i32, u32), 64>> {
    const { assert!(LIMIT <= 64) };
    PALETTE_HISTOGRAM_SCRATCH.with_borrow_mut(|scratch| {
        debug_assert!(scratch.seen.iter().all(|&word| word == 0));
        let mut words = 0u64;
        let mut distinct = 0usize;
        let mut y = 0;
        while y < h {
            // Equal source rows contribute the same multiplicity to every bin.
            let row = &src[(py + y) * stride + px..][..w];
            let first = y;
            y += 1;
            while y < h && row == &src[(py + y) * stride + px..][..w] {
                y += 1;
            }
            let copies = (y - first) as u32;
            for &s in row {
                let v = s as usize;
                if scratch.counts[v] == 0 {
                    if distinct == LIMIT {
                        scratch.drain(words, |_, _| {});
                        return None;
                    }
                    let word = v >> 6;
                    words |= 1u64 << word;
                    scratch.seen[word] |= 1u64 << (v & 63);
                    distinct += 1;
                }
                scratch.counts[v] += copies;
            }
        }
        let mut hist = FixedList::new((0, 0));
        scratch.drain(words, |v, count| hist.push((v, count)));
        (distinct >= 2).then_some(hist)
    })
}

/// Deterministic weighted k-means over a color histogram: identical result to
/// per-sample k-means (duplicate samples assign identically) at O(distinct)
/// instead of O(N) per iteration. Exact shortcut: `colors == hist.len()`
/// returns the distinct values themselves (the palette reproduces the source
/// exactly). Returns sorted distinct centers, or None on center collapse.
/// aom/SVT "dominant colors" family: the `colors` most frequent sample values
/// used DIRECTLY as the palette, no Lloyd refinement. On peaked histograms
/// (screen/synthetic content) most pixels then match their palette entry
/// exactly and the residual carries only the outliers — centroids averaged by
/// Lloyd land between the peaks and everything rings. Tie-break (count desc,
/// value asc) and the ascending final sort keep it a pure function of the
/// histogram, as wavefront replay requires.
#[cfg(test)]
fn top_palette_centers(hist: &[(i32, u32)], colors: usize) -> Option<FixedList<i32, 8>> {
    debug_assert!((2..=8).contains(&colors));
    // == case: identical to the exact path of `palette_centers`; skip the dup.
    if colors >= hist.len() {
        return None;
    }
    let mut idx = FixedList::<usize, 64>::new(0);
    for i in 0..hist.len() {
        idx.push(i);
    }
    idx.as_mut_slice()
        .sort_unstable_by_key(|&i| (core::cmp::Reverse(hist[i].1), hist[i].0));
    let mut centers = FixedList::new(0);
    for &i in &idx[..colors] {
        centers.push(hist[i].0);
    }
    centers.as_mut_slice().sort_unstable();
    Some(centers)
}

type PaletteCenterSets = [FixedList<i32, 8>; 7];

fn palette_centers(hist: &[(i32, u32)], colors: usize) -> Option<FixedList<i32, 8>> {
    debug_assert!((2..=8).contains(&colors));
    if colors > hist.len() {
        return None;
    }
    if colors == hist.len() {
        let mut centers = FixedList::new(0);
        for &(value, _) in hist {
            centers.push(value);
        }
        return Some(centers);
    }
    if crate::tuning::get().palette_dp_centers {
        return Some(dp_palette_center_sets(hist, colors)[colors - 2]);
    }
    let total: u32 = hist.iter().map(|&(_, c)| c).sum();
    // Weighted-quantile init == the old sorted-with-duplicates indexing.
    let mut centers = FixedList::new(0);
    for i in 0..colors {
        let target = ((2 * i + 1) * total as usize / (2 * colors)) as u32;
        let mut acc = 0u32;
        let mut center = hist.last().unwrap().0;
        for &(v, c) in hist {
            acc += c;
            if acc > target {
                center = v;
                break;
            }
        }
        centers.push(center);
    }
    centers.dedup();
    if centers.len() != colors {
        return None;
    }
    for _ in 0..8 {
        let previous = centers;
        let mut sums = [0i64; 8];
        let mut cnts = [0i64; 8];
        {
            let mut nearest = nearest_scan(centers.as_slice());
            for &(v, c) in hist {
                let best = nearest(v);
                sums[best] += i64::from(v) * i64::from(c);
                cnts[best] += i64::from(c);
            }
        }
        for i in 0..colors {
            if cnts[i] != 0 {
                centers[i] = ((sums[i] + cnts[i] / 2) / cnts[i]) as i32;
            }
        }
        centers.as_mut_slice().sort_unstable();
        centers.dedup();
        if centers.len() != colors {
            return None;
        }
        // Lloyd has reached a fixed point. Further iterations are guaranteed
        // to repeat the same assignments and centers, so stopping here is
        // result-identical and avoids the common 8x redundant tail.
        if centers == previous {
            break;
        }
    }
    Some(centers)
}

/// Globally SSE-optimal integer centers for every palette size 2..=`kmax`
/// (`Tuning::palette_dp_centers`, the exact replacement for the Lloyd path of
/// [`palette_centers`]). In 1-D an optimal clustering is a split of the sorted
/// histogram into contiguous intervals, each represented by its rounded
/// weighted mean, so `F(k, j) = min_i F(k-1, i) + C(i, j)` over interval costs
/// `C` from prefix sums is exact. Monotone split bounds reduce the work to
/// O(H² + kmax * H) with H <= 64. Index `k - 2` holds the size-`k` set
/// (empty when `k > H`). Ties keep the earliest start of the last interval
/// at every step, as wavefront replay requires.
fn dp_palette_center_sets(hist: &[(i32, u32)], kmax: usize) -> PaletteCenterSets {
    debug_assert!((2..=8).contains(&kmax) && hist.len() <= 64);
    let mut sets = [FixedList::new(0); 7];
    let h = hist.len();
    let mut pw = [0i64; 65];
    let mut p1 = [0i64; 65];
    let mut p2 = [0i64; 65];
    for (i, &(v, c)) in hist.iter().enumerate() {
        let (v, c) = (i64::from(v), i64::from(c));
        pw[i + 1] = pw[i] + c;
        p1[i + 1] = p1[i] + c * v;
        p2[i + 1] = p2[i] + c * v * v;
    }
    let center = |i: usize, j: usize| {
        let w = pw[j] - pw[i];
        (p1[j] - p1[i] + w / 2) / w
    };
    let interval_cost = |i: usize, j: usize| {
        let (w, s1, s2) = (pw[j] - pw[i], p1[j] - p1[i], p2[j] - p2[i]);
        let c = center(i, j);
        s2 - 2 * c * s1 + c * c * w
    };
    // For a <= b < c <= d, C(a,c) + C(b,d) <= C(a,d) + C(b,c) (Monge).
    // Use the smaller of the two right-hand centers on [a,c) and the larger
    // on [b,d). The overlap costs the same and neither outer tail pays more,
    // since the rounded center of [b,c) lies within its sample range.
    //
    // Thus the earliest optimal last split never moves left as j increases
    // (exchange the last intervals' endpoints). It also never moves left when
    // adding an interval. Align the two partitions from the end. If the longer
    // partition's last split were earlier, the boundaries would cross. Swap
    // suffixes at that crossing. Monge preserves optimality and gives the
    // shorter partition an earlier last split, a contradiction.
    let mut cost = [0i64; 65];
    let mut f = [[0i64; 65]; 8]; // f[k][j] covers the first j values in k + 1 intervals
    let mut arg = [[0u8; 65]; 8];
    for j in 2..=h {
        f[0][j] = interval_cost(0, j);
        // Cache only the column C(i,j) needed by this prefix.
        let first = (arg[1][j - 1] as usize).max(1);
        let mut hi = j - 1;
        for (i, slot) in cost.iter_mut().enumerate().take(hi).skip(first) {
            *slot = interval_cost(i, j);
        }
        cost[hi] = 0; // singleton
        for k in (1..kmax.min(j)).rev() {
            let lo = (arg[k][j - 1] as usize).max(k);
            let mut best = i64::MAX;
            let mut bi = lo;
            for i in lo..=hi {
                let c = f[k - 1][i] + cost[i];
                if c < best {
                    best = c;
                    bi = i;
                }
            }
            f[k][j] = best;
            arg[k][j] = bi as u8;
            hi = bi;
        }
    }
    for n in 2..=kmax.min(h) {
        let mut bounds = [0usize; 9];
        bounds[n] = h;
        for k in (1..n).rev() {
            bounds[k] = arg[k][bounds[k + 1]] as usize;
        }
        let set = &mut sets[n - 2];
        for k in 0..n {
            set.push(center(bounds[k], bounds[k + 1]) as i32);
        }
        debug_assert!(set.windows(2).all(|p| p[0] < p[1]));
    }
    sets
}

#[cfg(test)]
/// Palette candidate for a `w`x`h` luma block with `colors` entries: centers
/// via [`palette_centers`], plus the per-sample index map. Deterministic (the
/// wavefront replay re-derives it from (position, colors) alone).
#[allow(clippy::too_many_arguments)]
fn lossy_luma_palette(
    kmeans: &KmeansDispatch,
    src: &[u16],
    stride: usize,
    px: usize,
    py: usize,
    w: usize,
    h: usize,
    sel: usize,
    opts: &PalMapOpts<'_>,
) -> Option<LossyLumaPalette> {
    let hist = block_color_histogram(src, stride, px, py, w, h)?;
    let top = sel > 8;
    let colors = if top { sel - 8 } else { sel };
    lossy_luma_palette_from(kmeans, &hist, src, stride, px, py, w, h, colors, top, opts)
}

/// Test-only oracle for [`nearest_scan`]: independent per-value lookup with
/// the same tie rule (lower center wins).
#[cfg(test)]
fn nearest_center_idx(centers: &[i32], v: i32) -> usize {
    let idx = centers.partition_point(|&c| c < v);
    if idx == 0 {
        return 0;
    }
    if idx == centers.len() {
        return idx - 1;
    }
    if v - centers[idx - 1] <= centers[idx] - v {
        idx - 1
    } else {
        idx
    }
}

/// Nearest-center indices for an ASCENDING value sequence against ASCENDING
/// strictly-increasing centers, by monotone merge-scan: the nearest index is
/// non-decreasing in `v`, and it advances only when the next center is
/// STRICTLY closer — nearest value with ties to the LOWER center (the exact
/// semantics of the old per-value `partition_point` lookup it replaced), at
/// O(values + centers) instead of O(values * log(centers)).
#[inline]
fn nearest_scan<'c>(centers: &'c [i32]) -> impl FnMut(i32) -> usize + 'c {
    let mut j = 0usize;
    move |v: i32| {
        while j + 1 < centers.len() && centers[j + 1] - v < v - centers[j] {
            j += 1;
        }
        j
    }
}

#[allow(clippy::too_many_arguments)]
#[cfg(test)]
fn lossy_luma_palette_from(
    kmeans: &crate::kmeans::KmeansDispatch,
    hist: &[(i32, u32)],
    src: &[u16],
    stride: usize,
    px: usize,
    py: usize,
    w: usize,
    h: usize,
    colors: usize,
    top: bool,
    opts: &PalMapOpts<'_>,
) -> Option<LossyLumaPalette> {
    let centers = if top {
        top_palette_centers(hist, colors)?
    } else {
        palette_centers(hist, colors)?
    };
    Some(lossy_luma_palette_from_centers(
        kmeans,
        src,
        stride,
        px,
        py,
        w,
        h,
        centers.as_slice().to_vec(),
        colors + if top { 8 } else { 0 },
        opts,
    ))
}

type PaletteMapCosts = [[[f32; 8]; 5]; 7];

fn palette_map_costs(cdfs: &[Vec<Vec<u16>>]) -> Box<PaletteMapCosts> {
    let mut m = Box::new([[[0f32; 8]; 5]; 7]);
    for ns in 2..=8usize {
        for ctx in 0..5 {
            for (sym, cost) in m[ns - 2][ctx].iter_mut().enumerate().take(ns) {
                *cost = cdf_cost(&cdfs[ns - 2][ctx], sym);
            }
        }
    }
    m
}

/// Preserve the f32 addition order. UV starts with its header already
/// accumulated, while luma prices the map independently.
fn palette_map_bits(
    mut bits: f32,
    map: &[u8],
    w: usize,
    h: usize,
    ns: usize,
    tables: &PaletteMapCosts,
) -> f32 {
    let costs = tables[ns - 2].as_flattened();
    bits += dirty_log2f(ns as f32);
    let map = &map[..w * h];
    // Walk down-left in coding order. Only the first and last
    // entries of a diagonal can be on a one-neighbor boundary.
    for d in 1..w + h - 1 {
        if d < w {
            let (_, symbol) = palette_color_ctx(map, w, 0, d, ns);
            bits += costs[symbol];
        }
        // For an interior sample x + y = d, x > 0 and 0 < y < h,
        // so x runs from min(d - 1, w - 1) down to max(1, d - h + 1).
        let first = (d - 1).min(w - 1);
        let end = d.saturating_sub(h);
        let mut i = (d - first) * w + first;
        for _ in end..first {
            bits += costs[palette_interior_code(map, w, i)];
            i += w - 1;
        }
        if d < h {
            let (_, symbol) = palette_color_ctx(map, w, d, 0, ns);
            bits += costs[symbol];
        }
    }
    bits
}

// Source pixels and the map cost tables are immutable for the tile. The
// final snapped colors (including their order) and lambda can still change.
#[derive(Hash, PartialEq, Eq)]
struct PaletteMapKey {
    rect: (usize, usize, usize, usize),
    colors: [i32; 8],
    lambda: u32,
}

type PaletteMapCache = std::cell::RefCell<HashMap<PaletteMapKey, Vec<u8>>>;

/// How a lossy luma index map is built after the centers are fixed: the
/// `palette_smooth` tolerance and, when the row Viterbi is on, its cost
/// tables (`palette_y_color` decision costs, all sizes) and lambda. Built by
/// `palette_map_opts`; every builder is a deterministic function of
/// (src, centers, opts), which the wavefront replay relies on.
#[derive(Clone, Copy)]
struct PalMapOpts<'a> {
    smooth_t: i32,
    viterbi: Option<(&'a PaletteMapCosts, f32, &'a PaletteMapCache)>,
}

impl PalMapOpts<'_> {
    #[cfg(test)]
    fn plain(smooth_t: i32) -> Self {
        Self { smooth_t, viterbi: None }
    }
}

/// [`palette_color_ctx`] from neighbour VALUES instead of a map: `l` / `u`
/// are the left / above indices where they exist, `ul` the above-left one
/// (read only when both exist). Lets the Viterbi price a candidate index
/// under a hypothetical left neighbour. Bit-identical to the map version
/// (`palette_color_ctx_nb_matches_map`).
#[inline]
const fn palette_color_ctx_nb(l: Option<usize>, u: Option<usize>, ul: usize, current: usize) -> (usize, usize) {
    let (n, ctx, r0, r1, r2) = match (l, u) {
        (Some(l), Some(u)) => {
            if l == u {
                if l == ul {
                    (1, 4, l, 0, 0)
                } else {
                    (2, 3, l, ul, 0)
                }
            } else if l == ul {
                (2, 2, l, u, 0)
            } else if u == ul {
                (2, 2, u, l, 0)
            } else if l < u {
                (3, 1, l, u, ul)
            } else {
                (3, 1, u, l, ul)
            }
        }
        (Some(v), None) | (None, Some(v)) => (1, 0, v, 0, 0),
        (None, None) => return (0, current),
    };
    let symbol = if current == r0 {
        0
    } else if n >= 2 && current == r1 {
        1
    } else if n >= 3 && current == r2 {
        2
    } else {
        let mut scored_below = (r0 < current) as usize;
        if n >= 2 {
            scored_below += (r1 < current) as usize;
        }
        if n >= 3 {
            scored_below += (r2 < current) as usize;
        }
        n + current - scored_below
    };
    (ctx, symbol)
}

/// Row-wise Viterbi over the index map (`Tuning::palette_viterbi_*`). With
/// the rows above final, a row is an exact chain whose state is the left
/// pixel's index: a pixel's cost is its squared center error plus `lam` times
/// the real `palette_y_color` bits of its symbol under the (left, above,
/// above-left) context (the map is coded in wavefront order, but no context
/// looks right or down, so row-major decision matches the dependence). The
/// first map entry is a literal and prices as a constant. Ties keep the
/// lower index. O(w * n^2) per row, n <= 8.
#[allow(clippy::too_many_arguments)]
fn viterbi_palette_map(
    map: &mut [u8],
    src: &[u16],
    stride: usize,
    px: usize,
    py: usize,
    w: usize,
    h: usize,
    centers: &[i32],
    costs: &[[f32; 8]; 5],
    lam: f32,
) {
    let same_row = |y: usize| {
        let i = (py + y) * stride + px;
        src[i..i + w] == src[i - stride..i - stride + w]
    };
    viterbi_map_core(map, w, h, centers.len(), costs, lam, same_row, |x, y, dist| {
        let v = src[(py + y) * stride + px + x] as i32;
        for (d, &c) in dist.iter_mut().zip(centers) {
            let e = (v - c) as f32;
            *d = e * e;
        }
    });
}

/// [`viterbi_palette_map`] for the shared (U, V) index map of a UV palette
/// (`Tuning::palette_viterbi_uv`): per-pixel cost (dU^2 + dV^2) + `lam` x the
/// `palette_uv_color` bits, which use the same neighbour context as luma.
#[allow(clippy::too_many_arguments)]
fn viterbi_uv_palette_map(
    map: &mut [u8],
    src_u: &[u16],
    src_v: &[u16],
    stride: usize,
    cx: usize,
    cy: usize,
    w: usize,
    h: usize,
    centers: &[(i32, i32)],
    costs: &[[f32; 8]; 5],
    lam: f32,
) {
    let same_row = |y: usize| {
        let i = (cy + y) * stride + cx;
        src_u[i..i + w] == src_u[i - stride..i - stride + w]
            && src_v[i..i + w] == src_v[i - stride..i - stride + w]
    };
    viterbi_map_core(map, w, h, centers.len(), costs, lam, same_row, |x, y, dist| {
        let o = (cy + y) * stride + cx + x;
        let (u, v) = (src_u[o] as i32, src_v[o] as i32);
        for (d, &(cu, cv)) in dist.iter_mut().zip(centers) {
            let (eu, ev) = ((u - cu) as f32, (v - cv) as f32);
            *d = eu * eu + ev * ev;
        }
    });
}

/// The row Viterbi shared by the luma and UV maps; `dist(x, y, out)` fills
/// the squared error of every palette entry at map position (x, y).
#[allow(clippy::too_many_arguments)]
fn viterbi_map_core(
    map: &mut [u8],
    w: usize,
    h: usize,
    n: usize,
    costs: &[[f32; 8]; 5],
    lam: f32,
    same_row: impl Fn(usize) -> bool,
    dist_at: impl FnMut(usize, usize, &mut [f32; 8]),
) {
    debug_assert!((2..=8).contains(&n));
    // Neighbor indices alone determine the context and symbol. Each row
    // stores offsets into the block's weighted costs for one left index.
    // The final group is shared by the first row and the first column.
    static SYMBOLS: [[[u8; 8]; 8]; 65] = {
        let mut rows = [[[0; 8]; 8]; 65];
        let mut group = 0;
        while group <= 64 {
            let mut j = 0;
            while j < 8 {
                let mut i = 0;
                while i < 8 {
                    let u = if group == 64 { None } else { Some(group / 8) };
                    let (ctx, sym) = palette_color_ctx_nb(Some(j), u, group % 8, i);
                    rows[group][j][i] = (ctx * 8 + sym) as u8;
                    i += 1;
                }
                j += 1;
            }
            group += 1;
        }
        rows
    };
    // Repeated maps often use the same CDF snapshot and multiplier.
    // Key each palette size by its weighted prices, including when
    // switching between luma and chroma on the same thread.
    #[derive(Default)]
    struct Transitions {
        prices: [[f32; 8]; 5],
        rows: Vec<[[f32; 8]; 8]>,
        back: Vec<[u8; 8]>,
    }
    thread_local! {
        static CACHE: std::cell::RefCell<[Transitions; 7]> = std::cell::RefCell::default();
    }
    let weighted = costs.map(|row| row.map(|v| lam * v));
    CACHE.with_borrow_mut(|cache| {
        let Transitions { prices, rows, back } = &mut cache[n - 2];
        if rows.is_empty() || *prices != weighted {
            *prices = weighted;
            let costs = prices.as_flattened();
            // Keep only reachable pairs and one shared edge group.
            rows.resize(n * n + 1, [[0.0; 8]; 8]);
            for u in 0..n {
                for ul in 0..n {
                    for j in 0..n {
                        rows[u * n + ul][j] = SYMBOLS[u * 8 + ul][j].map(|s| costs[s as usize]);
                    }
                }
                rows[n * n][u] = SYMBOLS[64][u].map(|s| costs[s as usize]);
            }
        }
        // The tiny state count is fixed per map. Specialize the row walk
        // so the compiler can unroll predecessor sums and vectorize the
        // exact strict-tie comparisons, keeping the table cache shared.
        fn walk<const N: usize>(
            map: &mut [u8],
            w: usize,
            h: usize,
            trans: &[[[f32; 8]; 8]],
            back: &mut Vec<[u8; 8]>,
            same_row: impl Fn(usize) -> bool,
            mut dist_at: impl FnMut(usize, usize, &mut [f32; 8]),
        ) {
            let n = N;
            let mut prev = [0f32; 8];
            let mut cur = [0f32; 8];
            let mut dist = [0f32; 8];
            // The map pass overwrites every backpointer it reads for each row.
            back.resize(w, [0; 8]);
            for y in 0..h {
                // From the third row onward two identical source rows with
                // identical upper neighbors have the same costs, decisions
                // and tie breaks. Row zero has no upper neighbors.
                let start = y * w;
                if y >= 2 && same_row(y)
                    && map[start - w..start] == map[start - 2 * w..start - w]
                {
                    map.copy_within(start - w..start, start);
                    continue;
                }
                for x in 0..w {
                    dist_at(x, y, &mut dist);
                    if x == 0 {
                        if y > 0 {
                            let u = map[(y - 1) * w] as usize;
                            for i in 0..n {
                                cur[i] = dist[i] + trans[n * n][u][i];
                            }
                        } else {
                            cur[..n].copy_from_slice(&dist[..n]);
                        }
                    } else {
                        let group = if y > 0 {
                            let u = map[(y - 1) * w + x] as usize;
                            let ul = map[(y - 1) * w + x - 1] as usize;
                            u * n + ul
                        } else {
                            n * n
                        };
                        // Seed from predecessor zero, then visit the rest
                        // in order. Strict comparisons preserve lower-index ties.
                        let mut best = trans[group][0].map(|v| prev[0] + v);
                        let mut arg = [0u32; 8];
                        for j in 1..n {
                            let row = &trans[group][j];
                            for i in 0..n {
                                let c = prev[j] + row[i];
                                let take = c < best[i];
                                best[i] = if take { c } else { best[i] };
                                arg[i] = if take { j as u32 } else { arg[i] };
                            }
                        }
                        for i in 0..n {
                            cur[i] = best[i] + dist[i];
                        }
                        back[x] = arg.map(|a| a as u8);
                    }
                    prev = cur;
                }
                let mut bi = 0usize;
                let mut bc = f32::INFINITY;
                for (i, &c) in prev.iter().enumerate().take(n) {
                    if c < bc {
                        bc = c;
                        bi = i;
                    }
                }
                for x in (0..w).rev() {
                    map[y * w + x] = bi as u8;
                    if x > 0 {
                        bi = back[x][bi] as usize;
                    }
                }
            }
        }
        match n {
            2 => walk::<2>(map, w, h, rows, back, same_row, dist_at),
            3 => walk::<3>(map, w, h, rows, back, same_row, dist_at),
            4 => walk::<4>(map, w, h, rows, back, same_row, dist_at),
            5 => walk::<5>(map, w, h, rows, back, same_row, dist_at),
            6 => walk::<6>(map, w, h, rows, back, same_row, dist_at),
            7 => walk::<7>(map, w, h, rows, back, same_row, dist_at),
            8 => walk::<8>(map, w, h, rows, back, same_row, dist_at),
            _ => unreachable!(),
        }
    });
}

/// Raster-order index-map smoothing (see `Tuning::palette_smooth`): switch a
/// pixel to its left or above neighbor's index when that center is no
/// further than `nearest + t` from the source value (the closer of the two
/// qualifying neighbors wins, left on ties). Left/above are already final in
/// raster order, so the pass is a deterministic function of (src, centers, t)
/// and replay re-derives it exactly.
#[allow(clippy::too_many_arguments)]
fn smooth_palette_map(
    map: &mut [u8],
    src: &[u16],
    stride: usize,
    px: usize,
    py: usize,
    w: usize,
    h: usize,
    centers: &[i32],
    t: i32,
    guard: bool,
) {
    for y in 0..h {
        let row = &src[(py + y) * stride + px..(py + y) * stride + px + w];
        for x in 0..w {
            let v = row[x] as i32;
            let i0 = map[y * w + x] as usize;
            let d0 = (v - centers[i0]).abs();
            if guard && d0 == 0 {
                continue;
            }
            let bar = d0 + t;
            let mut best = i0;
            let mut best_d = bar;
            if x > 0 {
                let l = map[y * w + x - 1] as usize;
                let d = (v - centers[l]).abs();
                if l != i0 && d <= best_d {
                    best = l;
                    best_d = d;
                }
            }
            if y > 0 {
                let u = map[(y - 1) * w + x] as usize;
                let d = (v - centers[u]).abs();
                if u != i0 && u != best && d < best_d {
                    best = u;
                }
            }
            map[y * w + x] = best as u8;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn lossy_luma_palette_from_centers(
    kmeans: &crate::kmeans::KmeansDispatch,
    src: &[u16],
    stride: usize,
    px: usize,
    py: usize,
    w: usize,
    h: usize,
    centers: Vec<i32>,
    sel: usize,
    opts: &PalMapOpts<'_>,
) -> LossyLumaPalette {
    let n = w * h;
    let map = match opts.viterbi {
        Some((tables, lam, cache)) if centers.len() > 1 => {
            let mut colors = [-1; 8];
            colors[..centers.len()].copy_from_slice(&centers);
            let key = PaletteMapKey {
                rect: (px, py, w, h),
                colors,
                lambda: lam.to_bits(),
            };
            cache
                .borrow_mut()
                .entry(key)
                .or_insert_with(|| {
                    let mut map = vec![0u8; n];
                    viterbi_palette_map(
                        &mut map,
                        src,
                        stride,
                        px,
                        py,
                        w,
                        h,
                        &centers,
                        &tables[centers.len() - 2],
                        lam,
                    );
                    map
                })
                .clone()
        }
        _ => {
            let mut map = vec![0u8; n];
            (kmeans.luma_nearest_indices)(src, stride, px, py, w, h, &centers, &mut map);
            if opts.smooth_t > 0 && centers.len() > 1 {
                let guard = crate::tuning::get().palette_smooth_guard;
                smooth_palette_map(&mut map, src, stride, px, py, w, h, &centers, opts.smooth_t, guard);
            }
            map
        }
    };
    LossyLumaPalette {
        colors: centers,
        map,
        width: w,
        height: h,
        sel: sel as u8,
    }
}

/// Wrapped-delta plan for the V palette colors (dav1d `read_pal_uv`, delta
/// mode): `(bits, deltas)` with `bits` in `[bd-4, bd-1]`, each signed delta
/// satisfying `|d| < 2^bits` and `(prev + d) & max == next`. The shorter of
/// the direct and the wrapped step is taken per color. `None` when some step
/// needs more than `bd-1` bits (literal mode is then the only legal coding).
fn uv_v_delta_plan(v: &[i32], bd: u32) -> Option<(u32, FixedList<i32, 8>)> {
    let max = (1i32 << bd) - 1;
    let mut deltas = FixedList::<i32, 8>::new(0);
    let mut need = 0u32;
    let mut prev = v[0];
    for &c in &v[1..] {
        let direct = c - prev;
        let wrapped = if direct > 0 { direct - (max + 1) } else { direct + (max + 1) };
        let d = if direct.abs() <= wrapped.abs() { direct } else { wrapped };
        need = need.max(32 - d.unsigned_abs().leading_zeros());
        deltas.push(d);
        prev = c;
    }
    let bits = need.max(bd - 4);
    (bits < bd).then_some((bits, deltas))
}

/// Cheapest legal V-plane coding: `(bits, Some(plan))` for delta mode or
/// `(bits, None)` for literal mode (ties keep literal). Shared by the rate
/// model and the emitter so both see the same syntax.
fn uv_v_plane_plan(v: &[i32], bd: u32) -> (f32, Option<(u32, FixedList<i32, 8>)>) {
    let literal = 1.0 + (v.len() as u32 * bd) as f32;
    match uv_v_delta_plan(v, bd) {
        Some((bits, deltas)) => {
            let delta = 1.0
                + 2.0
                + bd as f32
                + deltas
                    .iter()
                    .map(|&d| bits as f32 + f32::from(u8::from(d != 0)))
                    .sum::<f32>();
            if delta < literal {
                (delta, Some((bits, deltas)))
            } else {
                (literal, None)
            }
        }
        None => (literal, None),
    }
}

/// Bits of the U-plane "new colors" transaction over the remaining multiset
/// `out` (first color literal, then the non-decreasing delta coding with the
/// `ulog2` range shrink), exactly as `emit_palette_mode_info` writes it.
fn uv_u_new_colors_bits(out: &[u32], bd: u32) -> f32 {
    let Some(&_first) = out.first() else {
        return 0.0;
    };
    let mut bits = bd as f32;
    if out.len() > 1 {
        let max = (1u32 << bd) - 1;
        let max_delta = out.array_windows::<2>().map(|w| w[1] - w[0]).max().unwrap();
        let min_bits = bd - 3;
        let mut nb = if max_delta == 0 {
            0
        } else {
            32 - max_delta.leading_zeros()
        };
        nb = nb.max(min_bits).min(bd);
        bits += 2.0;
        let mut prev = out[0];
        for w in out.array_windows::<2>() {
            let delta = w[1] - w[0];
            bits += nb as f32;
            prev = (prev + delta).min(max);
            if prev >= max {
                break;
            }
            let ulog2 = 31 - (max - prev).leading_zeros();
            nb = nb.min(1 + ulog2);
        }
    }
    bits
}

impl<'a> LossyTile<'a> {
    fn palette_estimate_context(
        &self,
        px: usize,
        py: usize,
        mlam: f32,
    ) -> PaletteEstimateContext {
        let (bx4, by4) = (px / 4, py / 4);
        let mut colors = [0u16; 18];
        for (i, palette) in [&self.ctx.a_palette[bx4], &self.ctx.l_palette[by4]]
            .iter()
            .enumerate()
        {
            for (dst, &color) in colors[i * 8..][..8].iter_mut().zip(palette.iter()) {
                *dst = color as u16;
            }
            colors[16 + i] = palette.len() as u16;
        }
        PaletteEstimateContext {
            colors,
            modes: [self.ctx.a_mode[bx4], self.ctx.l_mode[by4]],
            mlam: mlam.to_bits(),
        }
    }

    /// Palette finalists that get full syntax/transform RD. Screen frames
    /// (text) afford Slow twice the photo budget: their blocks pass the
    /// histogram gate densely and the extra finalists measured -0.4..-1.4%.
    fn palette_refine_budget(&self) -> usize {
        let b = self.cfg.speed.palette_refine_budget();
        match self.cfg.speed {
            Speed::Slow | Speed::ExtraSlow if self.cfg.screen_frame => 4,
            _ => b,
        }
    }

    /// Fast has one candidate: the sorted source colors, with the ordinary
    /// selector and an unmodified index map. Skip ranking and prediction.
    fn fast_exact_palette16(&self, px: usize, py: usize) -> Option<LossyLumaPalette> {
        debug_assert_eq!(self.cfg.speed, Speed::Fast);
        let src = &self.cfg.src[0];
        let first = src[py * self.cfg.w + px];
        if (py..py + 16).all(|y| src[y * self.cfg.w + px..][..16] == [first; 16]) {
            return None;
        }
        let hist = palette_histogram_up_to::<8>(src, self.cfg.w, px, py, 16, 16)?;
        Some(lossy_luma_palette_from_centers(
            &self.k.kmeans,
            src,
            self.cfg.w,
            px,
            py,
            16,
            16,
            hist.iter().map(|&(value, _)| value).collect(),
            hist.len(),
            &self.palette_map_opts(),
        ))
    }

    fn luma_palette_cache(&self, px: usize, py: usize) -> FixedList<i32, 16> {
        palette_cache(
            &self.ctx.a_palette[px / 4],
            &self.ctx.l_palette[py / 4],
            !py.is_multiple_of(64),
        )
    }

    /// libaom `av1_optimize_palette_colors`: move every center within 4
    /// levels of a neighbor-cache color onto that color, so it is coded as a
    /// 1-bit cache reuse instead of a fresh delta. Collapsed duplicates are
    /// dropped; None if fewer than two colors remain.
    fn snap_palette_to_cache(
        &self,
        cache: &[i32],
        mut centers: FixedList<i32, 8>,
    ) -> Option<FixedList<i32, 8>> {
        if cache.is_empty() {
            return Some(centers);
        }
        // Both lists are sorted. Moving to the nearest eligible cache entry
        // preserves order, including ties toward the smaller color.
        let thr = 4i32 << (self.cfg.bd - 8);
        let mut nearest = nearest_scan(cache);
        for c in centers.as_mut_slice() {
            let k = cache[nearest(*c)];
            if (*c - k).abs() <= thr {
                *c = k;
            }
        }
        centers.dedup();
        (centers.len() >= 2).then_some(centers)
    }

    /// The partition proxy can request multiple sizes for the same block,
    /// then the final mode search can visit it again. Solve the source-only
    /// clustering problem once. Cache snapping is applied after this lookup.
    fn palette_dp_sets(
        &self,
        hist: &[(i32, u32)],
        at: (usize, usize, usize, usize),
    ) -> Option<PaletteCenterSets> {
        if !crate::tuning::get().palette_dp_centers {
            return None;
        }
        if hist.len() <= 8 {
            return Some(dp_palette_center_sets(hist, 8));
        }
        let mut cache = self.memo.palette_centers.borrow_mut();
        Some(*cache.entry(at).or_insert_with(|| dp_palette_center_sets(hist, 8)))
    }

    /// Produce up to three palette candidates in the proxy's original order.
    /// The 8/4/2 path uses unsnapped centers even on screen frames.
    fn proxy_palette_centers(
        &self,
        hist: &[(i32, u32)],
        mlam: f32,
        at: (usize, usize, usize, usize),
    ) -> FixedList<(usize, FixedList<i32, 8>), 3> {
        let mut plan = FixedList::new((0, FixedList::new(0)));
        if self.cfg.speed == Speed::Fast
            || (crate::tuning::get().palette_proxy_ranked && (self.cfg.is_420() || self.cfg.is_422()))
        {
            let ranked = self.rank_palette_centers(hist, mlam, at);
            for &(_, order, centers, top) in ranked.iter().take(palette_proxy_finalists()) {
                plan.push((order / 2 + 2 + if top { 8 } else { 0 }, centers));
            }
        } else {
            let sets = self.palette_dp_sets(hist, at);
            for n in [8, 4, 2] {
                if n > hist.len() {
                    continue;
                }
                if let Some(centers) = sets.as_ref().map(|s| s[n - 2]).or_else(|| palette_centers(hist, n)) {
                    plan.push((n, centers));
                }
            }
        }
        plan
    }

    /// Histogram-domain ranking of every legal palette center set -- sizes
    /// 2..=8 x {Lloyd, top-frequency} -- cheapest first. Builds NO per-pixel
    /// map, so the partition proxy can afford the same shortlist the emitter
    /// uses instead of guessing at Lloyd 8/4/2.
    /// `mlam` is `lambda_part`: the ranking distortion is a plain histogram
    /// SSE, so wSSE-domain callers pass `lambda_d x K_PART_LAMBDA`.
    fn rank_palette_centers(
        &self,
        hist: &[(i32, u32)],
        mlam: f32,
        at: (usize, usize, usize, usize),
    ) -> FixedList<(f32, usize, FixedList<i32, 8>, bool), 14> {
        let mut ranked = FixedList::<(f32, usize, FixedList<i32, 8>, bool), 14>::new((
            f32::INFINITY,
            0,
            FixedList::new(0),
            false,
        ));
        if self.cfg.speed == Speed::Fast {
            // Keep only the exact set and its standard (even) selector.
            if (2..=8).contains(&hist.len())
                && let Some(centers) = palette_centers(hist, hist.len())
            {
                ranked.push((0.0, 2 * (hist.len() - 2), centers, false));
            }
            return ranked;
        }
        // Every dominant-color candidate uses a prefix of the same
        // frequency ordering. Build that ordering once instead of sorting the
        // histogram independently for palette sizes 2 through 8.
        let mut top_order = FixedList::<usize, 64>::new(0);
        for i in 0..hist.len() {
            top_order.push(i);
        }
        top_order
            .as_mut_slice()
            .sort_unstable_by_key(|&i| (core::cmp::Reverse(hist[i].1), hist[i].0));
        // One exact DP serves all seven sizes (`palette_dp_centers`).
        let dp_sets = self.palette_dp_sets(hist, at);
        // The two center families and all sizes share one neighbor context.
        let (px, py, w, h) = at;
        let cache = self
            .cfg
            .screen_frame
            .then(|| self.luma_palette_cache(px, py));
        let samples: u32 = hist.iter().map(|&(_, count)| count).sum();
        for (order, (n, top)) in (2..=8).flat_map(|n| [(n, false), (n, true)]).enumerate() {
            let Some(centers) = (if top {
                if n >= hist.len() {
                    None
                } else {
                    let mut centers = FixedList::new(0);
                    for &i in &top_order[..n] {
                        centers.push(hist[i].0);
                    }
                    centers.as_mut_slice().sort_unstable();
                    Some(centers)
                }
            } else if let Some(sets) = &dp_sets {
                (n <= hist.len()).then(|| sets[n - 2])
            } else {
                palette_centers(hist, n)
            }) else {
                continue;
            };
            let centers = if let Some(cache) = &cache {
                match self.snap_palette_to_cache(cache, centers) {
                    Some(c) => c,
                    None => continue,
                }
            } else {
                centers
            };
            // Cache snapping and the two center families often converge to
            // the same predictor. Refine each distinct screen palette once,
            // keeping the first selector so ties remain deterministic.
            if self.cfg.screen_frame
                && ranked
                    .iter()
                    .any(|&(_, _, c, _)| c.as_slice() == centers.as_slice())
            {
                continue;
            }
            // Histogram-domain model: exact palette prediction SSE plus a
            // compact entropy/header estimate, without constructing fourteen
            // per-pixel maps and running the context rate coder for all of
            // them. Full syntax/RD is still used for every finalist below.
            let mut counts = [0u32; 8];
            let mut sse = 0i64;
            let mut nearest = nearest_scan(centers.as_slice());
            for &(v, count) in hist {
                let idx = nearest(v);
                let d = v - centers[idx];
                sse += i64::from(d * d) * i64::from(count);
                counts[idx] += count;
            }
            let entropy_bits = counts[..centers.len()]
                .iter()
                .filter(|&&count| count != 0)
                .map(|&count| {
                    let p = count as f32 / samples as f32;
                    -(count as f32) * dirty_log2f(p)
                })
                .sum::<f32>();
            // Screen frames price the header exactly (cache-aware): with
            // snapped centers most colors are 1-bit cache reuses, and the flat
            // `n * bd` charge ranked the 7-8 color palettes text needs out of
            // the finalists.
            let model_bits = if let Some(cache) = &cache {
                self.palette_header_bits_for(px, py, w, h, &centers, cache) + entropy_bits * 0.5
            } else {
                centers.len() as f32 * self.cfg.bd as f32 + entropy_bits * 0.5 + 8.0
            };
            ranked.push((rd_cost_i64(sse, mlam, model_bits), order, centers, top));
        }
        ranked
            .as_mut_slice()
            .sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        ranked
    }

    /// Rank centers once and build one finalist map at a time. Callers
    /// can reject a map on syntax cost before expanding its prediction.
    fn rank_luma_palette_candidates(
        &self,
        hist: &[(i32, u32)],
        px: usize,
        py: usize,
        w: usize,
        h: usize,
        mlam: f32,
    ) -> impl Iterator<Item = LossyLumaPalette> + '_ {
        let ranked = self.rank_palette_centers(hist, mlam, (px, py, w, h));
        let opts = self.palette_map_opts();
        (0..ranked.len().min(self.palette_refine_budget())).map(move |i| {
            let (_, order, centers, top) = ranked[i];
            lossy_luma_palette_from_centers(
                &self.k.kmeans,
                &self.cfg.src[0],
                self.cfg.w,
                px,
                py,
                w,
                h,
                centers.as_slice().to_vec(),
                order / 2 + 2 + if top { 8 } else { 0 },
                &opts,
            )
        })
    }

    /// Whole-64 / rect64 palette leaves (`Tuning::palette64`): screen frames
    /// at Slow+ only, so photos never pay for the extra histogram/map work.
    fn palette_big_enabled(&self) -> bool {
        crate::tuning::get().palette64
            && self.cfg.screen_frame
            && self.try_palette()
            && self.cfg.speed.at_least_slow()
    }

    /// [`Self::rank_luma_palette_candidates`] for the large shapes (64x64,
    /// 64x32, 32x64): the same ranked shortlist, its first `take` entries,
    /// with the per-pixel prediction in a `Vec` (stride `w`) instead of a
    /// const array.
    #[allow(clippy::too_many_arguments)]
    fn rank_luma_palette_candidates_dyn(
        &self,
        hist: &[(i32, u32)],
        px: usize,
        py: usize,
        w: usize,
        h: usize,
        mlam: f32,
        take: usize,
        opts: &PalMapOpts<'_>,
    ) -> Vec<(LossyLumaPalette, Vec<i32>)> {
        let ranked = self.rank_palette_centers(hist, mlam, (px, py, w, h));
        ranked
            .iter()
            .take(take)
            .map(|&(_, order, centers, top)| {
                let palette = lossy_luma_palette_from_centers(
                    &self.k.kmeans,
                    &self.cfg.src[0],
                    self.cfg.w,
                    px,
                    py,
                    w,
                    h,
                    centers.as_slice().to_vec(),
                    order / 2 + 2 + if top { 8 } else { 0 },
                    opts,
                );
                let mut pred = vec![0i32; w * h];
                palette.predict(&mut pred);
                (palette, pred)
            })
            .collect()
    }

    /// Partition-proxy bound of a palette leaf over the `w`x`h` region at
    /// (px, py): residual left uncoded (an upper bound on the emitter's cost,
    /// like the `rd_cost_square` bracket), proxy map options, the shortlist's
    /// first `palette_proxy_finalists()`. `INFINITY` when the leaf is not
    /// available here.
    fn palette_region_bound(&self, px: usize, py: usize, w: usize, h: usize, mlam: f32) -> f32 {
        if !self.palette_big_enabled() {
            return f32::INFINITY;
        }
        // Memoized like the `rd_cost_square` bracket: (dist, bits) pairs per
        // (position, shape), keyed with the neighbour palette/mode context
        // and lambda (`PaletteEstimateContext`) so a stale cache or a changed
        // mode context recomputes. `choose_64` asks several times per
        // superblock (trial gate, decision, rect legs).
        let key = ((px as u64) << 34) | ((py as u64) << 8) | (((w / 8) as u64) << 4) | (h / 8) as u64;
        let context = self.palette_estimate_context(px, py, mlam);
        let cached = self.memo.pal_est_cache
            .borrow()
            .get(&key)
            .filter(|(saved, _)| *saved == context)
            .map(|&(_, pairs)| pairs);
        let pairs = if let Some(pairs) = cached {
            pairs
        } else {
            // Large shapes admit only exact palettes. Lossy palettes took
            // area from IntraBC and DC children on n_bbscreen. Cache the
            // negative result as well for flat blocks and excess colors.
            let mut pairs = [(f32::INFINITY, 0.0f32); 3];
            if let Some(hist) =
                palette_histogram_up_to::<8>(&self.cfg.src[0], self.cfg.w, px, py, w, h)
            {
                let acq = self.ctx.quant.ac_q() as f32;
                for (i, (p, pred)) in self
                    .rank_luma_palette_candidates_dyn(
                        &hist,
                        px,
                        py,
                        w,
                        h,
                        mlam,
                        palette_proxy_finalists(),
                        &self.palette_map_opts_proxy(),
                    )
                    .into_iter()
                    .enumerate()
                {
                    let dist = self.luma_partition_distortion(px, py, w, h, acq, &pred, 0, &[]);
                    let bits = self.mode_bits(px, py, DC_PRED) + self.palette_rate_bits(px, py, &p);
                    pairs[i] = (dist, bits);
                }
            }
            self.memo.pal_est_cache
                .borrow_mut()
                .insert(key, (context, pairs));
            pairs
        };
        pairs
            .iter()
            .filter(|(dist, _)| dist.is_finite())
            .map(|&(dist, bits)| crate::partition_rd::rd_cost(dist, mlam, bits))
            .fold(f32::INFINITY, f32::min)
    }

    /// Emitter-side palette finalists (two) for the large shapes, on the
    /// emitter's map options; empty when the leaf is not available.
    fn big_palette_finalists(
        &self,
        px: usize,
        py: usize,
        w: usize,
        h: usize,
        mlam: f32,
    ) -> Vec<(LossyLumaPalette, Vec<i32>)> {
        if !self.palette_big_enabled() {
            return Vec::new();
        }
        let Some(hist) = palette_histogram_up_to::<8>(&self.cfg.src[0], self.cfg.w, px, py, w, h)
        else {
            return Vec::new();
        };
        self.rank_luma_palette_candidates_dyn(&hist, px, py, w, h, mlam, 2, &self.palette_map_opts())
    }

    /// UV palette candidate pre-filter (`Tuning::uv_pal_gate_k`): true = skip
    /// the residual coding of this candidate. The first test is a sound lower
    /// bound (header + map bits alone already lose); the second is the
    /// zero-residual cost heuristic.
    fn uv_palette_gate(&self, raw_sse: i64, hdr_bits: f32, mlam: f32, best_total: f32) -> bool {
        let k = crate::tuning::get().uv_pal_gate_k;
        if k <= 0.0 {
            return false;
        }
        if rate_cost(mlam, hdr_bits) >= best_total {
            return true;
        }
        // V4 of the unification plan. `uv_pal_gate_wsse`: `raw_sse` is the
        // normalized wSSE of the prediction error, one unit with `best_total`.
        // Otherwise a plain SSE, and both sides are lifted to the proxy unit
        // so the gate keeps its pre-unification operating point.
        let k_unit = if crate::tuning::get().uv_pal_gate_wsse {
            1.0
        } else {
            crate::cost::K_PART_LAMBDA
        };
        rd_cost_i64(raw_sse, mlam * k_unit, hdr_bits) > k * k_unit * best_total
    }

    /// Distortion of a UV palette candidate's prediction error for
    /// [`Self::uv_palette_gate`]: plain SSE, or the decision wSSE
    /// (`Tuning::uv_pal_gate_wsse`).
    fn uv_pal_gate_dist(&self, resid_u: &[i32], resid_v: &[i32], w: usize, h: usize) -> i64 {
        if crate::tuning::get().uv_pal_gate_wsse {
            self.k.rd.wsse_err(resid_u, w, h) + self.k.rd.wsse_err(resid_v, w, h)
        } else {
            sum_sq(&resid_u[..w * h]) + sum_sq(&resid_v[..w * h])
        }
    }

    /// Index-map smoothing tolerance in pixel units (`Tuning::palette_smooth`).
    #[inline]
    pub(super) fn palette_smooth_t(&self) -> i32 {
        if !self.cfg.is_444() {
            return 0;
        }
        (self.ctx.quant.ac_q() * crate::tuning::get().palette_smooth as i32) >> 8
    }

    /// Index-map construction options for this tile (see [`PalMapOpts`]).
    /// The Viterbi lambda is `mlam()` (`lambda_part`: the map DP measures
    /// plain index-error, not wSSE; quantiser only, no perceptual anchor)
    /// so the map stays a function of (position, selector): the lambda-free
    /// palette memos and the wavefront replay both depend on that.
    fn palette_map_opts(&self) -> PalMapOpts<'_> {
        if self.cfg.speed == Speed::Fast {
            return PalMapOpts {
                smooth_t: 0,
                viterbi: None,
            };
        }
        let t = crate::tuning::get();
        let k = if !self.cfg.is_444() {
            t.palette_viterbi_420
        } else {
            t.palette_viterbi_444
        };
        let on = k > 0.0 && self.palette_viterbi_frame();
        let viterbi = on.then(|| {
            (
                self.pal_y_cost_tables(),
                self.mlam() * k,
                &self.memo.palette_maps,
            )
        });
        PalMapOpts {
            smooth_t: self.palette_smooth_t(),
            viterbi,
        }
    }

    /// `Tuning::palette_viterbi_screen_only`: whether this frame runs the
    /// palette index-map Viterbi at all.
    fn palette_viterbi_frame(&self) -> bool {
        match crate::tuning::get().palette_viterbi_screen_only {
            0 => true,
            1 => self.cfg.screen_frame,
            _ => self.cfg.screen_content,
        }
    }

    /// UV index-map options (`Tuning::palette_viterbi_uv`; UV palettes are
    /// 4:4:4-only). Lambda = the chroma decision base `min(mlam, mlam_c)`,
    /// quantiser only, so replay re-derives the identical map.
    fn uv_palette_map_opts(&self) -> UvMapOpts<'_> {
        let k = crate::tuning::get().palette_viterbi_uv;
        let on = k > 0.0 && !(!self.cfg.is_444()) && self.palette_viterbi_frame();
        on.then(|| {
            (
                self.pal_uv_cost_tables(),
                self.mlam().min(self.mlam_c()) * k,
            )
        })
    }

    /// [`Self::pal_y_cost_tables`] for `palette_uv_color`, from the same
    /// pinned frame-initial snapshot.
    fn pal_uv_cost_tables(&self) -> &PaletteMapCosts {
        self.model.pal_uv_cost.get_or_init(|| {
            let c = self
                .model
                .pal_cdfs
                .as_deref()
                .unwrap_or_else(|| self.dcdf());
            palette_map_costs(&c.palette_uv_color)
        })
    }

    /// UV search stays pinned for replay, but map pricing uses the current
    /// snapshot. Both can share a table until the first CDF switch.
    fn pal_uv_rate_tables(&self) -> &PaletteMapCosts {
        if self.model.pal_cdfs.is_none() {
            return self.pal_uv_cost_tables();
        }
        self.model
            .pal_uv_rate
            .get_or_init(|| palette_map_costs(&self.dcdf().palette_uv_color))
    }

    /// [`Self::palette_map_opts`] for the partition proxy's palette estimates
    /// (`palette_viterbi_proxy` false keeps nearest + smoothing there).
    fn palette_map_opts_proxy(&self) -> PalMapOpts<'_> {
        let mut o = self.palette_map_opts();
        if !crate::tuning::get().palette_viterbi_proxy {
            o.viterbi = None;
        }
        o
    }

    /// Flat per-tile `palette_y_color` decision-cost tables (see field doc).
    fn pal_y_cost_tables(&self) -> &PaletteMapCosts {
        self.model.pal_y_cost.get_or_init(|| {
            let c = self
                .model
                .pal_cdfs
                .as_deref()
                .unwrap_or_else(|| self.dcdf());
            palette_map_costs(&c.palette_y_color)
        })
    }

    /// With no cached colors, even a two-color palette needs a literal,
    /// the two delta-width bits and a first delta of at least bd-3 bits.
    /// Ignore size, map and residual entirely. Cached colors can be cheaper,
    /// so keep the full search when either neighbor has a palette.
    #[inline]
    fn palette_can_win(&self, px: usize, py: usize, dim: usize, mlam: f32, best: f32) -> bool {
        if !self.ctx.a_palette[px / 4].is_empty() || !self.ctx.l_palette[py / 4].is_empty() {
            return true;
        }
        let bctx = palette_bsize_ctx(dim, dim);
        let signal = cdf_cost(&self.dcdf().palette_y_mode[bctx][0], 1);
        let literal = f32::from(self.cfg.bd);
        let bits = signal + literal + 2.0 + (literal - 3.0);
        rate_cost(mlam, self.mode_bits(px, py, DC_PRED) + bits) < best
    }

    fn palette_rate_bits(&self, px: usize, py: usize, p: &LossyLumaPalette) -> f32 {
        self.palette_header_bits(px, py, p) + self.palette_index_bits(p)
    }

    /// Map-independent portion of [`Self::palette_rate_bits`]: mode/size
    /// symbols, color-cache reuse flags and the color-delta header. A true
    /// component of the exact rate (the index map only ever adds bits).
    fn palette_header_bits(&self, px: usize, py: usize, p: &LossyLumaPalette) -> f32 {
        self.palette_header_bits_for(
            px,
            py,
            p.width,
            p.height,
            &p.colors,
            &self.luma_palette_cache(px, py),
        )
    }

    fn palette_header_bits_for(
        &self,
        px: usize,
        py: usize,
        width: usize,
        height: usize,
        colors: &[i32],
        cache: &[i32],
    ) -> f32 {
        let (bx4, by4) = (px / 4, py / 4);
        let c = self.dcdf();
        let bctx = palette_bsize_ctx(width, height);
        // Cache-AWARE: a_palette/l_palette are now carried through the
        // wavefront capture's ctx handoff (packed 9xi32 planes, coder.rs), so
        // reading them here prices identically under -t1 and -tN. The color
        // cache credit matters most exactly where palette matters — dense
        // same-palette regions (screen content) — where the context-free
        // model overpriced every block's colors as new.
        let mctx = usize::from(!self.ctx.a_palette[bx4].is_empty())
            + usize::from(!self.ctx.l_palette[by4].is_empty());
        let mut bits = cdf_cost(&c.palette_y_mode[bctx][mctx], 1)
            + cdf_cost(&c.palette_y_size[bctx], colors.len() - 2);
        // Merge the sorted sets once. The flags end early only if every
        // requested color came from the cache. Keep the individual f32 adds.
        let mut out = FixedList::<u32, 8>::new(0);
        let mut next = 0;
        for &cv in cache {
            if next == colors.len() && out.is_empty() {
                break;
            }
            bits += 1.0;
            while next < colors.len() && colors[next] < cv {
                out.push(colors[next] as u32);
                next += 1;
            }
            if next < colors.len() && colors[next] == cv {
                next += 1;
            }
        }
        for &color in &colors[next..] {
            out.push(color as u32);
        }
        if !out.is_empty() {
            bits += self.cfg.bd as f32;
            if out.len() > 1 {
                let max_delta = out.array_windows::<2>().map(|w| w[1] - w[0]).max().unwrap();
                let min_bits = self.cfg.bd - 3;
                let mut nb = (32 - (max_delta - 1).leading_zeros()) as u8;
                nb = nb.max(min_bits);
                bits += 2.0;
                let mut range = (1u32 << self.cfg.bd) - out[0] - 1;
                for w in out.array_windows::<2>() {
                    let delta = w[1] - w[0];
                    bits += nb as f32;
                    range -= delta;
                    let rb = if range <= 1 {
                        0
                    } else {
                        (32 - (range - 1).leading_zeros()) as u8
                    };
                    nb = nb.min(rb);
                }
            }
        }
        bits
    }

    /// Index-map portion of [`Self::palette_rate_bits`]: first sample uniform,
    /// rest context-coded on the diagonal (the diagonal ORDER is kept — f32
    /// summation is order-sensitive and this must stay bit-identical).
    fn palette_index_bits(&self, p: &LossyLumaPalette) -> f32 {
        palette_map_bits(
            0.0,
            &p.map,
            p.width,
            p.height,
            p.colors.len(),
            self.pal_y_cost_tables(),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_palette_mode_info(
        &mut self,
        px: usize,
        py: usize,
        width: usize,
        height: usize,
        y_mode: usize,
        has_chroma: bool,
        palette: Option<&LossyLumaPalette>,
        uv_palette: Option<&LossyUvPalette>,
    ) {
        let (bx4, by4) = (px / 4, py / 4);
        // dav1d gate: `imax(bw4, bh4) <= 16 && bw4 + bh4 >= 4` (4px units) —
        // i.e. max(w, h) <= 64 AND w + h >= 16 px. This ADMITS the H4/V4 strip
        // sizes 16x4 / 4x16 (4+1 units >= 4): the decoder reads y_pal (and
        // uv_pal when the strip has chroma) for them, so the old `< 8` gate
        // silently desynced every quad-split bitstream.
        if width.max(height) > 64 || width + height < 16 {
            let xe = (bx4 + width.div_ceil(4)).min(self.ctx.a_palette.len());
            let ye = (by4 + height.div_ceil(4)).min(self.ctx.l_palette.len());
            self.ctx.a_palette[bx4..xe].fill(Vec::new());
            self.ctx.l_palette[by4..ye].fill(Vec::new());
            // The UV state must clear too (the decoder zeroes pal_sz for
            // EVERY block, eligible or not). Leaving it stale poisoned the
            // next UV palette's color cache — invisible while palettes were
            // exact-only (too sparse to ever bracket a 4x4 run), decode-fatal
            // once lossy UV palettes made them dense (x_fractal 444 q80).
            self.ctx.a_palette_uv[bx4..xe].fill(Vec::new());
            self.ctx.l_palette_uv[by4..ye].fill(Vec::new());
            return;
        }
        let bctx = palette_bsize_ctx(width, height);
        let mctx = usize::from(!self.ctx.a_palette[bx4].is_empty())
            + usize::from(!self.ctx.l_palette[by4].is_empty());
        if y_mode == DC_PRED {
            self.ent.enc.encode_symbol(
                usize::from(palette.is_some()),
                &mut self.ent.cdfs.palette_y_mode[bctx][mctx],
            );
            if let Some(p) = palette {
                #[cfg(test)]
                if !self.ent.enc.sink {
                    LOSSY_PALETTE_EMITTED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
                self.ent.enc
                    .encode_symbol(p.colors.len() - 2, &mut self.ent.cdfs.palette_y_size[bctx]);
                // AV1 excludes the above palette from the color cache at a
                // superblock-row boundary (the mode context still sees it).
                let cache = palette_cache(
                    &self.ctx.a_palette[bx4],
                    &self.ctx.l_palette[by4],
                    !py.is_multiple_of(64),
                );
                let mut found = 0;
                for &c in &cache {
                    if found == p.colors.len() {
                        break;
                    }
                    let yes = p.colors.binary_search(&c).is_ok();
                    self.ent.enc.encode_bool(yes, 16384);
                    found += usize::from(yes);
                }
                let mut out = FixedList::<u32, 8>::new(0);
                for &color in &p.colors {
                    if cache.binary_search(&color).is_err() {
                        out.push(color as u32);
                    }
                }
                if let Some(&first) = out.first() {
                    self.ent.enc.encode_literal(first, self.cfg.bd as u32);
                    if out.len() > 1 {
                        let max_delta =
                            out.array_windows::<2>().map(|w| w[1] - w[0]).max().unwrap();
                        let min_bits = self.cfg.bd - 3;
                        let mut bits = (32 - (max_delta - 1).leading_zeros()) as u8;
                        bits = bits.max(min_bits);
                        self.ent.enc.encode_literal(u32::from(bits - min_bits), 2);
                        let mut range = (1u32 << self.cfg.bd) - out[0] - 1;
                        for w in out.array_windows::<2>() {
                            let delta = w[1] - w[0];
                            self.ent.enc.encode_literal(delta - 1, bits as u32);
                            range -= delta;
                            let rb = if range <= 1 {
                                0
                            } else {
                                (32 - (range - 1).leading_zeros()) as u8
                            };
                            bits = bits.min(rb);
                        }
                    }
                }
            }
        }
        if has_chroma && !self.cfg.is_mono() && self.ctx.a_uv_mode[bx4] as usize == DC_PRED {
            self.ent.enc.encode_symbol(
                usize::from(uv_palette.is_some()),
                &mut self.ent.cdfs.palette_uv_mode[usize::from(palette.is_some())],
            );
            if let Some(up) = uv_palette {
                let bctx = palette_bsize_ctx(width, height);
                self.ent.enc
                    .encode_symbol(up.u.len() - 2, &mut self.ent.cdfs.palette_uv_size[bctx]);
                // U plane: the Y color-coding machinery with a NON-DECREASING
                // list (deltas may be 0, increment +0) and the same cache
                // mechanism, over the U-plane neighbor palettes.
                let cache = palette_cache(
                    &self.ctx.a_palette_uv[bx4],
                    &self.ctx.l_palette_uv[by4],
                    !py.is_multiple_of(64),
                );
                // The U list may hold DUPLICATES (pairs sharing U). Each
                // cache reuse contributes exactly ONE palette slot, so the
                // "new colors" list is the remaining MULTISET — one instance
                // of every reused cache color removed, duplicates kept.
                // Filtering out all instances of cached values instead
                // starved the decoder (it read the V-plane bits as the
                // missing U colors — volcanic 444 q100 multitile desync).
                let mut rem = FixedList::<i32, 8>::new(0);
                for &color in &up.u {
                    rem.push(color);
                }
                let mut found = 0;
                for &c in &cache {
                    if found == up.u.len() {
                        break;
                    }
                    let yes = up.u.binary_search(&c).is_ok();
                    self.ent.enc.encode_bool(yes, 16384);
                    if yes {
                        found += 1;
                        if let Ok(pos) = rem.binary_search(&c) {
                            rem.remove(pos);
                        }
                    }
                }
                let mut out = FixedList::<u32, 8>::new(0);
                for &color in &rem {
                    out.push(color as u32);
                }
                if let Some(&first) = out.first() {
                    self.ent.enc.encode_literal(first, self.cfg.bd as u32);
                    if out.len() > 1 {
                        let max = (1u32 << self.cfg.bd) - 1;
                        let max_delta =
                            out.array_windows::<2>().map(|w| w[1] - w[0]).max().unwrap();
                        let min_bits = self.cfg.bd - 3;
                        let mut bits = if max_delta == 0 {
                            0
                        } else {
                            (32 - max_delta.leading_zeros()) as u8
                        };
                        bits = bits.max(min_bits).min(self.cfg.bd);
                        self.ent.enc.encode_literal(u32::from(bits - min_bits), 2);
                        let mut prev = out[0];
                        for w in out.array_windows::<2>() {
                            let delta = w[1] - w[0];
                            self.ent.enc.encode_literal(delta, bits as u32);
                            prev = (prev + delta).min(max);
                            if prev >= max {
                                // decoder fills the rest with max and stops
                                break;
                            }
                            let ulog2 = 31 - (max - prev).leading_zeros();
                            bits = bits.min(1 + ulog2 as u8);
                        }
                    }
                }
                // V plane: the cheaper of literal mode (bool 0, one bd-bit
                // literal per color) and wrapped-delta mode (bool 1, 2-bit
                // `bits - (bd-4)`, first color literal, then `bits`-bit
                // magnitudes with a sign bool on nonzero steps; the decoder
                // wraps `(prev + delta) & max`). `uv_v_plane_plan` is shared
                // with `palette_uv_rate_bits`.
                let bd = self.cfg.bd as u32;
                match uv_v_plane_plan(&up.v, bd).1 {
                    Some((bits, deltas)) => {
                        self.ent.enc.encode_bool(true, 16384);
                        self.ent.enc.encode_literal(bits - (bd - 4), 2);
                        self.ent.enc.encode_literal(up.v[0] as u32, bd);
                        for &d in deltas.iter() {
                            self.ent.enc.encode_literal(d.unsigned_abs(), bits);
                            if d != 0 {
                                self.ent.enc.encode_bool(d < 0, 16384);
                            }
                        }
                    }
                    None => {
                        self.ent.enc.encode_bool(false, 16384);
                        for &v in &up.v {
                            self.ent.enc.encode_literal(v as u32, bd);
                        }
                    }
                }
            }
        }
        let stored = palette.map_or_else(Vec::new, |p| p.colors.clone());
        let xe = (bx4 + width / 4).min(self.ctx.a_palette.len());
        let ye = (by4 + height / 4).min(self.ctx.l_palette.len());
        for v in &mut self.ctx.a_palette[bx4..xe] {
            v.clone_from(&stored);
        }
        for v in &mut self.ctx.l_palette[by4..ye] {
            v.clone_from(&stored);
        }
        let stored_uv = uv_palette.map_or_else(Vec::new, |p| p.u.clone());
        for v in &mut self.ctx.a_palette_uv[bx4..xe] {
            v.clone_from(&stored_uv);
        }
        for v in &mut self.ctx.l_palette_uv[by4..ye] {
            v.clone_from(&stored_uv);
        }
    }

    /// Entropy-accurate rate of the UV palette transaction, mirroring
    /// `emit_palette_mode_info`: U colors priced against the REAL U-plane
    /// neighbor cache (`a_palette_uv` / `l_palette_uv` cross the wavefront
    /// handoff like the luma planes, so -t1 and -tN see the same cache), the
    /// remaining multiset through the non-decreasing delta coding, and V by
    /// the cheaper of literal and wrapped-delta mode (`uv_v_plane_plan`).
    fn palette_uv_rate_bits(&self, px: usize, py: usize, y_pal: bool, up: &LossyUvPalette) -> f32 {
        let (bx4, by4) = (px / 4, py / 4);
        let c = self.dcdf();
        let bd = self.cfg.bd as u32;
        // Palette size is signaled in the luma block's context. The map
        // below is coded at the actual chroma resolution.
        let bctx = palette_bsize_ctx(
            up.width << self.cfg.chroma.sub_x(),
            up.height << self.cfg.chroma.sub_y(),
        );
        let mut bits = cdf_cost(&c.palette_uv_mode[usize::from(y_pal)], 1)
            + cdf_cost(&c.palette_uv_size[bctx], up.u.len() - 2);
        let cache = palette_cache(
            &self.ctx.a_palette_uv[bx4],
            &self.ctx.l_palette_uv[by4],
            !py.is_multiple_of(64),
        );
        let mut rem = FixedList::<i32, 8>::new(0);
        for &color in &up.u {
            rem.push(color);
        }
        let mut found = 0;
        for &cv in &cache {
            if found == up.u.len() {
                break;
            }
            bits += 1.0; // reuse flag, p = 1/2 bypass
            if up.u.binary_search(&cv).is_ok() {
                found += 1;
                if let Ok(pos) = rem.binary_search(&cv) {
                    rem.remove(pos);
                }
            }
        }
        let mut out = FixedList::<u32, 8>::new(0);
        for &color in &rem {
            out.push(color as u32);
        }
        bits += uv_u_new_colors_bits(&out, bd);
        bits += uv_v_plane_plan(&up.v, bd).0;
        palette_map_bits(
            bits,
            &up.map,
            up.width,
            up.height,
            up.u.len(),
            self.pal_uv_rate_tables(),
        )
    }

    fn emit_palette_uv_map(&mut self, p: &LossyUvPalette) {
        self.ent.enc.encode_ns(p.map[0] as u32, p.u.len() as u32);
        for diagonal in 1..p.width + p.height - 1 {
            let first_x = diagonal.min(p.width - 1);
            let last_x = diagonal.saturating_sub(p.height - 1);
            for x in (last_x..=first_x).rev() {
                let y = diagonal - x;
                let (ctx, symbol) = palette_color_ctx(&p.map, p.width, y, x, p.u.len());
                self.ent.enc
                    .encode_symbol(symbol, &mut self.ent.cdfs.palette_uv_color[p.u.len() - 2][ctx]);
            }
        }
    }

    fn emit_palette_map(&mut self, p: &LossyLumaPalette) {
        self.ent.enc.encode_ns(p.map[0] as u32, p.colors.len() as u32);
        for diagonal in 1..p.width + p.height - 1 {
            let first_x = diagonal.min(p.width - 1);
            let last_x = diagonal.saturating_sub(p.height - 1);
            for x in (last_x..=first_x).rev() {
                let y = diagonal - x;
                let (ctx, symbol) = palette_color_ctx(&p.map, p.width, y, x, p.colors.len());
                self.ent.enc.encode_symbol(
                    symbol,
                    &mut self.ent.cdfs.palette_y_color[p.colors.len() - 2][ctx],
                );
            }
        }
    }
}

#[cfg(test)]
mod palette_generalization_tests {
    use super::*;

    #[test]
    fn uv_palette_distinguishes_solid_exact_and_overflow() {
        let u = [31; 64];
        let mut v = [10; 64];
        assert!(matches!(
            exact_uv_palette(&u, &v, 8, 0, 0, 8, 8),
            UvPaletteFit::Solid
        ));
        v[56..63].copy_from_slice(&[17, 16, 15, 14, 13, 12, 11]);
        let UvPaletteFit::Exact(p) = exact_uv_palette(&u, &v, 8, 0, 0, 8, 8) else {
            panic!("eight distinct pairs must fit");
        };
        assert_eq!(&p.map[56..], &[7, 6, 5, 4, 3, 2, 1, 0]);
        v[63] = 18;
        assert!(matches!(
            exact_uv_palette(&u, &v, 8, 0, 0, 8, 8),
            UvPaletteFit::TooManyColors
        ));
    }

    #[test]
    fn uv_candidates_preserve_center_order_and_ties() {
        // Sixteen equally frequent pairs. Nearest-center ties go to the
        // lower index, and dominant pairs use the lexicographic tie break.
        let u: Vec<u16> = (0..64).map(|i| (i % 16) * 256).collect();
        let v = vec![4095; 64];
        let sets = uv_center_sets(&u, &v, 8, 0, 0, 8, 8);
        let values = sets.map(|s| s.unwrap().iter().map(|p| p.0).collect::<Vec<_>>());
        assert_eq!(values[2], (0..8).map(|i| i * 256).collect::<Vec<_>>());
        assert_eq!(values[3], values[2][..4]);
        // Compute all eight rounds directly from the pixels, including
        // iterations after convergence, independently of histogram weights.
        for (candidate, k) in values[..2].iter().zip([8, 4]) {
            let mut centers: Vec<i32> = (0..k).map(|i| (2 * i + 1) * 16 / (2 * k) * 256).collect();
            for _ in 0..8 {
                let mut sums = vec![(0i32, 0i32); k as usize];
                for &sample in &u {
                    let x = i32::from(sample);
                    let idx = (0..centers.len()).min_by_key(|&j| ((centers[j] - x).abs(), j)).unwrap();
                    sums[idx].0 += x;
                    sums[idx].1 += 1;
                }
                for (center, (sum, count)) in centers.iter_mut().zip(sums) {
                    *center = (sum + count / 2) / count;
                }
            }
            assert_eq!(candidate, &centers);
        }
        // Quantiles that land on the same pair reject the clustering.
        assert!(uv_cluster_centers(&[((0, 0), 63), ((4095, 4095), 1)], 64, 4).is_none());
    }

    #[test]
    fn viterbi_cache_uses_the_rectangle_centers_and_exact_lambda() {
        let src = std::array::from_fn(|_| (0..32 * 32).map(|i| (i % 23) as u16).collect());
        let tile = LossyTile::new(Chroma::I444, 120, 8, 32, 32, &src, QmLevels::FLAT);
        let tables = tile.pal_y_cost_tables();
        let cache = &tile.memo.palette_maps;
        for (x, w, h, colors, lam) in [
            (0, 8, 16, vec![0, 12], 1.0f32),
            (8, 8, 16, vec![0, 12], 1.0),
            (0, 16, 8, vec![0, 12], 1.0),
            (0, 8, 16, vec![0, 12], 1.0f32.next_up()),
            (0, 8, 16, vec![0, 12, 22], 1.0),
        ] {
            let opts = PalMapOpts {
                smooth_t: 0,
                viterbi: Some((tables, lam, cache)),
            };
            let mut expected = vec![0; w * h];
            viterbi_palette_map(
                &mut expected,
                &src[0],
                32,
                x,
                0,
                w,
                h,
                &colors,
                &tables[colors.len() - 2],
                lam,
            );
            let previous = cache.borrow().len();
            for selector in [2, 10] {
                let p = lossy_luma_palette_from_centers(
                    &tile.k.kmeans,
                    &src[0],
                    32,
                    x,
                    0,
                    w,
                    h,
                    colors.clone(),
                    selector,
                    &opts,
                );
                assert_eq!(p.map, expected);
                assert_eq!(p.sel, selector as u8);
                assert_eq!(cache.borrow().len(), previous + 1);
            }
        }
        tile.clear_sb_rd_caches();
        assert!(cache.borrow().is_empty());
    }

    #[test]
    fn snapping_preserves_sorted_centers_and_lower_ties() {
        let src = std::array::from_fn(|_| vec![0; 32 * 32]);
        for bd in [8, 10, 12] {
            let tile = LossyTile::new(Chroma::I444, 120, bd, 32, 32, &src, QmLevels::FLAT);
            let step = 1i32 << (bd - 8);
            let cache = [4, 12, 25, 60].map(|v| v * step);
            for start in 0..60 {
                let mut centers = FixedList::new(0);
                let mut expected = Vec::new();
                for i in 0..8 {
                    let v = (start + 2 * i) * step;
                    centers.push(v);
                    let &k = cache.iter().min_by_key(|&&k| (v - k).abs()).unwrap();
                    expected.push(if (v - k).abs() <= 4 * step { k } else { v });
                }
                expected.sort_unstable();
                expected.dedup();
                let got = tile.snap_palette_to_cache(&cache, centers);
                assert_eq!(
                    got.as_ref().map(|c| c.as_slice()),
                    (expected.len() >= 2).then_some(expected.as_slice())
                );
            }
        }
    }

    #[test]
    fn palette_proxy_shares_only_matching_source_rectangles() {
        let mut src = std::array::from_fn(|_| vec![128; 32 * 32]);
        for y in 0..32 {
            for x in 0..32 {
                src[0][y * 32 + x] = ((x + 3 * y) % 53) as u16;
            }
        }
        let tile = LossyTile::new(Chroma::I444, 120, 8, 32, 32, &src, QmLevels::FLAT)
            .with_speed(Speed::Slow);
        for (w, h) in [(8, 16), (16, 8), (8, 16)] {
            let hist = block_color_histogram(&src[0], 32, 0, 0, w, h).unwrap();
            let plan = tile.proxy_palette_centers(&hist, 2.0, (0, 0, w, h));
            assert_eq!(plan.len(), 3);
            for ((n, centers), size) in plan.iter().zip([8, 4, 2]) {
                assert_eq!(*n, size);
                assert_eq!(centers.as_slice(), palette_centers(&hist, size).unwrap().as_slice());
            }
        }
        assert_eq!(tile.memo.palette_centers.borrow().len(), 2);
        tile.clear_sb_rd_caches();
        assert!(tile.memo.palette_centers.borrow().is_empty());
    }

    #[test]
    fn palette_bound_accounts_for_depth_and_cached_colors() {
        let src = std::array::from_fn(|_| vec![128; 64 * 64]);
        for bd in [8, 10, 12] {
            for dim in [8, 16, 32] {
                let mut tile = LossyTile::new(Chroma::I444, 120, bd, 64, 64, &src, QmLevels::FLAT);
                let mode = tile.mode_bits(8, 8, DC_PRED);
                assert!(!tile.palette_can_win(8, 8, dim, 1.0, mode + f32::from(bd)));
                for colors in [&[0, 1][..], &[0, 4, 255]] {
                    let header = tile.palette_header_bits_for(8, 8, dim, dim, colors, &[]);
                    assert!(tile.palette_can_win(8, 8, dim, 1.0, mode + header));
                }
                tile.ctx.l_palette[2] = vec![0, 1];
                assert!(tile.palette_can_win(8, 8, dim, 1.0, mode));
            }
        }
    }

    #[test]
    fn palette_estimates_follow_neighbor_context() {
        let (w, h) = (32, 32);
        let luma = (0..w * h)
            .map(|i| [10, 14, 100, 160][(i % w / 4) % 4])
            .collect();
        let src = [luma, vec![128; w * h], vec![128; w * h]];
        for screen_frame in [false, true] {
            let mut tile = LossyTile::new(Chroma::I444, 120, 8, w, h, &src, QmLevels::FLAT);
            tile.cfg.speed = Speed::Slow;
            tile.cfg.screen_frame = screen_frame;
            let key = (8u64 << 34) | (8u64 << 8) | 16;
            tile.rd_cost_square(8, 8, 16, false, false, 1.0);
            tile.ctx.l_palette[2] = vec![12, 100, 160];
            tile.ctx.l_mode[2] = DC_PRED as u8;
            let cached_cost = tile.rd_cost_square(8, 8, 16, false, false, 1.0);
            let cached_pairs = tile.memo.pal_est_cache.borrow()[&key].1;
            tile.memo.pal_est_cache.borrow_mut().clear();
            let fresh_cost = tile.rd_cost_square(8, 8, 16, false, false, 1.0);
            let fresh_pairs = tile.memo.pal_est_cache.borrow()[&key].1;
            assert_eq!(cached_cost, fresh_cost);
            assert_eq!(cached_pairs, fresh_pairs);
        }
    }

    #[test]
    fn fast_exact_palette_matches_ranked_map_and_predictor() {
        for bd in [8, 10, 12] {
            for n in 1..=9usize {
                let mut src = std::array::from_fn(|_| vec![1u16 << (bd - 1); 32 * 32]);
                for y in 0..16 {
                    for x in 0..16 {
                        let idx = (5 * x + y) % n;
                        src[0][(y + 8) * 32 + x + 8] =
                            (idx * ((1usize << bd) - 1) / (n - 1).max(1)) as u16;
                    }
                }
                let mut tile = LossyTile::new(Chroma::I444, 120, bd, 32, 32, &src, QmLevels::FLAT)
                    .with_speed(Speed::Fast);
                tile.cfg.screen_frame = true;
                let exact = tile.fast_exact_palette16(8, 8);
                if !(2..=8).contains(&n) {
                    assert!(exact.is_none());
                    continue;
                }
                let hist = block_color_histogram(&src[0], 32, 8, 8, 16, 16).unwrap();
                let ranked = tile
                    .rank_luma_palette_candidates(&hist, 8, 8, 16, 16, 1.0)
                    .next()
                    .unwrap();
                let mut pred = [0i32; 256];
                ranked.predict(&mut pred);
                assert_eq!(exact.unwrap(), ranked);
                for (i, value) in pred.into_iter().enumerate() {
                    assert_eq!(value, i32::from(src[0][(8 + i / 16) * 32 + 8 + i % 16]));
                }
            }
        }
    }

    #[test]
    fn repeated_rows_and_early_histogram_exits_restore_all_bins() {
        for n in [1, 2, 8, 9, 64, 65, 8, 2] {
            let mut plane = [0u16; 24 * 16];
            let mut counts = std::collections::BTreeMap::new();
            for y in 0..16 {
                for x in 0..16 {
                    // Repeated rows, nonzero origin and values in every
                    // bitset word, including the top bit of the last word.
                    let v = 4095 - 63 * (((y / 3) * 16 + x) % n) as u16;
                    plane[y * 24 + x + 3] = v;
                    *counts.entry(i32::from(v)).or_insert(0u32) += 1;
                }
            }
            let expected: Vec<_> = counts.into_iter().collect();
            let exact = palette_histogram_up_to::<8>(&plane, 24, 3, 0, 16, 16);
            let general = block_color_histogram(&plane, 24, 3, 0, 16, 16);
            for (result, limit) in [(exact, 8), (general, 64)] {
                assert_eq!(
                    result.as_deref(),
                    (2..=limit).contains(&n).then_some(expected.as_slice()),
                );
            }
        }
    }

    #[test]
    fn uv_map_pricing_follows_cdf_switches_while_search_stays_pinned() {
        let src = std::array::from_fn(|_| vec![0; 64 * 64]);
        let mut tile = LossyTile::new(Chroma::I444, 120, 8, 64, 64, &src, QmLevels::FLAT);
        let initial = *tile.pal_uv_rate_tables();
        let map: Vec<_> = (0..64).map(|i| ((i / 3) % 2) as u8).collect();
        for prob in [12345, 25000] {
            let mut cdfs = Cdfs::new(0);
            cdfs.palette_uv_color[0][0][0] = prob;
            tile.switch_decision_cdfs(std::sync::Arc::new(cdfs), true);
            assert_eq!(tile.pal_uv_cost_tables(), &initial);
            let header = 93.17f32;
            let mut bits = header + dirty_log2f(2.0);
            for d in 1usize..15 {
                for x in (d.saturating_sub(7)..=d.min(7)).rev() {
                    let (ctx, sym) = palette_color_ctx(&map, 8, d - x, x, 2);
                    bits += cdf_cost(&tile.dcdf().palette_uv_color[0][ctx], sym);
                }
            }
            let cached = palette_map_bits(header, &map, 8, 8, 2, tile.pal_uv_rate_tables());
            assert_eq!(cached.to_bits(), bits.to_bits());
        }
    }

    #[test]
    fn palette_index_cost_keeps_diagonal_addition_order() {
        let src = std::array::from_fn(|_| vec![0; 64 * 64]);
        let tile = LossyTile::new(Chroma::I444, 120, 8, 64, 64, &src, QmLevels::FLAT);
        for (w, h) in [
            (4, 16),
            (16, 4),
            (8, 8),
            (8, 16),
            (16, 8),
            (32, 64),
            (64, 32),
            (64, 64),
        ] {
            for n in 2..=8 {
                let p = LossyLumaPalette {
                    width: w,
                    height: h,
                    colors: (0..n as i32).collect(),
                    map: (0..w * h).map(|i| ((i ^ (i / w * 7)) % n) as u8).collect(),
                    sel: n as u8,
                };
                let costs = &tile.pal_y_cost_tables()[n - 2];
                let mut bits = dirty_log2f(n as f32);
                for d in 1..w + h - 1 {
                    for x in (d.saturating_sub(h - 1)..=d.min(w - 1)).rev() {
                        let (ctx, sym) = palette_color_ctx(&p.map, w, d - x, x, n);
                        bits += costs[ctx][sym];
                    }
                }
                assert_eq!(tile.palette_index_bits(&p).to_bits(), bits.to_bits());
            }
        }
    }

    #[test]
    fn histogram_kmeans_palette_basics() {
        // 16x16 block with 4 distinct values in a 32-wide plane.
        let mut plane = vec![0u16; 32 * 32];
        for y in 0..16 {
            for x in 0..16 {
                plane[(y + 4) * 32 + x + 4] = [10, 80, 150, 220][(x / 4 + y / 4) % 4];
            }
        }
        let h = block_color_histogram(&plane, 32, 4, 4, 16, 16).expect("histogram");
        assert_eq!(h.len(), 4);
        let p = lossy_luma_palette(
            &crate::kmeans::KmeansDispatch::scalar(),
            &plane,
            32,
            4,
            4,
            16,
            16,
            4,
            &PalMapOpts::plain(0),
        )
        .expect("exact palette");
        assert_eq!(p.colors, vec![10, 80, 150, 220]);
        let mut pred = vec![0i32; 256];
        p.predict(&mut pred);
        for y in 0..16 {
            for x in 0..16 {
                assert_eq!(
                    pred[y * 16 + x],
                    plane[(y + 4) * 32 + x + 4] as i32,
                    "exact recon"
                );
            }
        }
        // Lossy: 2 colors over 4 values still succeeds.
        assert!(
            lossy_luma_palette(
                &crate::kmeans::KmeansDispatch::scalar(),
                &plane,
                32,
                4,
                4,
                16,
                16,
                2,
                &PalMapOpts::plain(0),
            )
            .is_some()
        );
        // Flat block -> None; photo-like block (many distinct) -> None.
        let flat = vec![7u16; 32 * 32];
        assert!(block_color_histogram(&flat, 32, 4, 4, 16, 16).is_none());
        let noisy: Vec<u16> = (0..32 * 32).map(|i| ((i * 37) % 251) as u16).collect();
        assert!(block_color_histogram(&noisy, 32, 0, 0, 16, 16).is_none());
    }
}

#[cfg(test)]
mod ctx_tests {
    use super::*;

    #[test]
    fn nearest_center_matches_min_by_key() {
        // all sorted-distinct center lists over a small domain x all values
        fn rec(centers: &mut Vec<i32>, next: i32, max: i32) {
            if centers.len() >= 2 {
                for v in -1..=max + 1 {
                    let want = centers
                        .iter()
                        .enumerate()
                        .min_by_key(|&(i, &c)| ((v - c).abs(), i))
                        .unwrap()
                        .0;
                    assert_eq!(nearest_center_idx(centers, v), want, "{centers:?} v={v}");
                }
                // The merge-scan must reproduce the oracle over any ascending
                // sweep (hist values are ascending by construction).
                let mut scan = nearest_scan(centers);
                for v in -1..=10 {
                    assert_eq!(
                        scan(v),
                        nearest_center_idx(centers, v),
                        "scan {centers:?} v={v}"
                    );
                }
            }
            if centers.len() == 8 {
                return;
            }
            for c in next..=max {
                centers.push(c);
                rec(centers, c + 1, max);
                centers.pop();
            }
        }
        rec(&mut Vec::new(), 0, 9);
    }

    /// The specialized `palette_color_ctx` must match the generic
    /// (score/insertion-sort) implementation bit for bit on every reachable
    /// input: all sizes 2..=8, every neighbor color combination, both edges.
    #[test]
    fn palette_color_ctx_nb_matches_map() {
        let mut seed = 0x9e37_79b9u32;
        let mut rnd = || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed
        };
        for n in 2..=8usize {
            for &(w, h) in &[(4usize, 4usize), (8, 4), (4, 8), (16, 16)] {
                for _ in 0..8 {
                    let map: Vec<u8> = (0..w * h).map(|_| (rnd() % n as u32) as u8).collect();
                    for y in 0..h {
                        for x in 0..w {
                            if x == 0 && y == 0 {
                                continue;
                            }
                            let l = (x > 0).then(|| map[y * w + x - 1] as usize);
                            let u = (y > 0).then(|| map[(y - 1) * w + x] as usize);
                            let ul = if x > 0 && y > 0 { map[(y - 1) * w + x - 1] as usize } else { 0 };
                            assert_eq!(
                                palette_color_ctx_nb(l, u, ul, map[y * w + x] as usize),
                                palette_color_ctx(&map, w, y, x, n),
                                "n={n} w={w} h={h} ({x},{y})"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn palette_color_ctx_matches_generic() {
        for size in 2..=8usize {
            // Exhaustive 3x3 maps: 9 entries over `size` colors is too many to
            // enumerate fully at size 8, so enumerate the 4 cells that matter
            // (current + 3 neighbors) and fix the rest at 0.
            for cur in 0..size as u8 {
                for l in 0..size as u8 {
                    for u in 0..size as u8 {
                        for ul in 0..size as u8 {
                            // interior pixel (1,1) of a 2-wide map
                            let map = [ul, u, l, cur];
                            assert_eq!(
                                palette_color_ctx(&map, 2, 1, 1, size),
                                palette_color_ctx_generic(&map, 2, 1, 1, size),
                                "interior size={size} cur={cur} l={l} u={u} ul={ul}"
                            );
                            // top row (0,1): left neighbor only
                            let map2 = [l, cur, u, ul];
                            assert_eq!(
                                palette_color_ctx(&map2, 2, 0, 1, size),
                                palette_color_ctx_generic(&map2, 2, 0, 1, size),
                                "toprow size={size}"
                            );
                            // first column (1,0): above neighbor only
                            let map3 = [u, l, cur, ul];
                            assert_eq!(
                                palette_color_ctx(&map3, 2, 1, 0, size),
                                palette_color_ctx_generic(&map3, 2, 1, 0, size),
                                "firstcol size={size}"
                            );
                        }
                    }
                }
            }
        }
    }

    fn hist_sse(hist: &[(i32, u32)], centers: &[i32]) -> i64 {
        hist.iter()
            .map(|&(v, c)| {
                let d = centers.iter().map(|&k| (v - k).abs()).min().unwrap();
                i64::from(d * d) * i64::from(c)
            })
            .sum()
    }

    /// The two histograms of the 2026-10-25 review: Lloyd rejects the first
    /// (both seeds land on 0) and stops at a local minimum on the second.
    #[test]
    fn dp_palette_centers_review_cases() {
        let a = [(0, 90), (80, 5), (100, 5)];
        assert_eq!(dp_palette_center_sets(&a, 2)[0].as_slice(), &[0, 90]);
        assert_eq!(hist_sse(&a, &[0, 90]), 1000);
        let b = [(51, 11), (169, 7), (181, 18), (222, 16), (241, 15)];
        assert_eq!(dp_palette_center_sets(&b, 2)[0].as_slice(), &[51, 207]);
        assert_eq!(hist_sse(&b, &[51, 207]), 43_216);
        assert_eq!(hist_sse(&b, &[139, 231]), 126_032);
    }

    #[test]
    fn dp_palette_centers_match_full_search() {
        fn check(hist: &[(i32, u32)]) {
            // Original unrestricted recurrence. Price each interval directly
            // and keep the winning centers to check ties as well as SSE.
            let h = hist.len();
            let mut intervals = vec![vec![(0i64, 0i32); h + 1]; h];
            for (i, row) in intervals.iter_mut().enumerate() {
                let (mut w, mut sum) = (0i64, 0i64);
                for j in i + 1..=h {
                    let (v, count) = hist[j - 1];
                    w += i64::from(count);
                    sum += i64::from(count) * i64::from(v);
                    let c = ((sum + w / 2) / w) as i32;
                    row[j] = (hist_sse(&hist[i..j], &[c]), c);
                }
            }
            let all = dp_palette_center_sets(hist, 8);
            let mut dp = vec![(0i64, Vec::new()); h + 1];
            for n in 1..=8.min(h) {
                for j in (n..=h).rev() {
                    let end = if n == 1 { 1 } else { j };
                    let (cost, i) = (n - 1..end)
                        .map(|i| (dp[i].0 + intervals[i][j].0, i))
                        .min()
                        .unwrap();
                    let mut set = dp[i].1.clone();
                    set.push(intervals[i][j].1);
                    dp[j] = (cost, set);
                }
                if n >= 2 {
                    let sets = dp_palette_center_sets(hist, n);
                    let want = dp[h].1.as_slice();
                    assert_eq!(sets[n - 2].as_slice(), want, "{hist:?} n={n}");
                    assert_eq!(all[n - 2].as_slice(), want, "{hist:?} n={n}");
                }
            }
        }
        check(&[(0, 1), (1, 1), (2, 1)]); // tied splits and half-integer means
        check(&[(0, 2047), (1, 1), (4094, 1), (4095, 2047)]);
        let mut seed = 0x6a09_e667u32;
        let mut rnd = || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed
        };
        for h in 2..=64 {
            check(&(0..h).map(|v| (v, 1)).collect::<Vec<_>>());
            let hist: Vec<_> = (0..h)
                .map(|v| (64 * v + (rnd() % 64) as i32, 1 + rnd() % 64))
                .collect();
            check(&hist);
        }
    }

    /// Against brute force over every contiguous split (all optimal 1-D
    /// clusterings are contiguous) with rounded-mean centers, every size.
    #[test]
    fn dp_palette_centers_are_optimal() {
        let mut seed = 0x1234_5677u32;
        let mut rnd = || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed
        };
        fn best(hist: &[(i32, u32)], k: usize) -> i64 {
            if k == 1 {
                let w: i64 = hist.iter().map(|&(_, c)| i64::from(c)).sum();
                let s: i64 = hist.iter().map(|&(v, c)| i64::from(v) * i64::from(c)).sum();
                let m = ((s + w / 2) / w) as i32;
                return hist_sse(hist, &[m]);
            }
            (k - 1..hist.len()).map(|i| best(&hist[..i], k - 1) + best(&hist[i..], 1)).min().unwrap()
        }
        for _ in 0..200 {
            let h = 2 + (rnd() % 11) as usize;
            let mut vals: Vec<i32> = Vec::new();
            while vals.len() < h {
                let v = (rnd() % 256) as i32;
                if !vals.contains(&v) {
                    vals.push(v);
                }
            }
            vals.sort_unstable();
            let hist: Vec<(i32, u32)> = vals.iter().map(|&v| (v, 1 + rnd() % 40)).collect();
            let sets = dp_palette_center_sets(&hist, 8);
            for n in 2..=8usize {
                let set = sets[n - 2];
                if n > h {
                    assert!(set.is_empty());
                    continue;
                }
                assert_eq!(set.len(), n);
                assert!(set.windows(2).all(|p| p[0] < p[1]));
                assert_eq!(hist_sse(&hist, &set), best(&hist, n), "{hist:?} n={n}");
                // Lloyd (when it does not reject) can never beat the DP.
                if let Some(l) = palette_centers(&hist, n) {
                    assert!(hist_sse(&hist, &set) <= hist_sse(&hist, &l));
                }
            }
        }
    }

    /// With lambda 0 the UV row Viterbi is the nearest-pair map (ties to the
    /// lower index); on a single row (where it is exact) a positive lambda
    /// never loses to the nearest map on SSE + lam * bits.
    #[test]
    fn uv_v_delta_plan_roundtrips_through_the_decoder_wrap() {
        // Every plan must reproduce the colors under dav1d's
        // `prev = (prev + delta) & max`, with |delta| < 2^bits and bits in
        // [bd-4, bd-1]; the chosen mode is never costlier than literal.
        let mut seed = 0x1234_5678u32;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed
        };
        for bd in [8u32, 10, 12] {
            let max = (1i32 << bd) - 1;
            for n in 2..=8usize {
                for _ in 0..200 {
                    let spread = [2, 8, 40, 200, 1 << bd][(next() % 5) as usize];
                    let base = (next() % (1 << bd)) as i32;
                    let v: Vec<i32> = (0..n)
                        .map(|_| (base + (next() % spread) as i32 - spread as i32 / 2).rem_euclid(max + 1))
                        .collect();
                    if let Some((bits, deltas)) = uv_v_delta_plan(&v, bd) {
                        assert!((bd - 4..=bd - 1).contains(&bits));
                        assert_eq!(deltas.len(), n - 1);
                        let mut prev = v[0];
                        for (i, &d) in deltas.iter().enumerate() {
                            assert!(d.unsigned_abs() < (1u32 << bits));
                            prev = (prev + d) & max;
                            assert_eq!(prev, v[i + 1]);
                        }
                    }
                    let (bits, plan) = uv_v_plane_plan(&v, bd);
                    let literal = 1.0 + (n as u32 * bd) as f32;
                    assert!(bits <= literal);
                    if plan.is_some() {
                        assert!(bits < literal);
                    }
                }
            }
        }
        // A tight 2-color V list at 8-bit: delta mode (1+2+8+4+1 = 16) beats
        // literal (17); a wrap-around step is the short way round.
        let (bits, plan) = uv_v_plane_plan(&[250, 3], 8);
        assert_eq!(plan.as_ref().unwrap().0, 4);
        assert_eq!(plan.as_ref().unwrap().1[0], 9);
        assert_eq!(bits, 16.0);
    }

    #[test]
    fn viterbi_refreshes_prices_and_reuses_backpointers() {
        // The first pixel strongly favors index 0. The next one favors 1
        // unless a transition costs more than its unit distortion advantage.
        let mut costs = [[0.0; 8]; 5];
        for (width, penalty, lambda, second) in [
            (2, 2.0, 1.0, 0),
            (3, 2.0, 0.0, 1),
            (2, 2.0, 1.0, 0),
            (2, 0.5, 1.0, 1),
            (4, 0.5, 1.0, 1),
        ] {
            costs[0][1] = penalty;
            let mut map = vec![0; width];
            viterbi_map_core(&mut map, width, 1, 2, &costs, lambda, |_| false, |x, _, out| {
                out[0] = if x == 1 { 1.0 } else { 0.0 };
                out[1] = if x == 0 { 100.0 } else { 0.0 };
            });
            assert_eq!(map[0], 0);
            assert_eq!(map[1], second);
        }
    }

    #[test]
    fn viterbi_reuses_rows_only_after_the_upper_context_stabilizes() {
        // Identical input can still alternate between indices when matching
        // the upper neighbor costs more than switching to the other one.
        for (penalty, expected, visits) in [
            (1.0, [0, 1, 0, 1, 0], 5),
            (0.0, [0, 0, 0, 0, 0], 2),
        ] {
            let mut costs = [[0.0; 8]; 5];
            costs[0][0] = penalty;
            let mut map = [0; 5];
            let mut count = 0;
            viterbi_map_core(&mut map, 1, 5, 2, &costs, 1.0, |_| true, |_, _, out| {
                count += 1;
                out.fill(0.0);
            });
            assert_eq!(map, expected);
            assert_eq!(count, visits);
        }
    }

    #[test]
    fn viterbi_row_reuse_checks_both_chroma_planes() {
        let centers = [(0, 0), (0, 10), (10, 10)];
        let costs = [[0.0; 8]; 5];
        let u = [0, 0, 0, 0, 0, 10, 10, 10];
        let v = [0, 0, 10, 10, 10, 10, 10, 10];
        let mut map = [0; 8];
        viterbi_uv_palette_map(&mut map, &u, &v, 1, 0, 0, 1, 8, &centers, &costs, 1.0);
        assert_eq!(map, [0, 0, 1, 1, 1, 2, 2, 2]);
    }

    #[test]
    fn viterbi_matches_exhaustive_three_pixel_rows() {
        let costs = std::array::from_fn(|ctx| {
            std::array::from_fn(|sym| ((ctx * 5 + sym * 7) % 11) as f32 * 0.25)
        });
        for n in 2..=8usize {
            let dist = |p: usize, i: usize| ((p * 13 + i * 5 + p * i) % 9) as f32;
            let mut got = [0u8; 9];
            viterbi_map_core(&mut got, 3, 3, n, &costs, 2.0, |_| false, |x, y, out| {
                *out = std::array::from_fn(|i| dist(y * 3 + x, i));
            });
            let mut expected = [0u8; 9];
            for y in 0..3 {
                let mut best = f32::INFINITY;
                // Viterbi breaks ties at the last pixel first, then walks
                // backward. Enumerate the left pixel as the low digit.
                for code in 0..n.pow(3) {
                    let mut row = expected;
                    let mut cost = 0.0;
                    for x in 0..3 {
                        let i = (code / n.pow(x as u32)) % n;
                        row[3 * y + x] = i as u8;
                        if x + y > 0 {
                            let (ctx, sym) = palette_color_ctx(&row, 3, y, x, n);
                            cost += 2.0 * costs[ctx][sym];
                        }
                        cost += dist(3 * y + x, i);
                    }
                    if cost < best {
                        best = cost;
                        expected = row;
                    }
                }
            }
            assert_eq!(got, expected, "n={n}");
        }
    }

    #[test]
    fn uv_viterbi_matches_nearest_at_zero_lambda() {
        let mut seed = 0xdead_beefu32;
        let mut rnd = || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed
        };
        let (w, h) = (16usize, 16usize);
        let mut costs = [[0f32; 8]; 5];
        for row in costs.iter_mut() {
            for c in row.iter_mut() {
                *c = 0.5 + (rnd() % 64) as f32 / 8.0;
            }
        }
        for n in 2..=8usize {
            let src_u: Vec<u16> = (0..w * h).map(|_| (rnd() % 32) as u16).collect();
            let src_v: Vec<u16> = (0..w * h).map(|_| (rnd() % 32) as u16).collect();
            let mut centers: Vec<(i32, i32)> = Vec::new();
            while centers.len() < n {
                let c = ((rnd() % 32) as i32, (rnd() % 32) as i32);
                if !centers.contains(&c) {
                    centers.push(c);
                }
            }
            centers.sort_unstable();
            let mut near = vec![0u8; w * h];
            crate::kmeans::uv_nearest_indices_scalar(&src_u, &src_v, w, 0, 0, w, h, &centers, &mut near);
            let mut vit = vec![0u8; w * h];
            viterbi_uv_palette_map(&mut vit, &src_u, &src_v, w, 0, 0, w, h, &centers, &costs, 0.0);
            assert_eq!(vit, near, "n={n}");
            let total = |map: &[u8], lam: f32| {
                let mut t = 0f32;
                for y in 0..1 {
                    for x in 0..w {
                        let (cu, cv) = centers[map[y * w + x] as usize];
                        let (eu, ev) = ((src_u[y * w + x] as i32 - cu) as f32, (src_v[y * w + x] as i32 - cv) as f32);
                        t += eu * eu + ev * ev;
                        if x > 0 || y > 0 {
                            let (ctx, sym) = palette_color_ctx(map, w, y, x, n);
                            t += lam * costs[ctx][sym];
                        }
                    }
                }
                t
            };
            viterbi_uv_palette_map(&mut vit[..w], &src_u, &src_v, w, 0, 0, w, 1, &centers, &costs, 40.0);
            assert!(total(&vit, 40.0) <= total(&near, 40.0) + 1e-2, "n={n}");
        }
    }
}
