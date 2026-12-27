/*
 * // Copyright (c) Radzivon Bartoshyk 6/2026. All rights reserved.
 * //
 * // Redistribution and use in source and binary forms, with or without modification,
 * // are permitted provided that the following conditions are met:
 * //
 * // 1.  Redistributions of source code must retain the above copyright notice, this
 * // list of conditions and the following disclaimer.
 * //
 * // 2.  Redistributions in binary form must reproduce the above copyright notice,
 * // this list of conditions and the following disclaimer in the documentation
 * // and/or other materials provided with the distribution.
 * //
 * // 3.  Neither the name of the copyright holder nor the names of its
 * // contributors may be used to endorse or promote products derived from
 * // this software without specific prior written permission.
 * //
 * // THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * // AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * // IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
 * // DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
 * // FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
 * // DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
 * // SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
 * // CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
 * // OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 * // OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 */
const EC_PROB_SHIFT: u32 = 6;
const EC_MIN_PROB: u32 = 4;
const WINDOW_SIZE: i16 = 32; // ec_window = u32
const LOTS_OF_BITS: i16 = 0x4000;

#[allow(unused)]
pub(crate) fn uniform_icdf(n: usize) -> Vec<u16> {
    assert!(n >= 2);
    let mut cdf = vec![0u16; n + 1];
    for (i, slot) in cdf.iter_mut().take(n).enumerate() {
        let cumulative = ((i + 1) as u32 * 32768) / n as u32;
        *slot = (32768 - cumulative) as u16; // inverse; entry n-1 becomes 0
    }
    cdf[n] = 0; // counter
    cdf
}

/// AV1 / dav1d CDF adaptation. `cdf` is the inverse-form array (counter last).
pub(crate) fn update_cdf(cdf: &mut [u16], val: usize) {
    let nsymbs = cdf.len();
    let count = cdf[nsymbs - 1] as u32;
    let rate = 3 + (nsymbs >> 1).min(2) as u32 + (count >> 4);
    cdf[nsymbs - 1] = (count + 1 - (count >> 5)) as u16; // saturating counter
    for (i, dst) in cdf[..nsymbs - 1].iter_mut().enumerate() {
        if (i as u32) >= val as u32 {
            *dst -= *dst >> rate;
        } else {
            *dst += (32768 - *dst) >> rate;
        }
    }
}

/// Encode-side inverse of the spec's `inverse_recenter(r, v)`. Maps an absolute
/// value `v` in `0..n` to its recentred code so that values near the reference
/// `r` get small codes (spec 4.10.8). This is the exact inverse used by
/// `decode_unsigned_subexp_with_ref`.
pub(crate) fn recenter_finite(n: u32, r: u32, v: u32) -> u32 {
    // Mirror libaom's recenter_finite_nonneg.
    if (r << 1) <= n {
        recenter_nonneg(r, v)
    } else {
        recenter_nonneg(n - 1 - r, n - 1 - v)
    }
}

/// `recenter_nonneg(r, v)`: zig-zag the difference `v - r` around 0.
fn recenter_nonneg(r: u32, v: u32) -> u32 {
    if v > (r << 1) {
        v
    } else if v >= r {
        (v - r) << 1
    } else {
        ((r - v) << 1) - 1
    }
}

/// Spec `inverse_recenter(r, v)` — the decode-side inverse of `recenter_nonneg`.
pub(crate) fn inverse_recenter(r: u32, v: u32) -> u32 {
    if v > (r << 1) {
        v
    } else if (v & 1) != 0 {
        r - ((v + 1) >> 1)
    } else {
        r + (v >> 1)
    }
}

const TOKEN_TAG_SHIFT: u32 = 30;
const TOKEN_TAG_MASK: u32 = 3 << TOKEN_TAG_SHIFT;
const TOKEN_BOOL: u32 = 1 << TOKEN_TAG_SHIFT;
const TOKEN_GATHERED_PARTITION: u32 = 2 << TOKEN_TAG_SHIFT;
const TOKEN_NOUPDATE: u32 = 3 << TOKEN_TAG_SHIFT;

#[derive(Default)]
pub(crate) struct EntropyTokens {
    /// Two high tag bits select adaptive symbol, fixed boolean, gathered
    /// partition boolean, or non-adapting symbol. Payloads fit in 24 bits.
    pub(crate) ops: Vec<u32>,
    pub(crate) cdef_point: Option<u32>,
}

impl EntropyTokens {
    /// Estimated size in bits of this stream priced against the immutable
    /// `tables` (one copy per semantic slot, in `Cdfs::semantic_slots` order;
    /// no adaptation). Used by the trial-encode partition decision, so it
    /// must depend on nothing but the tokens and the decision snapshot.
    pub(crate) fn estimate_bits(&self, tables: &[Vec<u16>]) -> f32 {
        self.estimate_from(tables, 0, 0.0)
    }

    fn estimate_from(&self, tables: &[Vec<u16>], start: usize, mut bits: f32) -> f32 {
        let q = crate::cost::cost_q_table();
        let mass_bits =
            |p: i32| q[p.clamp(1, 32768) as usize] as f32 * crate::cost::COST_Q_SCALE_INV;
        for &token in &self.ops[start..] {
            let tag = token & TOKEN_TAG_MASK;
            if tag == 0 || tag == TOKEN_NOUPDATE {
                let cdf = ((token >> 8) & 0xffff) as usize;
                let s = (token & 0xff) as usize;
                bits += crate::cost::cdf_cost_with_table(&tables[cdf], s, q);
            } else if tag == TOKEN_BOOL {
                let f = ((token >> 1) & 0xffff) as i32;
                bits += mass_bits(if token & 1 != 0 { f } else { 32768 - f });
            } else {
                let cdf = ((token >> 2) & 0xffff) as usize;
                let top = token & 1 != 0;
                let split = token & 2 != 0;
                let p = i32::from(crate::coeffs::gather_split_prob_icdf(&tables[cdf], top));
                bits += mass_bits(if split { p } else { 32768 - p });
            }
        }
        bits
    }
}

/// Raw `store` ops with per-superblock `mark`s; replaying through a fresh
/// encoder reproduces the exact bytes while any recorded (fl, fh, nms) holds.
#[derive(Default)]
pub(crate) struct SymbolTrace {
    ops: Vec<u64>, // fl:[24..41) fh:[8..24) nms:[0..8)
    marks: Vec<u32>,
    /// Per superblock, the op offset of the AV1 `read_cdef()` point — right
    /// after the skip flag of the SB's first non-skip block — or `u32::MAX`
    /// when the SB is all-skip (no `cdef_idx` is signaled there).
    cdef_points: Vec<u32>,
}

impl SymbolTrace {
    #[inline]
    fn push(&mut self, fl: u32, fh: u32, nms: u32) {
        debug_assert!(fl <= 32768 && fh < 65536 && nms < 256);
        self.ops
            .push(((fl as u64) << 24) | ((fh as u64) << 8) | nms as u64);
    }

    pub(crate) fn mark(&mut self) {
        self.marks.push(self.ops.len() as u32);
        self.cdef_points.push(u32::MAX);
    }

    /// Record the current superblock's `read_cdef()` insertion point (first
    /// non-skip block). At most one per SB; later calls are ignored.
    pub(crate) fn cdef_mark(&mut self) {
        if let Some(p) = self.cdef_points.last_mut()
            && *p == u32::MAX
        {
            *p = self.ops.len() as u32;
        }
    }

    pub(crate) fn sb_count(&self) -> usize {
        self.marks.len()
    }

    /// All recorded ops (debug dumps).
    #[allow(unused)]
    pub(crate) fn ops(&self) -> &[u64] {
        &self.ops
    }

    /// Ops of superblock `i`: from its mark up to the next mark (or the end).
    pub(crate) fn sb_ops(&self, i: usize) -> &[u64] {
        let a = self.marks[i] as usize;
        let b = self
            .marks
            .get(i + 1)
            .map_or(self.ops.len(), |&m| m as usize);
        &self.ops[a..b]
    }

    /// Ops of superblock `i` split at its `read_cdef()` point: `(pre, Some(post))`
    /// when the SB carries a `cdef_idx`, `(all, None)` when it is all-skip.
    pub(crate) fn sb_ops_split(&self, i: usize) -> (&[u64], Option<&[u64]>) {
        let a = self.marks[i] as usize;
        let b = self
            .marks
            .get(i + 1)
            .map_or(self.ops.len(), |&m| m as usize);
        let p = self.cdef_points[i] as usize;
        if p == u32::MAX as usize {
            (&self.ops[a..b], None)
        } else {
            debug_assert!(a <= p && p <= b);
            (&self.ops[a..p], Some(&self.ops[p..b]))
        }
    }
}

pub(crate) struct OdEcEncoder {
    low: u32,
    rng: u16,
    cnt: i16,
    precarry: Vec<u16>,
    trace: Option<Box<SymbolTrace>>,
    semantic: Option<EntropyTokens>,
    /// Discard mode for wavefront capture workers: semantic operations are
    /// recorded, but `store` performs no range coding and grows no output.
    /// Bytes from a sink encoder are meaningless — never call `done()`
    /// expecting output.
    pub(crate) sink: bool,
    /// Whether `encode_symbol` mutates its CDF after coding the symbol.
    pub(crate) updating_cdf: bool,
}

impl Default for OdEcEncoder {
    fn default() -> Self {
        Self::new()
    }
}

impl OdEcEncoder {
    pub(crate) fn new() -> Self {
        OdEcEncoder {
            low: 0,
            rng: 0x8000,
            cnt: -9,
            precarry: Vec::new(),
            trace: None,
            semantic: None,
            sink: false,
            updating_cdf: true,
        }
    }

    pub(crate) fn with_updating_cdf(mut self, updating_cdf: bool) -> Self {
        self.updating_cdf = updating_cdf;
        self
    }

    /// Start recording every subsequent `store` into a fresh trace.
    pub(crate) fn begin_trace(&mut self) {
        self.trace = Some(Box::default());
    }

    /// Record a superblock boundary in the active trace (no-op otherwise).
    pub(crate) fn trace_mark(&mut self) {
        if let Some(t) = self.trace.as_mut() {
            t.mark();
        }
    }

    /// Record the current SB's `read_cdef()` insertion point (no-op without an
    /// active trace; at most one per SB).
    pub(crate) fn trace_cdef_mark(&mut self) {
        if let Some(t) = self.trace.as_mut() {
            t.cdef_mark();
        }
        if let Some(t) = self.semantic.as_mut()
            && t.cdef_point.is_none()
        {
            t.cdef_point = Some(t.ops.len() as u32);
        }
    }

    pub(crate) fn take_trace(&mut self) -> Option<Box<SymbolTrace>> {
        self.trace.take()
    }

    /// Tag each capture-worker CDF with its stable logical ID. Capture never
    /// consumes probability values, so the adaptation-counter word is free.
    pub(crate) fn set_semantic_cdfs(&mut self, cdfs: &[(*mut u16, usize)]) {
        for (i, &(ptr, len)) in cdfs.iter().enumerate() {
            debug_assert!(len > 0);
            // SAFETY: these slots belong exclusively to this worker tile.
            unsafe { *ptr.add(len - 1) = i as u16 };
        }
    }

    /// Reset the arithmetic sink and begin one superblock's semantic stream.
    /// The CDF registry is deliberately retained across cells.
    pub(crate) fn begin_semantic_sink(&mut self) {
        self.low = 0;
        self.rng = 0x8000;
        self.cnt = -9;
        self.precarry.clear();
        self.trace = None;
        self.semantic = Some(EntropyTokens::default());
        self.sink = true;
    }

    /// Price newly captured symbols in stream order. Continuing the same
    /// accumulator keeps the exact rounding of a single estimate_bits call.
    pub(crate) fn semantic_bits_since(
        &self,
        tables: &[Vec<u16>],
        cursor: &mut usize,
        bits: f32,
    ) -> f32 {
        let tokens = self
            .semantic
            .as_ref()
            .expect("semantic capture was not enabled");
        let bits = tokens.estimate_from(tables, *cursor, bits);
        *cursor = tokens.ops.len();
        bits
    }

    pub(crate) fn take_semantic(&mut self) -> EntropyTokens {
        self.semantic
            .take()
            .expect("semantic capture was not enabled")
    }

    /// A discard-only sink (e.g. CDF warmup) has no token stream.
    pub(crate) fn is_semantic_sink(&self) -> bool {
        self.sink && self.semantic.is_some()
    }

    /// Commit a nested trial captured with this sink's slot tags. The first
    /// CDEF marker belongs to the whole superblock, including earlier siblings.
    pub(crate) fn append_semantic(&mut self, tokens: &EntropyTokens) {
        debug_assert!(self.sink);
        let dst = self
            .semantic
            .as_mut()
            .expect("semantic capture was not enabled");
        if dst.cdef_point.is_none() {
            dst.cdef_point = tokens.cdef_point.map(|p| dst.ops.len() as u32 + p);
        }
        dst.ops.extend_from_slice(&tokens.ops);
    }

    /// Apply an unresolved capture stream to this encoder and the packer's
    /// live adaptive CDF slots.
    pub(crate) fn replay_semantic(
        &mut self,
        tokens: &EntropyTokens,
        cdfs: &mut [(*mut u16, usize)],
    ) {
        let split = tokens.cdef_point.map(|v| v as usize);
        for (i, &token) in tokens.ops.iter().enumerate() {
            if split == Some(i) {
                self.trace_cdef_mark();
            }
            if token & TOKEN_TAG_MASK == 0 {
                let cdf = ((token >> 8) & 0xffff) as usize;
                let symbol = (token & 0xff) as usize;
                let (ptr, len) = cdfs[cdf];
                // SAFETY: slots were collected from one live `Cdfs`
                // instance, its Vec allocations are not resized while
                // packing, and tokens are consumed strictly sequentially.
                let table = unsafe { std::slice::from_raw_parts_mut(ptr, len) };
                self.encode_symbol(symbol, table);
            } else if token & TOKEN_TAG_MASK == TOKEN_BOOL {
                let value = token & 1 != 0;
                let probability = ((token >> 1) & 0xffff) as u16;
                self.encode_bool(value, probability);
            } else if token & TOKEN_TAG_MASK == TOKEN_GATHERED_PARTITION {
                let cdf = ((token >> 2) & 0xffff) as usize;
                let top = token & 1 != 0;
                let split = token & 2 != 0;
                let (ptr, len) = cdfs[cdf];
                // SAFETY: same slot lifetime argument as the adaptive arm;
                // this operation reads but deliberately does not adapt it.
                let table = unsafe { std::slice::from_raw_parts(ptr, len) };
                let p = crate::coeffs::gather_split_prob_icdf(table, top);
                self.encode_bool(split, p);
            } else {
                let cdf = ((token >> 8) & 0xffff) as usize;
                let symbol = (token & 0xff) as usize;
                let (ptr, len) = cdfs[cdf];
                // SAFETY: same stable-slot contract; this arm deliberately
                // leaves the selected table unmodified.
                let table = unsafe { std::slice::from_raw_parts(ptr, len) };
                self.encode_symbol_noupdate(symbol, table);
            }
        }
        if split == Some(tokens.ops.len()) {
            self.trace_cdef_mark();
        }
    }

    /// Re-emit previously recorded ops through this encoder.
    pub(crate) fn replay(&mut self, ops: &[u64]) {
        for &op in ops {
            self.store(
                (op >> 24) as u32,
                ((op >> 8) & 0xffff) as u32,
                (op & 0xff) as u32,
            );
        }
    }

    /// Returns (low_addend, new_range) for cumulative freqs fl >= fh in Q15.
    #[inline]
    fn lr_compute(&self, fl: u32, fh: u32, nms: u32) -> (u32, u16) {
        let r = self.rng as u32;
        let mut u = (((r >> 8) * (fl >> EC_PROB_SHIFT)) >> (7 - EC_PROB_SHIFT)) + EC_MIN_PROB * nms;
        if fl >= 32768 {
            u = r;
        }
        let v =
            (((r >> 8) * (fh >> EC_PROB_SHIFT)) >> (7 - EC_PROB_SHIFT)) + EC_MIN_PROB * (nms - 1);
        (r - u, (u - v) as u16)
    }

    #[inline]
    fn store(&mut self, fl: u32, fh: u32, nms: u32) {
        if self.sink {
            return;
        }
        if let Some(t) = self.trace.as_mut() {
            t.push(fl, fh, nms);
        }
        let (l, r) = self.lr_compute(fl, fh, nms);
        let mut low = l + self.low;
        let mut c = self.cnt;
        let d = r.leading_zeros() as i16; // u16 range -> 0..=16
        let mut s = c + d;
        if s >= 0 {
            c += 16;
            let mut m: u32 = (1u32 << (c as u32)) - 1;
            if s >= 8 {
                self.precarry.push((low >> (c as u32)) as u16);
                low &= m;
                c -= 8;
                m >>= 8;
            }
            self.precarry.push((low >> (c as u32)) as u16);
            s = c + d - 24;
            low &= m;
        }
        self.low = low << (d as u32);
        self.rng = ((r as u32) << (d as u32)) as u16;
        self.cnt = s;
    }

    #[allow(unused)]
    pub(crate) fn enc_rng(&self) -> u16 {
        self.rng
    }
    pub(crate) fn encode_bool(&mut self, val: bool, f: u16) {
        if let Some(t) = self.semantic.as_mut() {
            t.ops.push(TOKEN_BOOL | ((f as u32) << 1) | val as u32);
            if self.sink {
                return;
            }
        }
        // equivalent to symbol(val, [f, 0]) with nms = 2 - val
        let s = val as u32;
        let cdf = [f as u32, 0u32];
        let nms = 2 - s;
        let fl = if s > 0 { cdf[(s - 1) as usize] } else { 32768 };
        let fh = cdf[s as usize];
        self.store(fl, fh, nms);
    }

    /// Encode an AV1 cropped-edge partition boolean whose probability is
    /// gathered from a live multi-symbol partition CDF without adapting it.
    /// `top` selects `split_or_horz` (content past the right midpoint) vs
    /// `split_or_vert`; `split` is the coded value (false = HORZ / VERT).
    pub(crate) fn encode_gathered_partition(&mut self, top: bool, split: bool, cdf: &[u16]) {
        if let Some(t) = self.semantic.as_mut() {
            let key = *cdf.last().expect("empty partition CDF");
            t.ops.push(
                TOKEN_GATHERED_PARTITION | ((key as u32) << 2) | ((split as u32) << 1) | top as u32,
            );
            if self.sink {
                return;
            }
        }
        let p = crate::coeffs::gather_split_prob_icdf(cdf, top);
        let s = split as u32;
        let fixed = [p as u32, 0u32];
        let nms = 2 - s;
        let fl = if s > 0 {
            fixed[(s - 1) as usize]
        } else {
            32768
        };
        let fh = fixed[s as usize];
        self.store(fl, fh, nms);
    }

    /// Encode `bits` raw bits of `value`, MSB first, with flat probability.
    #[allow(unused)]
    pub(crate) fn encode_literal(&mut self, value: u32, bits: u32) {
        for i in (0..bits).rev() {
            self.encode_bool((value >> i) & 1 == 1, 16384);
        }
    }

    /// Encode symbol `s` against an inverse-form `cdf` (NOT adapted).
    #[allow(unused)]
    pub(crate) fn encode_symbol_noupdate(&mut self, s: usize, cdf: &[u16]) {
        if let Some(t) = self.semantic.as_mut() {
            let key = *cdf.last().expect("empty non-adaptive CDF");
            t.ops.push(TOKEN_NOUPDATE | ((key as u32) << 8) | s as u32);
            if self.sink {
                return;
            }
        }
        let nms = (cdf.len() - s) as u32;
        let fl = if s > 0 { cdf[s - 1] as u32 } else { 32768 };
        let fh = cdf[s] as u32;
        self.store(fl, fh, nms);
    }

    /// Encode symbol `s`, then adapt `cdf` (dav1d-compatible).
    pub(crate) fn encode_symbol(&mut self, s: usize, cdf: &mut [u16]) {
        if let Some(t) = self.semantic.as_mut() {
            let key = *cdf.last().expect("empty adaptive CDF");
            debug_assert!(s < 256);
            t.ops.push(((key as u32) << 8) | s as u32);
            if self.sink {
                return;
            }
        }
        let nms = (cdf.len() - s) as u32;
        let fl = if s > 0 { cdf[s - 1] as u32 } else { 32768 };
        let fh = cdf[s] as u32;
        self.store(fl, fh, nms);
        if self.updating_cdf {
            update_cdf(cdf, s);
        }
    }

    /// `ns(n)` — non-symmetric flat coding of a value in `0..n` (spec 4.10.7).
    /// Uses `floor(log2(n))` or that+1 bits so the code is as short as possible.
    pub(crate) fn encode_ns(&mut self, v: u32, n: u32) {
        if n <= 1 {
            return;
        }
        let w = (32 - (n - 1).leading_zeros()).max(1); // ceil(log2(n)) bits max
        let m = (1u32 << w) - n;
        if v < m {
            // (w-1)-bit literal
            self.encode_literal(v, w - 1);
        } else {
            // w-bit literal of (v + m), MSB first
            let coded = v + m;
            // emit high w-1 bits then the low bit (matches spec NS read order)
            self.encode_literal(coded >> 1, w - 1);
            self.encode_bool((coded & 1) == 1, 16384);
        }
    }

    /// `decode_subexp(numSyms, k)` inverse: encode `v` in `0..num_syms` with the
    /// sub-exponential scheme (spec 4.10.6). `k` is the initial exponent; Wiener
    /// taps use per-tap `k` from `Wiener_Taps_K`, not a fixed 3.
    pub(crate) fn encode_subexp(&mut self, v: u32, num_syms: u32, k: u32) {
        let mut i = 0u32;
        let mut mk = 0u32;
        loop {
            let b2 = if i != 0 { k + i - 1 } else { k };
            let a = 1u32 << b2;
            if num_syms <= mk + 3 * a {
                // final: ns(numSyms - mk) of (v - mk)
                self.encode_ns(v - mk, num_syms - mk);
                return;
            } else if v < mk + a {
                // subexp_more_bits = 0, then b2-bit literal of (v - mk)
                self.encode_bool(false, 16384);
                self.encode_literal(v - mk, b2);
                return;
            } else {
                // subexp_more_bits = 1, advance
                self.encode_bool(true, 16384);
                i += 1;
                mk += a;
            }
        }
    }

    /// `decode_unsigned_subexp_with_ref(mx, k, r)` inverse. Encodes `v` in
    /// `0..mx` relative to reference `r` (spec 4.10.8).
    pub(crate) fn encode_unsigned_subexp_with_ref(&mut self, v: u32, mx: u32, k: u32, r: u32) {
        // The spec recentres v around r so small deltas are cheap, then codes
        // the recentred value with encode_subexp over `mx` symbols.
        let recentered = recenter_finite(mx, r, v);
        self.encode_subexp(recentered, mx, k);
    }

    /// `decode_signed_subexp_with_ref(low, high, k, r)` inverse. Encodes `v` in
    /// `[low, high)` relative to reference `r`.
    pub(crate) fn encode_signed_subexp_with_ref(
        &mut self,
        v: i32,
        low: i32,
        high: i32,
        k: u32,
        r: i32,
    ) {
        let x = (v - low) as u32;
        let mx = (high - low) as u32;
        let rr = (r - low) as u32;
        self.encode_unsigned_subexp_with_ref(x, mx, k, rr);
    }

    /// Flush and return the coded bytes.
    pub(crate) fn done(mut self) -> Vec<u8> {
        let l = self.low;
        let mut c = self.cnt;
        let mut s = 10i16;
        let m: u32 = 0x3FFF;
        let mut e: u32 = ((l + m) & !m) | (m + 1);
        s += c;
        if s > 0 {
            let mut n: u32 = (1u32 << ((c + 16) as u32)) - 1;
            loop {
                self.precarry.push((e >> ((c + 16) as u32)) as u16);
                e &= n;
                s -= 8;
                c -= 8;
                n >>= 8;
                if s <= 0 {
                    break;
                }
            }
        }
        // Carry propagation from the precarry buffer into output bytes.
        let mut carry = 0u32;
        let mut offs = self.precarry.len();
        let mut out = vec![0u8; offs];
        while offs > 0 {
            offs -= 1;
            carry += self.precarry[offs] as u32;
            out[offs] = carry as u8;
            carry >>= 8;
        }
        out
    }
}

#[allow(unused)]
pub(crate) struct OdEcDecoder<'a> {
    buf: &'a [u8],
    bptr: usize,
    dif: u32,
    rng: u16,
    cnt: i16,
}

#[allow(unused)]
impl<'a> OdEcDecoder<'a> {
    pub(crate) fn new(buf: &'a [u8]) -> Self {
        let mut r = OdEcDecoder {
            buf,
            bptr: 0,
            dif: (1u32 << (WINDOW_SIZE - 1)) - 1,
            rng: 0x8000,
            cnt: -15,
        };
        r.refill();
        r
    }

    fn refill(&mut self) {
        let mut s = WINDOW_SIZE - 9 - (self.cnt + 15);
        while s >= 0 && self.bptr < self.buf.len() {
            self.dif ^= (self.buf[self.bptr] as u32) << (s as u32);
            self.cnt += 8;
            s -= 8;
            self.bptr += 1;
        }
        if self.bptr >= self.buf.len() {
            self.cnt = LOTS_OF_BITS;
        }
    }

    fn normalize(&mut self, dif: u32, rng: u32) {
        let d = rng.leading_zeros() as i16 - 16; // rng <= 0xFFFF -> 0..=16
        self.cnt -= d;
        self.dif = ((dif + 1) << (d as u32)) - 1;
        self.rng = (rng << (d as u32)) as u16;
        if self.cnt < 0 {
            self.refill();
        }
    }

    #[allow(unused)]
    pub(crate) fn rng_dbg(&self) -> u16 {
        self.rng
    }
    pub(crate) fn decode_bool(&mut self, f: u16) -> bool {
        let r = self.rng as u32;
        let v = (((r >> 8) * (f as u32 >> EC_PROB_SHIFT)) >> (7 - EC_PROB_SHIFT)) + EC_MIN_PROB;
        let vw = v << ((WINDOW_SIZE - 16) as u32);
        let (dif, rng, ret) = if self.dif >= vw {
            (self.dif - vw, r - v, false)
        } else {
            (self.dif, v, true)
        };
        self.normalize(dif, rng);
        ret
    }

    pub(crate) fn decode_literal(&mut self, bits: u32) -> u32 {
        let mut v = 0u32;
        for _ in 0..bits {
            v = (v << 1) | self.decode_bool(16384) as u32;
        }
        v
    }

    /// `ns(n)` decode (spec 4.10.7).
    pub(crate) fn decode_ns(&mut self, n: u32) -> u32 {
        if n <= 1 {
            return 0;
        }
        let w = (32 - (n - 1).leading_zeros()).max(1);
        let m = (1u32 << w) - n;
        let v = self.decode_literal(w - 1);
        if v < m {
            v
        } else {
            let extra = self.decode_bool(16384) as u32;
            (v << 1) - m + extra
        }
    }

    /// `decode_subexp(numSyms, k)` (spec 4.10.6).
    pub(crate) fn decode_subexp(&mut self, num_syms: u32, k: u32) -> u32 {
        let mut i = 0u32;
        let mut mk = 0u32;
        loop {
            let b2 = if i != 0 { k + i - 1 } else { k };
            let a = 1u32 << b2;
            if num_syms <= mk + 3 * a {
                return self.decode_ns(num_syms - mk) + mk;
            } else if self.decode_bool(16384) {
                i += 1;
                mk += a;
            } else {
                return self.decode_literal(b2) + mk;
            }
        }
    }

    pub(crate) fn decode_unsigned_subexp_with_ref(&mut self, mx: u32, k: u32, r: u32) -> u32 {
        let v = self.decode_subexp(mx, k);
        if (r << 1) <= mx {
            inverse_recenter(r, v)
        } else {
            mx - 1 - inverse_recenter(mx - 1 - r, v)
        }
    }

    pub(crate) fn decode_signed_subexp_with_ref(
        &mut self,
        low: i32,
        high: i32,
        k: u32,
        r: i32,
    ) -> i32 {
        let x = self.decode_unsigned_subexp_with_ref((high - low) as u32, k, (r - low) as u32);
        x as i32 + low
    }

    pub(crate) fn decode_symbol_noupdate(&mut self, cdf: &[u16]) -> usize {
        let r = self.rng as u32;
        let n = cdf.len() as u32 - 1;
        let c = self.dif >> ((WINDOW_SIZE - 16) as u32);
        let mut ret = 0usize;
        let mut u = r;
        let mut v = ((r >> 8) * (cdf[0] as u32 >> EC_PROB_SHIFT)) >> (7 - EC_PROB_SHIFT);
        v += EC_MIN_PROB * n;
        while c < v {
            u = v;
            ret += 1;
            v = ((r >> 8) * (cdf[ret] as u32 >> EC_PROB_SHIFT)) >> (7 - EC_PROB_SHIFT);
            v += EC_MIN_PROB * (n - ret as u32);
        }
        let new_dif = self.dif - (v << ((WINDOW_SIZE - 16) as u32));
        self.normalize(new_dif, u - v);
        ret
    }

    pub(crate) fn decode_symbol(&mut self, cdf: &mut [u16]) -> usize {
        let s = self.decode_symbol_noupdate(cdf);
        update_cdf(cdf, s);
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
    }

    #[test]
    fn nested_semantic_capture_matches_direct_cdef_offsets() {
        for parent_mark in [false, true] {
            for child_mark in [None, Some(0), Some(1), Some(2)] {
                let prefix = |enc: &mut OdEcEncoder| {
                    enc.begin_semantic_sink();
                    enc.encode_bool(true, 16384);
                    if parent_mark {
                        enc.trace_cdef_mark();
                    }
                    enc.encode_bool(false, 8192);
                };
                let child = |enc: &mut OdEcEncoder| {
                    let mut cdf = [24000, 12000, 0, 7]; // tagged slot 7
                    if child_mark == Some(0) {
                        enc.trace_cdef_mark();
                    }
                    enc.encode_symbol(2, &mut cdf);
                    if child_mark == Some(1) {
                        enc.trace_cdef_mark();
                    }
                    enc.encode_symbol_noupdate(1, &cdf);
                    if child_mark == Some(2) {
                        enc.trace_cdef_mark();
                    }
                };
                let mut enc = OdEcEncoder::new();
                prefix(&mut enc);
                child(&mut enc);
                let direct = enc.take_semantic();

                enc.begin_semantic_sink();
                child(&mut enc);
                let tokens = enc.take_semantic();
                prefix(&mut enc);
                enc.append_semantic(&tokens);
                let nested = enc.take_semantic();
                assert_eq!(nested.ops, direct.ops);
                assert_eq!(nested.cdef_point, direct.cdef_point);
            }
        }
    }

    #[test]
    fn gathered_partition_cost_matches_boolean() {
        let mut enc = OdEcEncoder::new();
        // Use distinct slots so reading the split bit as part of the slot
        // changes the estimated mass. The last word holds the slot number.
        let tables = vec![
            vec![
                30000, 29000, 28000, 25000, 23000, 19000, 15000, 11000, 9000, 0, 0,
            ],
            vec![
                32000, 31000, 30000, 20000, 15000, 12000, 8000, 6000, 3000, 0, 1,
            ],
        ];
        for table in &tables {
            for top in [false, true] {
                let p = crate::coeffs::gather_split_prob_icdf(table, top);
                for split in [false, true] {
                    enc.begin_semantic_sink();
                    enc.encode_gathered_partition(top, split, table);
                    let gathered = enc.take_semantic().estimate_bits(&tables);
                    enc.begin_semantic_sink();
                    enc.encode_bool(split, p);
                    assert_eq!(gathered, enc.take_semantic().estimate_bits(&tables));
                }
            }
        }
    }

    #[test]
    fn bool_roundtrip_reference_case() {
        // Mirrors rav1e's own booleans() test.
        let mut w = OdEcEncoder::new();
        for &(v, f) in &[
            (false, 1u16),
            (true, 2),
            (false, 3),
            (true, 1),
            (true, 2),
            (false, 3),
        ] {
            w.encode_bool(v, f);
        }
        let b = w.done();
        let mut r = OdEcDecoder::new(&b);
        for &(v, f) in &[
            (false, 1u16),
            (true, 2),
            (false, 3),
            (true, 1),
            (true, 2),
            (false, 3),
        ] {
            assert_eq!(r.decode_bool(f), v);
        }
    }

    #[test]
    fn subexp_with_ref_roundtrip() {
        // Wiener tap ranges: (min, max, mid, k) per coded tap, both axes.
        let ranges = [
            (-5i32, 11i32, 3i32, 1u32),
            (-23, 9, -7, 2),
            (-17, 47, 15, 3),
        ];
        let mut rng = Rng(123);
        let mut enc = OdEcEncoder::new();
        let mut cases = Vec::new();
        for _ in 0..20_000 {
            let idx = (rng.next() % 3) as usize;
            let (lo, hi, mid, k) = ranges[idx];
            let span = (hi - lo) as u64;
            let v = lo + (rng.next() % span) as i32;
            let r = mid;
            enc.encode_signed_subexp_with_ref(v, lo, hi, k, r);
            cases.push((v, lo, hi, k, r));
        }
        let bytes = enc.done();
        let mut dec = OdEcDecoder::new(&bytes);
        for (v, lo, hi, k, r) in cases {
            assert_eq!(dec.decode_signed_subexp_with_ref(lo, hi, k, r), v);
        }
    }

    #[test]
    fn literal_roundtrip() {
        let mut rng = Rng(7);
        let mut enc = OdEcEncoder::new();
        let mut vals = Vec::new();
        for _ in 0..20_000 {
            let bits = 1 + (rng.next() % 16) as u32;
            let v = (rng.next() as u32) & ((1u32 << bits) - 1);
            vals.push((v, bits));
            enc.encode_literal(v, bits);
        }
        let bytes = enc.done();
        let mut dec = OdEcDecoder::new(&bytes);
        for (v, bits) in vals {
            assert_eq!(dec.decode_literal(bits), v);
        }
    }

    #[test]
    fn fixed_cdf_symbol_roundtrip() {
        let cdf = uniform_icdf(5);
        let mut rng = Rng(99);
        let syms: Vec<usize> = (0..20_000).map(|_| (rng.next() % 5) as usize).collect();
        let mut enc = OdEcEncoder::new();
        for &s in &syms {
            enc.encode_symbol_noupdate(s, &cdf);
        }
        let bytes = enc.done();
        let mut dec = OdEcDecoder::new(&bytes);
        for &s in &syms {
            assert_eq!(dec.decode_symbol_noupdate(&cdf), s);
        }
    }

    #[test]
    fn adaptive_symbol_roundtrip() {
        // Skewed source so adaptation moves the CDF; enc/dec must stay in sync.
        let mut rng = Rng(0xBADC0DE);
        let n = 8;
        let syms: Vec<usize> = (0..60_000)
            .map(|_| {
                let r = rng.next() % 100;
                if r < 60 {
                    0
                } else if r < 80 {
                    1
                } else {
                    (2 + r % (n as u64 - 2)) as usize
                }
            })
            .collect();

        let mut enc = OdEcEncoder::new();
        let mut cdf_e = uniform_icdf(n);
        for &s in &syms {
            enc.encode_symbol(s, &mut cdf_e);
        }
        let bytes = enc.done();

        let mut dec = OdEcDecoder::new(&bytes);
        let mut cdf_d = uniform_icdf(n);
        for &s in &syms {
            assert_eq!(dec.decode_symbol(&mut cdf_d), s);
        }
        // Both sides must have evolved the CDF identically.
        assert_eq!(cdf_e, cdf_d);
    }

    #[test]
    fn mixed_stream_roundtrip() {
        let mut enc = OdEcEncoder::new();
        let mut cdf_e = uniform_icdf(4);
        enc.encode_symbol(2, &mut cdf_e);
        enc.encode_bool(true, 10000);
        enc.encode_literal(0b1101, 4);
        enc.encode_symbol(0, &mut cdf_e);
        enc.encode_literal(0x2A, 6);
        let bytes = enc.done();

        let mut dec = OdEcDecoder::new(&bytes);
        let mut cdf_d = uniform_icdf(4);
        assert_eq!(dec.decode_symbol(&mut cdf_d), 2);
        assert!(dec.decode_bool(10000));
        assert_eq!(dec.decode_literal(4), 0b1101);
        assert_eq!(dec.decode_symbol(&mut cdf_d), 0);
        assert_eq!(dec.decode_literal(6), 0x2A);
    }
}
