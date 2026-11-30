//! Static canonical Huffman coding for the box stream.
//!
//! A box is eight small numbers, each with its own distribution, so each field
//! gets its own table and its own bit stream:
//!
//! 0 x0 - prev.x0 (mod 256)   1 x1-x0   2 y0 - prev.y0 (mod 256)  3 y1-y0
//! 4 z0 - prev.z0 (mod 256)   5 z1-z0   6 block id low byte        7 block id high
//!
//! Origins are delta-coded because the greedy scan emits boxes in z/x/y order.
//! Every table carries an escape symbol; a value the encoder never saw during
//! histogram collection is written as escape + 8 raw bits, so a table can
//! encode any byte and a bad corpus can never silently corrupt the archive.
//!
//! The tables are built once for the whole archive (257 bytes per table), not
//! per chunk: the box statistics are stationary across a world, and a per-chunk
//! table would cost more than it saved.

pub const FIELDS: usize = 8;

#[inline]
pub fn box_from_symbols(s: &[u8; FIELDS], prev: &crate::greedy::Box3) -> crate::greedy::Box3 {
    let x0 = (prev.x0 as u8).wrapping_add(s[0]) as u16;
    let y0 = (prev.y0 as u8).wrapping_add(s[2]) as u16;
    let z0 = (prev.z0 as u8).wrapping_add(s[4]) as u16;
    crate::greedy::Box3 {
        x0,
        x1: x0 + s[1] as u16,
        y0,
        y1: y0 + s[3] as u16,
        z0,
        z1: z0 + s[5] as u16,
        block: s[6] as u16 | ((s[7] as u16) << 8),
    }
}
pub const NSYM: usize = 257;
pub const ESC: usize = 256;
pub const MAXLEN: usize = 12;
pub const LUT_BITS: u32 = 8;
const LUT_SIZE: usize = 1 << LUT_BITS;

#[derive(Clone)]
pub struct Table {
    pub lens: [u8; NSYM],
    codes: [u16; NSYM],
    lut: Vec<u16>,
    first_code: [u32; MAXLEN + 1],
    first_rank: [u16; MAXLEN + 1],
    syms: [u16; NSYM],
    count: [u16; MAXLEN + 1],
    maxlen: u8,
}

impl Table {
    pub fn build(counts: &[u32; NSYM]) -> Table {
        let mut counts = *counts;
        counts[ESC] = counts[ESC].max(1);
        let present: Vec<usize> = (0..NSYM).filter(|&i| counts[i] > 0).collect();
        let lens = if present.len() == 1 {
            let mut l = [0u8; NSYM];
            l[present[0]] = 1;
            l
        } else {
            let mut shift = 0u32;
            loop {
                let l = huffman_lens(&counts, &present, shift);
                if !l.iter().any(|&x| x as usize > MAXLEN) {
                    break l;
                }
                shift += 1;
            }
        };
        Table::from_lens(lens)
    }

    pub fn from_lens(lens: [u8; NSYM]) -> Table {
        let mut t = Table {
            lens,
            codes: [0; NSYM],
            lut: vec![0; LUT_SIZE],
            first_code: [0; MAXLEN + 1],
            first_rank: [0; MAXLEN + 1],
            syms: [0; NSYM],
            count: [0; MAXLEN + 1],
            maxlen: 0,
        };
        t.finish();
        t
    }

    fn finish(&mut self) {
        let mut order: Vec<usize> = (0..NSYM).filter(|&i| self.lens[i] > 0).collect();
        order.sort_by_key(|&s| (self.lens[s], s));

        let mut code = 0u32;
        let mut prev = 0u8;
        for &s in &order {
            let len = self.lens[s];
            code <<= len - prev;
            self.codes[s] = code as u16;
            prev = len;
            code += 1;
        }
        self.maxlen = self.lens.iter().copied().max().unwrap_or(0);

        for l in 1..=MAXLEN {
            self.first_code[l] = 0;
            self.count[l] = 0;
        }
        for &s in &order {
            self.count[self.lens[s] as usize] += 1;
        }
        let mut acc = 0u32;
        for l in 1..=MAXLEN {
            self.first_code[l] = acc;
            acc = (acc + self.count[l] as u32) << 1;
        }
        for (rank, &s) in order.iter().enumerate() {
            self.syms[rank] = s as u16;
        }
        let mut cursor = 0u16;
        for l in 1..=MAXLEN {
            self.first_rank[l] = cursor;
            cursor += self.count[l];
        }
        for &s in &order {
            let len = self.lens[s] as u32;
            if len == 0 || len > LUT_BITS {
                continue;
            }
            let base = (self.codes[s] as usize) << (LUT_BITS - len);
            let span = 1usize << (LUT_BITS - len);
            let entry = ((len as u16) << 9) | s as u16;
            for i in 0..span {
                self.lut[base + i] = entry;
            }
        }
    }

    #[inline]
    fn in_table(&self, sym: usize) -> bool {
        self.lens[sym] != 0
    }
}

#[derive(Clone)]
pub struct Codebook {
    pub tables: Vec<Table>,
}

impl Codebook {
    pub fn build(counts: &[[u32; NSYM]; FIELDS]) -> Codebook {
        Codebook {
            tables: counts.iter().map(Table::build).collect(),
        }
    }

    pub fn from_lens(bytes: &[u8]) -> Option<Codebook> {
        if bytes.len() != FIELDS * NSYM {
            return None;
        }
        let mut tables = Vec::with_capacity(FIELDS);
        for k in 0..FIELDS {
            let mut lens = [0u8; NSYM];
            lens.copy_from_slice(&bytes[k * NSYM..(k + 1) * NSYM]);
            tables.push(Table::from_lens(lens));
        }
        Some(Codebook { tables })
    }

    pub fn lens_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(FIELDS * NSYM);
        for t in &self.tables {
            out.extend_from_slice(&t.lens);
        }
        out
    }
}

/// MSB-first bit writer.
pub struct BitWriter {
    out: Vec<u8>,
    acc: u64,
    have: u32,
}

impl BitWriter {
    fn new() -> Self {
        BitWriter {
            out: Vec::new(),
            acc: 0,
            have: 0,
        }
    }

    #[inline]
    fn put(&mut self, code: u32, len: u32) {
        if len == 0 {
            return;
        }
        self.acc = (self.acc << len) | (code as u64 & ((1u64 << len) - 1));
        self.have += len;
        while self.have >= 8 {
            self.have -= 8;
            self.out.push((self.acc >> self.have) as u8);
        }
    }

    fn finish(mut self) -> Vec<u8> {
        if self.have > 0 {
            self.out.push((self.acc << (8 - self.have)) as u8);
        }
        self.out
    }
}

pub struct BoxEncoder {
    streams: [BitWriter; FIELDS],
}

impl BoxEncoder {
    pub fn new() -> Self {
        BoxEncoder {
            streams: std::array::from_fn(|_| BitWriter::new()),
        }
    }

    /// Encode the eight symbol values produced by [`symbols`].
    pub fn put(&mut self, syms: &[u8; FIELDS], cb: &Codebook) {
        for k in 0..FIELDS {
            let s = syms[k] as usize;
            let t = &cb.tables[k];
            if t.in_table(s) {
                self.streams[k].put(t.codes[s] as u32, t.lens[s] as u32);
            } else {
                self.streams[k].put(t.codes[ESC] as u32, t.lens[ESC] as u32);
                self.streams[k].put(s as u32, 8);
            }
        }
    }

    pub fn finish(mut self) -> Vec<Vec<u8>> {
        let mut out = Vec::with_capacity(FIELDS);
        for w in &mut self.streams {
            out.push(std::mem::replace(w, BitWriter::new()).finish());
        }
        out
    }
}

#[inline]
pub fn symbols(b: &crate::greedy::Box3, prev: &crate::greedy::Box3) -> [u8; FIELDS] {
    [
        b.x0.wrapping_sub(prev.x0) as u8,
        (b.x1 - b.x0) as u8,
        b.y0.wrapping_sub(prev.y0) as u8,
        (b.y1 - b.y0) as u8,
        b.z0.wrapping_sub(prev.z0) as u8,
        (b.z1 - b.z0) as u8,
        (b.block & 0xff) as u8,
        (b.block >> 8) as u8,
    ]
}

struct BitReader<'a> {
    buf: &'a [u8],
    pos: usize,
    acc: u64,
    n: u32,
}

impl<'a> BitReader<'a> {
    fn new(buf: &'a [u8]) -> Self {
        BitReader {
            buf,
            pos: 0,
            acc: 0,
            n: 0,
        }
    }

    #[inline(always)]
    fn fill(&mut self) {
        if self.n <= 32 {
            if self.pos + 4 <= self.buf.len() {
                let w = u32::from_be_bytes([
                    self.buf[self.pos],
                    self.buf[self.pos + 1],
                    self.buf[self.pos + 2],
                    self.buf[self.pos + 3],
                ]) as u64;
                self.acc |= w << (32 - self.n);
                self.pos += 4;
                self.n += 32;
            } else {
                while self.n <= 56 && self.pos < self.buf.len() {
                    self.acc |= (self.buf[self.pos] as u64) << (56 - self.n);
                    self.pos += 1;
                    self.n += 8;
                }
            }
        }
    }

    #[inline(always)]
    fn peek(&mut self, k: u32) -> u32 {
        self.fill();
        if k == 0 {
            return 0;
        }
        (self.acc >> (64 - k)) as u32
    }

    #[inline(always)]
    fn consume(&mut self, k: u32) {
        self.acc <<= k;
        self.n = self.n.saturating_sub(k);
    }

    #[inline(always)]
    fn read_raw(&mut self, k: u32) -> u32 {
        let v = self.peek(k);
        self.consume(k);
        v
    }
}

#[inline(always)]
fn sym(r: &mut BitReader<'_>, t: &Table) -> usize {
    let e = t.lut[r.peek(LUT_BITS) as usize];
    let len = (e >> 9) as u32;
    if len != 0 {
        r.consume(len);
        let s = (e & 0x1ff) as usize;
        if s != ESC {
            return s;
        }
        return r.read_raw(8) as usize;
    }
    sym_slow(r, t)
}

#[inline(never)]
fn sym_slow(r: &mut BitReader<'_>, t: &Table) -> usize {
    let mut code = 0u32;
    for l in 1..=t.maxlen as u32 {
        code = (code << 1) | r.peek(1);
        r.consume(1);
        let idx = code as isize - t.first_code[l as usize] as isize;
        if idx >= 0 && (idx as usize) < t.count[l as usize] as usize {
            let rank = t.first_rank[l as usize] as usize + idx as usize;
            let s = t.syms[rank] as usize;
            if s == ESC {
                return r.read_raw(8) as usize;
            }
            return s;
        }
    }
    // A truncated stream: keep decoding as zero rather than panic. The archive
    // checksum/verification is what reports damage.
    0
}

pub struct BoxDecoder<'a> {
    readers: [BitReader<'a>; FIELDS],
}

impl<'a> BoxDecoder<'a> {
    pub fn new(streams: [&'a [u8]; FIELDS]) -> Self {
        BoxDecoder {
            readers: std::array::from_fn(|k| BitReader::new(streams[k])),
        }
    }

    #[inline]
    pub fn next(&mut self, prev: &crate::greedy::Box3, cb: &Codebook) -> crate::greedy::Box3 {
        let mut s = [0u8; FIELDS];
        for k in 0..FIELDS {
            s[k] = sym(&mut self.readers[k], &cb.tables[k]) as u8;
        }
        box_from_symbols(&s, prev)
    }
}

/// Huffman code lengths for `present` symbols, with weights shifted right by
/// `shift` (never below 1) to keep the tree shallow.
fn huffman_lens(counts: &[u32; NSYM], present: &[usize], shift: u32) -> [u8; NSYM] {
    use std::cmp::Reverse;
    use std::collections::BinaryHeap;
    let mut lens = [0u8; NSYM];
    let w = |s: usize| -> u64 { ((counts[s] as u64) >> shift).max(1) };

    let mut heap: BinaryHeap<Reverse<(u64, usize)>> = BinaryHeap::new();
    for &s in present {
        heap.push(Reverse((w(s), s)));
    }
    let mut parent = vec![usize::MAX; 2 * NSYM + 2];
    let mut next = NSYM;
    while heap.len() > 1 {
        let Reverse((wa, a)) = heap.pop().unwrap();
        let Reverse((wb, b)) = heap.pop().unwrap();
        parent[a] = next;
        parent[b] = next;
        heap.push(Reverse((wa + wb, next)));
        next += 1;
    }
    let root = heap.pop().unwrap().0 .1;
    for &s in present {
        let mut depth = 0u32;
        let mut n = s;
        while n != root {
            depth += 1;
            n = parent[n];
            if n == usize::MAX {
                depth = MAXLEN as u32 + 1;
                break;
            }
        }
        lens[s] = depth.min(255) as u8;
    }
    lens
}
