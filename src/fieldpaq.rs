//! Field-aware PAQ-style coders for the predictable skeleton fields.
//!
//! The generic skeleton coder treats the concatenated NBT bytes as one flat
//! stream (`paq::encode_stream`) or hands them to xz. Three of the eight
//! skeleton categories are much more structured than their bytes suggest:
//!
//! * **palette** -- one `block_states` compound per section: a tiny fixed set
//!   of keys, a palette list of block-state names/properties, and the voxel
//!   sentinel. The names repeat across sections, chunks and regions.
//! * **biomes** -- a `palette` list of biome names plus a bit-packed 4x4x4
//!   index array that is mostly long runs of one biome id.
//! * **other NBT / block entities / entities** -- named tags with a small key
//!   alphabet, repeated type/length prefixes and repeated value strings.
//!
//! Each of those gets its own coder here:
//!
//! * a **global string dictionary**: the first occurrence of a name, key or
//!   type string is stored as a literal (compressed later by the PAQ byte
//!   model with its match model), every repeat is a dictionary id;
//! * a **token model**: tag types, key ids, list/array lengths and dictionary
//!   decisions are range-coded with adaptive bit contexts, not shipped as raw
//!   bytes;
//! * a **block-state entry model** (`block_states.palette`): each entry is
//!   classified as one of the recognised shapes (bare name, `{"" : name}`,
//!   `id`/`properties`, `Name`/`Properties`) so the exact on-disk shape and
//!   property order are reconstructed;
//! * a **biome id model**: run-length coding with a neighbour prediction from
//!   the previous array at the same cell, plus bit-coded residuals with
//!   left-neighbour contexts;
//! * the **literal bytes** (first-seen strings and numeric payloads) go
//!   through [`crate::paq::encode_stream`], the byte PAQ with the match model.
//!
//! The archive layout of one field stream is
//!
//! ```text
//! "FPA1" | mode | varint(struct_len) | struct | varint(literal_len) | paq(literals)
//! ```
//!
//! Both sides rebuild the *parsed* NBT tree and serialize it with
//! `nbt::write`, which is byte-exact for key order, list element types and
//! compound names. If a stream cannot be parsed as NBT, `encode` returns an
//! error and the caller falls back to xz -- this module never changes bytes.

use std::collections::HashMap;

use crate::nbt::{self, Document, Tag};
use crate::paq::{self, RangeDecoder, RangeEncoder};

const MAGIC: &[u8; 4] = b"FPA1";

const MODE_PALETTE: u8 = 0;
const MODE_BIOMES: u8 = 1;
const MODE_DOC: u8 = 2;
const MODE_TAGS: u8 = 3;
/// Named-tag stream interleaved with top-level `TAG_End` bytes. The `other`
/// skeleton category drops the document header and keeps the root compound's
/// closing end marker after each chunk's remaining fields.
const MODE_TAG_STREAM: u8 = 4;

// Token kinds. Mixed into every context hash so the streams cannot pollute
// each other's statistics.
const K_TYPE: u32 = 1;
const K_KEY: u32 = 2;
const K_STR: u32 = 3;
const K_ELEM: u32 = 4;
const K_LISTLEN: u32 = 5;
const K_LEN: u32 = 6;
const K_BLOCK: u32 = 7;
const K_PROPKEY: u32 = 8;
const K_PROPVAL: u32 = 9;
const K_SHAPE: u32 = 10;
const K_MARK: u32 = 11;
const K_BIOME_PAL: u32 = 12;
const K_BIOME_PRED: u32 = 13;
const K_BIOME_VAL: u32 = 14;
const K_BIOME_RUN: u32 = 15;
const K_PROPLEN: u32 = 16;
const K_TAGCOUNT: u32 = 17;
const K_MATCH: u32 = 18;
const K_ITEM: u32 = 19;

const SUB_HIT: u64 = 1 << 28;
const SUB_UNARY: u64 = 1 << 32;
const SUB_BITS: u64 = 1 << 44;

// Block-state entry shapes recognised by the palette model.
const SHAPE_BARE: u32 = 0;
const SHAPE_EMPTY: u32 = 1;
const SHAPE_ID: u32 = 2;
const SHAPE_ID_PROPS: u32 = 3;
const SHAPE_NAME: u32 = 4;
const SHAPE_NAME_PROPS: u32 = 5;
const SHAPE_OTHER: u32 = 6;

const TABLE_BITS: u32 = 20;
const TABLE_SIZE: usize = 1 << TABLE_BITS;
const RATE_SHIFT: i32 = 4;

/// Which field-aware coder a benchmark stream is eligible for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// `block_states` named-tag sequence with the block-state entry model.
    Palette,
    /// `biomes` named-tag sequence with the biome id model.
    Biomes,
    /// Generic NBT token model (document or named-tag stream, auto-detected).
    Nbt,
}

// ---------------------------------------------------------------------------
// Adaptive bit model shared by the token stream

struct Adaptive {
    probs: Vec<u16>,
}

impl Adaptive {
    fn new() -> Self {
        Adaptive {
            probs: vec![2048u16; TABLE_SIZE],
        }
    }

    #[inline]
    fn index(kind: u32, ctx: u64, sub: u64) -> usize {
        let mut h = ctx.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        h ^= (kind as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F);
        h ^= sub.wrapping_mul(0x1656_67B1_9E37_79F9);
        h = h.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        ((h >> 24) as usize) & (TABLE_SIZE - 1)
    }

    #[inline]
    fn train(&mut self, idx: usize, bit: u8) {
        let cur = self.probs[idx] as i32;
        let target = if bit == 0 { 4096 } else { 0 };
        let next = cur + ((target - cur) >> RATE_SHIFT);
        self.probs[idx] = next.clamp(1, 4095) as u16;
    }
}

/// One global string dictionary shared by keys, names, block states and
/// property strings. Entries are added in first-seen order on both sides, so
/// only the first occurrence costs literal bytes.
#[derive(Default)]
struct StrDict {
    list: Vec<String>,
    map: HashMap<String, u32>,
}

impl StrDict {
    fn id_of(&self, s: &str) -> Option<u32> {
        self.map.get(s).copied()
    }

    fn insert(&mut self, s: &str) -> u32 {
        if let Some(&id) = self.map.get(s) {
            return id;
        }
        let id = self.list.len() as u32;
        self.list.push(s.to_string());
        self.map.insert(s.to_string(), id);
        id
    }
}

/// Depth/key context so the same tag type at different places in the tree
/// does not share one probability.
fn child_ctx(parent: u64, name: &str) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64 ^ parent;
    for &b in name.as_bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x100_0000_01b3);
    }
    h
}

fn list_item_ctx(ctx: u64, i: usize) -> u64 {
    ctx ^ (i as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15)
}

fn prop_ctx(ctx: u64, i: usize) -> u64 {
    ctx ^ (i as u64 + 1).wrapping_mul(0xD6E8_FEB8_6659_FD93)
}

enum TagItem {
    End,
    Tag(String, Tag),
}

/// Parse named tags while allowing top-level `TAG_End` bytes between them.
fn parse_tag_items(data: &[u8]) -> Result<Vec<TagItem>, String> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    while pos < data.len() {
        if data[pos] == nbt::TAG_END {
            pos += 1;
            out.push(TagItem::End);
        } else {
            let (name, tag) = nbt::parse_named(data, &mut pos).map_err(|e| e.to_string())?;
            out.push(TagItem::Tag(name, tag));
        }
    }
    Ok(out)
}

fn payload_key(tag: &Tag) -> Vec<u8> {
    let mut key = Vec::with_capacity(16);
    key.push(tag.type_id());
    nbt::write_payload(&mut key, tag);
    key
}

/// Count cap: no NBT count can exceed the whole serialized document.
fn count_cap(raw_len: usize, v: u32) -> Result<usize, String> {
    let n = v as usize;
    if n > raw_len + 1 {
        Err("declared count exceeds stream length".into())
    } else {
        Ok(n)
    }
}

// ---------------------------------------------------------------------------
// Encoder

struct FieldEnc {
    rc: RangeEncoder,
    model: Adaptive,
    dict: StrDict,
    /// Exact-payload match model: repeated named-tag payloads (whole section
    /// palettes, whole biomes blocks, repeated entity subtrees) are coded as
    /// an id instead of being tokenized again.
    match_map: HashMap<Vec<u8>, u32>,
    lits: Vec<u8>,
    biome_last: Vec<u32>,
}

impl FieldEnc {
    fn new() -> Self {
        FieldEnc {
            rc: RangeEncoder::new(),
            model: Adaptive::new(),
            dict: StrDict::default(),
            match_map: HashMap::new(),
            lits: Vec::new(),
            biome_last: Vec::new(),
        }
    }

    #[inline]
    fn bit(&mut self, kind: u32, ctx: u64, sub: u64, bit: u8) {
        let idx = Adaptive::index(kind, ctx, sub);
        let p = self.model.probs[idx] as i32;
        self.rc.encode(bit, p);
        self.model.train(idx, bit);
    }

    /// Elias-gamma style integer: unary length of `floor(log2(v + 1))` then
    /// the value bits, every bit carrying its own adaptive context.
    fn uint(&mut self, kind: u32, ctx: u64, v: u32) {
        let x = (v as u64) + 1;
        let n = 63 - x.leading_zeros() as u64;
        for i in 0..n {
            self.bit(kind, ctx, SUB_UNARY + i, 1);
        }
        self.bit(kind, ctx, SUB_UNARY + n, 0);
        for i in 0..n {
            let b = ((x >> (n - 1 - i)) & 1) as u8;
            self.bit(kind, ctx, SUB_BITS + i, b);
        }
    }

    fn enc_str(&mut self, kind: u32, ctx: u64, s: &str) {
        match self.dict.id_of(s) {
            Some(id) => {
                self.bit(kind, ctx, SUB_HIT, 1);
                self.uint(kind, ctx ^ 0xA5A5_5A5A, id);
            }
            None => {
                self.bit(kind, ctx, SUB_HIT, 0);
                self.uint(kind, ctx ^ 0x5A5A_A5A5, s.len() as u32);
                self.lits.extend_from_slice(s.as_bytes());
                self.dict.insert(s);
            }
        }
    }

    fn enc_bytes(&mut self, bytes: &[u8]) {
        self.lits.extend_from_slice(bytes);
    }

    fn enc_type(&mut self, ctx: u64, ty: u8) {
        self.uint(K_TYPE, ctx, ty as u32);
    }

    // -- payload ----------------------------------------------------------

    fn enc_payload(&mut self, tag: &Tag, ctx: u64) {
        match tag {
            Tag::Byte(v) => self.enc_bytes(&[*v as u8]),
            Tag::Short(v) => self.enc_bytes(&v.to_be_bytes()),
            Tag::Int(v) => self.enc_bytes(&v.to_be_bytes()),
            Tag::Long(v) => self.enc_bytes(&v.to_be_bytes()),
            Tag::Float(v) => self.enc_bytes(&v.to_be_bytes()),
            Tag::Double(v) => self.enc_bytes(&v.to_be_bytes()),
            Tag::ByteArray(v) => {
                self.uint(K_LEN, ctx, v.len() as u32);
                let bytes: Vec<u8> = v.iter().map(|b| *b as u8).collect();
                self.enc_bytes(&bytes);
            }
            Tag::Str(s) => self.enc_str(K_STR, ctx, s),
            Tag::List { elem_type, items } => {
                self.uint(K_ELEM, ctx, *elem_type as u32);
                self.uint(K_LISTLEN, ctx, items.len() as u32);
                for (i, item) in items.iter().enumerate() {
                    self.enc_payload(item, list_item_ctx(ctx, i));
                }
            }
            Tag::Compound(items) => self.enc_compound(items, ctx),
            Tag::IntArray(v) => {
                self.uint(K_LEN, ctx, v.len() as u32);
                let mut buf = Vec::with_capacity(v.len() * 4);
                for x in v {
                    buf.extend_from_slice(&x.to_be_bytes());
                }
                self.enc_bytes(&buf);
            }
            Tag::LongArray(v) => {
                self.uint(K_LEN, ctx, v.len() as u32);
                let mut buf = Vec::with_capacity(v.len() * 8);
                for x in v {
                    buf.extend_from_slice(&x.to_be_bytes());
                }
                self.enc_bytes(&buf);
            }
        }
    }

    fn enc_compound(&mut self, items: &[(String, Tag)], ctx: u64) {
        for (key, value) in items {
            self.enc_type(ctx, value.type_id());
            self.enc_str(K_KEY, ctx, key);
            self.enc_payload(value, child_ctx(ctx, key));
        }
        self.enc_type(ctx, nbt::TAG_END);
    }

    // -- doc / named-tag streams -----------------------------------------

    fn enc_doc(&mut self, doc: &Document) {
        self.enc_type(0, doc.root.type_id());
        self.enc_str(K_KEY, 0, &doc.root_name);
        self.enc_payload(&doc.root, child_ctx(0, &doc.root_name));
    }

    fn enc_tags(&mut self, tags: &[(String, Tag)]) {
        self.uint(K_TAGCOUNT, 0, tags.len() as u32);
        for (name, tag) in tags {
            self.enc_type(0, tag.type_id());
            self.enc_str(K_KEY, 0, name);
            let ctx = child_ctx(0, name);
            let key = payload_key(tag);
            if let Some(id) = self.match_map.get(&key).copied() {
                self.bit(K_MATCH, ctx, SUB_HIT, 1);
                self.uint(K_MATCH, ctx ^ 0x9E37_79B9, id);
                continue;
            }
            self.bit(K_MATCH, ctx, SUB_HIT, 0);
            self.enc_payload(tag, ctx);
            let id = self.match_map.len() as u32;
            self.match_map.insert(key, id);
        }
    }

    fn enc_tag_stream(&mut self, items: &[TagItem]) {
        self.uint(K_TAGCOUNT, 0, items.len() as u32);
        for item in items {
            match item {
                TagItem::End => self.bit(K_ITEM, 0, 0, 0),
                TagItem::Tag(name, tag) => {
                    self.bit(K_ITEM, 0, 0, 1);
                    self.enc_type(0, tag.type_id());
                    self.enc_str(K_KEY, 0, name);
                    let ctx = child_ctx(0, name);
                    let key = payload_key(tag);
                    if let Some(id) = self.match_map.get(&key).copied() {
                        self.bit(K_MATCH, ctx, SUB_HIT, 1);
                        self.uint(K_MATCH, ctx ^ 0x9E37_79B9, id);
                        continue;
                    }
                    self.bit(K_MATCH, ctx, SUB_HIT, 0);
                    self.enc_payload(tag, ctx);
                    let id = self.match_map.len() as u32;
                    self.match_map.insert(key, id);
                }
            }
        }
    }

    fn enc_palette_tags(&mut self, tags: &[(String, Tag)]) {
        self.uint(K_TAGCOUNT, 0, tags.len() as u32);
        for (name, tag) in tags {
            self.enc_named_palette(name, tag);
        }
    }

    fn enc_named_palette(&mut self, name: &str, tag: &Tag) {
        self.enc_type(0, tag.type_id());
        self.enc_str(K_KEY, 0, name);
        let ctx = child_ctx(0, name);
        let key = payload_key(tag);
        if let Some(id) = self.match_map.get(&key).copied() {
            self.bit(K_MATCH, ctx, SUB_HIT, 1);
            self.uint(K_MATCH, ctx ^ 0x9E37_79B9, id);
            return;
        }
        self.bit(K_MATCH, ctx, SUB_HIT, 0);
        if name == "block_states" {
            if let Tag::Compound(items) = tag {
                self.enc_block_states(items, ctx);
                let id = self.match_map.len() as u32;
                self.match_map.insert(key, id);
                return;
            }
        }
        self.enc_payload(tag, ctx);
        let id = self.match_map.len() as u32;
        self.match_map.insert(key, id);
    }

    fn enc_block_states(&mut self, items: &[(String, Tag)], ctx: u64) {
        for (key, value) in items {
            self.enc_type(ctx, value.type_id());
            self.enc_str(K_KEY, ctx, key);
            let fctx = child_ctx(ctx, key);
            if key == "palette" {
                if let Tag::List { elem_type, items } = value {
                    self.bit(K_MARK, fctx, SUB_HIT, 1);
                    self.uint(K_ELEM, fctx, *elem_type as u32);
                    self.uint(K_LISTLEN, fctx, items.len() as u32);
                    for item in items {
                        self.enc_palette_entry(item, fctx);
                    }
                    continue;
                }
                self.bit(K_MARK, fctx, SUB_HIT, 0);
            }
            self.enc_payload(value, fctx);
        }
        self.enc_type(ctx, nbt::TAG_END);
    }

    fn enc_palette_entry(&mut self, tag: &Tag, ctx: u64) {
        let shape = palette_shape(tag);
        self.uint(K_SHAPE, ctx, shape);
        match shape {
            SHAPE_BARE | SHAPE_EMPTY | SHAPE_ID | SHAPE_NAME => {
                if let Some((name, _)) = palette_parts(tag, shape) {
                    self.enc_block_name(ctx, name);
                }
            }
            SHAPE_ID_PROPS | SHAPE_NAME_PROPS => {
                if let Some((name, props)) = palette_parts(tag, shape) {
                    self.enc_block_name(ctx, name);
                    let props = props.unwrap_or(&[]);
                    self.uint(K_PROPLEN, ctx, props.len() as u32);
                    for (i, (k, v)) in props.iter().enumerate() {
                        let pctx = prop_ctx(ctx, i);
                        self.enc_str(K_PROPKEY, pctx, k);
                        self.enc_str(K_PROPVAL, pctx ^ 0x9E37_79B9, v.as_str().unwrap_or(""));
                    }
                }
            }
            _ => self.enc_payload(tag, ctx),
        }
    }

    /// The block-state dictionary id of a base name. The hit bit and id use
    /// the field context, so repeated palette orders predict the id.
    fn enc_block_name(&mut self, ctx: u64, name: &str) {
        match self.dict.id_of(name) {
            Some(id) => {
                self.bit(K_BLOCK, ctx, SUB_HIT, 1);
                self.uint(K_BLOCK, ctx ^ 0xA5A5_5A5A, id);
            }
            None => {
                self.bit(K_BLOCK, ctx, SUB_HIT, 0);
                self.uint(K_BLOCK, ctx ^ 0x5A5A_A5A5, name.len() as u32);
                self.lits.extend_from_slice(name.as_bytes());
                self.dict.insert(name);
            }
        }
    }

    fn enc_biomes_tags(&mut self, tags: &[(String, Tag)]) {
        self.uint(K_TAGCOUNT, 0, tags.len() as u32);
        for (name, tag) in tags {
            self.enc_named_biomes(name, tag);
        }
    }

    fn enc_named_biomes(&mut self, name: &str, tag: &Tag) {
        self.enc_type(0, tag.type_id());
        self.enc_str(K_KEY, 0, name);
        let ctx = child_ctx(0, name);
        let key = payload_key(tag);
        if let Some(id) = self.match_map.get(&key).copied() {
            self.bit(K_MATCH, ctx, SUB_HIT, 1);
            self.uint(K_MATCH, ctx ^ 0x9E37_79B9, id);
            return;
        }
        self.bit(K_MATCH, ctx, SUB_HIT, 0);
        if name == "biomes" {
            if let Tag::Compound(items) = tag {
                if let Some(count) = biome_palette_count(items) {
                    if count > 0 {
                        self.bit(K_MARK, ctx, SUB_HIT, 1);
                        self.uint(K_BIOME_PAL, ctx, count as u32);
                        self.enc_biome_fields(items, ctx, count);
                        let id = self.match_map.len() as u32;
                        self.match_map.insert(key, id);
                        return;
                    }
                }
            }
        }
        self.enc_payload(tag, ctx);
        let id = self.match_map.len() as u32;
        self.match_map.insert(key, id);
    }

    fn enc_biome_fields(&mut self, items: &[(String, Tag)], ctx: u64, palette_len: usize) {
        for (key, value) in items {
            self.enc_type(ctx, value.type_id());
            self.enc_str(K_KEY, ctx, key);
            let fctx = child_ctx(ctx, key);
            if key == "data" {
                match biome_data_values(value, palette_len) {
                    Some(vals) => {
                        self.bit(K_MARK, fctx, SUB_HIT, 1);
                        if let Tag::LongArray(arr) = value {
                            self.uint(K_LEN, fctx, arr.len() as u32);
                        }
                        self.enc_biome_values(&vals, palette_len, fctx);
                    }
                    None => {
                        self.bit(K_MARK, fctx, SUB_HIT, 0);
                        self.enc_payload(value, fctx);
                    }
                }
            } else {
                self.enc_payload(value, fctx);
            }
        }
        self.enc_type(ctx, nbt::TAG_END);
    }

    /// Run-length coded biome ids. Each run stores a neighbour prediction hit
    /// (the previous array's value at the same cell) and the run length; a
    /// miss stores the id itself with a left-neighbour context.
    fn enc_biome_values(&mut self, vals: &[u32], palette_len: usize, ctx: u64) {
        let bits = biome_bits(palette_len);
        let bucket = (bits as u64) << 8;
        let mut i = 0usize;
        while i < vals.len() {
            let v = vals[i];
            let mut len = 1usize;
            while i + len < vals.len() && vals[i + len] == v {
                len += 1;
            }
            let pred = self.biome_last.get(i).copied();
            let hit = (pred == Some(v)) as u8;
            self.bit(K_BIOME_PRED, ctx ^ bucket ^ (i as u64 & 0xff), SUB_HIT, hit);
            if hit == 0 {
                let left = if i % 4 != 0 { Some(vals[i - 1]) } else { None };
                let up = if i >= 4 { Some(vals[i - 4]) } else { None };
                self.uint(K_BIOME_VAL, biome_value_ctx(ctx, i, left, up, bucket), v);
            }
            let rctx = ctx ^ bucket ^ ((v as u64) << 16) ^ (i as u64 & 0xffff);
            self.uint(K_BIOME_RUN, rctx, (len - 1) as u32);
            i += len;
        }
        self.biome_last = vals.to_vec();
    }
}

fn biome_value_ctx(ctx: u64, i: usize, left: Option<u32>, up: Option<u32>, bucket: u64) -> u64 {
    let l = left.map_or(0, |v| (v as u64 & 0xff) + 1);
    let u = up.map_or(0, |v| (v as u64 & 0xff) + 1);
    ctx ^ bucket ^ l.rotate_left(32) ^ u.rotate_left(16) ^ ((i % 4) as u64).rotate_left(48)
}

// ---------------------------------------------------------------------------
// Decoder

struct FieldDec<'a> {
    rc: RangeDecoder<'a>,
    model: Adaptive,
    dict: StrDict,
    match_list: Vec<Tag>,
    lits: Vec<u8>,
    lpos: usize,
    raw_len: usize,
    biome_last: Vec<u32>,
    err: Option<String>,
}

impl<'a> FieldDec<'a> {
    fn new(structured: &'a [u8], lits: Vec<u8>, raw_len: usize) -> Self {
        FieldDec {
            rc: RangeDecoder::new(structured),
            model: Adaptive::new(),
            dict: StrDict::default(),
            match_list: Vec::new(),
            lits,
            lpos: 0,
            raw_len,
            biome_last: Vec::new(),
            err: None,
        }
    }

    fn dec_matched(&mut self, ctx: u64) -> Option<Tag> {
        if self.bit(K_MATCH, ctx, SUB_HIT) == 0 {
            return None;
        }
        let id = self.uint(K_MATCH, ctx ^ 0x9E37_79B9) as usize;
        match self.match_list.get(id) {
            Some(tag) => Some(tag.clone()),
            None => {
                self.fail::<()>("unknown match id").ok();
                Some(Tag::Byte(0))
            }
        }
    }

    fn remember(&mut self, tag: &Tag) {
        self.match_list.push(tag.clone());
    }

    fn fail<T>(&mut self, msg: &str) -> Result<T, String> {
        let msg = msg.to_string();
        if self.err.is_none() {
            self.err = Some(msg.clone());
        }
        Err(msg)
    }

    #[inline]
    fn bit(&mut self, kind: u32, ctx: u64, sub: u64) -> u8 {
        let idx = Adaptive::index(kind, ctx, sub);
        let p = self.model.probs[idx] as i32;
        let bit = self.rc.decode(p);
        self.model.train(idx, bit);
        bit
    }

    fn uint(&mut self, kind: u32, ctx: u64) -> u32 {
        let mut n = 0u64;
        loop {
            if n > 32 {
                self.fail::<()>("gamma integer too long").ok();
                return 0;
            }
            if self.bit(kind, ctx, SUB_UNARY + n) == 0 {
                break;
            }
            n += 1;
        }
        let mut low = 0u64;
        for i in 0..n {
            low = (low << 1) | self.bit(kind, ctx, SUB_BITS + i) as u64;
        }
        // The encoder omits the implicit leading one; `n` is its bit index.
        let x = if n == 0 { 1 } else { (1u64 << n) | low };
        (x - 1) as u32
    }

    fn take_literal_str(&mut self, len: usize) -> String {
        if self.lpos + len > self.lits.len() {
            self.fail::<()>("literal buffer underrun").ok();
            return String::new();
        }
        let bytes = &self.lits[self.lpos..self.lpos + len];
        self.lpos += len;
        match std::str::from_utf8(bytes) {
            Ok(s) => s.to_string(),
            Err(_) => {
                self.fail::<()>("literal is not valid UTF-8").ok();
                String::new()
            }
        }
    }

    fn dec_str(&mut self, kind: u32, ctx: u64) -> String {
        let hit = self.bit(kind, ctx, SUB_HIT);
        if hit != 0 {
            let id = self.uint(kind, ctx ^ 0xA5A5_5A5A) as usize;
            return match self.dict.list.get(id) {
                Some(s) => s.clone(),
                None => {
                    self.fail::<()>("unknown dictionary id").ok();
                    String::new()
                }
            };
        }
        let len = self.uint(kind, ctx ^ 0x5A5A_A5A5) as usize;
        let s = self.take_literal_str(len);
        self.dict.insert(&s);
        s
    }

    fn dec_block_name(&mut self, ctx: u64) -> String {
        let hit = self.bit(K_BLOCK, ctx, SUB_HIT);
        if hit != 0 {
            let id = self.uint(K_BLOCK, ctx ^ 0xA5A5_5A5A) as usize;
            return match self.dict.list.get(id) {
                Some(s) => s.clone(),
                None => {
                    self.fail::<()>("unknown block-state id").ok();
                    String::new()
                }
            };
        }
        let len = self.uint(K_BLOCK, ctx ^ 0x5A5A_A5A5) as usize;
        let s = self.take_literal_str(len);
        self.dict.insert(&s);
        s
    }

    fn take_bytes(&mut self, n: usize) -> Vec<u8> {
        if self.lpos + n > self.lits.len() {
            self.fail::<()>("literal buffer underrun").ok();
            return Vec::new();
        }
        let out = self.lits[self.lpos..self.lpos + n].to_vec();
        self.lpos += n;
        out
    }

    fn dec_type(&mut self, ctx: u64) -> u8 {
        self.uint(K_TYPE, ctx) as u8
    }

    // -- payload ----------------------------------------------------------

    fn dec_payload(&mut self, ty: u8, ctx: u64) -> Result<Tag, String> {
        Ok(match ty {
            nbt::TAG_BYTE => {
                let b = self.take_bytes(1);
                Tag::Byte(b.first().copied().unwrap_or(0) as i8)
            }
            nbt::TAG_SHORT => {
                let b = self.take_bytes(2);
                Tag::Short(i16::from_be_bytes(b.try_into().unwrap_or([0; 2])))
            }
            nbt::TAG_INT => {
                let b = self.take_bytes(4);
                Tag::Int(i32::from_be_bytes(b.try_into().unwrap_or([0; 4])))
            }
            nbt::TAG_LONG => {
                let b = self.take_bytes(8);
                Tag::Long(i64::from_be_bytes(b.try_into().unwrap_or([0; 8])))
            }
            nbt::TAG_FLOAT => {
                let b = self.take_bytes(4);
                Tag::Float(f32::from_be_bytes(b.try_into().unwrap_or([0; 4])))
            }
            nbt::TAG_DOUBLE => {
                let b = self.take_bytes(8);
                Tag::Double(f64::from_be_bytes(b.try_into().unwrap_or([0; 8])))
            }
            nbt::TAG_BYTE_ARRAY => {
                let n = count_cap(self.raw_len, self.uint(K_LEN, ctx))?;
                let b = self.take_bytes(n);
                Tag::ByteArray(b.into_iter().map(|x| x as i8).collect())
            }
            nbt::TAG_STRING => Tag::Str(self.dec_str(K_STR, ctx)),
            nbt::TAG_LIST => {
                let elem_type = self.uint(K_ELEM, ctx) as u8;
                let n = count_cap(self.raw_len, self.uint(K_LISTLEN, ctx))?;
                let mut items = Vec::with_capacity(n.min(1 << 20));
                for i in 0..n {
                    items.push(self.dec_payload(elem_type, list_item_ctx(ctx, i))?);
                }
                Tag::List { elem_type, items }
            }
            nbt::TAG_COMPOUND => self.dec_compound(ctx)?,
            nbt::TAG_INT_ARRAY => {
                let n = count_cap(self.raw_len, self.uint(K_LEN, ctx))?;
                let b = self.take_bytes(n * 4);
                let mut v = Vec::with_capacity(n);
                for c in b.chunks_exact(4) {
                    v.push(i32::from_be_bytes(c.try_into().unwrap_or([0; 4])));
                }
                Tag::IntArray(v)
            }
            nbt::TAG_LONG_ARRAY => {
                let n = count_cap(self.raw_len, self.uint(K_LEN, ctx))?;
                let b = self.take_bytes(n * 8);
                let mut v = Vec::with_capacity(n);
                for c in b.chunks_exact(8) {
                    v.push(i64::from_be_bytes(c.try_into().unwrap_or([0; 8])));
                }
                Tag::LongArray(v)
            }
            t => return self.fail(&format!("invalid tag type {t}")),
        })
    }

    fn dec_compound(&mut self, ctx: u64) -> Result<Tag, String> {
        let mut items: Vec<(String, Tag)> = Vec::new();
        loop {
            let ty = self.dec_type(ctx);
            if ty == nbt::TAG_END {
                break;
            }
            let key = self.dec_str(K_KEY, ctx);
            let value = self.dec_payload(ty, child_ctx(ctx, &key))?;
            items.push((key, value));
        }
        Ok(Tag::Compound(items))
    }

    fn dec_doc(&mut self) -> Result<Document, String> {
        let ty = self.dec_type(0);
        if ty != nbt::TAG_COMPOUND {
            return self.fail("document root is not a compound");
        }
        let root_name = self.dec_str(K_KEY, 0);
        let root = self.dec_payload(ty, child_ctx(0, &root_name))?;
        Ok(Document { root_name, root })
    }

    fn dec_tags(&mut self) -> Result<Vec<(String, Tag)>, String> {
        let n = count_cap(self.raw_len, self.uint(K_TAGCOUNT, 0))?;
        let mut out = Vec::with_capacity(n.min(1 << 20));
        for _ in 0..n {
            let ty = self.dec_type(0);
            if ty == nbt::TAG_END {
                return self.fail("TAG_End outside compound");
            }
            let name = self.dec_str(K_KEY, 0);
            let ctx = child_ctx(0, &name);
            let tag = match self.dec_matched(ctx) {
                Some(tag) => tag,
                None => {
                    let tag = self.dec_payload(ty, ctx)?;
                    self.remember(&tag);
                    tag
                }
            };
            out.push((name, tag));
        }
        Ok(out)
    }

    fn dec_tag_stream(&mut self) -> Result<Vec<TagItem>, String> {
        let n = count_cap(self.raw_len, self.uint(K_TAGCOUNT, 0))?;
        let mut out = Vec::with_capacity(n.min(1 << 20));
        for _ in 0..n {
            if self.bit(K_ITEM, 0, 0) == 0 {
                out.push(TagItem::End);
                continue;
            }
            let ty = self.dec_type(0);
            if ty == nbt::TAG_END {
                return self.fail("TAG_End inside a named tag");
            }
            let name = self.dec_str(K_KEY, 0);
            let ctx = child_ctx(0, &name);
            let tag = match self.dec_matched(ctx) {
                Some(tag) => tag,
                None => {
                    let tag = self.dec_payload(ty, ctx)?;
                    self.remember(&tag);
                    tag
                }
            };
            out.push(TagItem::Tag(name, tag));
        }
        Ok(out)
    }

    fn dec_palette_tags(&mut self) -> Result<Vec<(String, Tag)>, String> {
        let n = count_cap(self.raw_len, self.uint(K_TAGCOUNT, 0))?;
        let mut out = Vec::with_capacity(n.min(1 << 20));
        for _ in 0..n {
            let ty = self.dec_type(0);
            let name = self.dec_str(K_KEY, 0);
            let ctx = child_ctx(0, &name);
            let tag = match self.dec_matched(ctx) {
                Some(tag) => tag,
                None => {
                    let tag = if name == "block_states" && ty == nbt::TAG_COMPOUND {
                        self.dec_block_states(ctx)?
                    } else {
                        self.dec_payload(ty, ctx)?
                    };
                    self.remember(&tag);
                    tag
                }
            };
            out.push((name, tag));
        }
        Ok(out)
    }

    fn dec_block_states(&mut self, ctx: u64) -> Result<Tag, String> {
        let mut items: Vec<(String, Tag)> = Vec::new();
        loop {
            let ty = self.dec_type(ctx);
            if ty == nbt::TAG_END {
                break;
            }
            let key = self.dec_str(K_KEY, ctx);
            let fctx = child_ctx(ctx, &key);
            let value = if key == "palette" {
                if self.bit(K_MARK, fctx, SUB_HIT) != 0 {
                    let elem_type = self.uint(K_ELEM, fctx) as u8;
                    let n = count_cap(self.raw_len, self.uint(K_LISTLEN, fctx))?;
                    let mut entries = Vec::with_capacity(n.min(1 << 16));
                    for _ in 0..n {
                        entries.push(self.dec_palette_entry(fctx, elem_type)?);
                    }
                    Tag::List {
                        elem_type,
                        items: entries,
                    }
                } else {
                    self.dec_payload(ty, fctx)?
                }
            } else {
                self.dec_payload(ty, fctx)?
            };
            items.push((key, value));
        }
        Ok(Tag::Compound(items))
    }

    fn dec_palette_entry(&mut self, ctx: u64, elem_type: u8) -> Result<Tag, String> {
        let shape = self.uint(K_SHAPE, ctx);
        Ok(match shape {
            SHAPE_BARE => Tag::Str(self.dec_block_name(ctx)),
            SHAPE_EMPTY => {
                let name = self.dec_block_name(ctx);
                Tag::Compound(vec![("".to_string(), Tag::Str(name))])
            }
            SHAPE_ID => {
                let name = self.dec_block_name(ctx);
                Tag::Compound(vec![("id".to_string(), Tag::Str(name))])
            }
            SHAPE_NAME => {
                let name = self.dec_block_name(ctx);
                Tag::Compound(vec![("Name".to_string(), Tag::Str(name))])
            }
            SHAPE_ID_PROPS | SHAPE_NAME_PROPS => {
                let name = self.dec_block_name(ctx);
                let n = count_cap(self.raw_len, self.uint(K_PROPLEN, ctx))?;
                let mut props = Vec::with_capacity(n.min(1 << 16));
                for i in 0..n {
                    let pctx = prop_ctx(ctx, i);
                    let k = self.dec_str(K_PROPKEY, pctx);
                    let v = self.dec_str(K_PROPVAL, pctx ^ 0x9E37_79B9);
                    props.push((k, Tag::Str(v)));
                }
                if shape == SHAPE_ID_PROPS {
                    Tag::Compound(vec![
                        ("id".to_string(), Tag::Str(name)),
                        ("properties".to_string(), Tag::Compound(props)),
                    ])
                } else {
                    Tag::Compound(vec![
                        ("Name".to_string(), Tag::Str(name)),
                        ("Properties".to_string(), Tag::Compound(props)),
                    ])
                }
            }
            SHAPE_OTHER => self.dec_payload(elem_type, ctx)?,
            _ => return self.fail("invalid block-state shape"),
        })
    }

    fn dec_biomes_tags(&mut self) -> Result<Vec<(String, Tag)>, String> {
        let n = count_cap(self.raw_len, self.uint(K_TAGCOUNT, 0))?;
        let mut out = Vec::with_capacity(n.min(1 << 20));
        for _ in 0..n {
            let ty = self.dec_type(0);
            let name = self.dec_str(K_KEY, 0);
            let ctx = child_ctx(0, &name);
            let tag = match self.dec_matched(ctx) {
                Some(tag) => tag,
                None => {
                    let tag = if name == "biomes" && ty == nbt::TAG_COMPOUND {
                        if self.bit(K_MARK, ctx, SUB_HIT) != 0 {
                            let palette_len = count_cap(self.raw_len, self.uint(K_BIOME_PAL, ctx))?;
                            if palette_len == 0 {
                                return self.fail("biome palette cannot be empty");
                            }
                            self.dec_biome_fields(ctx, palette_len)?
                        } else {
                            self.dec_payload(ty, ctx)?
                        }
                    } else {
                        self.dec_payload(ty, ctx)?
                    };
                    self.remember(&tag);
                    tag
                }
            };
            out.push((name, tag));
        }
        Ok(out)
    }

    fn dec_biome_fields(&mut self, ctx: u64, palette_len: usize) -> Result<Tag, String> {
        let mut items: Vec<(String, Tag)> = Vec::new();
        loop {
            let ty = self.dec_type(ctx);
            if ty == nbt::TAG_END {
                break;
            }
            let key = self.dec_str(K_KEY, ctx);
            let fctx = child_ctx(ctx, &key);
            let value = if key == "data" && self.bit(K_MARK, fctx, SUB_HIT) != 0 {
                let nlongs = count_cap(self.raw_len, self.uint(K_LEN, fctx))?;
                let bits = biome_bits(palette_len);
                let per = (64 / bits as usize).max(1);
                let n = nlongs * per;
                if n > self.raw_len + 1 {
                    return self.fail("biome data too long");
                }
                let vals = self.dec_biome_values(n, palette_len, fctx)?;
                let packed = pack_biomes(&vals, bits);
                if packed.len() != nlongs {
                    return self.fail("biome packing length mismatch");
                }
                Tag::LongArray(packed)
            } else {
                self.dec_payload(ty, fctx)?
            };
            items.push((key, value));
        }
        Ok(Tag::Compound(items))
    }

    fn dec_biome_values(
        &mut self,
        n: usize,
        palette_len: usize,
        ctx: u64,
    ) -> Result<Vec<u32>, String> {
        let bits = biome_bits(palette_len);
        let bucket = (bits as u64) << 8;
        let mut out: Vec<u32> = Vec::with_capacity(n);
        while out.len() < n {
            let i = out.len();
            let pred = self.biome_last.get(i).copied();
            let hit = self.bit(K_BIOME_PRED, ctx ^ bucket ^ (i as u64 & 0xff), SUB_HIT);
            let v = if hit != 0 {
                match pred {
                    Some(v) => v,
                    None => return self.fail("biome prediction without history"),
                }
            } else {
                let left = if i % 4 != 0 {
                    out.get(i - 1).copied()
                } else {
                    None
                };
                let up = if i >= 4 {
                    out.get(i - 4).copied()
                } else {
                    None
                };
                let v = self.uint(K_BIOME_VAL, biome_value_ctx(ctx, i, left, up, bucket));
                if v as usize >= palette_len {
                    return self.fail("biome id outside palette");
                }
                v
            };
            let rctx = ctx ^ bucket ^ ((v as u64) << 16) ^ (i as u64 & 0xffff);
            let len = self.uint(K_BIOME_RUN, rctx) as usize + 1;
            if out.len() + len > n {
                return self.fail("biome run length out of range");
            }
            for _ in 0..len {
                out.push(v);
            }
        }
        out.truncate(n);
        self.biome_last = out.clone();
        Ok(out)
    }
}

// ---------------------------------------------------------------------------
// Block-state shape helpers

fn palette_shape(tag: &Tag) -> u32 {
    let Tag::Compound(items) = tag else {
        return if matches!(tag, Tag::Str(_)) {
            SHAPE_BARE
        } else {
            SHAPE_OTHER
        };
    };
    if items.len() == 1 && items[0].0.is_empty() && matches!(items[0].1, Tag::Str(_)) {
        return SHAPE_EMPTY;
    }
    let keys: Vec<&str> = items.iter().map(|(k, _)| k.as_str()).collect();
    let props_ok = |props: &Tag| match props {
        Tag::Compound(p) => p.iter().all(|(_, v)| matches!(v, Tag::Str(_))),
        _ => false,
    };
    match keys.as_slice() {
        ["id"] if matches!(items[0].1, Tag::Str(_)) => SHAPE_ID,
        ["id", "properties"] if matches!(items[0].1, Tag::Str(_)) && props_ok(&items[1].1) => {
            SHAPE_ID_PROPS
        }
        ["Name"] if matches!(items[0].1, Tag::Str(_)) => SHAPE_NAME,
        ["Name", "Properties"] if matches!(items[0].1, Tag::Str(_)) && props_ok(&items[1].1) => {
            SHAPE_NAME_PROPS
        }
        _ => SHAPE_OTHER,
    }
}

fn palette_parts<'a>(tag: &'a Tag, shape: u32) -> Option<(&'a str, Option<&'a [(String, Tag)]>)> {
    match shape {
        SHAPE_BARE => match tag {
            Tag::Str(s) => Some((s, None)),
            _ => None,
        },
        SHAPE_EMPTY => match tag {
            Tag::Compound(items) if items.len() == 1 => items[0].1.as_str().map(|s| (s, None)),
            _ => None,
        },
        SHAPE_ID | SHAPE_NAME => match tag {
            Tag::Compound(items) if items.len() == 1 => items[0].1.as_str().map(|s| (s, None)),
            _ => None,
        },
        SHAPE_ID_PROPS | SHAPE_NAME_PROPS => match tag {
            Tag::Compound(items) if items.len() == 2 => {
                let name = items[0].1.as_str()?;
                match &items[1].1 {
                    Tag::Compound(props) => Some((name, Some(props))),
                    _ => None,
                }
            }
            _ => None,
        },
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// Biome packing helpers

/// Biomes use `max(1, ceil(log2(palette_len)))` bits per 4x4x4 index, unlike
/// block states which use a minimum of four bits.
fn biome_bits(n: usize) -> u32 {
    if n <= 1 {
        1
    } else {
        (usize::BITS - (n - 1).leading_zeros()).max(1)
    }
}

fn biome_palette_count(items: &[(String, Tag)]) -> Option<usize> {
    let value = &items.iter().find(|(k, _)| k == "palette")?.1;
    let Tag::List { elem_type, items } = value else {
        return None;
    };
    if *elem_type != nbt::TAG_STRING || items.is_empty() {
        return None;
    }
    if !items.iter().all(|t| matches!(t, Tag::Str(_))) {
        return None;
    }
    Some(items.len())
}

fn unpack_biomes(arr: &[i64], bits: u32, n: usize) -> Option<Vec<u32>> {
    if bits == 0 || bits > 32 {
        return None;
    }
    let per = 64 / bits as usize;
    if per == 0 {
        return None;
    }
    let mask = (1u64 << bits) - 1;
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let li = i / per;
        if li >= arr.len() {
            return None;
        }
        let off = ((i % per) * bits as usize) as u32;
        out.push((((arr[li] as u64) >> off) & mask) as u32);
    }
    Some(out)
}

fn pack_biomes(vals: &[u32], bits: u32) -> Vec<i64> {
    if bits == 0 || bits > 32 {
        return Vec::new();
    }
    let per = (64 / bits as usize).max(1);
    let nlongs = vals.len().div_ceil(per);
    let mut words = vec![0u64; nlongs];
    for (i, &v) in vals.iter().enumerate() {
        words[i / per] |= (v as u64) << ((i % per) * bits as usize);
    }
    words.into_iter().map(|w| w as i64).collect()
}

fn biome_data_values(value: &Tag, palette_len: usize) -> Option<Vec<u32>> {
    let Tag::LongArray(arr) = value else {
        return None;
    };
    if palette_len == 0 || arr.is_empty() {
        return None;
    }
    let bits = biome_bits(palette_len);
    let per = 64 / bits as usize;
    let n = arr.len() * per;
    let vals = unpack_biomes(arr, bits, n)?;
    if vals.iter().any(|&v| v as usize >= palette_len) {
        return None;
    }
    if pack_biomes(&vals, bits) != *arr {
        return None;
    }
    Some(vals)
}

// ---------------------------------------------------------------------------
// Public entry points

fn put_var(out: &mut Vec<u8>, mut v: u32) {
    while v >= 0x80 {
        out.push((v as u8) | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}

fn take_var(data: &[u8], pos: &mut usize) -> Result<u32, String> {
    let mut v = 0u32;
    for shift in (0..35).step_by(7) {
        let Some(&b) = data.get(*pos) else {
            return Err("truncated varint".into());
        };
        *pos += 1;
        v |= ((b & 0x7f) as u32) << shift;
        if b & 0x80 == 0 {
            return Ok(v);
        }
    }
    Err("varint too long".into())
}

fn finish(mode: u8, enc: FieldEnc) -> Vec<u8> {
    let structured = enc.rc.finish();
    let literal_coded = paq::encode_stream(&enc.lits);
    let mut out = Vec::with_capacity(structured.len() + literal_coded.len() + 12);
    out.extend_from_slice(MAGIC);
    out.push(mode);
    put_var(&mut out, structured.len() as u32);
    out.extend_from_slice(&structured);
    put_var(&mut out, enc.lits.len() as u32);
    out.extend_from_slice(&literal_coded);
    out
}

/// Encode one field stream. `data` must be either a named-tag stream or (for
/// [`Kind::Nbt`]) a complete NBT document; otherwise an error is returned and
/// the caller keeps xz.
pub fn encode(kind: Kind, data: &[u8]) -> Result<Vec<u8>, String> {
    match kind {
        Kind::Palette => {
            let tags = nbt::parse_named_all(data).map_err(|e| e.to_string())?;
            let mut enc = FieldEnc::new();
            enc.enc_palette_tags(&tags);
            Ok(finish(MODE_PALETTE, enc))
        }
        Kind::Biomes => {
            let tags = nbt::parse_named_all(data).map_err(|e| e.to_string())?;
            let mut enc = FieldEnc::new();
            enc.enc_biomes_tags(&tags);
            Ok(finish(MODE_BIOMES, enc))
        }
        Kind::Nbt => {
            // A complete document is the natural shape for the `other`
            // category; block-entity/entity streams are named-tag sequences.
            if let Ok(doc) = nbt::parse(data) {
                if nbt::write(&doc) == data {
                    let mut enc = FieldEnc::new();
                    enc.enc_doc(&doc);
                    return Ok(finish(MODE_DOC, enc));
                }
            }
            match nbt::parse_named_all(data) {
                Ok(tags) => {
                    let mut enc = FieldEnc::new();
                    enc.enc_tags(&tags);
                    Ok(finish(MODE_TAGS, enc))
                }
                Err(first_err) => {
                    // The `other` category drops the document header and keeps
                    // each chunk's closing root TAG_End between field runs.
                    match parse_tag_items(data) {
                        Ok(items) => {
                            let mut enc = FieldEnc::new();
                            enc.enc_tag_stream(&items);
                            Ok(finish(MODE_TAG_STREAM, enc))
                        }
                        Err(_) => Err(first_err.to_string()),
                    }
                }
            }
        }
    }
}

/// Decode a stream written by [`encode`]. `raw_len` is the original field
/// stream length (the archive stores it alongside every chunk skeleton).
pub fn decode(coded: &[u8], raw_len: usize) -> Result<Vec<u8>, String> {
    if coded.len() < 6 || &coded[..4] != MAGIC {
        return Err("field stream magic mismatch".into());
    }
    let mode = coded[4];
    let mut pos = 5usize;
    let struct_len = take_var(coded, &mut pos)? as usize;
    let Some(struct_end) = pos.checked_add(struct_len) else {
        return Err("field stream length overflow".into());
    };
    if struct_end > coded.len() {
        return Err("truncated field structure".into());
    }
    let structured = &coded[pos..struct_end];
    pos = struct_end;
    let literal_len = take_var(coded, &mut pos)? as usize;
    let lits = paq::decode_stream(&coded[pos..], literal_len);
    if lits.len() != literal_len {
        return Err("literal stream length mismatch".into());
    }

    let mut dec = FieldDec::new(structured, lits, raw_len);
    let out = match mode {
        MODE_DOC => {
            let doc = dec.dec_doc()?;
            nbt::write(&doc)
        }
        MODE_TAGS => {
            let tags = dec.dec_tags()?;
            let mut out = Vec::new();
            for (name, tag) in &tags {
                nbt::write_named(&mut out, name, tag);
            }
            out
        }
        MODE_TAG_STREAM => {
            let items = dec.dec_tag_stream()?;
            let mut out = Vec::new();
            for item in &items {
                match item {
                    TagItem::End => out.push(nbt::TAG_END),
                    TagItem::Tag(name, tag) => nbt::write_named(&mut out, name, tag),
                }
            }
            out
        }
        MODE_PALETTE => {
            let tags = dec.dec_palette_tags()?;
            let mut out = Vec::new();
            for (name, tag) in &tags {
                nbt::write_named(&mut out, name, tag);
            }
            out
        }
        MODE_BIOMES => {
            let tags = dec.dec_biomes_tags()?;
            let mut out = Vec::new();
            for (name, tag) in &tags {
                nbt::write_named(&mut out, name, tag);
            }
            out
        }
        m => return Err(format!("unknown field stream mode {m}")),
    };
    if let Some(err) = dec.err {
        return Err(err);
    }
    if out.len() != raw_len {
        return Err(format!(
            "field stream decoded {} bytes, expected {raw_len}",
            out.len()
        ));
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Tests

#[cfg(test)]
mod tests {
    use super::*;

    fn palette_page(repeat: usize) -> Vec<u8> {
        let mut out = Vec::new();
        for _ in 0..repeat {
            let entry = Tag::Compound(vec![
                (
                    "id".to_string(),
                    Tag::Str("minecraft:oak_stairs".to_string()),
                ),
                (
                    "properties".to_string(),
                    Tag::Compound(vec![
                        ("facing".to_string(), Tag::Str("north".to_string())),
                        ("half".to_string(), Tag::Str("bottom".to_string())),
                        ("shape".to_string(), Tag::Str("straight".to_string())),
                    ]),
                ),
            ]);
            let tag = Tag::Compound(vec![
                (
                    "palette".to_string(),
                    Tag::List {
                        elem_type: nbt::TAG_COMPOUND,
                        items: vec![
                            Tag::Compound(vec![(
                                "id".to_string(),
                                Tag::Str("minecraft:air".to_string()),
                            )]),
                            entry,
                            Tag::Compound(vec![(
                                "".to_string(),
                                Tag::Str("minecraft:stone".to_string()),
                            )]),
                        ],
                    },
                ),
                ("data".to_string(), Tag::Byte(0)),
            ]);
            nbt::write_named(&mut out, "block_states", &tag);
        }
        out
    }

    fn biome_page(repeat: usize, data_first: bool) -> Vec<u8> {
        let mut vals = vec![0u32; 64];
        for v in vals.iter_mut().take(20).skip(8) {
            *v = 2;
        }
        for v in vals.iter_mut().take(48).skip(40) {
            *v = 1;
        }
        let palette = Tag::List {
            elem_type: nbt::TAG_STRING,
            items: vec![
                Tag::Str("minecraft:deep_dark".to_string()),
                Tag::Str("minecraft:forest".to_string()),
                Tag::Str("minecraft:plains".to_string()),
            ],
        };
        let data = Tag::LongArray(pack_biomes(&vals, biome_bits(3)));
        let mut out = Vec::new();
        for _ in 0..repeat {
            let fields = if data_first {
                vec![
                    ("data".to_string(), data.clone()),
                    ("palette".to_string(), palette.clone()),
                ]
            } else {
                vec![
                    ("palette".to_string(), palette.clone()),
                    ("data".to_string(), data.clone()),
                ]
            };
            nbt::write_named(&mut out, "biomes", &Tag::Compound(fields));
        }
        out
    }

    #[test]
    fn palette_repeated_names_round_trip() {
        let raw = palette_page(80);
        let coded = encode(Kind::Palette, &raw).expect("palette encode");
        assert!(
            coded.len() < raw.len() / 4,
            "dictionary did not shrink palette"
        );
        let back = decode(&coded, raw.len()).expect("palette decode");
        assert_eq!(back, raw);
    }

    #[test]
    fn palette_shape_and_property_order_preserved() {
        let mut raw = Vec::new();
        // A bare-string palette (all entries must share the list element type).
        let bare = Tag::Compound(vec![(
            "palette".to_string(),
            Tag::List {
                elem_type: nbt::TAG_STRING,
                items: vec![
                    Tag::Str("minecraft:stone".to_string()),
                    Tag::Str("minecraft:dirt".to_string()),
                ],
            },
        )]);
        nbt::write_named(&mut raw, "block_states", &bare);
        // Compound palette with the empty-key, id and Name shapes, preserving
        // the stored property order.
        let entries = vec![
            Tag::Compound(vec![(
                "".to_string(),
                Tag::Str("minecraft:dirt".to_string()),
            )]),
            Tag::Compound(vec![
                (
                    "id".to_string(),
                    Tag::Str("minecraft:oak_stairs".to_string()),
                ),
                (
                    "properties".to_string(),
                    Tag::Compound(vec![
                        ("facing".to_string(), Tag::Str("north".to_string())),
                        ("half".to_string(), Tag::Str("bottom".to_string())),
                    ]),
                ),
            ]),
            Tag::Compound(vec![
                (
                    "Name".to_string(),
                    Tag::Str("minecraft:oak_log".to_string()),
                ),
                (
                    "Properties".to_string(),
                    Tag::Compound(vec![
                        ("axis".to_string(), Tag::Str("z".to_string())),
                        ("waterlogged".to_string(), Tag::Str("false".to_string())),
                    ]),
                ),
            ]),
        ];
        let tag = Tag::Compound(vec![(
            "palette".to_string(),
            Tag::List {
                elem_type: nbt::TAG_COMPOUND,
                items: entries,
            },
        )]);
        nbt::write_named(&mut raw, "block_states", &tag);
        let coded = encode(Kind::Palette, &raw).expect("encode");
        assert_eq!(decode(&coded, raw.len()).expect("decode"), raw);
    }

    #[test]
    fn biome_runs_and_field_order_round_trip() {
        for data_first in [false, true] {
            let raw = biome_page(100, data_first);
            let coded = encode(Kind::Biomes, &raw).expect("biome encode");
            assert!(
                coded.len() < raw.len() / 2,
                "biome model did not shrink runs"
            );
            let back = decode(&coded, raw.len()).expect("biome decode");
            assert_eq!(back, raw);
        }
    }

    #[test]
    fn nbt_document_token_round_trip() {
        let doc = Document {
            root_name: String::new(),
            root: Tag::Compound(vec![
                ("zPos".to_string(), Tag::Int(-2)),
                ("xPos".to_string(), Tag::Int(7)),
                (
                    "block_entities".to_string(),
                    Tag::List {
                        elem_type: nbt::TAG_COMPOUND,
                        items: vec![
                            Tag::Compound(vec![
                                ("id".to_string(), Tag::Str("minecraft:chest".to_string())),
                                ("x".to_string(), Tag::Int(1)),
                                ("y".to_string(), Tag::Int(2)),
                                ("z".to_string(), Tag::Int(3)),
                                (
                                    "Items".to_string(),
                                    Tag::List {
                                        elem_type: nbt::TAG_COMPOUND,
                                        items: vec![Tag::Compound(vec![
                                            ("Slot".to_string(), Tag::Byte(0)),
                                            ("Count".to_string(), Tag::Byte(3)),
                                        ])],
                                    },
                                ),
                            ]),
                            Tag::Compound(vec![
                                ("id".to_string(), Tag::Str("minecraft:chest".to_string())),
                                ("x".to_string(), Tag::Int(4)),
                            ]),
                        ],
                    },
                ),
                (
                    "sections".to_string(),
                    Tag::List {
                        elem_type: nbt::TAG_COMPOUND,
                        items: vec![Tag::Compound(vec![
                            ("Y".to_string(), Tag::Byte(-4)),
                            ("data".to_string(), Tag::ByteArray(vec![0, 1, 2, 3, -1, -2])),
                        ])],
                    },
                ),
                ("ints".to_string(), Tag::IntArray(vec![1, -2, 3, 4])),
                ("longs".to_string(), Tag::LongArray(vec![1, -2, 3])),
                (
                    "empty".to_string(),
                    Tag::List {
                        elem_type: nbt::TAG_LONG,
                        items: vec![],
                    },
                ),
                ("double".to_string(), Tag::Double(-1.5)),
                ("float".to_string(), Tag::Float(0.25)),
                ("last".to_string(), Tag::Str("repeat".to_string())),
            ]),
        };
        let raw = nbt::write(&doc);
        let coded = encode(Kind::Nbt, &raw).expect("nbt encode");
        let back = decode(&coded, raw.len()).expect("nbt decode");
        assert_eq!(back, raw);
    }

    #[test]
    fn named_tag_sequence_and_key_order_round_trip() {
        let mut raw = Vec::new();
        for _ in 0..20 {
            let tag = Tag::Compound(vec![
                ("b".to_string(), Tag::Int(3)),
                ("a".to_string(), Tag::Str("minecraft:pig".to_string())),
                (
                    "c".to_string(),
                    Tag::List {
                        elem_type: nbt::TAG_SHORT,
                        items: vec![Tag::Short(1), Tag::Short(2)],
                    },
                ),
            ]);
            nbt::write_named(&mut raw, "entities", &tag);
        }
        let coded = encode(Kind::Nbt, &raw).expect("tags encode");
        assert_eq!(decode(&coded, raw.len()).expect("tags decode"), raw);
    }

    #[test]
    fn tag_stream_with_root_ends_round_trip() {
        // The `other` category is named tags with top-level TAG_End bytes
        // between chunks' field runs.
        let mut raw = Vec::new();
        for _ in 0..10 {
            let tag = Tag::Compound(vec![
                ("Status".to_string(), Tag::Str("minecraft:full".to_string())),
                ("zPos".to_string(), Tag::Int(-3)),
                ("xPos".to_string(), Tag::Int(9)),
            ]);
            nbt::write_named(&mut raw, "root", &tag);
            raw.push(nbt::TAG_END);
        }
        let coded = encode(Kind::Nbt, &raw).expect("tag stream encode");
        assert_eq!(decode(&coded, raw.len()).expect("tag stream decode"), raw);
    }

    #[test]
    fn invalid_stream_is_rejected_not_mangled() {
        assert!(encode(Kind::Palette, &[0xff, 0x00, 0x01]).is_err());
    }
}
