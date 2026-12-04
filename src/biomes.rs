//! Biome-aware transform for a `biomes` named-tag stream.
//!
//! The stream is the concatenation of every section's named `biomes` tag (the
//! same bytes the skeleton reports as the `biomes` category). Fed to a generic
//! coder it is mostly repeated palette strings and packed 4x4x4 index arrays
//! whose bits change with the palette size. This module rewrites it into a
//! compact token stream before the bytes reach PPMd7:
//!
//! * every biome name in a palette is replaced by an id from a global
//!   dictionary, and each complete palette list is replaced by a palette id;
//! * every packed biome index array is unpacked to one id per 4x4x4 cell when
//!   the original packing is canonical;
//! * the id stream is coded with runs, left/up (horizontal) neighbour
//!   prediction and a prediction from the previous array at the same cell
//!   (the section below), so runs only store a prediction code plus a run
//!   length and misses store the literal id;
//! * complete arrays that were seen before become ids in a pattern dictionary,
//!   which is the common case for chunks whose sections all share one biome
//!   pattern.
//!
//! Exactness is non-negotiable: [`encode`] re-parses the whole stream and
//! verifies that re-serialising every tag reproduces the input byte for byte.
//! A `biomes` compound is only structured when its palette is a list of
//! strings and its data array unpacks and re-packs to the exact same longs;
//! everything else (modded biome names, nonstandard field order, unusual list
//! shapes, odd packing) is kept as a literal field or literal tag. [`decode`]
//! rebuilds the field order through [`nbt::write_named`], so palettes, data and
//! key order are unchanged.

use std::collections::{BTreeSet, HashMap};

use crate::nbt::{self, Tag, TAG_STRING};

/// Transform format version, independent of the archive version.
const VERSION: u8 = 1;

// Top-level named-tag kinds.
const TAG_STRUCT: u8 = 0;
const TAG_LITERAL: u8 = 1;

// `biomes` field kinds.
const FIELD_PALETTE: u8 = 0;
const FIELD_DATA: u8 = 1;
const FIELD_LITERAL: u8 = 2;

// Unpacked id-array kinds.
const ARRAY_PATTERN: u8 = 0;
const ARRAY_CONST: u8 = 1;
const ARRAY_RLE: u8 = 2;

// Run prediction codes.
/// Largest single array accepted from a biome token stream. A section array is
/// 64 entries; 65536 leaves room for future formats without allowing a
/// multi-gigabyte allocation from a few bytes.
const MAX_ARRAY: usize = 1 << 16;
const MAX_PATTERNS: usize = 1 << 16;
const MAX_PATTERN_BYTES: usize = 128 << 20;
const MAX_TAGS: usize = 1 << 24;
const MAX_FIELDS: usize = 1 << 16;

const PRED_LEFT: u8 = 0;
const PRED_UP: u8 = 1;
const PRED_PREV: u8 = 2;
const PRED_LITERAL: u8 = 3;

/// Biomes use `max(1, ceil(log2(palette_len)))` bits per 4x4x4 index, unlike
/// block states which use a minimum of four bits.
fn biome_bits(n: usize) -> u32 {
    if n <= 1 {
        1
    } else {
        (usize::BITS - (n - 1).leading_zeros()).max(1)
    }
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

/// Split a biome palette field into names, but only for the standard shape
/// (`TAG_List` of `TAG_String`, non-empty, every element a string).
fn palette_names(tag: &Tag) -> Option<Vec<String>> {
    let Tag::List { elem_type, items } = tag else {
        return None;
    };
    if *elem_type != TAG_STRING || items.is_empty() {
        return None;
    }
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        let Tag::Str(s) = item else {
            return None;
        };
        out.push(s.clone());
    }
    Some(out)
}

/// Unpack a biome `data` long array, but only when it re-packs to the exact
/// original longs and every id is inside the palette. This single check keeps
/// nonstandard packing lossless: odd arrays fall through to literal fields.
fn data_values(value: &Tag, palette_len: usize) -> Option<Vec<u32>> {
    let Tag::LongArray(arr) = value else {
        return None;
    };
    if palette_len == 0 || arr.is_empty() {
        return None;
    }
    let bits = biome_bits(palette_len);
    if bits > 32 {
        return None;
    }
    let per = 64 / bits as usize;
    if per == 0 {
        return None;
    }
    let n = arr.len().checked_mul(per)?;
    let vals = unpack_biomes(arr, bits, n)?;
    if vals.iter().any(|&v| v as usize >= palette_len) {
        return None;
    }
    if pack_biomes(&vals, bits) != *arr {
        return None;
    }
    Some(vals)
}

#[derive(Default)]
struct Dicts {
    names: BTreeSet<String>,
    palettes: BTreeSet<Vec<String>>,
}

impl Dicts {
    fn add_palette(&mut self, palette: &[String]) {
        for name in palette {
            self.names.insert(name.clone());
        }
        self.palettes.insert(palette.to_vec());
    }
}

struct Tables {
    name: HashMap<String, u32>,
    palette: HashMap<Vec<String>, u32>,
}

fn index_names(set: BTreeSet<String>) -> (Vec<String>, HashMap<String, u32>) {
    let list: Vec<String> = set.into_iter().collect();
    let map = list
        .iter()
        .enumerate()
        .map(|(i, s)| (s.clone(), i as u32))
        .collect();
    (list, map)
}

fn index_palettes(set: BTreeSet<Vec<String>>) -> (Vec<Vec<String>>, HashMap<Vec<String>, u32>) {
    let list: Vec<Vec<String>> = set.into_iter().collect();
    let map = list
        .iter()
        .enumerate()
        .map(|(i, p)| (p.clone(), i as u32))
        .collect();
    (list, map)
}

fn write_varint(out: &mut Vec<u8>, mut v: u64) {
    while v >= 0x80 {
        out.push((v as u8) | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}

fn write_dict(out: &mut Vec<u8>, list: &[String]) {
    write_varint(out, list.len() as u64);
    for s in list {
        write_varint(out, s.len() as u64);
        out.extend_from_slice(s.as_bytes());
    }
}

fn write_palettes(out: &mut Vec<u8>, palettes: &[Vec<String>], names: &HashMap<String, u32>) -> Option<()> {
    write_varint(out, palettes.len() as u64);
    for palette in palettes {
        write_varint(out, palette.len() as u64);
        for name in palette {
            write_varint(out, *names.get(name)? as u64);
        }
    }
    Some(())
}

/// The first valid palette in a compound fixes the bit width for its `data`
/// fields, exactly like the field-aware PAQ coder.
fn first_palette_len(fields: &[(String, Tag)]) -> Option<usize> {
    fields
        .iter()
        .filter(|(k, _)| k == "palette")
        .find_map(|(_, v)| palette_names(v))
        .map(|p| p.len())
}

/// Whether a compound can be represented with its field order intact.
fn structured_compound(name: &str, tag: &Tag) -> bool {
    name == "biomes" && matches!(tag, Tag::Compound(_))
}

fn encode_array(
    out: &mut Vec<u8>,
    vals: &[u32],
    last: &[u32],
    patterns: &mut Vec<Vec<u32>>,
    pattern_ids: &mut HashMap<Vec<u32>, u32>,
) {
    if let Some(&id) = pattern_ids.get(vals) {
        out.push(ARRAY_PATTERN);
        write_varint(out, id as u64);
        return;
    }
    if let Some(&first) = vals.first() {
        if vals.iter().all(|&v| v == first) {
            out.push(ARRAY_CONST);
            write_varint(out, vals.len() as u64);
            write_varint(out, first as u64);
            let id = patterns.len() as u32;
            patterns.push(vals.to_vec());
            pattern_ids.insert(vals.to_vec(), id);
            return;
        }
    }
    // Runs with a left/up/previous-cell predictor: a hit stores only a
    // one-byte prediction code and the run length; a miss adds the literal id.
    out.push(ARRAY_RLE);
    write_varint(out, vals.len() as u64);
    let mut i = 0usize;
    while i < vals.len() {
        let v = vals[i];
        let mut len = 1usize;
        while i + len < vals.len() && vals[i + len] == v {
            len += 1;
        }
        let pred = if i % 4 != 0 && vals[i - 1] == v {
            PRED_LEFT
        } else if i >= 4 && vals[i - 4] == v {
            PRED_UP
        } else if last.get(i) == Some(&v) {
            PRED_PREV
        } else {
            PRED_LITERAL
        };
        out.push(pred);
        if pred == PRED_LITERAL {
            write_varint(out, v as u64);
        }
        write_varint(out, (len - 1) as u64);
        i += len;
    }
    let id = patterns.len() as u32;
    patterns.push(vals.to_vec());
    pattern_ids.insert(vals.to_vec(), id);
}

/// Encode a raw `biomes` named-tag stream into the token stream. Returns `None`
/// when the stream cannot be represented losslessly.
pub fn encode(raw: &[u8]) -> Option<Vec<u8>> {
    // Prove that every tag re-serialises byte for byte before touching it.
    let mut tags: Vec<(String, Tag)> = Vec::new();
    let mut pos = 0usize;
    while pos < raw.len() {
        let start = pos;
        let (name, tag) = nbt::parse_named(raw, &mut pos).ok()?;
        let mut check = Vec::new();
        nbt::write_named(&mut check, &name, &tag);
        if check != raw[start..pos] {
            return None;
        }
        tags.push((name, tag));
    }

    // Pass 1: collect the global biome-name and palette dictionaries.
    let mut dicts = Dicts::default();
    for (name, tag) in &tags {
        let Tag::Compound(fields) = tag else {
            continue;
        };
        if name != "biomes" {
            continue;
        }
        for (key, value) in fields {
            if key == "palette" {
                if let Some(palette) = palette_names(value) {
                    dicts.add_palette(&palette);
                }
            }
        }
    }
    let (name_list, name_ids) = index_names(dicts.names);
    let (palette_list, palette_ids) = index_palettes(dicts.palettes);
    let tables = Tables {
        name: name_ids,
        palette: palette_ids,
    };

    // Pass 2: header dictionaries, then the structured token body.
    let mut out = Vec::new();
    out.push(VERSION);
    write_dict(&mut out, &name_list);
    write_palettes(&mut out, &palette_list, &tables.name)?;

    write_varint(&mut out, tags.len() as u64);
    let mut patterns: Vec<Vec<u32>> = Vec::new();
    let mut pattern_ids: HashMap<Vec<u32>, u32> = HashMap::new();
    let mut last: Vec<u32> = Vec::new();
    for (name, tag) in &tags {
        if !structured_compound(name, tag) {
            out.push(TAG_LITERAL);
            let mut buf = Vec::new();
            nbt::write_named(&mut buf, name, tag);
            write_varint(&mut out, buf.len() as u64);
            out.extend_from_slice(&buf);
            continue;
        }
        out.push(TAG_STRUCT);
        let Tag::Compound(fields) = tag else {
            unreachable!()
        };
        let palette_len = first_palette_len(fields);
        write_varint(&mut out, fields.len() as u64);
        for (key, value) in fields {
            if key == "palette" {
                if let Some(palette) = palette_names(value) {
                    out.push(FIELD_PALETTE);
                    write_varint(&mut out, *tables.palette.get(&palette)? as u64);
                    continue;
                }
            } else if key == "data" {
                if let Some(values) = palette_len.and_then(|n| data_values(value, n)) {
                    out.push(FIELD_DATA);
                    encode_array(&mut out, &values, &last, &mut patterns, &mut pattern_ids);
                    last = values;
                    continue;
                }
            }
            out.push(FIELD_LITERAL);
            out.push(value.type_id());
            write_varint(&mut out, key.len() as u64);
            out.extend_from_slice(key.as_bytes());
            let mut payload = Vec::new();
            nbt::write_payload(&mut payload, value);
            write_varint(&mut out, payload.len() as u64);
            out.extend_from_slice(&payload);
        }
    }
    Some(out)
}

struct Rd<'a> {
    b: &'a [u8],
    p: usize,
}

impl<'a> Rd<'a> {
    fn remaining(&self) -> usize {
        self.b.len().saturating_sub(self.p)
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self.p.checked_add(n).ok_or("biomes: length overflow")?;
        if end > self.b.len() {
            return Err("biomes: truncated token stream".into());
        }
        let s = &self.b[self.p..end];
        self.p = end;
        Ok(s)
    }
    fn u8(&mut self) -> Result<u8, String> {
        Ok(self.take(1)?[0])
    }
    fn varint(&mut self) -> Result<u64, String> {
        let mut v = 0u64;
        let mut shift = 0u32;
        loop {
            let byte = self.u8()?;
            v |= ((byte & 0x7f) as u64) << shift;
            if byte & 0x80 == 0 {
                break;
            }
            shift += 7;
            if shift >= 64 {
                return Err("biomes: varint overflow".into());
            }
        }
        Ok(v)
    }
    fn len(&mut self) -> Result<usize, String> {
        Ok(self.varint()? as usize)
    }
    fn bytes(&mut self, n: usize) -> Result<&'a [u8], String> {
        self.take(n)
    }
}

fn read_dict(r: &mut Rd<'_>) -> Result<Vec<String>, String> {
    let n = r.len()?;
    let mut out = Vec::with_capacity(n.min(1 << 20));
    for _ in 0..n {
        let len = r.len()?;
        let bytes = r.bytes(len)?;
        out.push(
            String::from_utf8(bytes.to_vec())
                .map_err(|_| "biomes: dict string is not UTF-8".to_string())?,
        );
    }
    Ok(out)
}

fn read_palettes(r: &mut Rd<'_>, names: &[String]) -> Result<Vec<Vec<String>>, String> {
    let n = r.len()?;
    if n > r.remaining() {
        return Err("biomes: palette count exceeds the token stream".into());
    }
    let mut out = Vec::with_capacity(n.min(1 << 20));
    for _ in 0..n {
        let count = r.len()?;
        if count > r.remaining() {
            return Err("biomes: palette length exceeds the token stream".into());
        }
        let mut palette = Vec::with_capacity(count.min(1 << 20));
        for _ in 0..count {
            let id = r.varint()? as usize;
            palette.push(
                names
                    .get(id)
                    .cloned()
                    .ok_or_else(|| "biomes: name id out of range".to_string())?,
            );
        }
        out.push(palette);
    }
    Ok(out)
}

/// Decode one array token. The flag is true when the token defines a new
/// pattern (CONST/RLE) and therefore has to be appended to the dictionary,
/// matching the encoder which only records first occurrences.
fn decode_array(
    r: &mut Rd<'_>,
    patterns: &[Vec<u32>],
    last: &[u32],
) -> Result<(Vec<u32>, bool), String> {
    let decoded = match r.u8()? {
        ARRAY_PATTERN => {
            let id = r.varint()? as usize;
            return patterns
                .get(id)
                .cloned()
                .map(|vals| (vals, false))
                .ok_or_else(|| "biomes: pattern id out of range".to_string());
        }
        ARRAY_CONST => {
            let count = r.len()?;
            if count > MAX_ARRAY {
                return Err(format!("biomes: const array length {count} exceeds {MAX_ARRAY}"));
            }
            let value = r.varint()? as u32;
            Ok::<Vec<u32>, String>(vec![value; count])
        }
        ARRAY_RLE => {
            let count = r.len()?;
            if count > MAX_ARRAY {
                return Err(format!("biomes: rle array length {count} exceeds {MAX_ARRAY}"));
            }
            let mut out = Vec::with_capacity(count);
            while out.len() < count {
                let i = out.len();
                let pred = r.u8()?;
                let value = match pred {
                    PRED_LEFT if i % 4 != 0 => out[i - 1],
                    PRED_UP if i >= 4 => out[i - 4],
                    PRED_PREV => *last
                        .get(i)
                        .ok_or_else(|| "biomes: previous array too short".to_string())?,
                    PRED_LITERAL => r.varint()? as u32,
                    _ => return Err("biomes: bad run prediction".into()),
                };
                let run = r.len()?.checked_add(1).ok_or("biomes: run overflow")?;
                if out.len().checked_add(run).is_none_or(|end| end > count) {
                    return Err("biomes: run past array end".into());
                }
                out.extend(std::iter::repeat_n(value, run));
            }
            Ok::<Vec<u32>, String>(out)
        }
        _ => Err("biomes: bad array token".into()),
    }?;
    Ok((decoded, true))
}

fn parse_literal_payload(ty: u8, name: &str, payload: &[u8]) -> Result<(String, Tag), String> {
    let name_len = u16::try_from(name.len()).map_err(|_| "biomes: name too long".to_string())?;
    let mut buf = Vec::with_capacity(3 + name.len() + payload.len());
    buf.push(ty);
    buf.extend_from_slice(&name_len.to_be_bytes());
    buf.extend_from_slice(name.as_bytes());
    buf.extend_from_slice(payload);
    let mut pos = 0usize;
    let (n, tag) =
        nbt::parse_named(&buf, &mut pos).map_err(|e| format!("biomes: bad literal: {e}"))?;
    if pos != buf.len() {
        return Err("biomes: trailing bytes in literal".into());
    }
    Ok((n, tag))
}

enum FieldToken {
    Palette(usize),
    Data(Vec<u32>),
    Literal(String, Tag),
}

/// Decode a token stream back into the exact `biomes` stream bytes.
pub fn decode(data: &[u8]) -> Result<Vec<u8>, String> {
    let mut r = Rd { b: data, p: 0 };
    if r.u8()? != VERSION {
        return Err("biomes: unsupported transform version".into());
    }
    let names = read_dict(&mut r)?;
    let palettes = read_palettes(&mut r, &names)?;

    let n_tags = r.len()?;
    if n_tags > data.len() || n_tags > MAX_TAGS {
        return Err("biomes: tag count exceeds the token stream".into());
    }
    let mut tags: Vec<(String, Tag)> = Vec::with_capacity(n_tags.min(1 << 20));
    let mut patterns: Vec<Vec<u32>> = Vec::new();
    let mut pattern_bytes = 0usize;
    let mut last: Vec<u32> = Vec::new();
    for _ in 0..n_tags {
        match r.u8()? {
            TAG_STRUCT => {
                let n_fields = r.len()?;
                if n_fields > r.b.len().saturating_sub(r.p) || n_fields > MAX_FIELDS {
                    return Err("biomes: field count exceeds the token stream".into());
                }
                let mut tokens: Vec<FieldToken> = Vec::with_capacity(n_fields.min(1 << 20));
                for _ in 0..n_fields {
                    match r.u8()? {
                        FIELD_PALETTE => {
                            let id = r.varint()? as usize;
                            if id >= palettes.len() {
                                return Err("biomes: palette id out of range".into());
                            }
                            tokens.push(FieldToken::Palette(id));
                        }
                        FIELD_DATA => {
                            let (vals, is_new) = decode_array(&mut r, &patterns, &last)?;
                            if is_new {
                                pattern_bytes = pattern_bytes
                                    .checked_add(vals.len().saturating_mul(4))
                                    .ok_or("biomes: pattern size overflow")?;
                                if patterns.len() >= MAX_PATTERNS
                                    || pattern_bytes > MAX_PATTERN_BYTES
                                {
                                    return Err("biomes: pattern table exceeds its limit".into());
                                }
                                patterns.push(vals.clone());
                            }
                            last = vals.clone();
                            tokens.push(FieldToken::Data(vals));
                        }
                        FIELD_LITERAL => {
                            let ty = r.u8()?;
                            let key_len = r.len()?;
                            let key = r.bytes(key_len)?;
                            let key = String::from_utf8(key.to_vec())
                                .map_err(|_| "biomes: field name is not UTF-8".to_string())?;
                            let payload_len = r.len()?;
                            let payload = r.bytes(payload_len)?;
                            let (n, tag) = parse_literal_payload(ty, &key, payload)?;
                            tokens.push(FieldToken::Literal(n, tag));
                        }
                        _ => return Err("biomes: bad field token".into()),
                    }
                }
                // `data` may precede `palette` in the field order; resolve the
                // palette id first so every array repacks at the exact width.
                let palette_len = tokens.iter().find_map(|t| match t {
                    FieldToken::Palette(id) => Some(palettes[*id].len()),
                    _ => None,
                });
                let mut fields = Vec::with_capacity(tokens.len());
                for token in tokens {
                    match token {
                        FieldToken::Palette(id) => {
                            let items = palettes[id]
                                .iter()
                                .map(|s| Tag::Str(s.clone()))
                                .collect();
                            fields.push((
                                "palette".to_string(),
                                Tag::List {
                                    elem_type: TAG_STRING,
                                    items,
                                },
                            ));
                        }
                        FieldToken::Data(vals) => {
                            let n = palette_len
                                .ok_or_else(|| "biomes: data without palette".to_string())?;
                            if vals.iter().any(|&v| v as usize >= n) {
                                return Err("biomes: biome id outside palette".into());
                            }
                            let arr = Tag::LongArray(pack_biomes(&vals, biome_bits(n)));
                            fields.push(("data".to_string(), arr));
                        }
                        FieldToken::Literal(name, tag) => fields.push((name, tag)),
                    }
                }
                tags.push(("biomes".to_string(), Tag::Compound(fields)));
            }
            TAG_LITERAL => {
                let len = r.len()?;
                let bytes = r.bytes(len)?;
                let mut pos = 0usize;
                let (n, tag) = nbt::parse_named(bytes, &mut pos)
                    .map_err(|e| format!("biomes: bad literal tag: {e}"))?;
                if pos != bytes.len() {
                    return Err("biomes: trailing bytes in literal tag".into());
                }
                tags.push((n, tag));
            }
            _ => return Err("biomes: bad tag token".into()),
        }
    }
    if r.p != data.len() {
        return Err("biomes: trailing bytes in token stream".into());
    }

    let mut out = Vec::new();
    for (name, tag) in &tags {
        nbt::write_named(&mut out, name, tag);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn huge_array_counts_are_rejected() {
        // ARRAY_CONST followed by a varint count far above the limit.
        let mut token = vec![ARRAY_CONST];
        write_varint(&mut token, (MAX_ARRAY as u64) + 1);
        write_varint(&mut token, 0);
        let mut r = Rd { b: &token, p: 0 };
        let last = [0u32; 64];
        assert!(decode_array(&mut r, &[], &last).is_err());

        let mut ok = vec![ARRAY_CONST];
        write_varint(&mut ok, 64);
        write_varint(&mut ok, 3);
        let mut r2 = Rd { b: &ok, p: 0 };
        let (vals, _) = decode_array(&mut r2, &[], &last).expect("64 entries are valid");
        assert_eq!(vals.len(), 64);
    }
    use crate::nbt::TAG_COMPOUND;

    fn named_biomes(fields: Vec<(String, Tag)>) -> Vec<u8> {
        let mut out = Vec::new();
        nbt::write_named(&mut out, "biomes", &Tag::Compound(fields));
        out
    }

    fn palette(items: &[&str]) -> Tag {
        Tag::List {
            elem_type: TAG_STRING,
            items: items.iter().map(|s| Tag::Str((*s).to_string())).collect(),
        }
    }

    fn standard(fields: &[&str], vals: &[u32]) -> Vec<u8> {
        let bits = biome_bits(fields.len());
        named_biomes(vec![
            ("data".to_string(), Tag::LongArray(pack_biomes(vals, bits))),
            ("palette".to_string(), palette(fields)),
        ])
    }

    fn round_trip(raw: &[u8]) {
        let token = encode(raw).expect("transform should accept this stream");
        let back = decode(&token).expect("transform should decode");
        assert_eq!(back, raw, "transform did not round-trip");
    }

    fn vals(palette_len: usize, seed: u32) -> Vec<u32> {
        (0..64)
            .map(|i| ((i as u32).wrapping_mul(seed).wrapping_add(i as u32)) % palette_len as u32)
            .collect()
    }

    #[test]
    fn const_array_round_trips() {
        let raw = standard(&["minecraft:plains"], &[0u32; 64]);
        round_trip(&raw);
        let token = encode(&raw).unwrap();
        assert!(token.contains(&ARRAY_CONST));
    }

    #[test]
    fn runs_and_checkerboards_round_trip() {
        let names = [
            "minecraft:plains",
            "minecraft:forest",
            "minecraft:desert",
            "minecraft:ocean",
        ];
        // Long runs.
        let mut runs = vec![0u32; 64];
        for v in runs.iter_mut().take(48).skip(16) {
            *v = 2;
        }
        round_trip(&standard(&names, &runs));
        // Alternating checkerboard: no run is longer than one cell.
        let checker: Vec<u32> = (0..64).map(|i| ((i / 4) % 2) as u32).collect();
        round_trip(&standard(&names, &checker));
        let checker_x: Vec<u32> = (0..64).map(|i| (i % 2) as u32).collect();
        round_trip(&standard(&names, &checker_x));
    }



    #[test]
    fn repeated_palettes_and_patterns_use_ids() {
        let mut raw = Vec::new();
        let names = ["minecraft:plains", "minecraft:forest"];
        let a = standard(&names, &vals(2, 7));
        let b = standard(&names, &vals(2, 13));
        for _ in 0..200 {
            raw.extend_from_slice(&a);
            raw.extend_from_slice(&b);
        }
        // A new pattern after many references: pattern ids must stay in step
        // with the encoder's first-occurrence dictionary.
        raw.extend_from_slice(&standard(&names, &vals(2, 29)));
        round_trip(&raw);
        let token = encode(&raw).unwrap();
        assert!(token.len() < raw.len() / 4, "token stream did not shrink");
        assert!(token.contains(&ARRAY_PATTERN));
    }

    #[test]
    fn different_palettes_with_same_length_round_trip() {
        let mut raw = Vec::new();
        raw.extend_from_slice(&standard(&["minecraft:plains", "minecraft:forest"], &vals(2, 3)));
        raw.extend_from_slice(&standard(&["minecraft:swamp", "minecraft:jungle"], &vals(2, 5)));
        raw.extend_from_slice(&standard(&["minecraft:plains"], &[0; 64]));
        round_trip(&raw);
    }

    #[test]
    fn nonstandard_biome_ids_round_trip() {
        // More than 16 entries needs 5-bit cells; modded names and duplicate
        // palette entries must be preserved exactly.
        let names: Vec<String> = (0..20).map(|i| format!("mymod:biome_{i}")).collect();
        let refs: Vec<&str> = names.iter().map(|s| s.as_str()).collect();
        round_trip(&standard(&refs, &vals(20, 9)));

        let dup = [
            "minecraft:plains",
            "minecraft:plains",
            "somemod:weird_biome[custom=true]",
            "minecraft:forest",
        ];
        round_trip(&standard(&dup, &vals(4, 11)));

        // A single-entry palette with no data tag at all.
        let raw = named_biomes(vec![("palette".to_string(), palette(&["minecraft:the_void"]))]);
        round_trip(&raw);
    }

    #[test]
    fn field_and_key_order_are_preserved() {
        let names = ["minecraft:plains", "minecraft:forest"];
        let bits = biome_bits(2);
        for data_first in [false, true] {
            let data = ("data".to_string(), Tag::LongArray(pack_biomes(&vals(2, 3), bits)));
            let pal = ("palette".to_string(), palette(&names));
            let extra = ("custom".to_string(), Tag::Int(9));
            let fields = if data_first {
                vec![data, extra, pal]
            } else {
                vec![pal, extra, data]
            };
            let raw = named_biomes(fields);
            round_trip(&raw);
            let token = encode(&raw).unwrap();
            let back = decode(&token).unwrap();
            let (_, Tag::Compound(fields)) = nbt::parse_named(&back, &mut 0).unwrap() else {
                panic!()
            };
            let keys: Vec<&str> = fields.iter().map(|(k, _)| k.as_str()).collect();
            if data_first {
                assert_eq!(keys, ["data", "custom", "palette"]);
            } else {
                assert_eq!(keys, ["palette", "custom", "data"]);
            }
        }
    }

    #[test]
    fn noncanonical_packing_and_shapes_stay_literal() {
        // Trailing garbage bits that do not repack, an empty long array, a
        // non-string palette and a non-`biomes` tag all have to round-trip.
        let mut raw = Vec::new();
        raw.extend_from_slice(&named_biomes(vec![
            ("palette".to_string(), palette(&["minecraft:plains", "minecraft:forest"])),
            ("data".to_string(), Tag::LongArray(vec![-1])),
        ]));
        raw.extend_from_slice(&named_biomes(vec![
            ("palette".to_string(), palette(&["minecraft:plains"])),
            ("data".to_string(), Tag::LongArray(Vec::new())),
        ]));
        raw.extend_from_slice(&named_biomes(vec![
            (
                "palette".to_string(),
                Tag::List {
                    elem_type: TAG_COMPOUND,
                    items: vec![Tag::Compound(vec![])],
                },
            ),
        ]));
        let mut other = Vec::new();
        nbt::write_named(&mut other, "biomes", &Tag::Str("not a compound".into()));
        raw.extend_from_slice(&other);
        let mut other = Vec::new();
        nbt::write_named(&mut other, "not_biomes", &Tag::Int(3));
        raw.extend_from_slice(&other);
        round_trip(&raw);
    }

    #[test]
    fn empty_stream_round_trips() {
        let token = encode(&[]).unwrap();
        assert_eq!(decode(&token).unwrap(), Vec::<u8>::new());
    }
}
