//! NBT-aware token transform for the non-voxel skeleton stream.
//!
//! The skeleton that remains after palette/biome extraction still spends bytes
//! on NBT framing: every compound field repeats a key string and a type byte,
//! every string repeats its full value, and every list/array carries 4- or
//! 8-byte lengths. `xz -9e` sees the raw bytes and models them, but the
//! dictionary replaces the repeated structure with ids before xz runs.
//!
//! The token stream is deliberately simple and self-describing:
//!
//! * a `(key, type)` field dictionary turns each compound field header into a
//!   varint id; a first use writes `id == current size`, the key string and the
//!   type byte, so the decoder grows the same dictionary in lockstep;
//! * every string (names and payloads) is a global string-dictionary id, again
//!   defined in first-use order and never written as a separate table;
//! * list element types stay explicit, while list/array/compound counts and
//!   string/byte-array lengths become varints instead of 4-byte big-endian;
//! * bare `TAG_End` items (the `other` category's chunk terminator) round-trip
//!   as a one-byte opcode.
//!
//! Exactness is non-negotiable: [`encode`] parses the input as a sequence of
//! named tags / bare ends, re-serialises every item and requires the result to
//! equal the input byte for byte. If that fails the caller keeps raw `xz`.
//! [`decode`] rebuilds through [`nbt::write_named`], so key order, types and
//! payload bytes are unchanged.
//!
//! A zigzag-varint mode for `Short`/`Int`/`Long` payloads is available as an
//! experiment, but it loses to fixed-width integers on real skeleton streams
//! (the high bytes of coordinates and seeds are not compressible and the extra
//! length entropy costs more than it saves), so the default is off.

use std::collections::HashMap;

use crate::nbt::{self, Tag};

/// Transform format version, independent of the archive version.
const VERSION: u8 = 1;

/// Flags stored right after the version.
const FLAG_VARINT_INTS: u8 = 1;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Options {
    /// Zigzag-varint `Short`/`Int`/`Long` payloads instead of fixed width.
    pub varint_ints: bool,
}

fn write_varint(out: &mut Vec<u8>, mut v: u64) {
    while v >= 0x80 {
        out.push((v as u8) | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}

fn zigzag(v: i64) -> u64 {
    ((v << 1) ^ (v >> 63)) as u64
}

fn unzigzag(v: u64) -> i64 {
    ((v >> 1) as i64) ^ -((v & 1) as i64)
}

/// A top-level item: a named tag, or the bare `TAG_End` that the `other`
/// category carries at the end of each chunk root.
fn parse_items(raw: &[u8]) -> Option<Vec<Option<(String, Tag)>>> {
    let mut items = Vec::new();
    let mut pos = 0usize;
    while pos < raw.len() {
        let start = pos;
        if raw[pos] == nbt::TAG_END {
            pos += 1;
            items.push(None);
            continue;
        }
        let (name, tag) = nbt::parse_named(raw, &mut pos).ok()?;
        let mut check = Vec::new();
        nbt::write_named(&mut check, &name, &tag);
        if check != raw[start..pos] {
            return None;
        }
        items.push(Some((name, tag)));
    }
    Some(items)
}

struct Enc {
    out: Vec<u8>,
    varint_ints: bool,
    strings: HashMap<String, u32>,
    fields: HashMap<(String, u8), u32>,
}

impl Enc {
    fn string(&mut self, s: &str) {
        if let Some(&id) = self.strings.get(s) {
            write_varint(&mut self.out, id as u64);
            return;
        }
        let id = self.strings.len() as u32;
        self.strings.insert(s.to_string(), id);
        write_varint(&mut self.out, id as u64);
        write_varint(&mut self.out, s.len() as u64);
        self.out.extend_from_slice(s.as_bytes());
    }

    fn field(&mut self, key: &str, ty: u8) {
        if let Some(&id) = self.fields.get(&(key.to_string(), ty)) {
            write_varint(&mut self.out, id as u64);
            return;
        }
        let id = self.fields.len() as u32;
        self.fields.insert((key.to_string(), ty), id);
        write_varint(&mut self.out, id as u64);
        self.string(key);
        self.out.push(ty);
    }

    fn payload(&mut self, tag: &Tag) {
        match tag {
            Tag::Byte(v) => self.out.push(*v as u8),
            Tag::Short(v) if self.varint_ints => write_varint(&mut self.out, zigzag(*v as i64)),
            Tag::Int(v) if self.varint_ints => write_varint(&mut self.out, zigzag(*v as i64)),
            Tag::Long(v) if self.varint_ints => write_varint(&mut self.out, zigzag(*v)),
            Tag::Short(v) => self.out.extend_from_slice(&v.to_be_bytes()),
            Tag::Int(v) => self.out.extend_from_slice(&v.to_be_bytes()),
            Tag::Long(v) => self.out.extend_from_slice(&v.to_be_bytes()),
            Tag::Float(v) => self.out.extend_from_slice(&v.to_be_bytes()),
            Tag::Double(v) => self.out.extend_from_slice(&v.to_be_bytes()),
            Tag::ByteArray(v) => {
                write_varint(&mut self.out, v.len() as u64);
                self.out.extend(v.iter().map(|&b| b as u8));
            }
            Tag::Str(s) => self.string(s),
            Tag::List { elem_type, items } => {
                self.out.push(*elem_type);
                write_varint(&mut self.out, items.len() as u64);
                for item in items {
                    self.payload(item);
                }
            }
            Tag::Compound(fields) => {
                write_varint(&mut self.out, fields.len() as u64);
                for (key, value) in fields {
                    let ty = value.type_id();
                    self.field(key, ty);
                    self.payload(value);
                }
            }
            Tag::IntArray(v) => {
                write_varint(&mut self.out, v.len() as u64);
                for x in v {
                    if self.varint_ints {
                        write_varint(&mut self.out, zigzag(*x as i64));
                    } else {
                        self.out.extend_from_slice(&x.to_be_bytes());
                    }
                }
            }
            Tag::LongArray(v) => {
                write_varint(&mut self.out, v.len() as u64);
                for x in v {
                    if self.varint_ints {
                        write_varint(&mut self.out, zigzag(*x));
                    } else {
                        self.out.extend_from_slice(&x.to_be_bytes());
                    }
                }
            }
        }
    }
}

/// Encode a raw NBT stream into the token stream. Returns `None` when the
/// stream is not a sequence of named tags / bare `TAG_End`s, or when
/// re-serialising an item does not reproduce it byte for byte.
pub fn encode(raw: &[u8]) -> Option<Vec<u8>> {
    encode_with(raw, Options::default())
}

pub fn encode_with(raw: &[u8], opts: Options) -> Option<Vec<u8>> {
    let items = parse_items(raw)?;
    let mut enc = Enc {
        out: Vec::with_capacity(raw.len()),
        varint_ints: opts.varint_ints,
        strings: HashMap::new(),
        fields: HashMap::new(),
    };
    enc.out.push(VERSION);
    enc.out.push(if opts.varint_ints {
        FLAG_VARINT_INTS
    } else {
        0
    });
    for item in &items {
        match item {
            None => enc.out.push(nbt::TAG_END),
            Some((name, tag)) => {
                enc.out.push(tag.type_id());
                enc.string(name);
                enc.payload(tag);
            }
        }
    }
    Some(enc.out)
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
        let end = self.p.checked_add(n).ok_or("ntok: length overflow")?;
        if end > self.b.len() {
            return Err("ntok: truncated token stream".into());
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
                return Err("ntok: varint overflow".into());
            }
        }
        Ok(v)
    }
    fn len(&mut self) -> Result<usize, String> {
        usize::try_from(self.varint()?).map_err(|_| "ntok: length overflow".into())
    }
}

struct Dec {
    strings: Vec<String>,
    fields: Vec<(String, u8)>,
    varint_ints: bool,
    depth: usize,
}

/// Maximum container nesting accepted from a token stream, matching the NBT
/// parser's own limit. Without it a crafted archive can overflow the stack.
const MAX_DEPTH: usize = 512;

impl Dec {
    fn enter(&mut self) -> Result<(), String> {
        if self.depth >= MAX_DEPTH {
            return Err("ntok: nesting depth exceeds 512".into());
        }
        self.depth += 1;
        Ok(())
    }

    fn string(&mut self, r: &mut Rd<'_>) -> Result<String, String> {
        let id = r.len()?;
        if id < self.strings.len() {
            return Ok(self.strings[id].clone());
        }
        if id != self.strings.len() {
            return Err("ntok: string id out of range".into());
        }
        let n = r.len()?;
        let s = String::from_utf8(r.take(n)?.to_vec())
            .map_err(|_| "ntok: string is not UTF-8".to_string())?;
        self.strings.push(s.clone());
        Ok(s)
    }

    fn field(&mut self, r: &mut Rd<'_>) -> Result<(String, u8), String> {
        let id = r.len()?;
        if id < self.fields.len() {
            return Ok(self.fields[id].clone());
        }
        if id != self.fields.len() {
            return Err("ntok: field id out of range".into());
        }
        let key = self.string(r)?;
        let ty = r.u8()?;
        self.fields.push((key.clone(), ty));
        Ok((key, ty))
    }

    fn read_int(&mut self, r: &mut Rd<'_>, width: usize) -> Result<i64, String> {
        if self.varint_ints {
            return Ok(unzigzag(r.varint()?));
        }
        let b = r.take(width)?;
        Ok(match width {
            4 => i32::from_be_bytes(b.try_into().unwrap()) as i64,
            8 => i64::from_be_bytes(b.try_into().unwrap()),
            _ => return Err("ntok: bad integer width".into()),
        })
    }

    fn payload(&mut self, r: &mut Rd<'_>, ty: u8) -> Result<Tag, String> {
        Ok(match ty {
            nbt::TAG_BYTE => Tag::Byte(r.u8()? as i8),
            nbt::TAG_SHORT => {
                if self.varint_ints {
                    Tag::Short(unzigzag(r.varint()?) as i16)
                } else {
                    Tag::Short(i16::from_be_bytes(r.take(2)?.try_into().unwrap()))
                }
            }
            nbt::TAG_INT => {
                if self.varint_ints {
                    Tag::Int(unzigzag(r.varint()?) as i32)
                } else {
                    Tag::Int(i32::from_be_bytes(r.take(4)?.try_into().unwrap()))
                }
            }
            nbt::TAG_LONG => {
                if self.varint_ints {
                    Tag::Long(unzigzag(r.varint()?))
                } else {
                    Tag::Long(i64::from_be_bytes(r.take(8)?.try_into().unwrap()))
                }
            }
            nbt::TAG_FLOAT => Tag::Float(f32::from_be_bytes(r.take(4)?.try_into().unwrap())),
            nbt::TAG_DOUBLE => Tag::Double(f64::from_be_bytes(r.take(8)?.try_into().unwrap())),
            nbt::TAG_BYTE_ARRAY => {
                let n = r.len()?;
                Tag::ByteArray(r.take(n)?.iter().map(|&b| b as i8).collect())
            }
            nbt::TAG_STRING => Tag::Str(self.string(r)?),
            nbt::TAG_LIST => {
                self.enter()?;
                let elem_type = r.u8()?;
                let n = r.len()?;
                if n > r.remaining() {
                    return Err("ntok: list length exceeds the token stream".into());
                }
                let mut items = Vec::with_capacity(n.min(1 << 20));
                for _ in 0..n {
                    items.push(self.payload(r, elem_type)?);
                }
                self.depth -= 1;
                Tag::List { elem_type, items }
            }
            nbt::TAG_COMPOUND => {
                self.enter()?;
                let n = r.len()?;
                if n > r.remaining() {
                    return Err("ntok: compound length exceeds the token stream".into());
                }
                let mut items = Vec::with_capacity(n.min(1 << 20));
                for _ in 0..n {
                    let (key, vty) = self.field(r)?;
                    let value = self.payload(r, vty)?;
                    items.push((key, value));
                }
                self.depth -= 1;
                Tag::Compound(items)
            }
            nbt::TAG_INT_ARRAY => {
                let n = r.len()?;
                let mut v = Vec::with_capacity(n.min(1 << 22));
                for _ in 0..n {
                    v.push(self.read_int(r, 4)? as i32);
                }
                Tag::IntArray(v)
            }
            nbt::TAG_LONG_ARRAY => {
                let n = r.len()?;
                let mut v = Vec::with_capacity(n.min(1 << 22));
                for _ in 0..n {
                    v.push(self.read_int(r, 8)?);
                }
                Tag::LongArray(v)
            }
            t => return Err(format!("ntok: bad payload type {t}")),
        })
    }
}

/// Decode a token stream back into the exact NBT stream bytes.
pub fn decode(data: &[u8]) -> Result<Vec<u8>, String> {
    let mut r = Rd { b: data, p: 0 };
    let version = r.u8()?;
    if version != VERSION {
        return Err("ntok: unsupported transform version".into());
    }
    let flags = r.u8()?;
    if flags & !FLAG_VARINT_INTS != 0 {
        return Err("ntok: unsupported flag".into());
    }
    let mut dec = Dec {
        strings: Vec::new(),
        fields: Vec::new(),
        varint_ints: flags & FLAG_VARINT_INTS != 0,
        depth: 0,
    };
    let mut out = Vec::new();
    while r.p < data.len() {
        let ty = r.u8()?;
        if ty == nbt::TAG_END {
            out.push(nbt::TAG_END);
            continue;
        }
        if !(1..=12).contains(&ty) {
            return Err("ntok: bad item type".into());
        }
        let name = dec.string(&mut r)?;
        let tag = dec.payload(&mut r, ty)?;
        nbt::write_named(&mut out, &name, &tag);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nesting_depth_is_capped() {
        let mut dec = Dec {
            strings: Vec::new(),
            fields: Vec::new(),
            varint_ints: false,
            depth: 0,
        };
        for _ in 0..MAX_DEPTH {
            dec.enter().expect("depth below the limit is accepted");
        }
        assert!(dec.enter().is_err(), "depth above the limit must be rejected");
    }
    use crate::nbt::{TAG_COMPOUND, TAG_SHORT, TAG_STRING};

    fn ok(raw: &[u8], opts: Options) {
        let token = encode_with(raw, opts)
            .unwrap_or_else(|| panic!("transform should accept this stream ({opts:?})"));
        let back =
            decode(&token).unwrap_or_else(|e| panic!("transform should decode ({opts:?}): {e}"));
        assert_eq!(back, raw, "transform did not round-trip ({opts:?})");
    }

    fn sample() -> Vec<u8> {
        let doc = nbt::Document {
            root_name: String::new(),
            root: Tag::Compound(vec![
                ("xPos".into(), Tag::Int(17)),
                ("zPos".into(), Tag::Int(-4)),
                ("Status".into(), Tag::Str("minecraft:full".into())),
                (
                    "block_entities".into(),
                    Tag::List {
                        elem_type: TAG_COMPOUND,
                        items: vec![
                            Tag::Compound(vec![
                                ("id".into(), Tag::Str("minecraft:chest".into())),
                                ("x".into(), Tag::Int(1)),
                                ("y".into(), Tag::Int(2)),
                                ("z".into(), Tag::Int(3)),
                                (
                                    "Items".into(),
                                    Tag::List {
                                        elem_type: TAG_COMPOUND,
                                        items: vec![Tag::Compound(vec![
                                            ("id".into(), Tag::Str("minecraft:stone".into())),
                                            ("Count".into(), Tag::Byte(5)),
                                        ])],
                                    },
                                ),
                            ]),
                            Tag::Compound(vec![
                                ("id".into(), Tag::Str("minecraft:chest".into())),
                                ("x".into(), Tag::Int(4)),
                            ]),
                        ],
                    },
                ),
                (
                    "entities".into(),
                    Tag::List {
                        elem_type: TAG_COMPOUND,
                        items: vec![],
                    },
                ),
                ("LastUpdate".into(), Tag::Long(1234567890123)),
                (
                    "Rotation".into(),
                    Tag::List {
                        elem_type: TAG_SHORT,
                        items: vec![Tag::Short(0), Tag::Short(90)],
                    },
                ),
                ("UUID".into(), Tag::IntArray(vec![i32::MIN, -1, 0, 42])),
                (
                    "data".into(),
                    Tag::LongArray(vec![i64::MIN, -1, 0, 1, i64::MAX]),
                ),
            ]),
        };
        nbt::write(&doc)
    }

    #[test]
    fn document_round_trips_both_integer_modes() {
        let raw = sample();
        ok(&raw, Options::default());
        ok(&raw, Options { varint_ints: true });
    }

    #[test]
    fn top_level_end_items_round_trip() {
        let mut raw = Vec::new();
        raw.push(nbt::TAG_END);
        nbt::write_named(&mut raw, "xPos", &Tag::Int(3));
        raw.push(nbt::TAG_END);
        nbt::write_named(&mut raw, "xPos", &Tag::Int(3));
        raw.push(nbt::TAG_END);
        ok(&raw, Options::default());
        ok(&raw, Options { varint_ints: true });
    }

    #[test]
    fn nonstandard_shapes_round_trip() {
        let mut raw = Vec::new();
        let tag = Tag::Compound(vec![
            (String::new(), Tag::Compound(vec![])),
            ("a".into(), Tag::Str(String::new())),
            ("a".into(), Tag::Str(String::new())),
            (
                "l".into(),
                Tag::List {
                    elem_type: TAG_COMPOUND,
                    items: vec![Tag::Compound(vec![("k".into(), Tag::Long(-7))])],
                },
            ),
            (
                "z".into(),
                Tag::List {
                    elem_type: nbt::TAG_END,
                    items: vec![],
                },
            ),
            ("b".into(), Tag::ByteArray(vec![-1, 0, 1])),
            ("f".into(), Tag::Float(1.5)),
            ("d".into(), Tag::Double(-2.25)),
            (
                "s".into(),
                Tag::List {
                    elem_type: TAG_STRING,
                    items: vec![Tag::Str("x".into()), Tag::Str("x".into())],
                },
            ),
        ]);
        nbt::write_named(&mut raw, "", &tag);
        nbt::write_named(&mut raw, "empty", &Tag::Compound(vec![]));
        ok(&raw, Options::default());
        ok(&raw, Options { varint_ints: true });
    }

    #[test]
    fn empty_stream_round_trips() {
        let token = encode(&[]).unwrap();
        assert_eq!(decode(&token).unwrap(), Vec::<u8>::new());
    }

    #[test]
    fn non_nbt_input_is_rejected() {
        assert!(encode(b"hello world").is_none());
        assert!(encode(&[0xff, 0x00, 0x01]).is_none());
    }
}
