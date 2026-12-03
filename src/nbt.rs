//! Minimal, byte-exact NBT reader/writer.
//!
//! The codec does not just need the voxels: it needs to rebuild every chunk's
//! NBT document exactly, including fields it does not understand. So this is a
//! full tag tree, not a schema-specific parser. Quantities are kept in their
//! on-disk representation (byte arrays stay `u8`, long arrays stay `i64`) so
//! serialising a parsed tree reproduces the input bytes.
//!
//! List element types are preserved even for empty lists, and compound key
//! order is preserved (a `Vec`, not a map). Both matter for byte equality.

use std::fmt;

pub const TAG_END: u8 = 0;
pub const TAG_BYTE: u8 = 1;
pub const TAG_SHORT: u8 = 2;
pub const TAG_INT: u8 = 3;
pub const TAG_LONG: u8 = 4;
pub const TAG_FLOAT: u8 = 5;
pub const TAG_DOUBLE: u8 = 6;
pub const TAG_BYTE_ARRAY: u8 = 7;
pub const TAG_STRING: u8 = 8;
pub const TAG_LIST: u8 = 9;
pub const TAG_COMPOUND: u8 = 10;
pub const TAG_INT_ARRAY: u8 = 11;
pub const TAG_LONG_ARRAY: u8 = 12;

#[derive(Debug, Clone)]
pub enum Tag {
    Byte(i8),
    Short(i16),
    Int(i32),
    Long(i64),
    Float(f32),
    Double(f64),
    ByteArray(Vec<i8>),
    /// Strict UTF-8. Chunk NBT is ASCII in practice; a document that is not
    /// valid UTF-8 falls back to being stored raw by the codec.
    Str(String),
    List {
        elem_type: u8,
        items: Vec<Tag>,
    },
    Compound(Vec<(String, Tag)>),
    IntArray(Vec<i32>),
    LongArray(Vec<i64>),
}

impl Tag {
    pub fn type_id(&self) -> u8 {
        match self {
            Tag::Byte(_) => TAG_BYTE,
            Tag::Short(_) => TAG_SHORT,
            Tag::Int(_) => TAG_INT,
            Tag::Long(_) => TAG_LONG,
            Tag::Float(_) => TAG_FLOAT,
            Tag::Double(_) => TAG_DOUBLE,
            Tag::ByteArray(_) => TAG_BYTE_ARRAY,
            Tag::Str(_) => TAG_STRING,
            Tag::List { .. } => TAG_LIST,
            Tag::Compound(_) => TAG_COMPOUND,
            Tag::IntArray(_) => TAG_INT_ARRAY,
            Tag::LongArray(_) => TAG_LONG_ARRAY,
        }
    }

    pub fn get(&self, key: &str) -> Option<&Tag> {
        match self {
            Tag::Compound(items) => items.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }

    pub fn get_mut(&mut self, key: &str) -> Option<&mut Tag> {
        match self {
            Tag::Compound(items) => items.iter_mut().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }

    pub fn as_i64(&self) -> Option<i64> {
        match self {
            Tag::Byte(v) => Some(*v as i64),
            Tag::Short(v) => Some(*v as i64),
            Tag::Int(v) => Some(*v as i64),
            Tag::Long(v) => Some(*v),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Tag::Str(s) => Some(s),
            _ => None,
        }
    }

    pub fn as_list(&self) -> Option<&[Tag]> {
        match self {
            Tag::List { items, .. } => Some(items),
            _ => None,
        }
    }

    pub fn as_list_mut(&mut self) -> Option<&mut Vec<Tag>> {
        match self {
            Tag::List { items, .. } => Some(items),
            _ => None,
        }
    }

    pub fn as_compound(&self) -> Option<&[(String, Tag)]> {
        match self {
            Tag::Compound(items) => Some(items),
            _ => None,
        }
    }

    pub fn as_long_array(&self) -> Option<&[i64]> {
        match self {
            Tag::LongArray(v) => Some(v),
            _ => None,
        }
    }
}

#[derive(Debug)]
pub struct NbtError(pub String);

impl fmt::Display for NbtError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for NbtError {}

pub type Result<T> = std::result::Result<T, NbtError>;

#[derive(Debug, Clone)]
pub struct Document {
    pub root_name: String,
    pub root: Tag,
}

struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| NbtError("length overflow".into()))?;
        if end > self.buf.len() {
            return Err(NbtError(format!(
                "unexpected end at {} (need {}, have {})",
                self.pos,
                n,
                self.buf.len() - self.pos
            )));
        }
        let s = &self.buf[self.pos..end];
        self.pos = end;
        Ok(s)
    }

    fn u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }
    fn i8(&mut self) -> Result<i8> {
        Ok(self.u8()? as i8)
    }
    fn i16(&mut self) -> Result<i16> {
        Ok(i16::from_be_bytes(self.take(2)?.try_into().unwrap()))
    }
    fn i32(&mut self) -> Result<i32> {
        Ok(i32::from_be_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn i64(&mut self) -> Result<i64> {
        Ok(i64::from_be_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn string(&mut self) -> Result<String> {
        let n = self.i16()?;
        if n < 0 {
            return Err(NbtError("negative string length".into()));
        }
        let bytes = self.take(n as usize)?;
        String::from_utf8(bytes.to_vec()).map_err(|_| NbtError("string is not valid UTF-8".into()))
    }

    fn payload(&mut self, ty: u8, depth: u32) -> Result<Tag> {
        if depth > 512 {
            return Err(NbtError("nesting too deep".into()));
        }
        Ok(match ty {
            TAG_BYTE => Tag::Byte(self.i8()?),
            TAG_SHORT => Tag::Short(self.i16()?),
            TAG_INT => Tag::Int(self.i32()?),
            TAG_LONG => Tag::Long(self.i64()?),
            TAG_FLOAT => Tag::Float(f32::from_be_bytes(self.take(4)?.try_into().unwrap())),
            TAG_DOUBLE => Tag::Double(f64::from_be_bytes(self.take(8)?.try_into().unwrap())),
            TAG_BYTE_ARRAY => {
                let n = non_negative(self.i32()?)?;
                Tag::ByteArray(self.take(n)?.iter().map(|&b| b as i8).collect())
            }
            TAG_STRING => Tag::Str(self.string()?),
            TAG_LIST => {
                let elem_type = self.u8()?;
                let n = non_negative(self.i32()?)?;
                // Reserve at most a small amount up front: the length is attacker
                // controlled, and a deep chain of large declarations must not
                // reserve gigabytes before any element is read.
                let mut items = Vec::with_capacity(n.min(4096));
                for _ in 0..n {
                    items.push(self.payload(elem_type, depth + 1)?);
                }
                Tag::List { elem_type, items }
            }
            TAG_COMPOUND => {
                let mut items = Vec::new();
                loop {
                    let t = self.u8()?;
                    if t == TAG_END {
                        break;
                    }
                    let name = self.string()?;
                    let val = self.payload(t, depth + 1)?;
                    items.push((name, val));
                }
                Tag::Compound(items)
            }
            TAG_INT_ARRAY => {
                let n = non_negative(self.i32()?)?;
                let mut v = Vec::with_capacity(n.min(1 << 22));
                for _ in 0..n {
                    v.push(self.i32()?);
                }
                Tag::IntArray(v)
            }
            TAG_LONG_ARRAY => {
                let n = non_negative(self.i32()?)?;
                let mut v = Vec::with_capacity(n.min(1 << 22));
                for _ in 0..n {
                    v.push(self.i64()?);
                }
                Tag::LongArray(v)
            }
            t => return Err(NbtError(format!("unknown tag type {t}"))),
        })
    }

    fn skip_string(&mut self) -> Result<()> {
        let n = self.i16()?;
        if n < 0 {
            return Err(NbtError("negative string length".into()));
        }
        self.take(n as usize)?;
        Ok(())
    }

    /// Advance over a payload without allocating it. Used to index concatenated
    /// named-tag streams (biomes, palettes) cheaply.
    fn skip_payload(&mut self, ty: u8, depth: u32) -> Result<()> {
        if depth > 512 {
            return Err(NbtError("nesting too deep".into()));
        }
        match ty {
            TAG_BYTE => { self.take(1)?; }
            TAG_SHORT => { self.take(2)?; }
            TAG_INT | TAG_FLOAT => { self.take(4)?; }
            TAG_LONG | TAG_DOUBLE => { self.take(8)?; }
            TAG_BYTE_ARRAY => {
                let n = non_negative(self.i32()?)?;
                self.take(n)?;
            }
            TAG_STRING => self.skip_string()?,
            TAG_LIST => {
                let elem = self.u8()?;
                let n = non_negative(self.i32()?)?;
                if elem == TAG_END && n != 0 {
                    return Err(NbtError("non-empty TAG_End list".into()));
                }
                for _ in 0..n {
                    self.skip_payload(elem, depth + 1)?;
                }
            }
            TAG_COMPOUND => loop {
                let t = self.u8()?;
                if t == TAG_END {
                    break;
                }
                self.skip_string()?;
                self.skip_payload(t, depth + 1)?;
            },
            TAG_INT_ARRAY => {
                let n = non_negative(self.i32()?)?;
                let bytes = n.checked_mul(4).ok_or_else(|| NbtError("length overflow".into()))?;
                self.take(bytes)?;
            }
            TAG_LONG_ARRAY => {
                let n = non_negative(self.i32()?)?;
                let bytes = n.checked_mul(8).ok_or_else(|| NbtError("length overflow".into()))?;
                self.take(bytes)?;
            }
            t => return Err(NbtError(format!("unknown tag type {t}"))),
        }
        Ok(())
    }
}

/// Skip one named tag at `*pos`, returning its name. The payload is not
/// materialised; use this to index streams without allocating each tag.
pub fn skip_named(buf: &[u8], pos: &mut usize) -> Result<String> {
    let mut r = Reader { buf, pos: *pos };
    let t = r.u8()?;
    if t == TAG_END {
        return Err(NbtError("unexpected TAG_End in named tag stream".into()));
    }
    let name = r.string()?;
    r.skip_payload(t, 0)?;
    *pos = r.pos;
    Ok(name)
}

fn non_negative(n: i32) -> Result<usize> {
    if n < 0 {
        Err(NbtError(format!("negative length {n}")))
    } else {
        Ok(n as usize)
    }
}

/// Parse one named tag at `*pos`, advancing the cursor. Used by the field
/// coders, whose streams concatenate named tags without a document root.
pub fn parse_named(buf: &[u8], pos: &mut usize) -> Result<(String, Tag)> {
    let mut r = Reader { buf, pos: *pos };
    let t = r.u8()?;
    if t == TAG_END {
        return Err(NbtError("unexpected TAG_End in named tag stream".into()));
    }
    let name = r.string()?;
    let tag = r.payload(t, 0)?;
    *pos = r.pos;
    Ok((name, tag))
}

/// Parse a stream that is one named tag after another. This is the shape of
/// the palette, biomes, block-entity and entity skeleton categories.
pub fn parse_named_all(buf: &[u8]) -> Result<Vec<(String, Tag)>> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    while pos < buf.len() {
        out.push(parse_named(buf, &mut pos)?);
    }
    Ok(out)
}

/// Parse an unnamed-root NBT document (what an Anvil chunk payload contains).
pub fn parse(buf: &[u8]) -> Result<Document> {
    let mut r = Reader { buf, pos: 0 };
    let t = r.u8()?;
    if t != TAG_COMPOUND {
        return Err(NbtError(format!("root is not a compound (type {t})")));
    }
    let root_name = r.string()?;
    let root = r.payload(TAG_COMPOUND, 0)?;
    Ok(Document { root_name, root })
}

pub fn write(doc: &Document) -> Vec<u8> {
    let mut out = Vec::new();
    write_named(&mut out, &doc.root_name, &doc.root);
    out
}

/// Append one named tag (type id, name, payload). Used by the codec to build
/// the skeleton field by field so it can attribute bytes to categories.
pub fn write_named(out: &mut Vec<u8>, name: &str, tag: &Tag) {
    out.push(tag.type_id());
    write_string(out, name);
    write_payload(out, tag);
}

/// Append a tag payload without its type id or name.
pub fn write_payload(out: &mut Vec<u8>, tag: &Tag) {
    match tag {
        Tag::Byte(v) => out.push(*v as u8),
        Tag::Short(v) => out.extend_from_slice(&v.to_be_bytes()),
        Tag::Int(v) => out.extend_from_slice(&v.to_be_bytes()),
        Tag::Long(v) => out.extend_from_slice(&v.to_be_bytes()),
        Tag::Float(v) => out.extend_from_slice(&v.to_be_bytes()),
        Tag::Double(v) => out.extend_from_slice(&v.to_be_bytes()),
        Tag::ByteArray(v) => {
            out.extend_from_slice(&(v.len() as i32).to_be_bytes());
            for &b in v {
                out.push(b as u8);
            }
        }
        Tag::Str(s) => write_string(out, s),
        Tag::List { elem_type, items } => {
            out.push(*elem_type);
            out.extend_from_slice(&(items.len() as i32).to_be_bytes());
            for it in items {
                // Guard: a malformed tree whose item type disagrees with the
                // list header would silently write the wrong bytes.
                debug_assert_eq!(it.type_id(), *elem_type);
                write_payload(out, it);
            }
        }
        Tag::Compound(items) => {
            for (k, v) in items {
                write_named(out, k, v);
            }
            out.push(TAG_END);
        }
        Tag::IntArray(v) => {
            out.extend_from_slice(&(v.len() as i32).to_be_bytes());
            for &x in v {
                out.extend_from_slice(&x.to_be_bytes());
            }
        }
        Tag::LongArray(v) => {
            out.extend_from_slice(&(v.len() as i32).to_be_bytes());
            for &x in v {
                out.extend_from_slice(&x.to_be_bytes());
            }
        }
    }
}

pub fn write_string(out: &mut Vec<u8>, s: &str) {
    let b = s.as_bytes();
    out.extend_from_slice(&(b.len() as i16).to_be_bytes());
    out.extend_from_slice(b);
}

/// Intern a block-state palette entry as a canonical string.
///
/// Minecraft 26.x writes the same conceptual palette in three shapes:
///
/// * `"minecraft:stone"` (a bare string, no properties)
/// * `{"": "minecraft:stone"}` (a one-entry compound left by some save paths)
/// * `{"id": "minecraft:oak_stairs", "properties": {"facing": "north", ...}}`
/// * older worlds use `{"Name": ..., "Properties": {...}}`
///
/// All four map to the same key here. The encoder and the decoder both derive
/// ids from the stored palette entry, so any stable property order is fine.
pub fn block_state_key(tag: &Tag) -> Option<String> {
    let (name, props): (&str, Option<&[(String, Tag)]>) = match tag {
        Tag::Str(s) => (s.as_str(), None),
        Tag::Compound(items) => {
            if let Some((_, v)) = items.iter().find(|(k, _)| k.is_empty()) {
                (v.as_str()?, None)
            } else {
                let name = tag
                    .get("Name")
                    .or_else(|| tag.get("id"))
                    .and_then(Tag::as_str)?;
                let props = tag
                    .get("Properties")
                    .or_else(|| tag.get("properties"))
                    .and_then(Tag::as_compound);
                (name, props)
            }
        }
        _ => return None,
    };

    let mut key = String::from(name);
    if let Some(props) = props {
        if !props.is_empty() {
            key.push('[');
            for (i, (k, v)) in props.iter().enumerate() {
                if i > 0 {
                    key.push(',');
                }
                key.push_str(k);
                key.push('=');
                key.push_str(v.as_str().unwrap_or(""));
            }
            key.push(']');
        }
    }
    Some(key)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn palette_entry_shapes_share_a_key() {
        let bare = Tag::Str("minecraft:stone".into());
        let empty = Tag::Compound(vec![("".into(), Tag::Str("minecraft:stone".into()))]);
        let new = Tag::Compound(vec![
            ("id".into(), Tag::Str("minecraft:oak_stairs".into())),
            (
                "properties".into(),
                Tag::Compound(vec![("facing".into(), Tag::Str("north".into()))]),
            ),
        ]);
        let old = Tag::Compound(vec![
            ("Name".into(), Tag::Str("minecraft:oak_stairs".into())),
            (
                "Properties".into(),
                Tag::Compound(vec![("facing".into(), Tag::Str("north".into()))]),
            ),
        ]);
        assert_eq!(block_state_key(&bare).unwrap(), "minecraft:stone");
        assert_eq!(block_state_key(&empty).unwrap(), "minecraft:stone");
        assert_eq!(
            block_state_key(&new).unwrap(),
            block_state_key(&old).unwrap()
        );
    }

    #[test]
    fn nbt_round_trips() {
        let doc = Document {
            root_name: String::new(),
            root: Tag::Compound(vec![
                ("i".into(), Tag::Int(7)),
                (
                    "list".into(),
                    Tag::List {
                        elem_type: TAG_SHORT,
                        items: vec![Tag::Short(1), Tag::Short(2)],
                    },
                ),
                (
                    "empty".into(),
                    Tag::List {
                        elem_type: TAG_COMPOUND,
                        items: vec![],
                    },
                ),
            ]),
        };
        let bytes = write(&doc);
        assert_eq!(write(&parse(&bytes).unwrap()), bytes);
    }
}
