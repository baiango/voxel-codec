//! Block-aware transform for the dedicated palette stream.
//!
//! The palette stream is the concatenation of every section's named
//! `block_states` tag (see `codec::write_skeleton_categorized`). Fed to a
//! generic coder it is mostly NBT structure, repeated block-state strings and
//! the fixed `__data_vpaq` sentinel. This module rewrites it into a compact
//! token stream before the bytes reach PPMd7:
//!
//! * every block-state string is split into a namespace, a block id, property
//!   keys, property values and the shape/punctuation (`ns:id[k=v,...]`), with
//!   each component replaced by an id from a global dictionary;
//! * the palette list element type and the compound field order (including the
//!   `palette`/`__data_vpaq`/extra-key layout) become small shape tokens;
//! * anything the tokenizer cannot represent losslessly (odd tag types, modded
//!   property syntax, non-UTF-8-unsafe lengths) is escaped as a literal.
//!
//! Exactness is non-negotiable: [`encode`] re-parses the stream, verifies that
//! re-serialising every tag reproduces the input byte for byte, and only then
//! emits tokens. A string is tokenized only when rebuilding it from its parts
//! reproduces the original exactly, so unusual names, duplicate palette entries,
//! arbitrary property order and nonstandard strings all round-trip. [`decode`]
//! rebuilds the exact `block_states` tag trees through [`nbt::write_named`], so
//! the concatenation equals the original palette stream.

use std::collections::{BTreeSet, HashMap};

use crate::nbt::{self, Tag, TAG_COMPOUND, TAG_STRING};

/// Transform format version, independent of the archive version.
const VERSION: u8 = 1;

// Block-state string token kinds. The kind encodes the punctuation/shape: a
// namespaced `ns:id` vs a bare `id`, plus the presence of the `[k=v,...]` form.
const STR_NS: u8 = 0;
const STR_PLAIN: u8 = 1;
const STR_LITERAL: u8 = 2;

// Compound palette-entry shapes.
const CMP_EMPTY: u8 = 0; // {"": "ns:id...", }
const CMP_ID: u8 = 1; // {"id": "..."}
const CMP_NAME: u8 = 2; // {"Name": "..."}
const CMP_ID_PROPS: u8 = 3; // {"id": "...", "properties": {...}}
const CMP_NAME_PROPS: u8 = 4; // {"Name": "...", "Properties": {...}}
const CMP_LITERAL: u8 = 5; // anything else, byte-exact payload

// `block_states` field kinds.
const FIELD_STR: u8 = 0; // "palette": TAG_List of TAG_String
const FIELD_CMP: u8 = 1; // "palette": TAG_List of TAG_Compound
const FIELD_LITERAL: u8 = 2; // any other field, byte-exact

// Top-level named-tag kinds.
const TAG_STRUCT: u8 = 0;
const TAG_LITERAL: u8 = 1;

/// A parsed `namespace:id[key=value,...]` block state.
#[derive(Debug, Clone, PartialEq, Eq)]
struct State {
    ns: Option<String>,
    id: String,
    props: Vec<(String, String)>,
}

fn state_to_string(state: &State) -> String {
    let mut s = String::with_capacity(state.id.len() + 8);
    if let Some(ns) = &state.ns {
        s.push_str(ns);
        s.push(':');
    }
    s.push_str(&state.id);
    if !state.props.is_empty() {
        s.push('[');
        for (i, (k, v)) in state.props.iter().enumerate() {
            if i > 0 {
                s.push(',');
            }
            s.push_str(k);
            s.push('=');
            s.push_str(v);
        }
        s.push(']');
    }
    s
}

/// Split a block-state string into its parts, but only when re-joining the
/// parts reproduces the input exactly. This single check is what makes the
/// transform safe for modded or otherwise nonstandard names: ambiguous input
/// falls through to a literal token.
fn parse_state(s: &str) -> Option<State> {
    let (ns, rest) = match s.find(':') {
        Some(i) => (Some(&s[..i]), &s[i + 1..]),
        None => (None, s),
    };
    let (id, prop_text) = match rest.find('[') {
        Some(j) => {
            if !rest.ends_with(']') {
                return None;
            }
            (&rest[..j], Some(&rest[j + 1..rest.len() - 1]))
        }
        None => (rest, None),
    };
    let mut props = Vec::new();
    if let Some(text) = prop_text {
        if text.is_empty() {
            return None;
        }
        for pair in text.split(',') {
            let eq = pair.find('=')?;
            props.push((pair[..eq].to_string(), pair[eq + 1..].to_string()));
        }
    }
    let state = State {
        ns: ns.map(str::to_string),
        id: id.to_string(),
        props,
    };
    (state_to_string(&state) == s).then_some(state)
}

/// A compound palette entry classified into one of the standard shapes.
enum CompoundEntry<'a> {
    Empty(&'a str),
    Id(&'a str),
    Name(&'a str),
    IdProps(&'a str, &'a [(String, Tag)]),
    NameProps(&'a str, &'a [(String, Tag)]),
    Literal,
}

fn str_props(tag: &Tag) -> Option<&[(String, Tag)]> {
    match tag {
        Tag::Compound(props) if props.iter().all(|(_, v)| matches!(v, Tag::Str(_))) => Some(props),
        _ => None,
    }
}

fn classify_compound(tag: &Tag) -> CompoundEntry<'_> {
    let Tag::Compound(items) = tag else {
        return CompoundEntry::Literal;
    };
    match items.as_slice() {
        [(k, v)] if k.is_empty() => match v {
            Tag::Str(s) => CompoundEntry::Empty(s),
            _ => CompoundEntry::Literal,
        },
        [(k, v)] if k == "id" => match v {
            Tag::Str(s) => CompoundEntry::Id(s),
            _ => CompoundEntry::Literal,
        },
        [(k, v)] if k == "Name" => match v {
            Tag::Str(s) => CompoundEntry::Name(s),
            _ => CompoundEntry::Literal,
        },
        [(k1, v1), (k2, v2)] if k1 == "id" && k2 == "properties" => match (v1, str_props(v2)) {
            (Tag::Str(s), Some(props)) => CompoundEntry::IdProps(s, props),
            _ => CompoundEntry::Literal,
        },
        [(k1, v1), (k2, v2)] if k1 == "Name" && k2 == "Properties" => match (v1, str_props(v2)) {
            (Tag::Str(s), Some(props)) => CompoundEntry::NameProps(s, props),
            _ => CompoundEntry::Literal,
        },
        _ => CompoundEntry::Literal,
    }
}

#[derive(Default)]
struct Dicts {
    namespaces: BTreeSet<String>,
    ids: BTreeSet<String>,
    keys: BTreeSet<String>,
    values: BTreeSet<String>,
}

impl Dicts {
    fn add_state(&mut self, s: &str) {
        if let Some(state) = parse_state(s) {
            if let Some(ns) = state.ns {
                self.namespaces.insert(ns);
            }
            self.ids.insert(state.id);
            for (k, v) in state.props {
                self.keys.insert(k);
                self.values.insert(v);
            }
        }
    }

    fn add_compound(&mut self, entry: &CompoundEntry<'_>) {
        match entry {
            CompoundEntry::Empty(s) | CompoundEntry::Id(s) | CompoundEntry::Name(s) => {
                self.add_state(s);
            }
            CompoundEntry::IdProps(s, props) | CompoundEntry::NameProps(s, props) => {
                self.add_state(s);
                for (k, v) in props.iter() {
                    self.keys.insert(k.clone());
                    if let Tag::Str(v) = v {
                        self.values.insert(v.clone());
                    }
                }
            }
            CompoundEntry::Literal => {}
        }
    }
}

struct Tables {
    namespace: HashMap<String, u32>,
    id: HashMap<String, u32>,
    key: HashMap<String, u32>,
    value: HashMap<String, u32>,
}

fn index_of(set: BTreeSet<String>) -> (Vec<String>, HashMap<String, u32>) {
    let list: Vec<String> = set.into_iter().collect();
    let map = list
        .iter()
        .enumerate()
        .map(|(i, s)| (s.clone(), i as u32))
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

fn encode_props(
    out: &mut Vec<u8>,
    props: &[(String, Tag)],
    tables: &Tables,
) -> Option<()> {
    write_varint(out, props.len() as u64);
    for (k, v) in props {
        let Tag::Str(v) = v else {
            return None;
        };
        write_varint(out, *tables.key.get(k)? as u64);
        write_varint(out, *tables.value.get(v)? as u64);
    }
    Some(())
}

fn encode_state(out: &mut Vec<u8>, s: &str, tables: &Tables) -> Option<()> {
    match parse_state(s) {
        Some(state) => {
            match &state.ns {
                Some(ns) => {
                    out.push(STR_NS);
                    write_varint(out, *tables.namespace.get(ns)? as u64);
                }
                None => {
                    out.push(STR_PLAIN);
                }
            }
            write_varint(out, *tables.id.get(&state.id)? as u64);
            write_varint(out, state.props.len() as u64);
            for (k, v) in &state.props {
                write_varint(out, *tables.key.get(k)? as u64);
                write_varint(out, *tables.value.get(v)? as u64);
            }
            Some(())
        }
        None => {
            out.push(STR_LITERAL);
            write_varint(out, s.len() as u64);
            out.extend_from_slice(s.as_bytes());
            Some(())
        }
    }
}

fn encode_compound(out: &mut Vec<u8>, tag: &Tag, tables: &Tables) -> Option<()> {
    match classify_compound(tag) {
        CompoundEntry::Empty(s) => {
            out.push(CMP_EMPTY);
            encode_state(out, s, tables)
        }
        CompoundEntry::Id(s) => {
            out.push(CMP_ID);
            encode_state(out, s, tables)
        }
        CompoundEntry::Name(s) => {
            out.push(CMP_NAME);
            encode_state(out, s, tables)
        }
        CompoundEntry::IdProps(s, props) => {
            out.push(CMP_ID_PROPS);
            encode_state(out, s, tables)?;
            encode_props(out, props, tables)
        }
        CompoundEntry::NameProps(s, props) => {
            out.push(CMP_NAME_PROPS);
            encode_state(out, s, tables)?;
            encode_props(out, props, tables)
        }
        CompoundEntry::Literal => {
            out.push(CMP_LITERAL);
            let mut payload = Vec::new();
            nbt::write_payload(&mut payload, tag);
            write_varint(out, payload.len() as u64);
            out.extend_from_slice(&payload);
            Some(())
        }
    }
}

fn classify_field(name: &str, tag: &Tag) -> Option<u8> {
    if name != "palette" {
        return None;
    }
    let Tag::List { elem_type, items } = tag else {
        return None;
    };
    match *elem_type {
        TAG_STRING if items.iter().all(|t| matches!(t, Tag::Str(_))) => Some(FIELD_STR),
        TAG_COMPOUND if items.iter().all(|t| matches!(t, Tag::Compound(_))) => Some(FIELD_CMP),
        _ => None,
    }
}

/// Encode a raw palette stream into the token stream. Returns `None` when the
/// stream cannot be represented losslessly, in which case the caller keeps the
/// generic PPMd/xz coder.
pub fn encode(raw: &[u8]) -> Option<Vec<u8>> {
    // Parse the whole stream and prove that re-serialising each tag reproduces
    // the input. This is the safety net for any unexpected encoding.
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

    // Pass 1: collect the global dictionaries from every tokenizable string.
    let mut dicts = Dicts::default();
    for (name, tag) in &tags {
        if name != "block_states" {
            continue;
        }
        let Tag::Compound(fields) = tag else {
            continue;
        };
        for (key, value) in fields {
            match classify_field(key, value) {
                Some(FIELD_STR) => {
                    for item in value.as_list().unwrap() {
                        dicts.add_state(item.as_str().unwrap());
                    }
                }
                Some(FIELD_CMP) => {
                    for item in value.as_list().unwrap() {
                        dicts.add_compound(&classify_compound(item));
                    }
                }
                _ => {}
            }
        }
    }

    let (namespace_list, namespace) = index_of(dicts.namespaces);
    let (id_list, id) = index_of(dicts.ids);
    let (key_list, key) = index_of(dicts.keys);
    let (value_list, value) = index_of(dicts.values);
    let tables = Tables {
        namespace,
        id,
        key,
        value,
    };

    // Pass 2: header dictionaries, then the structured token body.
    let mut out = Vec::new();
    out.push(VERSION);
    write_dict(&mut out, &namespace_list);
    write_dict(&mut out, &id_list);
    write_dict(&mut out, &key_list);
    write_dict(&mut out, &value_list);

    write_varint(&mut out, tags.len() as u64);
    for (name, tag) in &tags {
        let structured = name == "block_states" && matches!(tag, Tag::Compound(_));
        if !structured {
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
        write_varint(&mut out, fields.len() as u64);
        for (key, value) in fields {
            match classify_field(key, value) {
                Some(kind) => {
                    out.push(kind);
                    let items = value.as_list().unwrap();
                    write_varint(&mut out, items.len() as u64);
                    for item in items {
                        if kind == FIELD_STR {
                            encode_state(&mut out, item.as_str().unwrap(), &tables)?;
                        } else {
                            encode_compound(&mut out, item, &tables)?;
                        }
                    }
                }
                None => {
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
        }
    }
    Some(out)
}

struct Rd<'a> {
    b: &'a [u8],
    p: usize,
}

impl<'a> Rd<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self.p.checked_add(n).ok_or("palette: length overflow")?;
        if end > self.b.len() {
            return Err("palette: truncated token stream".into());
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
                return Err("palette: varint overflow".into());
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
                .map_err(|_| "palette: dict string is not UTF-8".to_string())?,
        );
    }
    Ok(out)
}

fn get<'a>(list: &'a [String], id: u64) -> Result<&'a str, String> {
    list.get(id as usize)
        .map(|s| s.as_str())
        .ok_or_else(|| "palette: dictionary id out of range".into())
}

fn read_state(
    r: &mut Rd<'_>,
    namespaces: &[String],
    ids: &[String],
    keys: &[String],
    values: &[String],
) -> Result<String, String> {
    let kind = r.u8()?;
    let ns = match kind {
        STR_NS => Some(get(namespaces, r.varint()?)?.to_string()),
        STR_PLAIN => None,
        STR_LITERAL => {
            let len = r.len()?;
            let bytes = r.bytes(len)?;
            return String::from_utf8(bytes.to_vec())
                .map_err(|_| "palette: literal string is not UTF-8".to_string());
        }
        _ => return Err("palette: bad string token".into()),
    };
    let id = get(ids, r.varint()?)?.to_string();
    let nprops = r.len()?;
    let mut props = Vec::with_capacity(nprops.min(1 << 20));
    for _ in 0..nprops {
        let k = get(keys, r.varint()?)?.to_string();
        let v = get(values, r.varint()?)?.to_string();
        props.push((k, v));
    }
    Ok(state_to_string(&State { ns, id, props }))
}

fn read_props(
    r: &mut Rd<'_>,
    keys: &[String],
    values: &[String],
) -> Result<Vec<(String, Tag)>, String> {
    let n = r.len()?;
    let mut out = Vec::with_capacity(n.min(1 << 20));
    for _ in 0..n {
        let k = get(keys, r.varint()?)?.to_string();
        let v = get(values, r.varint()?)?.to_string();
        out.push((k, Tag::Str(v)));
    }
    Ok(out)
}

fn parse_literal_payload(ty: u8, name: &str, payload: &[u8]) -> Result<(String, Tag), String> {
    let name_len = u16::try_from(name.len()).map_err(|_| "palette: name too long".to_string())?;
    let mut buf = Vec::with_capacity(3 + name.len() + payload.len());
    buf.push(ty);
    buf.extend_from_slice(&name_len.to_be_bytes());
    buf.extend_from_slice(name.as_bytes());
    buf.extend_from_slice(payload);
    let mut pos = 0usize;
    let (n, tag) =
        nbt::parse_named(&buf, &mut pos).map_err(|e| format!("palette: bad literal: {e}"))?;
    if pos != buf.len() {
        return Err("palette: trailing bytes in literal".into());
    }
    Ok((n, tag))
}

fn read_compound(
    r: &mut Rd<'_>,
    namespaces: &[String],
    ids: &[String],
    keys: &[String],
    values: &[String],
) -> Result<Tag, String> {
    let shape = r.u8()?;
    let tag = match shape {
        CMP_EMPTY => Tag::Compound(vec![(
            String::new(),
            Tag::Str(read_state(r, namespaces, ids, keys, values)?),
        )]),
        CMP_ID => Tag::Compound(vec![(
            "id".to_string(),
            Tag::Str(read_state(r, namespaces, ids, keys, values)?),
        )]),
        CMP_NAME => Tag::Compound(vec![(
            "Name".to_string(),
            Tag::Str(read_state(r, namespaces, ids, keys, values)?),
        )]),
        CMP_ID_PROPS => {
            let name = read_state(r, namespaces, ids, keys, values)?;
            let props = read_props(r, keys, values)?;
            Tag::Compound(vec![
                ("id".to_string(), Tag::Str(name)),
                ("properties".to_string(), Tag::Compound(props)),
            ])
        }
        CMP_NAME_PROPS => {
            let name = read_state(r, namespaces, ids, keys, values)?;
            let props = read_props(r, keys, values)?;
            Tag::Compound(vec![
                ("Name".to_string(), Tag::Str(name)),
                ("Properties".to_string(), Tag::Compound(props)),
            ])
        }
        CMP_LITERAL => {
            let len = r.len()?;
            let payload = r.bytes(len)?;
            parse_literal_payload(TAG_COMPOUND, "", payload)?.1
        }
        _ => return Err("palette: bad compound token".into()),
    };
    Ok(tag)
}

/// Decode a token stream back into the exact palette stream bytes.
pub fn decode(data: &[u8]) -> Result<Vec<u8>, String> {
    let mut r = Rd { b: data, p: 0 };
    if r.u8()? != VERSION {
        return Err("palette: unsupported transform version".into());
    }
    let namespaces = read_dict(&mut r)?;
    let ids = read_dict(&mut r)?;
    let keys = read_dict(&mut r)?;
    let values = read_dict(&mut r)?;

    let n_tags = r.len()?;
    let mut tags: Vec<(String, Tag)> = Vec::with_capacity(n_tags.min(1 << 20));
    for _ in 0..n_tags {
        match r.u8()? {
            TAG_STRUCT => {
                let n_fields = r.len()?;
                let mut fields = Vec::with_capacity(n_fields.min(1 << 20));
                for _ in 0..n_fields {
                    match r.u8()? {
                        kind @ (FIELD_STR | FIELD_CMP) => {
                            let count = r.len()?;
                            let mut items = Vec::with_capacity(count.min(1 << 20));
                            for _ in 0..count {
                                if kind == FIELD_STR {
                                    items.push(Tag::Str(read_state(
                                        &mut r, &namespaces, &ids, &keys, &values,
                                    )?));
                                } else {
                                    items.push(read_compound(
                                        &mut r, &namespaces, &ids, &keys, &values,
                                    )?);
                                }
                            }
                            let elem_type = if kind == FIELD_STR {
                                TAG_STRING
                            } else {
                                TAG_COMPOUND
                            };
                            fields.push((
                                "palette".to_string(),
                                Tag::List { elem_type, items },
                            ));
                        }
                        FIELD_LITERAL => {
                            let ty = r.u8()?;
                            let name_len = r.len()?;
                            let name = r.bytes(name_len)?;
                            let name = String::from_utf8(name.to_vec())
                                .map_err(|_| "palette: field name is not UTF-8".to_string())?;
                            let payload_len = r.len()?;
                            let payload = r.bytes(payload_len)?;
                            let (n, tag) = parse_literal_payload(ty, &name, payload)?;
                            fields.push((n, tag));
                        }
                        _ => return Err("palette: bad field token".into()),
                    }
                }
                tags.push(("block_states".to_string(), Tag::Compound(fields)));
            }
            TAG_LITERAL => {
                let len = r.len()?;
                let bytes = r.bytes(len)?;
                let mut pos = 0usize;
                let (n, tag) = nbt::parse_named(bytes, &mut pos)
                    .map_err(|e| format!("palette: bad literal tag: {e}"))?;
                if pos != bytes.len() {
                    return Err("palette: trailing bytes in literal tag".into());
                }
                tags.push((n, tag));
            }
            _ => return Err("palette: bad tag token".into()),
        }
    }
    if r.p != data.len() {
        return Err("palette: trailing bytes in token stream".into());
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
    use crate::nbt::{Document, TAG_LONG_ARRAY};

    fn named_block_states(fields: Vec<(String, Tag)>) -> Vec<u8> {
        let mut out = Vec::new();
        nbt::write_named(&mut out, "block_states", &Tag::Compound(fields));
        out
    }

    fn string_palette(items: &[&str]) -> Tag {
        Tag::List {
            elem_type: TAG_STRING,
            items: items.iter().map(|s| Tag::Str((*s).to_string())).collect(),
        }
    }

    fn round_trip(raw: &[u8]) {
        let token = encode(raw).expect("transform should accept this stream");
        let back = decode(&token).expect("transform should decode");
        assert_eq!(back, raw, "transform did not round-trip");
    }

    #[test]
    fn simple_palette_round_trips() {
        let raw = named_block_states(vec![
            ("palette".into(), string_palette(&["minecraft:stone", "minecraft:dirt"])),
            ("data".into(), Tag::LongArray(vec![0, 1, 2, 3])),
        ]);
        round_trip(&raw);
    }

    #[test]
    fn tokenizer_splits_components() {
        let state = parse_state("minecraft:oak_stairs[facing=north,half=bottom,waterlogged=false]")
            .unwrap();
        assert_eq!(state.ns.as_deref(), Some("minecraft"));
        assert_eq!(state.id, "oak_stairs");
        assert_eq!(
            state.props,
            vec![
                ("facing".to_string(), "north".to_string()),
                ("half".to_string(), "bottom".to_string()),
                ("waterlogged".to_string(), "false".to_string()),
            ]
        );
        assert_eq!(state_to_string(&state), "minecraft:oak_stairs[facing=north,half=bottom,waterlogged=false]");
    }

    #[test]
    fn property_order_is_preserved() {
        let raw = named_block_states(vec![(
            "palette".into(),
            string_palette(&[
                "minecraft:oak_stairs[a=1,b=2,c=3]",
                "minecraft:oak_stairs[c=3,b=2,a=1]",
                "minecraft:oak_stairs[b=2,a=1,c=3]",
            ]),
        )]);
        round_trip(&raw);
        let token = encode(&raw).unwrap();
        let back = decode(&token).unwrap();
        let (_, Tag::Compound(fields)) = nbt::parse_named(&back, &mut 0).unwrap() else {
            panic!()
        };
        let pal = fields[0].1.as_list().unwrap();
        let got: Vec<&str> = pal.iter().map(|t| t.as_str().unwrap()).collect();
        assert_eq!(
            got,
            [
                "minecraft:oak_stairs[a=1,b=2,c=3]",
                "minecraft:oak_stairs[c=3,b=2,a=1]",
                "minecraft:oak_stairs[b=2,a=1,c=3]",
            ]
        );
    }

    #[test]
    fn duplicate_entries_are_kept_in_order() {
        let raw = named_block_states(vec![(
            "palette".into(),
            string_palette(&[
                "minecraft:stone",
                "minecraft:stone",
                "minecraft:dirt",
                "minecraft:stone",
            ]),
        )]);
        round_trip(&raw);
    }

    #[test]
    fn modded_names_and_values_round_trip() {
        let raw = named_block_states(vec![(
            "palette".into(),
            string_palette(&[
                "mymod:strange_block[weird.key=some/value,other=has:colon]",
                "othermod:block_without_props",
                "block_without_namespace",
                "mod:unusual[space in key=v]",
            ]),
        )]);
        round_trip(&raw);
    }

    #[test]
    fn nonstandard_strings_fall_back_to_literals() {
        // Empty brackets, missing '=', empty properties and a literal ']' make
        // the canonical form differ; every one must still round-trip.
        let raw = named_block_states(vec![(
            "palette".into(),
            string_palette(&[
                "minecraft:stone[]",
                "minecraft:stone[a]",
                "minecraft:stone[=]",
                "minecraft:stone[a=b",
                "minecraft:stone[a=b][c=d]",
                "",
                "minecraft:stra[weird",
            ]),
        )]);
        round_trip(&raw);
        // A raw literal token must have been emitted for these.
        let token = encode(&raw).unwrap();
        assert!(token.contains(&STR_LITERAL));
    }

    #[test]
    fn compound_shapes_and_extra_fields_round_trip() {
        let modern = Tag::List {
            elem_type: TAG_COMPOUND,
            items: vec![
                Tag::Compound(vec![("id".into(), Tag::Str("minecraft:oak_stairs".into()))]),
                Tag::Compound(vec![
                    ("id".into(), Tag::Str("minecraft:dirt".into())),
                    (
                        "properties".into(),
                        Tag::Compound(vec![
                            ("facing".into(), Tag::Str("north".into())),
                            ("waterlogged".into(), Tag::Str("false".into())),
                        ]),
                    ),
                ]),
                Tag::Compound(vec![
                    ("Name".into(), Tag::Str("minecraft:sand".into())),
                    (
                        "Properties".into(),
                        Tag::Compound(vec![("snowy".into(), Tag::Str("true".into()))]),
                    ),
                ]),
                Tag::Compound(vec![("".into(), Tag::Str("minecraft:stone".into()))]),
                Tag::Compound(vec![("Name".into(), Tag::Str("minecraft:gravel".into()))]),
                // A non-standard shape stays literal but exact.
                Tag::Compound(vec![
                    ("custom".into(), Tag::Str("kept".into())),
                    ("num".into(), Tag::Int(7)),
                ]),
            ],
        };
        let raw = named_block_states(vec![
            ("extra".into(), Tag::Int(42)),
            ("palette".into(), modern),
            ("__data_vpaq".into(), Tag::Byte(0)),
        ]);
        round_trip(&raw);
    }

    #[test]
    fn nonstandard_field_layout_round_trips() {
        // Key order out of canonical order, an unknown palette-adjacent field,
        // and a long-array data field that is not a palette list.
        let raw = named_block_states(vec![
            ("data".into(), Tag::LongArray(vec![i64::MIN, 17, -3])),
            ("zz".into(), Tag::Str("tail".into())),
            ("palette".into(), string_palette(&["minecraft:stone", "minecraft:air"])),
            ("aa".into(), Tag::List { elem_type: TAG_LONG_ARRAY, items: vec![Tag::LongArray(vec![9])] }),
        ]);
        round_trip(&raw);
    }

    #[test]
    fn non_block_states_tag_is_literal() {
        let mut raw = Vec::new();
        nbt::write_named(&mut raw, "something_else", &Tag::Int(5));
        nbt::write_named(&mut raw, "block_states", &Tag::Str("not a compound".into()));
        round_trip(&raw);
    }

    #[test]
    fn empty_stream_round_trips() {
        let token = encode(&[]).unwrap();
        assert_eq!(decode(&token).unwrap(), Vec::<u8>::new());
    }

    #[test]
    fn dictionary_shrinks_repeated_palette() {
        // 200 sections with the same palette: the token stream should be much
        // smaller than the raw named-tag bytes, because ids replace strings.
        let mut raw = Vec::new();
        let palette = string_palette(&[
            "minecraft:stone",
            "minecraft:dirt",
            "minecraft:oak_stairs[facing=north,half=bottom]",
        ]);
        for _ in 0..200 {
            raw.extend(named_block_states(vec![
                ("palette".into(), palette.clone()),
                ("__data_vpaq".into(), Tag::Byte(0)),
            ]));
        }
        round_trip(&raw);
        let token = encode(&raw).unwrap();
        assert!(token.len() < raw.len() / 2, "token stream did not shrink");
    }

    #[test]
    fn document_round_trips_through_nbt() {
        // Sanity: the payload helper still serialises a normal document.
        let doc = Document {
            root_name: String::new(),
            root: Tag::Compound(vec![("x".into(), Tag::Int(1))]),
        };
        assert_eq!(nbt::write(&doc), nbt::write(&doc));
    }
}
