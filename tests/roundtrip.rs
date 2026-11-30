use std::fs;
use std::path::PathBuf;

use voxel_codec::codec::{self, Options, PaqScope, SkeletonCoder};
use voxel_codec::nbt::{self, Document, Tag, TAG_COMPOUND};
use voxel_codec::region::{self, Header, OutChunk};

fn tmp(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("voxel-codec-test-{}-{name}", std::process::id()));
    let _ = fs::remove_dir_all(&d);
    fs::create_dir_all(&d).unwrap();
    d
}

fn section(y: i8, palette: &[&str], indices: Option<&[u8; 4096]>) -> Tag {
    let mut bc = vec![(
        "palette".to_string(),
        Tag::List {
            elem_type: nbt::TAG_STRING,
            items: palette.iter().map(|s| Tag::Str(s.to_string())).collect(),
        },
    )];
    if let Some(idx) = indices {
        let bits = 4u32;
        let per = 64 / bits as usize;
        let mut words = vec![0u64; 4096usize.div_ceil(per)];
        for (i, &v) in idx.iter().enumerate() {
            words[i / per] |= (v as u64) << ((i % per) * bits as usize);
        }
        bc.push((
            "data".to_string(),
            Tag::LongArray(words.into_iter().map(|w| w as i64).collect()),
        ));
    }
    Tag::Compound(vec![
        ("block_states".to_string(), Tag::Compound(bc)),
        ("Y".to_string(), Tag::Byte(y)),
    ])
}

fn chunk_nbt() -> Vec<u8> {
    let mut idx = [0u8; 4096];
    for y in 0..16 {
        for z in 0..16 {
            for x in 0..16 {
                let i = x + 16 * (z + 16 * y);
                idx[i] = if (x == 4 && z == 4 && y < 3) || (x == 9 && z == 9 && y < 5) {
                    0
                } else if y < 8 {
                    1
                } else {
                    2
                };
            }
        }
    }
    let root = Tag::Compound(vec![
        ("DataVersion".to_string(), Tag::Int(5023)),
        (
            "sections".to_string(),
            Tag::List {
                elem_type: TAG_COMPOUND,
                items: vec![
                    section(
                        -4,
                        &["minecraft:air", "minecraft:stone", "minecraft:dirt"],
                        Some(&idx),
                    ),
                    section(5, &["minecraft:stone"], None),
                ],
            },
        ),
    ]);
    nbt::write(&Document {
        root_name: String::new(),
        root,
    })
}

fn write_region(path: &PathBuf, timestamp: u32, nbt: &[u8]) -> Header {
    let header = Header {
        locations: [0; 1024],
        timestamps: {
            let mut t = [0u32; 1024];
            t[0] = timestamp;
            t
        },
    };
    region::write_region(
        path,
        &header,
        &[OutChunk {
            index: 0,
            compression: region::COMPRESSION_ZLIB,
            nbt,
        }],
    )
    .unwrap();
    header
}

fn adjacent_chunk_nbt() -> Vec<u8> {
    let mut sections = Vec::new();
    // Mixed ordering: some pairs are directly below each other, others are
    // not, so both the carried layer and the zero fallback are exercised.
    for &y in &[-4i8, -2, -3, 0, 1, 5] {
        let mut idx = [0u8; 4096];
        for yy in 0..16usize {
            for z in 0..16usize {
                for x in 0..16usize {
                    let i = x + 16 * (z + 16 * yy);
                    idx[i] = ((x + yy / 2 + z + (y as usize) * 3) & 3) as u8;
                }
            }
        }
        sections.push(section(
            y,
            &[
                "minecraft:air",
                "minecraft:stone",
                "minecraft:dirt",
                "minecraft:grass_block",
            ],
            Some(&idx),
        ));
    }
    let root = Tag::Compound(vec![
        ("DataVersion".to_string(), Tag::Int(5023)),
        (
            "sections".to_string(),
            Tag::List {
                elem_type: TAG_COMPOUND,
                items: sections,
            },
        ),
    ]);
    nbt::write(&Document {
        root_name: String::new(),
        root,
    })
}

#[test]
fn cross_section_below_archive_round_trips() {
    let dir = tmp("below-in");
    let nbt = adjacent_chunk_nbt();
    write_region(&dir.join("r.0.0.mca"), 42, &nbt);

    for scope in [PaqScope::Chunk, PaqScope::Region] {
        let archive = dir.join(format!("below-{}.voxc", scope as u8));
        let out = tmp(&format!("below-out-{}", scope as u8));
        let opts = Options {
            paq_scope: scope,
            skeleton: SkeletonCoder::Zlib,
            gpu: false,
            vpaq_params: voxel_codec::vpaq::VpaqParams::default(),
            vpaq_search: 0,
            vpaq_search_chunks: 0,
            vpaq_search_sched: voxel_codec::codec::SearchSched::Queue,
        };
        codec::pack(&dir, &archive, opts).unwrap();
        codec::unpack(&archive, &out).unwrap();
        let back = region::read_region(&out.join("r.0.0.mca")).unwrap();
        assert_eq!(back.chunks.len(), 1);
        assert_eq!(back.chunks[0].nbt, nbt);
    }
}

#[test]
fn vpaq_archive_round_trips_a_synthetic_world() {
    let dir = tmp("in");
    let nbt = chunk_nbt();
    let header_a = write_region(&dir.join("r.0.0.mca"), 12345, &nbt);
    let header_b = write_region(&dir.join("r.1.0.mca"), 67890, &nbt);

    let tuned = voxel_codec::vpaq::VpaqParams {
        table_bits: 15,
        ctx_mask: 0b0011_0111,
        table_shift: 5,
        weight_shift: 11,
        weight_init: 4096,
        flags: 1,
    };

    let cases = [
        (
            "chunk-default",
            PaqScope::Chunk,
            SkeletonCoder::Xz,
            voxel_codec::vpaq::VpaqParams::default(),
        ),
        (
            "region-default",
            PaqScope::Region,
            SkeletonCoder::Zlib,
            voxel_codec::vpaq::VpaqParams::default(),
        ),
        ("chunk-tuned", PaqScope::Chunk, SkeletonCoder::Xz, tuned),
        ("region-tuned", PaqScope::Region, SkeletonCoder::Zlib, tuned),
    ];

    for (name, scope, skeleton, vpaq_params) in cases {
        let archive = dir.join(format!("world-{name}.voxc"));
        let out = tmp(&format!("out-{name}"));
        let opts = Options {
            paq_scope: scope,
            skeleton,
            gpu: false,
            vpaq_params,
            vpaq_search: 0,
            vpaq_search_chunks: 0,
            vpaq_search_sched: voxel_codec::codec::SearchSched::Queue,
        };
        codec::pack(&dir, &archive, opts).unwrap();
        codec::unpack(&archive, &out).unwrap();

        let a = region::read_region(&out.join("r.0.0.mca")).unwrap();
        let b = region::read_region(&out.join("r.1.0.mca")).unwrap();
        assert_eq!(a.header.timestamps, header_a.timestamps);
        assert_eq!(b.header.timestamps, header_b.timestamps);
        assert_eq!(a.chunks.len(), 1);
        assert_eq!(b.chunks.len(), 1);
        assert_eq!(a.chunks[0].nbt, nbt);
        assert_eq!(b.chunks[0].nbt, nbt);
    }
}
