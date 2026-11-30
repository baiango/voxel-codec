use std::fs;
use std::path::PathBuf;

use voxel_codec::codec::{self, EntropyCoder, Options, PaqScope, SkeletonCoder, Transform};
use voxel_codec::nbt::{self, Document, Tag, TAG_COMPOUND};
use voxel_codec::region::{self, Header, OutChunk};

fn tmp(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("voxel-codec-test-{}-{name}", std::process::id()));
    let _ = fs::remove_dir_all(&d);
    fs::create_dir_all(&d).unwrap();
    d
}

fn section(y: i8, palette: &[&str], indices: Option<&[u16; 4096]>) -> Tag {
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
    let mut idx = [0u16; 4096];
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

#[test]
fn whole_archive_round_trips_a_synthetic_region() {
    let dir = tmp("in");
    let mca = dir.join("r.0.0.mca");
    let header = Header {
        locations: [0; 1024],
        timestamps: {
            let mut t = [0u32; 1024];
            t[0] = 12345;
            t
        },
    };
    let nbt = chunk_nbt();
    region::write_region(
        &mca,
        &header,
        &[OutChunk {
            index: 0,
            compression: region::COMPRESSION_ZLIB,
            nbt: &nbt,
        }],
    )
    .unwrap();

    for (coder, scope) in [
        (EntropyCoder::Huffman, PaqScope::Chunk),
        (EntropyCoder::Paq, PaqScope::Chunk),
        (EntropyCoder::Paq, PaqScope::Region),
        (EntropyCoder::Vpaq, PaqScope::Chunk),
        (EntropyCoder::Vpaq, PaqScope::Region),
    ] {
        let archive = dir.join("world.voxc");
        let out = tmp("out");
        let opts = Options {
            coder,
            paq_scope: scope,
            skeleton: SkeletonCoder::Xz,
            transform: Transform::Boxes,
            gpu: false,
            ..Options::default()
        };
        codec::pack(&mca, &archive, opts).unwrap();
        codec::unpack(&archive, &out).unwrap();
        let back = region::read_region(&out.join("r.0.0.mca")).unwrap();
        assert_eq!(back.header.timestamps, header.timestamps);
        assert_eq!(back.chunks.len(), 1);
        assert_eq!(back.chunks[0].nbt, nbt);
    }

    for transform in [
        Transform::Rle1,
        Transform::Rle2,
        Transform::IdxY,
        Transform::Idx,
    ] {
        let archive = dir.join("world-rle.voxc");
        let out = tmp("out-rle");
        let opts = Options {
            coder: EntropyCoder::Huffman,
            paq_scope: PaqScope::Chunk,
            skeleton: SkeletonCoder::Xz,
            transform,
            gpu: false,
            ..Options::default()
        };
        codec::pack(&mca, &archive, opts).unwrap();
        codec::unpack(&archive, &out).unwrap();
        let back = region::read_region(&out.join("r.0.0.mca")).unwrap();
        assert_eq!(back.chunks[0].nbt, nbt);
    }

    // Default path: no box transform, complete NBT in the skeleton.
    let archive = dir.join("world-none.voxc");
    let out = tmp("out-none");
    let opts = Options {
        coder: EntropyCoder::Huffman,
        paq_scope: PaqScope::Chunk,
        skeleton: SkeletonCoder::Xz,
        transform: Transform::None,
        gpu: false,
        ..Options::default()
    };
    codec::pack(&mca, &archive, opts).unwrap();
    codec::unpack(&archive, &out).unwrap();
    let back = region::read_region(&out.join("r.0.0.mca")).unwrap();
    assert_eq!(back.chunks[0].nbt, nbt);

    // Non-default voxel model parameters are stored in the archive.
    let archive = dir.join("world-vpaq-params.voxc");
    let out = tmp("out-vpaq-params");
    let opts = Options {
        coder: EntropyCoder::Vpaq,
        paq_scope: PaqScope::Chunk,
        skeleton: SkeletonCoder::Xz,
        transform: Transform::Vpaq,
        gpu: false,
        vpaq_params: voxel_codec::vpaq::VpaqParams {
            table_bits: 15,
            ctx_mask: 0b0011_0111,
            table_shift: 5,
            weight_shift: 11,
            weight_init: 4096,
            flags: 0,
        },
        vpaq_search: 0,
        vpaq_search_chunks: 0,
    };
    codec::pack(&mca, &archive, opts).unwrap();
    codec::unpack(&archive, &out).unwrap();
    let back = region::read_region(&out.join("r.0.0.mca")).unwrap();
    assert_eq!(back.chunks[0].nbt, nbt);
}
