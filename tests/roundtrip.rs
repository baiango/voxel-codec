use std::fs;
use std::path::PathBuf;

use voxel_codec::codec::{self, Options, PaqScope, SearchSched, SkeletonCoder};
use voxel_codec::nbt::{self, Document, Tag, TAG_COMPOUND};
use voxel_codec::region::{self, Header, OutChunk};
use voxel_codec::vpaq::{
    VpaqParams, DEFAULT_FLAGS, FLAG_BLOCK_CLASS, FLAG_GRAD, FLAG_HIST, FLAG_MATCH, FLAG_SSE2,
};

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
                    idx[i] = (x
                        .wrapping_add(yy / 2)
                        .wrapping_add(z)
                        .wrapping_add((y as usize).wrapping_mul(3))
                        & 3) as u8;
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
            threads: 0,
        };
        codec::pack(&dir, &archive, opts).unwrap();
        codec::unpack(&archive, &out, opts).unwrap();
        let back = region::read_region(&out.join("r.0.0.mca")).unwrap();
        assert_eq!(back.chunks.len(), 1);
        assert_eq!(back.chunks[0].nbt, nbt);
    }
}

fn write_multi_region(path: &PathBuf, timestamp: u32, nbt: &[u8], indices: &[u16]) {
    let mut header = Header::default();
    header.timestamps[0] = timestamp;
    let chunks: Vec<OutChunk<'_>> = indices
        .iter()
        .map(|&index| OutChunk {
            index,
            compression: region::COMPRESSION_ZLIB,
            nbt,
        })
        .collect();
    region::write_region(path, &header, &chunks).unwrap();
}

#[test]
fn threaded_archives_are_byte_identical() {
    let dir = tmp("threaded-in");
    let nbt = chunk_nbt();
    // Several chunks per region, and two regions: chunk scope parallelises the
    // chunks, region scope parallelises the regions.
    write_multi_region(&dir.join("r.0.0.mca"), 11, &nbt, &[0, 1, 7, 42]);
    write_multi_region(&dir.join("r.1.0.mca"), 22, &nbt, &[3, 9, 100]);

    for scope in [PaqScope::Chunk, PaqScope::Region] {
        let base = Options {
            paq_scope: scope,
            skeleton: SkeletonCoder::Zlib,
            gpu: false,
            vpaq_params: voxel_codec::vpaq::VpaqParams::default(),
            vpaq_search: 0,
            vpaq_search_chunks: 0,
            vpaq_search_sched: voxel_codec::codec::SearchSched::Queue,
            threads: 0,
        };
        let serial = dir.join(format!("serial-{}.voxc", scope as u8));
        let threaded = dir.join(format!("threaded-{}.voxc", scope as u8));
        let out = tmp(&format!("threaded-out-{}", scope as u8));
        codec::pack(&dir, &serial, base).unwrap();
        codec::pack(&dir, &threaded, Options { threads: 4, ..base }).unwrap();
        assert_eq!(
            fs::read(&serial).unwrap(),
            fs::read(&threaded).unwrap(),
            "archive bytes differ for {scope:?}"
        );

        codec::unpack(&threaded, &out, Options { threads: 4, ..base }).unwrap();
        for (name, indices) in [
            ("r.0.0.mca", &[0u16, 1, 7, 42][..]),
            ("r.1.0.mca", &[3, 9, 100][..]),
        ] {
            let back = region::read_region(&out.join(name)).unwrap();
            let got: Vec<u16> = back.chunks.iter().map(|c| c.index).collect();
            assert_eq!(got, indices, "chunk set for {name} / {scope:?}");
            for c in &back.chunks {
                assert_eq!(c.nbt, nbt);
            }
        }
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
            threads: 0,
        };
        codec::pack(&dir, &archive, opts).unwrap();
        codec::unpack(&archive, &out, opts).unwrap();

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

#[test]
fn new_cpu_models_round_trip_through_the_archive() {
    let dir = tmp("new-models-in");
    let nbt = adjacent_chunk_nbt();
    write_region(&dir.join("r.0.0.mca"), 4242, &nbt);

    for (name, extra) in [
        ("match", FLAG_MATCH),
        ("sse2", FLAG_SSE2),
        ("grad", FLAG_GRAD),
        ("block-class", FLAG_BLOCK_CLASS),
        ("histogram", FLAG_HIST),
        ("block-hist", FLAG_BLOCK_CLASS | FLAG_HIST),
        (
            "all",
            FLAG_MATCH | FLAG_SSE2 | FLAG_GRAD | FLAG_BLOCK_CLASS | FLAG_HIST,
        ),
    ] {
        let params = VpaqParams {
            table_bits: 15,
            ctx_mask: 0xFFFF,
            table_shift: 1,
            weight_shift: 13,
            weight_init: 8192,
            flags: DEFAULT_FLAGS | extra,
        };
        let archive = dir.join(format!("{name}.voxc"));
        let out = tmp(&format!("new-models-out-{name}"));
        let opts = Options {
            paq_scope: PaqScope::Chunk,
            skeleton: SkeletonCoder::Zlib,
            gpu: false,
            vpaq_params: params,
            vpaq_search: 0,
            vpaq_search_chunks: 0,
            vpaq_search_sched: SearchSched::Queue,
            threads: 0,
        };
        let packed = codec::pack(&dir, &archive, opts).unwrap();
        assert_eq!(packed.vpaq_params.unwrap().flags, params.flags);
        let unpacked = codec::unpack(&archive, &out, opts).unwrap();
        assert_eq!(
            unpacked.vpaq_params.unwrap().flags,
            params.flags,
            "flags must survive archive serialization for {name}"
        );
        let back = region::read_region(&out.join("r.0.0.mca")).unwrap();
        assert_eq!(back.chunks.len(), 1, "{name}");
        assert_eq!(back.chunks[0].nbt, nbt, "{name}");
    }
}

fn heightmap_long_array(values: &[i32; 256]) -> Tag {
    let mut words = vec![0u64; 37];
    for (i, &v) in values.iter().enumerate() {
        words[i / 7] |= (v as u64) << ((i % 7) * 9);
    }
    Tag::LongArray(words.into_iter().map(|w| w as i64).collect())
}

/// One stone/air section at Y=4 above an all-air section at Y=-4. The stone
/// top is y=71, so with min_y=-64 MOTION_BLOCKING is 136 in every column.
fn heightmap_chunk(all_columns_exact: bool) -> Vec<u8> {
    let mut idx = [0u8; 4096];
    for ly in 0..8usize {
        for z in 0..16usize {
            for x in 0..16usize {
                idx[x + 16 * (z + 16 * ly)] = 1;
            }
        }
    }
    let mut values = [136i32; 256];
    if !all_columns_exact {
        values[37] = 137;
    }
    let root = Tag::Compound(vec![
        ("DataVersion".to_string(), Tag::Int(5023)),
        (
            "Heightmaps".to_string(),
            Tag::Compound(vec![
                ("MOTION_BLOCKING".to_string(), heightmap_long_array(&values)),
                ("WORLD_SURFACE".to_string(), heightmap_long_array(&values)),
            ]),
        ),
        (
            "sections".to_string(),
            Tag::List {
                elem_type: TAG_COMPOUND,
                items: vec![
                    section(-4, &["minecraft:air"], None),
                    section(-3, &["minecraft:stone"], None),
                    section(4, &["minecraft:air", "minecraft:stone"], Some(&idx)),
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
fn heightmap_is_recomputed_only_when_exact() {
    let dir = tmp("heightmap-in");
    let exact = heightmap_chunk(true);
    let kept = heightmap_chunk(false);
    write_region(&dir.join("r.0.0.mca"), 1, &exact);
    write_region(&dir.join("r.1.0.mca"), 2, &kept);

    let archive = dir.join("heightmap.voxc");
    let out = tmp("heightmap-out");
    let opts = Options {
        paq_scope: PaqScope::Chunk,
        skeleton: SkeletonCoder::Xz,
        gpu: false,
        vpaq_params: voxel_codec::vpaq::VpaqParams::default(),
        vpaq_search: 0,
        vpaq_search_chunks: 0,
        vpaq_search_sched: SearchSched::Queue,
        threads: 0,
    };
    let stats = codec::pack(&dir, &archive, opts).unwrap();
    assert_eq!(stats.heightmap_omitted_chunks, 1);
    assert_eq!(stats.heightmap_kept_chunks, 1);
    assert!(stats.heightmap_saved_bytes > 0);

    codec::unpack(&archive, &out, opts).unwrap();
    let a = region::read_region(&out.join("r.0.0.mca")).unwrap();
    let b = region::read_region(&out.join("r.1.0.mca")).unwrap();
    assert_eq!(a.chunks[0].nbt, exact);
    assert_eq!(b.chunks[0].nbt, kept);
}

#[cfg(feature = "cuda")]
#[test]
fn gpu_path_rejects_cpu_only_flags_before_loading_a_library() {
    let dir = tmp("gpu-flags-in");
    let nbt = chunk_nbt();
    write_region(&dir.join("r.0.0.mca"), 1, &nbt);
    for extra in [
        FLAG_MATCH,
        FLAG_SSE2,
        FLAG_GRAD,
        FLAG_BLOCK_CLASS,
        FLAG_HIST,
        FLAG_BLOCK_CLASS | FLAG_HIST,
    ] {
        let opts = Options {
            paq_scope: PaqScope::Chunk,
            skeleton: SkeletonCoder::Zlib,
            gpu: true,
            vpaq_params: VpaqParams {
                flags: DEFAULT_FLAGS | extra,
                ..VpaqParams::default()
            },
            vpaq_search: 0,
            vpaq_search_chunks: 0,
            vpaq_search_sched: SearchSched::Queue,
            threads: 0,
        };
        let err = match codec::pack(&dir, &dir.join("gpu.voxc"), opts) {
            Ok(_) => panic!("GPU pack accepted CPU-only model flags {extra}"),
            Err(e) => e,
        };
        assert!(
            err.to_string().contains("CPU-only"),
            "unexpected error: {err}"
        );
    }
}
