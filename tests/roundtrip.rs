use std::fs;
use std::path::PathBuf;

use voxel_codec::codec::{self, Options, PaqScope, SearchSched};
use voxel_codec::nbt::{self, Document, Tag, TAG_COMPOUND};
use voxel_codec::region::{self, Header, OutChunk};
use voxel_codec::vpaq::VpaqParams;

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
        flags: voxel_codec::vpaq::DEFAULT_FLAGS,
    };

    let cases = [
        (
            "chunk-default",
            PaqScope::Chunk,
            voxel_codec::vpaq::VpaqParams::default(),
        ),
        (
            "region-default",
            PaqScope::Region,
            voxel_codec::vpaq::VpaqParams::default(),
        ),
        ("chunk-tuned", PaqScope::Chunk, tuned),
        ("region-tuned", PaqScope::Region, tuned),
    ];

    for (name, scope, vpaq_params) in cases {
        let archive = dir.join(format!("world-{name}.voxc"));
        let out = tmp(&format!("out-{name}"));
        let opts = Options {
            paq_scope: scope,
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


fn heightmap_long_array(values: &[i32; 256]) -> Tag {
    let mut words = vec![0u64; 37];
    for (i, &v) in values.iter().enumerate() {
        words[i / 7] |= (v as u64) << ((i % 7) * 9);
    }
    Tag::LongArray(words.into_iter().map(|w| w as i64).collect())
}

fn heightmap_chunk_fields(fields: &[(&str, &[i32; 256])]) -> Vec<u8> {
    let mut idx = [0u8; 4096];
    for ly in 0..8usize {
        for z in 0..16usize {
            for x in 0..16usize {
                idx[x + 16 * (z + 16 * ly)] = 1;
            }
        }
    }
    let heightmaps = fields
        .iter()
        .map(|(key, values)| ((*key).to_string(), heightmap_long_array(values)))
        .collect();
    let root = Tag::Compound(vec![
        ("DataVersion".to_string(), Tag::Int(5023)),
        ("Heightmaps".to_string(), Tag::Compound(heightmaps)),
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

/// One stone/air section at Y=4 above an all-air section at Y=-4. The stone
/// top is y=71, so with min_y=-64 MOTION_BLOCKING is 136 in every column.
fn heightmap_chunk(all_columns_exact: bool) -> Vec<u8> {
    let mut values = [136i32; 256];
    if !all_columns_exact {
        values[37] = 137;
    }
    heightmap_chunk_fields(&[("MOTION_BLOCKING", &values), ("WORLD_SURFACE", &values)])
}

fn heightmap_opts() -> Options {
    Options {
        paq_scope: PaqScope::Chunk,
        gpu: false,
        vpaq_params: voxel_codec::vpaq::VpaqParams::default(),
        vpaq_search: 0,
        vpaq_search_chunks: 0,
        vpaq_search_sched: SearchSched::Queue,
        threads: 0,
    }
}

#[test]
fn zero_residual_heightmaps_round_trip() {
    let dir = tmp("heightmap-zero-in");
    let nbt = heightmap_chunk(true);
    write_region(&dir.join("r.0.0.mca"), 1, &nbt);

    let archive = dir.join("heightmap-zero.voxc");
    let out = tmp("heightmap-zero-out");
    let opts = heightmap_opts();
    let stats = codec::pack(&dir, &archive, opts).unwrap();
    assert_eq!(stats.heightmap_omitted_chunks, 1);
    assert_eq!(stats.heightmap_kept_chunks, 0);
    assert_eq!(stats.heightmap_mismatch_values, 0);
    assert!(stats.heightmap_saved_bytes > 0);

    codec::unpack(&archive, &out, opts).unwrap();
    let back = region::read_region(&out.join("r.0.0.mca")).unwrap();
    assert_eq!(back.chunks[0].nbt, nbt);
}

#[test]
fn sparse_heightmap_residual_round_trips() {
    let dir = tmp("heightmap-sparse-in");
    let exact = heightmap_chunk(true);
    let sparse = heightmap_chunk(false);
    write_region(&dir.join("r.0.0.mca"), 1, &exact);
    write_region(&dir.join("r.1.0.mca"), 2, &sparse);

    let archive = dir.join("heightmap-sparse.voxc");
    let out = tmp("heightmap-sparse-out");
    let opts = heightmap_opts();
    let stats = codec::pack(&dir, &archive, opts).unwrap();
    // Both chunks lose all their standard fields; the mismatching chunk sends
    // two exceptions (one column in each of its two heightmap types).
    assert_eq!(stats.heightmap_omitted_chunks, 2);
    assert_eq!(stats.heightmap_kept_chunks, 0);
    assert_eq!(stats.heightmap_mismatch_values, 2);
    assert!(stats.heightmap_residual_raw_bytes > 0);
    assert!(stats.heightmap_residual_bytes > 0);

    codec::unpack(&archive, &out, opts).unwrap();
    let a = region::read_region(&out.join("r.0.0.mca")).unwrap();
    let b = region::read_region(&out.join("r.1.0.mca")).unwrap();
    assert_eq!(a.chunks[0].nbt, exact);
    assert_eq!(b.chunks[0].nbt, sparse);
}

#[test]
fn heavy_heightmap_residual_round_trips_all_types() {
    let names = [
        "OCEAN_FLOOR",
        "MOTION_BLOCKING_NO_LEAVES",
        "MOTION_BLOCKING",
        "WORLD_SURFACE",
        "OCEAN_FLOOR_WG",
        "WORLD_SURFACE_WG",
    ];
    let arrays: Vec<[i32; 256]> = (0..6)
        .map(|ty| {
            let mut values = [0i32; 256];
            for (col, value) in values.iter_mut().enumerate() {
                *value = 300 + ty as i32 * 10 + (col % 23) as i32;
            }
            values
        })
        .collect();
    let fields: Vec<(&str, &[i32; 256])> = names
        .iter()
        .zip(arrays.iter())
        .map(|(&name, values)| (name, values))
        .collect();
    let nbt = heightmap_chunk_fields(&fields);

    let dir = tmp("heightmap-heavy-in");
    write_region(&dir.join("r.0.0.mca"), 1, &nbt);
    let archive = dir.join("heightmap-heavy.voxc");
    let out = tmp("heightmap-heavy-out");
    let opts = heightmap_opts();
    let stats = codec::pack(&dir, &archive, opts).unwrap();
    assert_eq!(stats.heightmap_omitted_chunks, 1);
    assert_eq!(stats.heightmap_kept_chunks, 0);
    assert_eq!(stats.heightmap_mismatch_values, 6 * 256);
    assert!(stats.heightmap_residual_raw_bytes > 0);
    assert!(stats.heightmap_residual_bytes > 0);

    codec::unpack(&archive, &out, opts).unwrap();
    let back = region::read_region(&out.join("r.0.0.mca")).unwrap();
    assert_eq!(back.chunks[0].nbt, nbt);
}

#[test]
fn noncanonical_and_nonstandard_heightmaps_keep_exact_order() {
    let mut ocean = [136i32; 256];
    ocean[1] = 130;
    ocean[99] = 131;
    let mut motion = [136i32; 256];
    motion[7] = 200;
    let mut surface = [136i32; 256];
    surface[255] = 140;
    let nbt = {
        let mut idx = [0u8; 4096];
        for ly in 0..8usize {
            for z in 0..16usize {
                for x in 0..16usize {
                    idx[x + 16 * (z + 16 * ly)] = 1;
                }
            }
        }
        let root = Tag::Compound(vec![
            ("DataVersion".to_string(), Tag::Int(5023)),
            (
                "Heightmaps".to_string(),
                Tag::Compound(vec![
                    ("WORLD_SURFACE".to_string(), heightmap_long_array(&surface)),
                    ("custom:roof".to_string(), Tag::LongArray(vec![7, 8, 9])),
                    ("MOTION_BLOCKING".to_string(), heightmap_long_array(&motion)),
                    ("OCEAN_FLOOR".to_string(), heightmap_long_array(&ocean)),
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
    };

    let dir = tmp("heightmap-order-in");
    write_region(&dir.join("r.0.0.mca"), 1, &nbt);
    let archive = dir.join("heightmap-order.voxc");
    let out = tmp("heightmap-order-out");
    let opts = heightmap_opts();
    let stats = codec::pack(&dir, &archive, opts).unwrap();
    assert_eq!(stats.heightmap_omitted_chunks, 1);
    assert_eq!(stats.heightmap_kept_chunks, 0);

    codec::unpack(&archive, &out, opts).unwrap();
    let back = region::read_region(&out.join("r.0.0.mca")).unwrap();
    assert_eq!(back.chunks[0].nbt, nbt);
}

fn light_array(values: &[u8; 4096]) -> Tag {
    let bytes = values
        .chunks_exact(2)
        .map(|p| (p[0] | (p[1] << 4)) as i8)
        .collect();
    Tag::ByteArray(bytes)
}

fn with_light(mut section: Tag, block: Option<&[u8; 4096]>, sky: Option<&[u8; 4096]>) -> Tag {
    let Tag::Compound(items) = &mut section else {
        panic!("section is not a compound");
    };
    if let Some(values) = block {
        items.push(("BlockLight".to_string(), light_array(values)));
    }
    if let Some(values) = sky {
        items.push(("SkyLight".to_string(), light_array(values)));
    }
    section
}

fn chunk_with_sections(sections: Vec<Tag>) -> Vec<u8> {
    nbt::write(&Document {
        root_name: String::new(),
        root: Tag::Compound(vec![
            ("DataVersion".to_string(), Tag::Int(5023)),
            (
                "sections".to_string(),
                Tag::List {
                    elem_type: TAG_COMPOUND,
                    items: sections,
                },
            ),
        ]),
    })
}

#[test]
fn exact_light_recompute_round_trips() {
    let zero = [0u8; 4096];
    let full = [15u8; 4096];
    let sections = vec![
        with_light(
            section(-1, &["minecraft:air"], None),
            Some(&zero),
            Some(&full),
        ),
        with_light(
            section(0, &["minecraft:air"], None),
            Some(&zero),
            Some(&full),
        ),
    ];
    let nbt = chunk_with_sections(sections);

    let dir = tmp("light-exact-in");
    write_region(&dir.join("r.0.0.mca"), 1, &nbt);
    let archive = dir.join("light-exact.voxc");
    let out = tmp("light-exact-out");
    let opts = heightmap_opts();
    let stats = codec::pack(&dir, &archive, opts).unwrap();
    assert_eq!(stats.light_omitted_chunks, 1);
    assert_eq!(stats.light_kept_chunks, 0);
    assert_eq!(stats.light_mismatch_values, 0);
    assert!(stats.light_saved_bytes > 0);

    codec::unpack(&archive, &out, opts).unwrap();
    let back = region::read_region(&out.join("r.0.0.mca")).unwrap();
    assert_eq!(back.chunks[0].nbt, nbt);
}

#[test]
fn stale_light_round_trips_through_residual() {
    let stale_block = [7u8; 4096];
    let stale_sky = [0u8; 4096];
    let sections = vec![
        with_light(
            section(-1, &["minecraft:air"], None),
            Some(&stale_block),
            Some(&stale_sky),
        ),
        with_light(
            section(0, &["minecraft:air"], None),
            Some(&stale_block),
            Some(&stale_sky),
        ),
    ];
    let nbt = chunk_with_sections(sections);

    let dir = tmp("light-stale-in");
    write_region(&dir.join("r.0.0.mca"), 1, &nbt);
    let archive = dir.join("light-stale.voxc");
    let out = tmp("light-stale-out");
    let opts = heightmap_opts();
    let stats = codec::pack(&dir, &archive, opts).unwrap();
    assert_eq!(stats.light_omitted_chunks, 1);
    assert_eq!(stats.light_kept_chunks, 0);
    assert_eq!(stats.light_mismatch_values, 2 * 2 * 4096);
    assert!(stats.light_residual_raw_bytes > 0);
    assert!(stats.light_residual_bytes > 0);

    codec::unpack(&archive, &out, opts).unwrap();
    let back = region::read_region(&out.join("r.0.0.mca")).unwrap();
    assert_eq!(back.chunks[0].nbt, nbt);
}

#[test]
fn nonstandard_light_arrays_are_preserved_byte_exactly() {
    let full = [15u8; 4096];
    let mut section = section(0, &["minecraft:air"], None);
    let Tag::Compound(items) = &mut section else {
        unreachable!();
    };
    // A nonstandard-length standard key and a custom light-like key both stay
    // in the skeleton; only the standard 2048-byte SkyLight array is removed.
    items.push(("BlockLight".to_string(), Tag::ByteArray(vec![1, 2, 3])));
    items.push(("custom:Glow".to_string(), Tag::ByteArray(vec![9; 2048])));
    items.push(("SkyLight".to_string(), light_array(&full)));
    items.push(("AfterLight".to_string(), Tag::Int(7)));
    let nbt = chunk_with_sections(vec![section]);

    let dir = tmp("light-custom-in");
    write_region(&dir.join("r.0.0.mca"), 1, &nbt);
    let archive = dir.join("light-custom.voxc");
    let out = tmp("light-custom-out");
    let opts = heightmap_opts();
    let stats = codec::pack(&dir, &archive, opts).unwrap();
    assert_eq!(stats.light_omitted_chunks, 1);
    assert_eq!(stats.light_mismatch_values, 0);

    codec::unpack(&archive, &out, opts).unwrap();
    let back = region::read_region(&out.join("r.0.0.mca")).unwrap();
    assert_eq!(back.chunks[0].nbt, nbt);
}

// ---------------------------------------------------------------- palettes

#[test]
fn light_manifest_round_trips_sparse_sections() {
    let stale_block = [7u8; 4096];
    let stale_sky = [3u8; 4096];
    // Block light exists only in sections -2 and 0, so its section list is
    // non-contiguous while sky light covers all four. Different field
    // positions exercise the manifest's layout modes.
    let mut sections = vec![
        with_light(
            section(-2, &["minecraft:air"], None),
            Some(&stale_block),
            Some(&stale_sky),
        ),
        with_light(
            section(-1, &["minecraft:air"], None),
            None,
            Some(&stale_sky),
        ),
        with_light(
            section(0, &["minecraft:air"], None),
            Some(&stale_block),
            Some(&stale_sky),
        ),
    ];
    let mut last = with_light(section(1, &["minecraft:air"], None), None, Some(&stale_sky));
    let Tag::Compound(items) = &mut last else {
        unreachable!();
    };
    items.push(("AfterSky".to_string(), Tag::Int(9)));
    sections.push(last);
    let nbt = chunk_with_sections(sections);

    let dir = tmp("light-manifest-in");
    write_region(&dir.join("r.0.0.mca"), 1, &nbt);
    let archive = dir.join("light-manifest.voxc");
    let out = tmp("light-manifest-out");
    let opts = heightmap_opts();
    let stats = codec::pack(&dir, &archive, opts).unwrap();
    assert_eq!(stats.light_omitted_chunks, 1);
    assert_eq!(stats.light_kept_chunks, 0);
    assert!(stats.light_manifest_raw_bytes > 0);
    assert!(stats.light_manifest_bytes > 0);
    assert!(stats.light_mismatch_values > 0);

    codec::unpack(&archive, &out, opts).unwrap();
    let back = region::read_region(&out.join("r.0.0.mca")).unwrap();
    assert_eq!(back.chunks[0].nbt, nbt);
}

// ---------------------------------------------------------------- palettes

fn packed_long_array(indices: &[u8; 4096], bits: u32) -> Tag {
    let per = 64 / bits as usize;
    let mut words = vec![0u64; 4096usize.div_ceil(per)];
    for (i, &v) in indices.iter().enumerate() {
        words[i / per] |= (v as u64) << ((i % per) * bits as usize);
    }
    Tag::LongArray(words.into_iter().map(|w| w as i64).collect())
}

fn palette_indices(len: usize, seed: u32) -> [u8; 4096] {
    let mut idx = [0u8; 4096];
    for (i, slot) in idx.iter_mut().enumerate() {
        *slot = ((i as u32 * 7 + seed) % len as u32) as u8;
    }
    idx
}

fn palette_section(y: i8, block_states: Tag, suffix: &[(&str, Tag)]) -> Tag {
    let mut fields = vec![("Y".to_string(), Tag::Byte(y))];
    fields.push(("block_states".to_string(), block_states));
    for (key, value) in suffix {
        fields.push(((*key).to_string(), value.clone()));
    }
    Tag::Compound(fields)
}

fn pack_unpack_roundtrip(name: &str, nbt: &[u8]) -> codec::Stats {
    let dir = tmp(&format!("{name}-in"));
    write_region(&dir.join("r.0.0.mca"), 1, nbt);
    let archive = dir.join(format!("{name}.voxc"));
    let out = tmp(&format!("{name}-out"));
    let opts = heightmap_opts();
    let stats = codec::pack(&dir, &archive, opts).unwrap();
    codec::unpack(&archive, &out, opts).unwrap();
    let back = region::read_region(&out.join("r.0.0.mca")).unwrap();
    assert_eq!(back.chunks.len(), 1, "{name}");
    assert_eq!(back.chunks[0].nbt, nbt, "{name}");
    stats
}

#[test]
fn repeated_palette_names_round_trip() {
    // The same palette, including duplicate local entries, is repeated across
    // many sections. The dedicated palette stream must preserve every copy.
    let palette = [
        "minecraft:stone",
        "minecraft:stone",
        "minecraft:dirt",
        "minecraft:dirt",
    ];
    let mut sections = Vec::new();
    for s in 0..24i8 {
        let idx = palette_indices(palette.len(), s as u32);
        sections.push(section(s - 12, &palette, Some(&idx)));
    }
    let nbt = chunk_with_sections(sections);
    let stats = pack_unpack_roundtrip("palette-repeated", &nbt);
    assert!(stats.palette_raw_bytes > 0);
    assert!(stats.palette_stream_bytes > 0);
    assert!(stats.palette_coder.is_some());
}

#[test]
fn unusual_palette_shapes_round_trip() {
    let old_shape = Tag::List {
        elem_type: nbt::TAG_COMPOUND,
        items: vec![
            Tag::Compound(vec![("".to_string(), Tag::Str("minecraft:stone".into()))]),
            Tag::Compound(vec![("".to_string(), Tag::Str("minecraft:dirt".into()))]),
            Tag::Compound(vec![(
                "".to_string(),
                Tag::Str("minecraft:grass_block".into()),
            )]),
        ],
    };
    let modern_shape = Tag::List {
        elem_type: nbt::TAG_COMPOUND,
        items: vec![
            Tag::Compound(vec![
                ("id".to_string(), Tag::Str("minecraft:oak_stairs".into())),
                (
                    "properties".to_string(),
                    Tag::Compound(vec![
                        ("facing".to_string(), Tag::Str("north".into())),
                        ("half".to_string(), Tag::Str("bottom".into())),
                    ]),
                ),
            ]),
            Tag::Compound(vec![("id".to_string(), Tag::Str("minecraft:dirt".into()))]),
            Tag::Compound(vec![
                ("Name".to_string(), Tag::Str("minecraft:sand".into())),
                (
                    "Properties".to_string(),
                    Tag::Compound(vec![("waterlogged".to_string(), Tag::Str("false".into()))]),
                ),
            ]),
        ],
    };
    let duplicate_strings = Tag::List {
        elem_type: nbt::TAG_STRING,
        items: vec![
            Tag::Str("minecraft:stone".into()),
            Tag::Str("minecraft:stone".into()),
            Tag::Str("minecraft:dirt".into()),
            Tag::Str("minecraft:dirt".into()),
        ],
    };
    let single_string = Tag::List {
        elem_type: nbt::TAG_STRING,
        items: vec![Tag::Str("minecraft:air".into())],
    };

    let old_idx = palette_indices(3, 1);
    let modern_idx = palette_indices(3, 2);
    let dup_idx = palette_indices(4, 3);
    let sections = vec![
        palette_section(
            -2,
            Tag::Compound(vec![
                ("palette".to_string(), old_shape),
                ("data".to_string(), packed_long_array(&old_idx, 4)),
            ]),
            &[],
        ),
        palette_section(
            0,
            Tag::Compound(vec![
                ("extra".to_string(), Tag::Int(99)),
                ("palette".to_string(), modern_shape),
                ("data".to_string(), packed_long_array(&modern_idx, 4)),
            ]),
            &[("AfterBlockStates", Tag::Str("kept".into()))],
        ),
        // One palette entry means the whole section is that state; no data
        // array and no voxel stream, but the block_states bytes still move
        // through the palette stream.
        palette_section(
            2,
            Tag::Compound(vec![("palette".to_string(), single_string)]),
            &[],
        ),
        palette_section(
            4,
            Tag::Compound(vec![
                ("data".to_string(), packed_long_array(&dup_idx, 4)),
                ("palette".to_string(), duplicate_strings),
                ("custom_key".to_string(), Tag::Byte(7)),
            ]),
            &[],
        ),
    ];
    let nbt = chunk_with_sections(sections);
    let stats = pack_unpack_roundtrip("palette-unusual", &nbt);
    assert!(stats.palette_raw_bytes > 0);
}

#[test]
fn palette_split_preserves_exact_key_order() {
    let idx = palette_indices(3, 4);
    let palette = Tag::List {
        elem_type: nbt::TAG_STRING,
        items: vec![
            Tag::Str("minecraft:stone".into()),
            Tag::Str("minecraft:dirt".into()),
            Tag::Str("minecraft:bedrock".into()),
        ],
    };
    // Root keys, section keys and block_states keys are all deliberately out
    // of canonical order. NBT is order-sensitive, so the round trip must keep
    // these exact positions after the palette is restored.
    let block_states = Tag::Compound(vec![
        ("data".to_string(), packed_long_array(&idx, 4)),
        ("zz_extra".to_string(), Tag::Int(11)),
        ("palette".to_string(), palette),
        ("aa_extra".to_string(), Tag::Str("tail".into())),
    ]);
    let section = Tag::Compound(vec![
        ("z_field".to_string(), Tag::Str("after".into())),
        ("block_states".to_string(), block_states),
        ("Y".to_string(), Tag::Byte(3)),
        ("a_field".to_string(), Tag::Int(5)),
    ]);
    let nbt = nbt::write(&Document {
        root_name: String::new(),
        root: Tag::Compound(vec![
            ("z_root".to_string(), Tag::Int(1)),
            (
                "sections".to_string(),
                Tag::List {
                    elem_type: TAG_COMPOUND,
                    items: vec![section],
                },
            ),
            ("a_root".to_string(), Tag::Int(2)),
        ]),
    });
    pack_unpack_roundtrip("palette-order", &nbt);
}

#[test]
fn block_aware_palette_round_trips_modded_and_nonstandard_names() {
    // Four palettes cycled across many sections so the block-aware transform
    // clearly wins. They cover modded names, duplicate entries, two property
    // orders of the same state, and strings that the tokenizer must escape.
    let palettes: [&[&str]; 4] = [
        &[
            "minecraft:stone",
            "minecraft:stone",
            "minecraft:dirt",
            "minecraft:stone",
        ],
        &[
            "somemod:strange_block[weird.key=some/value,other=has:colon]",
            "minecraft:air",
        ],
        &[
            "minecraft:oak_stairs[facing=north,half=bottom]",
            "minecraft:oak_stairs[half=bottom,facing=north]",
            "minecraft:oak_stairs[facing=south]",
        ],
        &["minecraft:stone[]", "bareid_without_namespace"],
    ];
    let mut sections = Vec::new();
    for k in 0..48usize {
        let palette = palettes[k % palettes.len()];
        let idx = palette_indices(palette.len(), k as u32);
        sections.push(section((k % 24) as i8 - 12, palette, Some(&idx)));
    }
    let nbt = chunk_with_sections(sections);
    let stats = pack_unpack_roundtrip("palette-block-modded", &nbt);
    assert_eq!(
        stats.palette_coder,
        Some(codec::PaletteCoder::Ppmd7Block),
        "block-aware transform should win on repeated palettes"
    );
    assert!(stats.palette_token_bytes > 0);
}

#[test]
fn missing_block_states_round_trips_an_empty_palette_stream() {
    let nbt = nbt::write(&Document {
        root_name: String::new(),
        root: Tag::Compound(vec![
            ("DataVersion".to_string(), Tag::Int(5023)),
            (
                "sections".to_string(),
                Tag::List {
                    elem_type: TAG_COMPOUND,
                    items: Vec::new(),
                },
            ),
        ]),
    });
    let stats = pack_unpack_roundtrip("palette-empty", &nbt);
    assert_eq!(stats.palette_raw_bytes, 0);
    assert_eq!(stats.palette_stream_bytes, 0);
}

// ----------------------------------------------------------------- biomes

fn biome_bits(n: usize) -> u32 {
    if n <= 1 {
        1
    } else {
        (usize::BITS - (n - 1).leading_zeros()).max(1)
    }
}

fn biome_long_array(vals: &[u32], palette_len: usize) -> Tag {
    let bits = biome_bits(palette_len);
    let per = 64 / bits as usize;
    let mut words = vec![0u64; vals.len().div_ceil(per)];
    for (i, &v) in vals.iter().enumerate() {
        words[i / per] |= (v as u64) << ((i % per) * bits as usize);
    }
    Tag::LongArray(words.into_iter().map(|w| w as i64).collect())
}

fn biome_palette(names: &[&str]) -> Tag {
    Tag::List {
        elem_type: nbt::TAG_STRING,
        items: names.iter().map(|s| Tag::Str((*s).to_string())).collect(),
    }
}

/// A section with a `biomes` compound in a deliberately non-canonical field
/// order (`data` first, extra keys around the palette) plus out-of-order
/// section keys, so the split and restore has to preserve exact positions.
fn biome_section(y: i8, names: &[&str], vals: &[u32], data_first: bool) -> Tag {
    let data = ("data".to_string(), biome_long_array(vals, names.len()));
    let palette = ("palette".to_string(), biome_palette(names));
    let extra = ("biome_extra".to_string(), Tag::Str("kept".into()));
    let biomes = if data_first {
        Tag::Compound(vec![data, extra, palette])
    } else {
        Tag::Compound(vec![palette, data, extra])
    };
    Tag::Compound(vec![
        ("z_before".to_string(), Tag::Byte(1)),
        ("biomes".to_string(), biomes),
        ("Y".to_string(), Tag::Byte(y)),
        ("a_after".to_string(), Tag::Int(y as i32)),
    ])
}

#[test]
fn biome_runs_checkerboards_and_repeated_palettes_round_trip() {
    // Long runs, horizontal and vertical checkerboards, and four palettes
    // (including duplicates and modded names) cycled across sections. Exact
    // section/compound key order is covered by the byte comparison.
    let palettes: [&[&str]; 4] = [
        &["minecraft:plains", "minecraft:forest"],
        &[
            "minecraft:deep_dark",
            "minecraft:deep_dark",
            "somemod:weird_biome[custom=true]",
        ],
        &["minecraft:the_void"],
        &[
            "mymod:a", "mymod:b", "mymod:c", "mymod:d", "mymod:e", "mymod:f",
            "mymod:g", "mymod:h", "mymod:i", "mymod:j", "mymod:k", "mymod:l",
            "mymod:m", "mymod:n", "mymod:o", "mymod:p", "mymod:q",
        ],
    ];
    let mut sections = Vec::new();
    for s in 0..24usize {
        let names = palettes[s % palettes.len()];
        let vals: Vec<u32> = match s % 4 {
            // Long vertical runs.
            0 => (0..64).map(|i| ((i / 16) % names.len()) as u32).collect(),
            // Checkerboard in x.
            1 => (0..64).map(|i| (i % 2) as u32 % names.len() as u32).collect(),
            // Repeated whole pattern (same as the previous section of this
            // shape) to exercise the pattern dictionary.
            2 => (0..64).map(|i| ((i / 4) % names.len()) as u32).collect(),
            // A nonstandard palette with 17 entries needs 5-bit cells.
            _ => (0..64).map(|i| (i % names.len()) as u32).collect(),
        };
        sections.push(biome_section(s as i8 - 4, names, &vals, s % 2 == 0));
    }
    let nbt = chunk_with_sections(sections);
    let stats = pack_unpack_roundtrip("biome-runs", &nbt);
    assert!(stats.biome_raw_bytes > 0);
    assert!(stats.biome_stream_bytes > 0);
    assert!(stats.biome_coder.is_some());
}

#[test]
fn nbt_token_skeleton_archive_round_trips() {
    // Enough repeated chunks that the NBT token stream beats raw xz on the
    // skeleton, so the archive really stores coder 3 (xz + ntok).
    let dir = tmp("skeleton-ntok-in");
    let nbt = chunk_nbt();
    let indices: Vec<u16> = (0..256).collect();
    write_multi_region(&dir.join("r.0.0.mca"), 7, &nbt, &indices);
    let archive = dir.join("skeleton-ntok.voxc");
    let out = tmp("skeleton-ntok-out");
    let opts = Options {
        paq_scope: PaqScope::Chunk,
        gpu: false,
        vpaq_params: voxel_codec::vpaq::VpaqParams::default(),
        vpaq_search: 0,
        vpaq_search_chunks: 0,
        vpaq_search_sched: SearchSched::Queue,
        threads: 0,
    };
    let stats = codec::pack(&dir, &archive, opts).unwrap();
    assert!(
        stats.skeleton_token_bytes > 0,
        "NBT token skeleton should beat raw xz on this input"
    );
    codec::unpack(&archive, &out, opts).unwrap();
    let back = region::read_region(&out.join("r.0.0.mca")).unwrap();
    assert_eq!(back.chunks.len(), indices.len());
    for c in &back.chunks {
        assert_eq!(c.nbt, nbt);
    }
}

// ------------------------------------------------------------ v24 metadata

/// Pack a region with an explicit timestamp table and chunk set.
fn write_region_header(
    path: &PathBuf,
    header: &Header,
    indices: &[u16],
    nbt: &[u8],
) -> Vec<u8> {
    let chunks: Vec<OutChunk<'_>> = indices
        .iter()
        .map(|&index| OutChunk {
            index,
            compression: region::COMPRESSION_ZLIB,
            nbt,
        })
        .collect();
    region::write_region(path, header, &chunks).unwrap();
    fs::read(path).unwrap()
}

#[test]
fn metadata_header_tables_round_trip_single_and_multi_region() {
    let nbt = chunk_nbt();
    let opts = heightmap_opts();

    // "single" exercises one all-zero timestamp table and one region; "multi"
    // mixes all-zero and sparse timestamp tables across three regions.
    for (label, n_regions) in [("single", 1i32), ("multi", 3i32)] {
        let dir = tmp(&format!("metadata-{label}-in"));
        let mut expected = Vec::new();
        for i in 0..n_regions {
            let mut header = Header::default();
            if i % 2 == 1 {
                header.timestamps[0] = 1000 + i as u32;
                header.timestamps[511] = 0xdead_0000 + i as u32;
                header.timestamps[1023] = u32::MAX - i as u32;
            }
            let base = (i * 4) as u16;
            let indices = [base, base + 1, 1023 - base];
            let name = region::region_filename(i, -i);
            let original = write_region_header(&dir.join(&name), &header, &indices, &nbt);
            expected.push((name, header.timestamps, indices, original));
        }

        let archive = dir.join(format!("metadata-{label}.voxc"));
        let stats = codec::pack(&dir, &archive, opts).unwrap();
        assert!(stats.metadata_raw_bytes > 0);
        assert!(stats.metadata_bytes > 0);
        assert!(
            stats.metadata_bytes < stats.metadata_raw_bytes,
            "metadata blob should be smaller than raw ({} vs {})",
            stats.metadata_bytes,
            stats.metadata_raw_bytes
        );
        assert!(stats.metadata_coder <= 2);
        assert_eq!(
            fs::metadata(&archive).unwrap().len() as usize,
            stats.archive_bytes
        );

        let out = tmp(&format!("metadata-{label}-out"));
        let decoded = codec::unpack(&archive, &out, opts).unwrap();
        assert_eq!(decoded.metadata_raw_bytes, stats.metadata_raw_bytes);
        assert_eq!(decoded.metadata_bytes, stats.metadata_bytes);
        assert_eq!(decoded.metadata_coder, stats.metadata_coder);

        for (name, timestamps, indices, original) in expected {
            let back = region::read_region(&out.join(&name)).unwrap();
            assert_eq!(back.header.timestamps, timestamps, "timestamps {name}");
            let got: Vec<u16> = back.chunks.iter().map(|c| c.index).collect();
            assert_eq!(got, indices.to_vec(), "chunk set {name}");
            for c in &back.chunks {
                assert_eq!(c.nbt, nbt, "chunk NBT {name}");
            }
            // Every decoded region is byte-identical to the source file.
            assert_eq!(fs::read(out.join(&name)).unwrap(), original, "{name}");
        }
    }
}

#[test]
fn v23_archive_still_decodes() {
    let base = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/v23_min");
    let archive = base.join("archive.voxc");
    let bytes = fs::read(&archive).unwrap();
    assert_eq!(&bytes[..4], b"VOXC");
    assert_eq!(bytes[4], 23, "fixture must stay a v23 archive");

    let out = tmp("v23-decode-out");
    codec::unpack(&archive, &out, heightmap_opts()).unwrap();

    let orig = region::read_region(&base.join("r.3.-2.mca")).unwrap();
    let back = region::read_region(&out.join("r.3.-2.mca")).unwrap();
    assert_eq!(back.header.timestamps, orig.header.timestamps);
    assert_eq!(back.chunks.len(), orig.chunks.len());
    for (a, b) in orig.chunks.iter().zip(&back.chunks) {
        assert_eq!(a.index, b.index);
        assert_eq!(a.nbt, b.nbt);
    }
}

#[test]
fn corrupt_and_truncated_archives_are_rejected() {
    let dir = tmp("metadata-corrupt-in");
    let nbt = chunk_nbt();
    for (i, name) in ["r.0.0.mca", "r.1.0.mca", "r.0.1.mca"].iter().enumerate() {
        let mut header = Header::default();
        header.timestamps[0] = 7 + i as u32;
        write_region_header(&dir.join(name), &header, &[0, 3, 9], &nbt);
    }
    let opts = heightmap_opts();
    let archive = dir.join("valid.voxc");
    codec::pack(&dir, &archive, opts).unwrap();
    let bytes = fs::read(&archive).unwrap();
    let out = tmp("metadata-corrupt-out");
    codec::unpack(&archive, &out, opts).unwrap();

    let bad_path = dir.join("bad.voxc");

    // Unknown metadata coder.
    let mut bad = bytes.clone();
    let meta_coder = bad[7];
    assert!(meta_coder <= 2);
    bad[7] = 0xff;
    fs::write(&bad_path, &bad).unwrap();
    assert!(codec::unpack(&bad_path, &out, opts).is_err());

    // Absurd metadata raw length must be rejected before allocation.
    let mut bad = bytes.clone();
    bad[8..16].copy_from_slice(&u64::MAX.to_le_bytes());
    fs::write(&bad_path, &bad).unwrap();
    assert!(codec::unpack(&bad_path, &out, opts).is_err());

    // Corrupt payload inside the coded metadata blob (checksum detects it).
    let coded_len = u64::from_le_bytes(bytes[16..24].try_into().unwrap()) as usize;
    if meta_coder != 0 {
        assert!(coded_len > 0);
        let mut bad = bytes.clone();
        let pos = 24 + coded_len / 2;
        bad[pos] ^= 0xff;
        fs::write(&bad_path, &bad).unwrap();
        assert!(codec::unpack(&bad_path, &out, opts).is_err());
    }

    // Truncations at every structural boundary and in the middle of streams.
    let cuts = [
        0usize,
        3,
        4,
        5,
        6,
        7,
        8,
        12,
        16,
        23,
        24,
        24 + coded_len,
        24 + coded_len + 8,
        bytes.len() / 2,
        bytes.len() - 1,
    ];
    for cut in cuts {
        fs::write(&bad_path, &bytes[..cut]).unwrap();
        assert!(
            codec::unpack(&bad_path, &out, opts).is_err(),
            "truncated archive of {cut} bytes was accepted"
        );
    }
}
