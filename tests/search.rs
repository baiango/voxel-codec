//! Measurement-only CPU search: it must report every candidate and account for
//! every searched chunk in the final winner distribution.

use std::fs;
use std::path::{Path, PathBuf};

use voxel_codec::codec::{self, Options};
use voxel_codec::csv::{self, SearchRun};
use voxel_codec::nbt::{self, Document, Tag, TAG_COMPOUND};
use voxel_codec::region::{self, Header, OutChunk};
use voxel_codec::vpaq::CPU_ONLY_FLAGS;

fn tmp(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("voxel-codec-search-{}-{name}", std::process::id()));
    let _ = fs::remove_dir_all(&d);
    fs::create_dir_all(&d).unwrap();
    d
}

fn chunk_nbt() -> Vec<u8> {
    let mut idx = [0u8; 4096];
    for y in 0..16usize {
        for z in 0..16usize {
            for x in 0..16usize {
                let i = x + 16 * (z + 16 * y);
                idx[i] = ((x / 3 + y / 4 + z / 5) % 4) as u8;
            }
        }
    }
    let bits = 4u32;
    let per = 64 / bits as usize;
    let mut words = vec![0u64; 4096usize.div_ceil(per)];
    for (i, &v) in idx.iter().enumerate() {
        words[i / per] |= (v as u64) << ((i % per) * bits as usize);
    }
    let section = Tag::Compound(vec![
        (
            "block_states".to_string(),
            Tag::Compound(vec![
                (
                    "palette".to_string(),
                    Tag::List {
                        elem_type: nbt::TAG_STRING,
                        items: vec![
                            Tag::Str("minecraft:air".into()),
                            Tag::Str("minecraft:stone".into()),
                            Tag::Str("minecraft:dirt".into()),
                            Tag::Str("minecraft:grass_block".into()),
                        ],
                    },
                ),
                (
                    "data".to_string(),
                    Tag::LongArray(words.into_iter().map(|w| w as i64).collect()),
                ),
            ]),
        ),
        ("Y".to_string(), Tag::Byte(-4)),
    ]);
    let root = Tag::Compound(vec![
        ("DataVersion".to_string(), Tag::Int(5023)),
        (
            "sections".to_string(),
            Tag::List {
                elem_type: TAG_COMPOUND,
                items: vec![section],
            },
        ),
    ]);
    nbt::write(&Document {
        root_name: String::new(),
        root,
    })
}

fn write_region(path: &PathBuf, nbt: &[u8]) {
    let header = Header {
        locations: [0; 1024],
        timestamps: {
            let mut t = [0u32; 1024];
            t[0] = 42;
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
}

#[test]
fn cpu_search_accounts_for_every_candidate_and_chunk() {
    let dir = tmp("report");
    let nbt = chunk_nbt();
    write_region(&dir.join("r.0.0.mca"), &nbt);

    let opts = Options {
        vpaq_search: 5,
        vpaq_search_chunks: 0,
        threads: 0,
        ..Options::default()
    };
    let report = codec::cpu_search(&dir, opts).unwrap();

    assert_eq!(report.units, 1);
    assert_eq!(report.searched, 1);
    assert_eq!(report.configs.len(), 5);
    assert_eq!(report.candidates.len(), 5);
    assert_eq!(
        report.candidates.iter().filter(|c| c.wins > 0).count(),
        1,
        "one searched chunk has exactly one candidate winner"
    );

    let mut chunk_total = 0usize;
    for (id, candidate) in report.candidates.iter().enumerate() {
        assert_eq!(candidate.id, id);
        assert_eq!(
            candidate.cpu_only,
            candidate.params.flags & CPU_ONLY_FLAGS != 0
        );
        assert!(candidate.bytes > 0, "a coded section cannot be empty");
        chunk_total += candidate.wins;
    }
    assert_eq!(
        chunk_total, 1,
        "one chunk contributes exactly one search win"
    );

    let winner_total: usize = report
        .winner_distribution
        .iter()
        .map(|winner| winner.chunks)
        .sum();
    assert_eq!(
        winner_total, report.searched,
        "final winners must cover every searched chunk"
    );

    // The used-model CSV keeps only models the search actually selected:
    // every final winner, plus any winner of at least one search chunk.
    let used = csv::used_models(
        "search",
        Path::new("r.0.0.mca"),
        &report.candidates,
        &report.winner_distribution,
        SearchRun {
            searched_chunks: report.searched,
            search_configs: report.configs.len(),
            search_seed: report.seed,
            ..SearchRun::default()
        },
    );
    assert!(
        !used.is_empty(),
        "at least the single searched chunk's winner is used"
    );
    for row in &used {
        assert!(
            row.chunks_won > 0 || row.chunks_used > 0,
            "used rows must have wins or final chunks"
        );
    }
    for c in report.candidates.iter().filter(|c| c.wins == 0) {
        assert!(
            !used
                .iter()
                .any(|r| r.candidate_id == Some(c.id) && r.chunks_used == 0),
            "zero-win candidate {} must be omitted",
            c.id
        );
    }
    assert_eq!(
        used.iter().map(|r| r.chunks_used).sum::<usize>(),
        report.searched,
        "used rows cover every searched chunk exactly once"
    );
}
