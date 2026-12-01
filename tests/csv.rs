use std::fs;
use std::path::{Path, PathBuf};

use voxel_codec::codec::{Options, Stats};
use voxel_codec::csv::{self, Record};
use voxel_codec::vpaq::VpaqParams;

fn tmp(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!(
        "voxel-codec-csv-test-{}-{name}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&d);
    fs::create_dir_all(&d).unwrap();
    d
}

fn sample_stats() -> Stats {
    Stats {
        chunks: 7,
        nbt_bytes: 123_456,
        archive_bytes: 4_242,
        encode_ms: 12.5,
        decode_ms: 3.25,
        search_ms: 1.75,
        config_chunk_tests: 32,
        search_configs: 16,
        search_units: 2,
        search_seed: 0x5EED_1234,
        gpu_devices: 2,
        vpaq_params: Some(VpaqParams {
            table_bits: 15,
            ctx_mask: 0x00ff,
            table_shift: 2,
            weight_shift: 11,
            weight_init: 4096,
            flags: 60,
        }),
        ..Stats::default()
    }
}

#[test]
fn header_and_row_have_same_columns() {
    let stats = sample_stats();
    let opts = Options::default();
    let rec = Record::from_stats(
        "pack",
        Path::new("in/dir"),
        Some(Path::new("out.voxc")),
        opts,
        &stats,
        0,
    );
    let row = csv::format_row(&rec);
    assert_eq!(
        row.split(',').count(),
        csv::HEADER.split(',').count(),
        "header and row column counts differ"
    );
    assert!(row.contains(",pack,in/dir,out.voxc,"));
    assert!(row.contains(",0x00ff,"));
    assert!(row.contains(",123456,4242,"));
    assert!(row.ends_with(",0"));
    assert_eq!(csv::HEADER.matches(',').count() + 1, 25);
}

#[test]
fn fields_with_commas_are_quoted() {
    let stats = sample_stats();
    let opts = Options::default();
    let rec = Record::from_stats("verify", Path::new("world,a"), None, opts, &stats, 0);
    let row = csv::format_row(&rec);
    assert!(row.contains("\"world,a\""));
    // verify has no persistent archive, so the archive field is empty.
    assert!(row.contains("\"world,a\",,"));
}

#[test]
fn append_writes_header_once_and_keeps_rows() {
    let dir = tmp("append");
    let path = dir.join("runs.csv");
    let stats = sample_stats();
    let opts = Options::default();
    let rec = Record::from_stats(
        "pack",
        Path::new("in"),
        Some(Path::new("out.voxc")),
        opts,
        &stats,
        0,
    );

    csv::append(&path, &rec).unwrap();
    csv::append(&path, &rec).unwrap();

    let text = fs::read_to_string(&path).unwrap();
    let lines: Vec<&str> = text.lines().collect();
    assert_eq!(lines.len(), 3, "expected header plus two rows");
    assert_eq!(lines[0], csv::HEADER);
    assert!(lines[1].contains(",pack,in,out.voxc,"));
    assert!(lines[2].contains(",pack,in,out.voxc,"));
}
