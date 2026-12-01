use std::fs;
use std::path::{Path, PathBuf};

use voxel_codec::codec::{Options, Stats};
use voxel_codec::csv::{self, Record, SearchRecord};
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
    assert_eq!(csv::HEADER.matches(',').count() + 1, 45);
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

fn search_params(flags: u16, table_bits: u8) -> VpaqParams {
    VpaqParams {
        table_bits,
        ctx_mask: 0x00ff,
        table_shift: 2,
        weight_shift: 11,
        weight_init: 4096,
        flags,
    }
}

#[test]
fn search_rows_match_header() {
    let rec = SearchRecord {
        command: "search",
        input: Path::new("world.mca"),
        row_type: "candidate",
        candidate_id: Some(7),
        params: search_params(1084, 15),
        coded_bytes: Some(1_234_567),
        chunks: 5,
        cpu_only: true,
        searched_chunks: 794,
        search_configs: 16,
        search_seed: 0x5EED_1234,
    };
    let row = csv::format_search_row(&rec);
    assert_eq!(
        row.split(',').count(),
        csv::SEARCH_HEADER.split(',').count(),
        "search header and row column counts differ"
    );
    assert!(row.contains(",search,world.mca,candidate,7,"));
    assert!(row.contains(",1084,15,0x00ff,2,11,4096,1234567,5,1,794,16,"));
    assert!(row.ends_with(",1592594996"));
}

#[test]
fn winner_rows_leave_candidate_and_bytes_empty() {
    let rec = SearchRecord {
        command: "search",
        input: Path::new("r.0.0.mca"),
        row_type: "winner",
        candidate_id: None,
        params: search_params(60, 17),
        coded_bytes: None,
        chunks: 700,
        cpu_only: false,
        searched_chunks: 794,
        search_configs: 16,
        search_seed: 0x5EED_1234,
    };
    let row = csv::format_search_row(&rec);
    assert_eq!(
        row.split(',').count(),
        csv::SEARCH_HEADER.split(',').count()
    );
    // row_type, empty candidate id, flags ...
    assert!(row.contains(",winner,,60,17,"));
    // empty coded bytes before the win count
    assert!(row.contains(",4096,,700,0,794,16,"));
}

#[test]
fn append_search_writes_header_once_for_all_rows() {
    let dir = tmp("search-append");
    let path = dir.join("search.csv");
    let candidate = SearchRecord {
        command: "search",
        input: Path::new("in"),
        row_type: "candidate",
        candidate_id: Some(0),
        params: search_params(60, 14),
        coded_bytes: Some(10),
        chunks: 2,
        cpu_only: false,
        searched_chunks: 2,
        search_configs: 16,
        search_seed: 1,
    };
    let winner = SearchRecord {
        command: "search",
        input: Path::new("in"),
        row_type: "winner",
        candidate_id: Some(0),
        params: search_params(60, 14),
        coded_bytes: None,
        chunks: 2,
        cpu_only: false,
        searched_chunks: 2,
        search_configs: 16,
        search_seed: 1,
    };
    csv::append_search(&path, &[candidate, winner]).unwrap();
    csv::append_search(&path, &[]).unwrap();
    csv::append_search(&path, &[winner]).unwrap();

    let text = fs::read_to_string(&path).unwrap();
    let lines: Vec<&str> = text.lines().collect();
    assert_eq!(lines.len(), 4, "header plus three rows");
    assert_eq!(lines[0], csv::SEARCH_HEADER);
    assert_eq!(
        text.matches(csv::SEARCH_HEADER).count(),
        1,
        "header must be written exactly once"
    );
    assert!(lines[1].contains(",candidate,0,"));
    assert!(lines[2].contains(",winner,0,"));
    assert!(lines[3].contains(",winner,0,"));
}
