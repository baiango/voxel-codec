//! Rust FFI for the CUDA CNN decoder (`gpu/cnn_cuda.cu`).
//!
//! The decoder is chunk-scoped: one warp per chunk, with the range coder and
//! causal feedback on the device. The library is the same `libpaq_cuda.so` used
//! by voxel-PAQ, and is loaded with `libloading` so non-CUDA builds stay clean.

use std::io;
use std::path::Path;

use libloading::{Library, Symbol};

const SECTION_BYTES: usize = 4096;
const LAYOUT: u64 = 0x434e_4e44_0005; // "CNND" v5

pub struct Job<'a> {
    pub model: u8,
    pub stream: &'a [u8],
    pub palette_lens: &'a [u16],
    pub maps: &'a [[u8; 256]],
}

type EncodeFn = unsafe extern "C" fn(
    *const u8, u32, u32,
    *const u8, *const u16, *const u8,
    *const u32, *const u8,
    *mut u32, *mut u8, u32,
    i32, i32, i32, *mut i8, i32,
) -> i32;

const ENCODE_CAP: u32 = 64 * 1024;

/// Encode one chunk-scope CNN stream per chunk on the GPU. `model_ids[c]` is
/// the pack model chosen for chunk `c`; `chunk_sections` is the section
/// boundary array (one more entry than chunks).
pub fn encode_chunks(
    pack: &[u8],
    section_indices: &[u8],
    section_lens: &[u16],
    section_maps: &[[u8; 256]],
    chunk_sections: &[u32],
    model_ids: &[u8],
    lib_path: &Path,
    device: usize,
) -> io::Result<Vec<Vec<u8>>> {
    if pack.len() < 8 || &pack[..4] != b"CNNP" {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "not a CNNP pack"));
    }
    let pack_models = u32::from_le_bytes(pack[4..8].try_into().unwrap()) as usize;
    if pack_models == 0 || pack_models > 256 {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "bad CNN model count"));
    }
    let n_sections = section_lens.len();
    if section_indices.len() != n_sections * SECTION_BYTES || section_maps.len() != n_sections {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "CNN encode buffers do not match the section count",
        ));
    }
    if chunk_sections.is_empty() {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "empty CNN chunk map"));
    }
    let n_chunks = chunk_sections.len() - 1;
    if model_ids.len() != n_chunks {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "CNN model ids do not match the chunk count",
        ));
    }
    if let Some((i, &id)) = model_ids.iter().enumerate().find(|&(_, &id)| id as usize >= pack_models) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("CNN chunk {i} model id {id} is outside the {pack_models}-model pack"),
        ));
    }
    if n_chunks == 0 {
        return Ok(Vec::new());
    }

    let lib = unsafe { Library::new(lib_path) }.map_err(|e| {
        io::Error::new(
            io::ErrorKind::NotFound,
            format!("cannot load {}: {e}", lib_path.display()),
        )
    })?;
    type HashFn = unsafe extern "C" fn() -> u64;
    let hash: Symbol<HashFn> = unsafe { lib.get(b"cnn_layout_hash_cuda\0") }.map_err(|e| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            format!("{} has no CNN encoder ({e})", lib_path.display()),
        )
    })?;
    let got = unsafe { hash() };
    if got != LAYOUT {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "{} was built for CNN layout {got:016x}, codec expects {LAYOUT:016x}",
                lib_path.display()
            ),
        ));
    }
    let f: Symbol<EncodeFn> = unsafe { lib.get(b"cnn_encode_chunks\0") }.map_err(|e| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            format!("{} has no cnn_encode_chunks ({e})", lib_path.display()),
        )
    })?;

    let mut streams = Vec::with_capacity(n_chunks);
    let mut err = [0i8; 512];
    const ENCODE_BATCH_CHUNKS: usize = 2048;
    let mut c0 = 0usize;
    while c0 < n_chunks {
        let c1 = (c0 + ENCODE_BATCH_CHUNKS).min(n_chunks);
        let s0 = chunk_sections[c0] as usize;
        let s1 = chunk_sections[c1] as usize;
        let nb_sec = s1 - s0;
        let nb_chunks = c1 - c0;
        let mut rel = Vec::with_capacity(nb_chunks + 1);
        for c in c0..=c1 {
            rel.push(chunk_sections[c] - chunk_sections[c0]);
        }
        let mut lens = vec![0u32; nb_chunks];
        let mut out = vec![0u8; nb_chunks * ENCODE_CAP as usize];
        let rc = unsafe {
            f(
                pack.as_ptr(),
                pack.len() as u32,
                pack_models as u32,
                if nb_sec == 0 { std::ptr::null() } else { section_indices[s0 * SECTION_BYTES..].as_ptr() },
                if nb_sec == 0 { std::ptr::null() } else { section_lens[s0..].as_ptr() },
                if nb_sec == 0 { std::ptr::null() } else { section_maps[s0..].as_ptr() as *const u8 },
                rel.as_ptr(),
                model_ids[c0..].as_ptr(),
                lens.as_mut_ptr(),
                out.as_mut_ptr(),
                ENCODE_CAP,
                nb_chunks as i32,
                nb_sec as i32,
                device as i32,
                err.as_mut_ptr(),
                err.len() as i32,
            )
        };
        if rc != 0 {
            let msg = unsafe { std::ffi::CStr::from_ptr(err.as_ptr()) }
                .to_string_lossy()
                .into_owned();
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("CNN CUDA encode failed: {msg}"),
            ));
        }
        for (j, &len) in lens.iter().enumerate() {
            let i = c0 + j;
            if len == u32::MAX {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!(
                        "CNN CUDA encode overflowed chunk {i} (cap {} bytes); use the CPU encode",
                        ENCODE_CAP
                    ),
                ));
            }
            let len = len as usize;
            if len > ENCODE_CAP as usize {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "CNN CUDA encode reported an invalid length",
                ));
            }
            let start = j * ENCODE_CAP as usize;
            streams.push(out[start..start + len].to_vec());
        }
        c0 = c1;
    }
    Ok(streams)
}

type DecodeFn = unsafe extern "C" fn(
    *const u8, u32, u32,
    *const u8, *const u32, *const u32, *const u8, *const u32,
    *const u16, *const u8,
    *mut u8, i32, i32, i32, *mut i8, i32,
) -> i32;

pub fn decode(
    pack: &[u8],
    jobs: &[Job<'_>],
    lib_path: &Path,
    device: usize,
) -> io::Result<Vec<u8>> {
    if pack.len() < 8 || &pack[..4] != b"CNNP" {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "not a CNNP pack"));
    }
    let n_models = u32::from_le_bytes(pack[4..8].try_into().unwrap());
    if jobs.is_empty() {
        return Ok(Vec::new());
    }
    let n_sections: usize = jobs.iter().map(|j| j.palette_lens.len()).sum();
    if n_sections == 0 {
        return Ok(Vec::new());
    }

    let mut streams: Vec<u8> = Vec::new();
    let mut soff: Vec<u32> = Vec::with_capacity(jobs.len());
    let mut slen: Vec<u32> = Vec::with_capacity(jobs.len());
    let mut ids: Vec<u8> = Vec::with_capacity(jobs.len());
    let mut secs: Vec<u32> = Vec::with_capacity(jobs.len() + 1);
    let mut plens: Vec<u16> = Vec::with_capacity(n_sections);
    let mut maps: Vec<u8> = Vec::with_capacity(n_sections * 256);
    secs.push(0);
    for j in jobs {
        let off = u32::try_from(streams.len()).map_err(|_| {
            io::Error::new(io::ErrorKind::InvalidInput, "CNN stream buffer exceeds 4 GiB")
        })?;
        let len = u32::try_from(j.stream.len()).map_err(|_| {
            io::Error::new(io::ErrorKind::InvalidInput, "CNN chunk stream exceeds 4 GiB")
        })?;
        if j.model as usize >= n_models as usize {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("CNN chunk model id {} is outside the {}-model pack", j.model, n_models),
            ));
        }
        soff.push(off);
        slen.push(len);
        streams.extend_from_slice(j.stream);
        ids.push(j.model);
        let next = secs.last().copied().unwrap() + j.palette_lens.len() as u32;
        secs.push(next);
        plens.extend_from_slice(j.palette_lens);
        for m in j.maps {
            maps.extend_from_slice(m);
        }
    }

    let lib = unsafe { Library::new(lib_path) }.map_err(|e| {
        io::Error::new(
            io::ErrorKind::NotFound,
            format!("cannot load {}: {e}", lib_path.display()),
        )
    })?;
    type HashFn = unsafe extern "C" fn() -> u64;
    let hash: Symbol<HashFn> = unsafe { lib.get(b"cnn_layout_hash_cuda\0") }.map_err(|e| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            format!("{} has no CNN decoder ({e})", lib_path.display()),
        )
    })?;
    let got = unsafe { hash() };
    if got != LAYOUT {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "{} was built for CNN layout {got:016x}, codec expects {LAYOUT:016x}",
                lib_path.display()
            ),
        ));
    }
    let f: Symbol<DecodeFn> = unsafe { lib.get(b"cnn_decode_chunks\0") }.map_err(|e| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            format!("{} has no cnn_decode_chunks ({e})", lib_path.display()),
        )
    })?;

    let mut out = vec![0u8; n_sections * SECTION_BYTES];
    let mut err = [0i8; 512];
    let rc = unsafe {
        f(
            pack.as_ptr(),
            pack.len() as u32,
            n_models,
            streams.as_ptr(),
            soff.as_ptr(),
            slen.as_ptr(),
            ids.as_ptr(),
            secs.as_ptr(),
            plens.as_ptr(),
            maps.as_ptr(),
            out.as_mut_ptr(),
            jobs.len() as i32,
            n_sections as i32,
            device as i32,
            err.as_mut_ptr(),
            err.len() as i32,
        )
    };
    if rc != 0 {
        let msg = unsafe { std::ffi::CStr::from_ptr(err.as_ptr()) }
            .to_string_lossy()
            .into_owned();
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("CNN CUDA decode failed: {msg}"),
        ));
    }
    Ok(out)
}

type ScoreFn = unsafe extern "C" fn(
    *const u8, u32, u32,
    *const u8, *const u16, *const u8,
    *mut f64, i32, i32, *mut i8, i32, i32,
) -> i32;

/// Score every section under models `0..n_models` and return the best model
/// per chunk (lowest ideal cross-entropy). The final range encode still runs on
/// the CPU for the one winning model.
pub fn score(
    pack: &[u8],
    section_indices: &[u8],
    section_lens: &[u16],
    section_maps: &[[u8; 256]],
    chunk_sections: &[u32],
    n_models: usize,
    lib_path: &Path,
    device: usize,
    stride: usize,
) -> io::Result<Vec<u8>> {
    if pack.len() < 8 || &pack[..4] != b"CNNP" {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "not a CNNP pack"));
    }
    let pack_models = u32::from_le_bytes(pack[4..8].try_into().unwrap()) as usize;
    let n_models = n_models.min(pack_models);
    if n_models == 0 || n_models > 256 {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "bad CNN model count"));
    }
    let n_sections = section_lens.len();
    if section_indices.len() != n_sections * SECTION_BYTES || section_maps.len() != n_sections {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "CNN score buffers do not match the section count",
        ));
    }
    if chunk_sections.is_empty() {
        return Ok(Vec::new());
    }
    if n_sections == 0 {
        return Ok(vec![0u8; chunk_sections.len() - 1]);
    }

    let lib = unsafe { Library::new(lib_path) }.map_err(|e| {
        io::Error::new(
            io::ErrorKind::NotFound,
            format!("cannot load {}: {e}", lib_path.display()),
        )
    })?;
    type HashFn = unsafe extern "C" fn() -> u64;
    let hash: Symbol<HashFn> = unsafe { lib.get(b"cnn_layout_hash_cuda\0") }.map_err(|e| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            format!("{} has no CNN encoder ({e})", lib_path.display()),
        )
    })?;
    let got = unsafe { hash() };
    if got != LAYOUT {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "{} was built for CNN layout {got:016x}, codec expects {LAYOUT:016x}",
                lib_path.display()
            ),
        ));
    }
    let f: Symbol<ScoreFn> = unsafe { lib.get(b"cnn_score_sections\0") }.map_err(|e| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            format!("{} has no cnn_score_sections ({e})", lib_path.display()),
        )
    })?;

    let n_chunks = chunk_sections.len() - 1;
    let mut best = vec![0u8; n_chunks];
    let mut err = [0i8; 512];
    // Batch by chunks so a large world does not allocate the full
    // sections x models cost table on the device.
    const SCORE_BATCH_CHUNKS: usize = 512;
    let mut c0 = 0usize;
    while c0 < n_chunks {
        let c1 = (c0 + SCORE_BATCH_CHUNKS).min(n_chunks);
        let s0 = chunk_sections[c0] as usize;
        let s1 = chunk_sections[c1] as usize;
        let nb_sec = s1 - s0;
        if nb_sec == 0 {
            c0 = c1;
            continue;
        }
        let mut rel = Vec::with_capacity(c1 - c0 + 1);
        for c in c0..=c1 {
            rel.push(chunk_sections[c] - chunk_sections[c0]);
        }
        let mut costs = vec![0f64; nb_sec * n_models];
        let rc = unsafe {
            f(
                pack.as_ptr(),
                pack.len() as u32,
                n_models as u32,
                section_indices[s0 * SECTION_BYTES..].as_ptr(),
                section_lens[s0..].as_ptr(),
                section_maps[s0..].as_ptr() as *const u8,
                costs.as_mut_ptr(),
                nb_sec as i32,
                device as i32,
                err.as_mut_ptr(),
                err.len() as i32,
                stride as i32,
            )
        };
        if rc != 0 {
            let msg = unsafe { std::ffi::CStr::from_ptr(err.as_ptr()) }
                .to_string_lossy()
                .into_owned();
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("CNN CUDA score failed: {msg}"),
            ));
        }
        for c in c0..c1 {
            let a = rel[c - c0] as usize;
            let b = rel[c - c0 + 1] as usize;
            let mut best_m = 0usize;
            let mut best_cost = f64::INFINITY;
            for m in 0..n_models {
                let mut cost = 0.0;
                for s in a..b {
                    cost += costs[s * n_models + m];
                }
                if cost < best_cost {
                    best_cost = cost;
                    best_m = m;
                }
            }
            best[c] = best_m as u8;
        }
        c0 = c1;
    }
    Ok(best)
}
