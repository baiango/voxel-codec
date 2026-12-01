//! Rust side of the CUDA PAQ FFI, plus the random-configuration search.
//!
//! The CUDA library (`libpaq_cuda.so`) exports one function per device. Rust
//! loads it with `libloading`, so the codec still builds and runs without CUDA
//! installed; the GPU path is opt-in by passing a library path.
//!
//! `gpu-search` generates random GPU-compatible PAQ configurations, splits them
//! across devices, encodes the box stream through the C ABI, and ranks the
//! configurations by compressed size. No Python is involved.

use std::ffi::c_char;
use std::io;
use std::path::Path;

use libloading::{Library, Symbol};

use crate::paq::PaqParams;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GpuMode {
    Boxes,
    Bytes,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct PaqCfgC {
    table_bits: i32,
    orders: i32,
    cross: i32,
    block_ctx: i32,
    lr_shift: i32,
    rate_shift: i32,
    weight_init: i32,
    apm: i32,
    mode: i32,
}

type EncodeFn = unsafe extern "C" fn(
    *const u8,
    u64,
    *const u64,
    i32,
    *const PaqCfgC,
    i32,
    *mut u8,
    *const u64,
    u64,
    *mut u64,
    *mut c_char,
    i32,
) -> i32;

fn cfg_from(p: PaqParams) -> PaqCfgC {
    PaqCfgC {
        table_bits: p.table_bits as i32,
        orders: p.orders as i32,
        cross: p.cross as i32,
        block_ctx: p.block_ctx as i32,
        lr_shift: p.lr_shift,
        rate_shift: p.rate_shift,
        weight_init: p.weight_init,
        apm: p.apm as i32,
        mode: 0,
    }
}

fn validate_gpu(p: &PaqParams, mode: GpuMode) -> Result<(), String> {
    if p.apm {
        return Err("the CUDA model does not implement APM".into());
    }
    if p.table_bits > 15 {
        return Err("CUDA search tables are capped at 15 bits".into());
    }
    if mode == GpuMode::Boxes && p.orders + p.cross > 10 {
        return Err("too many context models for the CUDA kernel".into());
    }
    if !p.validate() {
        return Err(format!("invalid PAQ params: {p:?}"));
    }
    Ok(())
}

/// Encode chunks with one configuration on one CUDA device.
///
/// `data` is the concatenated 8-bytes-per-box stream. `box_offsets` has
/// `chunks + 1` entries and is measured in boxes. Returns one compressed
/// stream per chunk, in order.
pub fn encode_chunks(
    lib_path: &Path,
    data: &[u8],
    box_offsets: &[u64],
    device: i32,
    params: PaqParams,
    mode: GpuMode,
) -> io::Result<Vec<Vec<u8>>> {
    let (lens, out, out_offsets) = encode_raw(lib_path, data, box_offsets, device, params, mode)?;
    let mut streams = Vec::with_capacity(lens.len());
    for (i, &len) in lens.iter().enumerate() {
        let a = out_offsets[i] as usize;
        let b = a + len as usize;
        if b > out.len() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "CUDA returned a bad length",
            ));
        }
        streams.push(out[a..b].to_vec());
    }
    Ok(streams)
}

/// Encode chunks and return only their compressed sizes.
pub fn encode_chunk_lens(
    lib_path: &Path,
    data: &[u8],
    box_offsets: &[u64],
    device: i32,
    params: PaqParams,
    mode: GpuMode,
) -> io::Result<Vec<u64>> {
    let (lens, _out, _offsets) = encode_raw(lib_path, data, box_offsets, device, params, mode)?;
    Ok(lens)
}

fn encode_raw(
    lib_path: &Path,
    data: &[u8],
    box_offsets: &[u64],
    device: i32,
    params: PaqParams,
    mode: GpuMode,
) -> io::Result<(Vec<u64>, Vec<u8>, Vec<u64>)> {
    validate_gpu(&params, mode).map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e))?;
    if box_offsets.len() < 2 {
        return Ok((Vec::new(), Vec::new(), Vec::new()));
    }
    let n_chunks = box_offsets.len() - 1;
    let mut out_offsets = Vec::with_capacity(n_chunks);
    let mut total = 0u64;
    for i in 0..n_chunks {
        let boxes = box_offsets[i + 1].saturating_sub(box_offsets[i]);
        out_offsets.push(total);
        // A binary range coder costs at most 12 bits per bit when a model
        // probability is clamped to 1/4096: 96 bytes per 8-symbol box plus the
        // 5-byte flush. Allocating this worst case means the GPU can never
        // write past a chunk's buffer, even on adversarial input.
        let cap = if mode == GpuMode::Bytes { 12 } else { 96 };
        total = total
            .checked_add(boxes.saturating_mul(cap).saturating_add(16))
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "output size overflow"))?;
    }
    let mut out = vec![0u8; total as usize];
    let mut lens = vec![0u64; n_chunks];
    let mut cfg = cfg_from(params);
    cfg.mode = if mode == GpuMode::Bytes { 1 } else { 0 };

    // Keep the library alive for the duration of the call.
    let lib = unsafe { Library::new(lib_path) }.map_err(|e| {
        io::Error::new(
            io::ErrorKind::NotFound,
            format!("cannot load {}: {e}", lib_path.display()),
        )
    })?;
    let func: Symbol<EncodeFn> = unsafe { lib.get(b"paq_encode_chunks_cuda\0") }.map_err(|e| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            format!("paq_encode_chunks_cuda missing: {e}"),
        )
    })?;
    let mut err = [0i8; 512];
    let rc = unsafe {
        func(
            data.as_ptr(),
            data.len() as u64,
            box_offsets.as_ptr(),
            n_chunks as i32,
            &cfg,
            device,
            out.as_mut_ptr(),
            out_offsets.as_ptr(),
            total,
            lens.as_mut_ptr(),
            err.as_mut_ptr() as *mut c_char,
            err.len() as i32,
        )
    };
    if rc != 0 {
        let msg = unsafe { std::ffi::CStr::from_ptr(err.as_ptr()) }
            .to_string_lossy()
            .into_owned();
        return Err(io::Error::new(
            io::ErrorKind::Other,
            format!("CUDA PAQ failed ({rc}): {msg}"),
        ));
    }
    Ok((lens, out, out_offsets))
}

/// Encode every chunk across `gpus` devices, splitting the chunk list into
/// contiguous ranges. Returns streams in original chunk order.
pub fn encode_chunks_multi(
    lib_path: &Path,
    data: &[u8],
    box_offsets: &[u64],
    params: PaqParams,
    mode: GpuMode,
    gpus: usize,
) -> io::Result<Vec<Vec<u8>>> {
    let n = box_offsets.len().saturating_sub(1);
    if n == 0 {
        return Ok(Vec::new());
    }
    let gpus = gpus.max(1).min(n);
    let mut parts: Vec<Option<Vec<u8>>> = (0..n).map(|_| None).collect();
    let mut errors: Vec<io::Error> = Vec::new();
    std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for g in 0..gpus {
            let start = n * g / gpus;
            let end = n * (g + 1) / gpus;
            if start == end {
                continue;
            }
            let offs = &box_offsets[start..=end];
            handles.push((
                start,
                scope.spawn(move || encode_chunks(lib_path, data, offs, g as i32, params, mode)),
            ));
        }
        for (start, h) in handles {
            match h.join().expect("GPU encode thread panicked") {
                Ok(v) => {
                    for (i, s) in v.into_iter().enumerate() {
                        parts[start + i] = Some(s);
                    }
                }
                Err(e) => errors.push(e),
            }
        }
    });
    if let Some(e) = errors.into_iter().next() {
        return Err(e);
    }
    Ok(parts.into_iter().map(|x| x.unwrap()).collect())
}

#[repr(C)]
#[derive(Clone, Copy)]
struct VpaqParamsC {
    table_bits: i32,
    ctx_mask: i32,
    table_shift: i32,
    weight_shift: i32,
    weight_init: i32,
    flags: i32,
}

impl From<crate::vpaq::VpaqParams> for VpaqParamsC {
    fn from(p: crate::vpaq::VpaqParams) -> Self {
        VpaqParamsC {
            table_bits: p.table_bits as i32,
            ctx_mask: p.ctx_mask as i32,
            table_shift: p.table_shift as i32,
            weight_shift: p.weight_shift as i32,
            weight_init: p.weight_init,
            flags: p.flags as i32,
        }
    }
}

fn vpaq_lib(lib_path: &Path) -> io::Result<Library> {
    unsafe { Library::new(lib_path) }.map_err(|e| {
        io::Error::new(
            io::ErrorKind::NotFound,
            format!("cannot load {}: {e}", lib_path.display()),
        )
    })
}

fn vpaq_check(
    indices: &[u8],
    palettes: &[u16],
    classes: &[u8],
    below: &[u8],
    chunk_sections: &[u32],
) -> io::Result<()> {
    if indices.len() % 4096 != 0 || palettes.len() != indices.len() / 4096 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "bad section arrays",
        ));
    }
    if classes.len() != palettes.len() * crate::vpaq::SECTION_CLASSES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "block-class array does not match the section count",
        ));
    }
    if below.len() != palettes.len() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "below flags do not match the section count",
        ));
    }
    if chunk_sections.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "no chunk offsets",
        ));
    }
    if *chunk_sections.last().unwrap() as usize != palettes.len() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "chunk offsets do not cover the sections",
        ));
    }
    Ok(())
}

type DevCountFn = unsafe extern "C" fn(*mut i32, *mut c_char, i32) -> i32;

pub fn vpaq_device_count(lib_path: &Path) -> io::Result<usize> {
    let lib = vpaq_lib(lib_path)?;
    let func: Symbol<DevCountFn> =
        unsafe { lib.get(b"vpaq_device_count_cuda\0") }.map_err(|e| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!("vpaq_device_count_cuda missing: {e}"),
            )
        })?;
    let mut n = 0i32;
    let mut err = [0i8; 512];
    let rc = unsafe { func(&mut n, err.as_mut_ptr() as *mut c_char, err.len() as i32) };
    if rc != 0 {
        return Err(vpaq_err(&err, rc));
    }
    Ok(n.max(1) as usize)
}

type SmCountFn = unsafe extern "C" fn(i32, *mut i32, *mut c_char, i32) -> i32;

/// Number of SMs on the device. The search launches one block per SM.
pub fn vpaq_device_sms(lib_path: &Path, device: i32) -> io::Result<usize> {
    let lib = vpaq_lib(lib_path)?;
    let func: Symbol<SmCountFn> = unsafe { lib.get(b"vpaq_device_sms_cuda\0") }.map_err(|e| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            format!("vpaq_device_sms_cuda missing: {e}"),
        )
    })?;
    let mut sms = 0i32;
    let mut err = [0i8; 512];
    let rc = unsafe {
        func(
            device,
            &mut sms,
            err.as_mut_ptr() as *mut c_char,
            err.len() as i32,
        )
    };
    if rc != 0 {
        return Err(vpaq_err(&err, rc));
    }
    Ok(sms.max(1) as usize)
}

type VpaqEncodeFn = unsafe extern "C" fn(
    *const u8,
    u64,
    *const u16,
    *const u8,
    *const u8,
    *const u32,
    i32,
    i32,
    *const VpaqParamsC,
    *mut u8,
    *const u64,
    u64,
    *mut u64,
    *mut c_char,
    i32,
) -> i32;

type VpaqSearchFn = unsafe extern "C" fn(
    *const u8,
    u64,
    *const u16,
    *const u8,
    *const u8,
    *const u32,
    i32,
    *const VpaqParamsC,
    i32,
    i32,
    *mut u64,
    *mut c_char,
    i32,
) -> i32;

type VpaqDecodeFn = unsafe extern "C" fn(
    *const u8,
    *const u64,
    *const u64,
    u64,
    *const u16,
    *const u8,
    *const u8,
    *const u32,
    i32,
    i32,
    *const VpaqParamsC,
    *mut u8,
    *mut c_char,
    i32,
) -> i32;

fn vpaq_err(err: &[i8], rc: i32) -> io::Error {
    let msg = unsafe { std::ffi::CStr::from_ptr(err.as_ptr()) }
        .to_string_lossy()
        .into_owned();
    io::Error::new(
        io::ErrorKind::Other,
        format!("CUDA VPAQ failed ({rc}): {msg}"),
    )
}

/// The CUDA kernels implement every voxel-PAQ model switch. Only structural
/// parameter validation remains here.
fn validate_vpaq_gpu(p: &crate::vpaq::VpaqParams) -> io::Result<()> {
    if !p.validate() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "invalid voxel-PAQ params",
        ));
    }
    Ok(())
}

/// GPU voxel-PAQ: one thread per Minecraft chunk, model reset per chunk.
/// `indices` is 4096 bytes per section; `palettes` one length per section;
/// `classes` is `SECTION_CLASSES` bytes per section; `chunk_sections` has
/// n_chunks+1 section offsets.
pub fn vpaq_encode_chunks(
    lib_path: &Path,
    indices: &[u8],
    palettes: &[u16],
    classes: &[u8],
    below: &[u8],
    chunk_sections: &[u32],
    params: &[crate::vpaq::VpaqParams],
    device: i32,
) -> io::Result<Vec<Vec<u8>>> {
    vpaq_check(indices, palettes, classes, below, chunk_sections)?;
    if chunk_sections.len() < 2 {
        return Ok(Vec::new());
    }
    let n_chunks = chunk_sections.len() - 1;
    if params.len() != n_chunks {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "params per unit mismatch",
        ));
    }
    for p in params {
        validate_vpaq_gpu(p)?;
    }
    let params_c: Vec<VpaqParamsC> = params.iter().copied().map(Into::into).collect();
    let mut out_offsets = Vec::with_capacity(n_chunks);
    let mut total = 0u64;
    for i in 0..n_chunks {
        let secs = chunk_sections[i + 1] - chunk_sections[i];
        out_offsets.push(total);
        total = total
            .checked_add((secs as u64) * 4096 + 64)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "output size overflow"))?;
    }
    let mut out = vec![0u8; total as usize];
    let mut lens = vec![0u64; n_chunks];
    let lib = vpaq_lib(lib_path)?;
    let func: Symbol<VpaqEncodeFn> =
        unsafe { lib.get(b"vpaq_encode_chunks_cuda\0") }.map_err(|e| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!("vpaq_encode_chunks_cuda missing: {e}"),
            )
        })?;
    let mut err = [0i8; 512];
    let rc = unsafe {
        func(
            indices.as_ptr(),
            indices.len() as u64,
            palettes.as_ptr(),
            classes.as_ptr(),
            below.as_ptr(),
            chunk_sections.as_ptr(),
            n_chunks as i32,
            device,
            params_c.as_ptr(),
            out.as_mut_ptr(),
            out_offsets.as_ptr(),
            total,
            lens.as_mut_ptr(),
            err.as_mut_ptr() as *mut c_char,
            err.len() as i32,
        )
    };
    if rc != 0 {
        return Err(vpaq_err(&err, rc));
    }
    let mut streams = Vec::with_capacity(n_chunks);
    for (i, &len) in lens.iter().enumerate() {
        let a = out_offsets[i] as usize;
        let b = a + len as usize;
        if b > out.len() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "CUDA VPAQ returned a bad length",
            ));
        }
        streams.push(out[a..b].to_vec());
    }
    Ok(streams)
}

/// One-thread CUDA voxel-PAQ benchmark result.
pub struct ThreadBench {
    /// Allocation + host-to-device copy time, measured once before the kernel
    /// loop. Per-chunk work does not include this.
    pub setup_ms: f64,
    /// CUDA-event wall time of each timed iteration (all chunks on one thread).
    pub iter_ms: Vec<f64>,
    /// `iters * n_chunks` device clock64 cycles, iteration-major.
    pub cycles: Vec<u64>,
    /// Device max SM clock in kHz (cudaDevAttrClockRate).
    pub clock_khz: u64,
    /// Device memory clock in kHz (cudaDevAttrMemoryClockRate).
    pub mem_clock_khz: u64,
    pub sms: u32,
    pub cc_major: i32,
    pub cc_minor: i32,
    /// Encoded length per chunk from the last timed iteration.
    pub lens: Vec<u64>,
    /// Encoded stream per chunk from the last timed iteration.
    pub streams: Vec<Vec<u8>>,
}

type VpaqBench1tFn = unsafe extern "C" fn(
    *const u8,
    u64,
    *const u16,
    *const u8,
    *const u8,
    *const u32,
    i32,
    i32,
    *const VpaqParamsC,
    *mut u8,
    *const u64,
    u64,
    *mut u64,
    i32,
    i32,
    *mut f64,
    *mut f64,
    *mut u64,
    *mut i32,
    *mut i32,
    *mut i32,
    *mut i32,
    *mut i32,
    *mut c_char,
    i32,
) -> i32;

/// Benchmark voxel-PAQ encode with exactly one active CUDA thread. The CUDA
/// entry point allocates and copies its inputs once, then launches its kernel
/// as `<<<1,1>>>` for `warmup` untimed and `iters` timed iterations. Every chunk
/// is encoded on the same thread with a per-chunk model reset, matching the
/// chunk-scope CPU model. Setup and kernel time are returned separately.
pub fn vpaq_bench_single_thread(
    lib_path: &Path,
    indices: &[u8],
    palettes: &[u16],
    classes: &[u8],
    below: &[u8],
    chunk_sections: &[u32],
    params: crate::vpaq::VpaqParams,
    device: i32,
    warmup: usize,
    iters: usize,
) -> io::Result<ThreadBench> {
    vpaq_check(indices, palettes, classes, below, chunk_sections)?;
    validate_vpaq_gpu(&params)?;
    if chunk_sections.len() < 2 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "no chunks to benchmark",
        ));
    }
    if iters == 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "benchmark needs at least one timed iteration",
        ));
    }
    let n_chunks = chunk_sections.len() - 1;
    let mut out_offsets = Vec::with_capacity(n_chunks);
    let mut total = 0u64;
    for i in 0..n_chunks {
        let secs = chunk_sections[i + 1] - chunk_sections[i];
        out_offsets.push(total);
        // Generous cap: production allocates 1 byte per voxel; 2x plus a
        // padding window leaves the range coder room without changing timing.
        total = total
            .checked_add((secs as u64) * 4096 * 2 + 64)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "output size overflow"))?;
    }
    let mut out = vec![0u8; total as usize];
    let mut lens = vec![0u64; n_chunks];
    let params_c: VpaqParamsC = params.into();
    let mut setup_ms = 0f64;
    let mut iter_ms = vec![0f64; iters];
    let mut cycles = vec![0u64; iters * n_chunks];
    let mut clock_khz = 0i32;
    let mut mem_clock_khz = 0i32;
    let mut sms = 0i32;
    let mut cc_major = 0i32;
    let mut cc_minor = 0i32;
    let lib = vpaq_lib(lib_path)?;
    let func: Symbol<VpaqBench1tFn> = unsafe { lib.get(b"vpaq_bench_1t_cuda\0") }.map_err(|e| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            format!("vpaq_bench_1t_cuda missing: {e}"),
        )
    })?;
    let mut err = [0i8; 512];
    let rc = unsafe {
        func(
            indices.as_ptr(),
            indices.len() as u64,
            palettes.as_ptr(),
            classes.as_ptr(),
            below.as_ptr(),
            chunk_sections.as_ptr(),
            n_chunks as i32,
            device,
            &params_c,
            out.as_mut_ptr(),
            out_offsets.as_ptr(),
            total,
            lens.as_mut_ptr(),
            warmup as i32,
            iters as i32,
            &mut setup_ms,
            iter_ms.as_mut_ptr(),
            cycles.as_mut_ptr(),
            &mut clock_khz,
            &mut sms,
            &mut cc_major,
            &mut cc_minor,
            &mut mem_clock_khz,
            err.as_mut_ptr() as *mut c_char,
            err.len() as i32,
        )
    };
    if rc != 0 {
        return Err(vpaq_err(&err, rc));
    }
    let mut streams = Vec::with_capacity(n_chunks);
    for (i, &len) in lens.iter().enumerate() {
        let a = out_offsets[i] as usize;
        let b = a + len as usize;
        if b > out.len() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "CUDA single-thread bench returned a bad length",
            ));
        }
        streams.push(out[a..b].to_vec());
    }
    Ok(ThreadBench {
        setup_ms,
        iter_ms,
        cycles,
        clock_khz: clock_khz.max(0) as u64,
        mem_clock_khz: mem_clock_khz.max(0) as u64,
        sms: sms.max(0) as u32,
        cc_major,
        cc_minor,
        lens,
        streams,
    })
}

/// Result of spreading one configuration per GPU core. Every config is tested
/// on every sampled unit (chunk or region), so each unit sees N configs.
pub struct VpaqSearch {
    pub units: usize,
    /// Sampled unit ids in the original ordering.
    pub ids: Vec<usize>,
    /// Best config for each sampled unit.
    pub best: Vec<crate::vpaq::VpaqParams>,
    /// Best config across all sampled units, used as a fallback.
    pub global: crate::vpaq::VpaqParams,
    /// Coded bytes for the global best over the sample.
    pub global_bytes: u64,
    /// Coded bytes per candidate, summed over every sampled unit.
    pub candidate_bytes: Vec<u64>,
    /// Sampled units where each candidate had the smallest stream (ties keep
    /// the earlier candidate, matching the per-unit winner selection).
    pub candidate_wins: Vec<usize>,
    /// Populated by the global queue scheduler; `None` for the static split.
    pub queue: Option<QueueMetrics>,
}

/// Measurements from the global atomic (config, chunk) queue.
#[derive(Clone, Debug, Default)]
pub struct QueueMetrics {
    /// Jobs completed by each device, in device-list order.
    pub device_jobs: Vec<u64>,
    /// Sum over threads of clock cycles spent actually encoding.
    pub device_busy_cycles: Vec<u64>,
    /// Per-device worker wall time in milliseconds.
    pub device_ms: Vec<f64>,
    /// Search worker slots (resident threads) per device.
    pub device_slots: Vec<usize>,
    /// SM clock in kHz, used to turn busy cycles into seconds.
    pub device_clock_khz: Vec<u64>,
    /// Jobs per device batch, in device-list order.
    pub device_batch_jobs: Vec<u64>,
    /// Device-local per-job claims, summed over devices.
    pub worker_claims: u64,
    /// Device clock cycles spent inside the device-local `atomicAdd`.
    pub worker_atomic_cycles: u64,
    /// Host `fetch_add` calls that claimed a job range.
    pub global_claims: u64,
    /// Time spent inside the host atomic `fetch_add`, in milliseconds.
    pub global_atomic_ms: f64,
    /// Jobs per resident thread in one device batch.
    pub batch: u32,
}

/// Run `configs` on every sampled unit. Each config is one CUDA core.
pub fn vpaq_search(
    lib_path: &Path,
    indices: &[u8],
    palettes: &[u16],
    classes: &[u8],
    below: &[u8],
    unit_sections: &[u32],
    configs: &[crate::vpaq::VpaqParams],
    max_units: usize,
    device: i32,
) -> io::Result<VpaqSearch> {
    vpaq_check(indices, palettes, classes, below, unit_sections)?;
    for c in configs {
        validate_vpaq_gpu(c)?;
        if c.table_bits > 15 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "search configs need valid voxel-PAQ params with table_bits <= 15",
            ));
        }
    }
    let n_units = unit_sections.len() - 1;
    if n_units == 0 || configs.is_empty() {
        let p = configs.first().copied().unwrap_or_default();
        return Ok(VpaqSearch {
            units: 0,
            ids: Vec::new(),
            best: Vec::new(),
            global: p,
            global_bytes: 0,
            candidate_bytes: vec![0; configs.len()],
            candidate_wins: vec![0; configs.len()],
            queue: None,
        });
    }
    let units = if max_units == 0 {
        n_units
    } else {
        max_units.min(n_units)
    };
    let ids: Vec<usize> = (0..units).map(|i| i * n_units / units).collect();
    let mut sample_indices = Vec::new();
    let mut sample_palettes = Vec::new();
    let mut sample_classes = Vec::new();
    let mut sample_below = Vec::new();
    let mut sample_sec = vec![0u32];
    for &unit in &ids {
        let a = unit_sections[unit] as usize;
        let b = unit_sections[unit + 1] as usize;
        sample_indices.extend_from_slice(&indices[a * 4096..b * 4096]);
        sample_palettes.extend_from_slice(&palettes[a..b]);
        let stride = crate::vpaq::SECTION_CLASSES;
        sample_classes.extend_from_slice(&classes[a * stride..b * stride]);
        sample_below.extend_from_slice(&below[a..b]);
        sample_sec.push(sample_palettes.len() as u32);
    }
    let cfgs: Vec<VpaqParamsC> = configs.iter().copied().map(Into::into).collect();
    let mut sizes = vec![0u64; cfgs.len() * units];
    let lib = vpaq_lib(lib_path)?;
    let func: Symbol<VpaqSearchFn> =
        unsafe { lib.get(b"vpaq_search_chunks_cuda\0") }.map_err(|e| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!("vpaq_search_chunks_cuda missing: {e}"),
            )
        })?;
    let mut err = [0i8; 512];
    let rc = unsafe {
        func(
            sample_indices.as_ptr(),
            sample_indices.len() as u64,
            sample_palettes.as_ptr(),
            sample_classes.as_ptr(),
            sample_below.as_ptr(),
            sample_sec.as_ptr(),
            units as i32,
            cfgs.as_ptr(),
            cfgs.len() as i32,
            device,
            sizes.as_mut_ptr(),
            err.as_mut_ptr() as *mut c_char,
            err.len() as i32,
        )
    };
    if rc != 0 {
        return Err(vpaq_err(&err, rc));
    }
    let mut best = Vec::with_capacity(units);
    let mut global_totals = vec![0u64; configs.len()];
    let mut candidate_wins = vec![0usize; configs.len()];
    for u in 0..units {
        let row = &sizes[u * configs.len()..(u + 1) * configs.len()];
        let mut bi = 0usize;
        for i in 1..row.len() {
            if row[i] < row[bi] {
                bi = i;
            }
        }
        for (i, &v) in row.iter().enumerate() {
            global_totals[i] += v;
        }
        candidate_wins[bi] += 1;
        best.push(configs[bi]);
    }
    let mut gi = 0usize;
    for i in 1..global_totals.len() {
        if global_totals[i] < global_totals[gi] {
            gi = i;
        }
    }
    Ok(VpaqSearch {
        units,
        ids,
        best,
        global: configs[gi],
        global_bytes: global_totals[gi],
        candidate_bytes: global_totals.clone(),
        candidate_wins,
        queue: None,
    })
}

type VpaqSearchQueueFn = unsafe extern "C" fn(
    *const u8,
    u64,
    *const u16,
    *const u8,
    *const u8,
    *const u32,
    i32,
    *const VpaqParamsC,
    i32,
    *const i32,
    i32,
    *mut u64,
    *mut u64,
    *mut u64,
    *mut f64,
    *mut i32,
    *mut i32,
    *mut i32,
    *mut u64,
    *mut u64,
    *mut u64,
    *mut f64,
    *mut i32,
    *mut c_char,
    i32,
) -> i32;

/// Run the whole config x unit search through one global atomic job queue
/// shared by every device. Each thread claims the next job with `atomicAdd`
/// on a host-mapped counter, so faster devices and threads take more work and
/// slower jobs do not block them. Results are returned per (config, unit).
pub fn vpaq_search_queue(
    lib_path: &Path,
    indices: &[u8],
    palettes: &[u16],
    classes: &[u8],
    below: &[u8],
    unit_sections: &[u32],
    configs: &[crate::vpaq::VpaqParams],
    max_units: usize,
    devices: &[i32],
) -> io::Result<VpaqSearch> {
    vpaq_check(indices, palettes, classes, below, unit_sections)?;
    for c in configs {
        validate_vpaq_gpu(c)?;
        if c.table_bits > 15 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "search configs need valid voxel-PAQ params with table_bits <= 15",
            ));
        }
    }
    let n_units = unit_sections.len() - 1;
    if n_units == 0 || configs.is_empty() || devices.is_empty() {
        let p = configs.first().copied().unwrap_or_default();
        return Ok(VpaqSearch {
            units: 0,
            ids: Vec::new(),
            best: Vec::new(),
            global: p,
            global_bytes: 0,
            candidate_bytes: vec![0; configs.len()],
            candidate_wins: vec![0; configs.len()],
            queue: Some(QueueMetrics {
                device_jobs: vec![0; devices.len()],
                ..QueueMetrics::default()
            }),
        });
    }
    let units = if max_units == 0 {
        n_units
    } else {
        max_units.min(n_units)
    };
    let ids: Vec<usize> = (0..units).map(|i| i * n_units / units).collect();
    let mut sample_indices = Vec::new();
    let mut sample_palettes = Vec::new();
    let mut sample_classes = Vec::new();
    let mut sample_below = Vec::new();
    let mut sample_sec = vec![0u32];
    for &unit in &ids {
        let a = unit_sections[unit] as usize;
        let b = unit_sections[unit + 1] as usize;
        sample_indices.extend_from_slice(&indices[a * 4096..b * 4096]);
        sample_palettes.extend_from_slice(&palettes[a..b]);
        let stride = crate::vpaq::SECTION_CLASSES;
        sample_classes.extend_from_slice(&classes[a * stride..b * stride]);
        sample_below.extend_from_slice(&below[a..b]);
        sample_sec.push(sample_palettes.len() as u32);
    }
    let cfgs: Vec<VpaqParamsC> = configs.iter().copied().map(Into::into).collect();
    let n_jobs = cfgs.len() * units;
    let mut sizes = vec![0u64; n_jobs];
    let mut device_jobs = vec![0u64; devices.len()];
    let mut device_busy = vec![0u64; devices.len()];
    let mut device_ms = vec![0f64; devices.len()];
    let mut device_slots = vec![0i32; devices.len()];
    let mut device_clock = vec![0i32; devices.len()];
    let mut device_batch = vec![0i32; devices.len()];
    let mut worker_claims = 0u64;
    let mut worker_atomic_cycles = 0u64;
    let mut global_claims = 0u64;
    let mut global_atomic_ms = 0f64;
    let mut batch = 0i32;
    let lib = vpaq_lib(lib_path)?;
    let func: Symbol<VpaqSearchQueueFn> = unsafe { lib.get(b"vpaq_search_queue_multi_cuda\0") }
        .map_err(|e| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!("vpaq_search_queue_multi_cuda missing: {e}"),
            )
        })?;
    let mut err = [0i8; 512];
    let rc = unsafe {
        func(
            sample_indices.as_ptr(),
            sample_indices.len() as u64,
            sample_palettes.as_ptr(),
            sample_classes.as_ptr(),
            sample_below.as_ptr(),
            sample_sec.as_ptr(),
            units as i32,
            cfgs.as_ptr(),
            cfgs.len() as i32,
            devices.as_ptr(),
            devices.len() as i32,
            sizes.as_mut_ptr(),
            device_jobs.as_mut_ptr(),
            device_busy.as_mut_ptr(),
            device_ms.as_mut_ptr(),
            device_slots.as_mut_ptr(),
            device_clock.as_mut_ptr(),
            device_batch.as_mut_ptr(),
            &mut worker_claims,
            &mut worker_atomic_cycles,
            &mut global_claims,
            &mut global_atomic_ms,
            &mut batch,
            err.as_mut_ptr() as *mut c_char,
            err.len() as i32,
        )
    };
    if rc != 0 {
        return Err(vpaq_err(&err, rc));
    }
    let mut best = Vec::with_capacity(units);
    let mut global_totals = vec![0u64; configs.len()];
    let mut candidate_wins = vec![0usize; configs.len()];
    for u in 0..units {
        let row = &sizes[u * configs.len()..(u + 1) * configs.len()];
        let mut bi = 0usize;
        for i in 1..row.len() {
            if row[i] < row[bi] {
                bi = i;
            }
        }
        for (i, &v) in row.iter().enumerate() {
            global_totals[i] += v;
        }
        candidate_wins[bi] += 1;
        best.push(configs[bi]);
    }
    let mut gi = 0usize;
    for i in 1..global_totals.len() {
        if global_totals[i] < global_totals[gi] {
            gi = i;
        }
    }
    Ok(VpaqSearch {
        units,
        ids,
        best,
        global: configs[gi],
        global_bytes: global_totals[gi],
        candidate_bytes: global_totals.clone(),
        candidate_wins,
        queue: Some(QueueMetrics {
            device_jobs,
            device_busy_cycles: device_busy,
            device_ms,
            device_slots: device_slots
                .into_iter()
                .map(|v| v.max(0) as usize)
                .collect(),
            device_clock_khz: device_clock.into_iter().map(|v| v.max(0) as u64).collect(),
            device_batch_jobs: device_batch.into_iter().map(|v| v.max(0) as u64).collect(),
            worker_claims,
            worker_atomic_cycles,
            global_claims,
            global_atomic_ms,
            batch: batch.max(0) as u32,
        }),
    })
}

/// Decode every per-chunk voxel-PAQ stream on the GPU. Returns one 4096-byte
/// section buffer per section, in chunk order.
pub fn vpaq_decode_chunks(
    lib_path: &Path,
    streams: &[&[u8]],
    palettes: &[u16],
    classes: &[u8],
    below: &[u8],
    chunk_sections: &[u32],
    params: &[crate::vpaq::VpaqParams],
    device: i32,
) -> io::Result<Vec<u8>> {
    if chunk_sections.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "no chunk offsets",
        ));
    }
    let n_chunks = chunk_sections.len() - 1;
    if streams.len() != n_chunks {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "stream count does not match chunk count",
        ));
    }
    if params.len() != n_chunks {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "params per unit mismatch",
        ));
    }
    for p in params {
        validate_vpaq_gpu(p)?;
    }
    let params_c: Vec<VpaqParamsC> = params.iter().copied().map(Into::into).collect();
    let n_sections = *chunk_sections.last().unwrap() as usize;
    if palettes.len() != n_sections {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "palette count does not match section count",
        ));
    }
    if classes.len() != n_sections * crate::vpaq::SECTION_CLASSES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "block-class array does not match section count",
        ));
    }
    if below.len() != n_sections {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "below flags do not match section count",
        ));
    }
    let mut offs = Vec::with_capacity(n_chunks);
    let mut lens = Vec::with_capacity(n_chunks);
    let mut total = 0u64;
    for s in streams {
        offs.push(total);
        lens.push(s.len() as u64);
        total += s.len() as u64;
    }
    let mut packed = Vec::with_capacity(total as usize);
    for s in streams {
        packed.extend_from_slice(s);
    }
    let mut out = vec![0u8; n_sections * 4096];
    let lib = vpaq_lib(lib_path)?;
    let func: Symbol<VpaqDecodeFn> =
        unsafe { lib.get(b"vpaq_decode_chunks_cuda\0") }.map_err(|e| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!("vpaq_decode_chunks_cuda missing: {e}"),
            )
        })?;
    let mut err = [0i8; 512];
    let rc = unsafe {
        func(
            packed.as_ptr(),
            offs.as_ptr(),
            lens.as_ptr(),
            total,
            palettes.as_ptr(),
            classes.as_ptr(),
            below.as_ptr(),
            chunk_sections.as_ptr(),
            n_chunks as i32,
            device,
            params_c.as_ptr(),
            out.as_mut_ptr(),
            err.as_mut_ptr() as *mut c_char,
            err.len() as i32,
        )
    };
    if rc != 0 {
        return Err(vpaq_err(&err, rc));
    }
    Ok(out)
}

// ------------------------------------------------------- light residual model

/// One light array plus the recomputed light field that gives it context.
/// Mirrors `lres::ArrayCtx`; the slices borrow a chunk's recomputed grids.
pub struct LightArrayCtx<'a> {
    /// 0 = block light, 1 = sky light.
    pub ty: u8,
    pub values: &'a [u8],
    pub emission: &'a [u8],
    pub top: &'a [i32],
    pub min_y: i32,
    pub section_y: i32,
    pub off: usize,
}

/// A light array and its residual diff, for GPU encoding.
pub struct LightDiff<'a> {
    pub ctx: LightArrayCtx<'a>,
    pub diff: &'a [i8],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct LresArrayC {
    ty: i32,
    min_y: i32,
    section_y: i32,
    off: i32,
    emission_len: i32,
    values_off: i64,
    emission_off: i64,
    top_off: i64,
    diff_off: i64,
}

const LRES_VOXELS: usize = 4096;

/// Flattening builder shared by the encode and decode wrappers. Values,
/// emission and top grids are deduplicated by their source address, so every
/// array of a chunk points at one uploaded copy instead of a per-array copy.
#[derive(Default)]
struct LresBlobs {
    arrays: Vec<LresArrayC>,
    values: Vec<u8>,
    emission: Vec<u8>,
    top: Vec<i32>,
    diffs: Vec<i8>,
    seen_values: std::collections::HashMap<(usize, usize), i64>,
    seen_emission: std::collections::HashMap<(usize, usize), i64>,
    seen_top: std::collections::HashMap<(usize, usize), i64>,
    n_block: usize,
    n_sky: usize,
}

fn lres_intern_u8(
    blob: &mut Vec<u8>,
    seen: &mut std::collections::HashMap<(usize, usize), i64>,
    data: &[u8],
) -> i64 {
    let key = (data.as_ptr() as usize, data.len());
    if let Some(&off) = seen.get(&key) {
        return off;
    }
    let off = blob.len() as i64;
    blob.extend_from_slice(data);
    seen.insert(key, off);
    off
}

fn lres_intern_i32(
    blob: &mut Vec<i32>,
    seen: &mut std::collections::HashMap<(usize, usize), i64>,
    data: &[i32],
) -> i64 {
    let key = (data.as_ptr() as usize, data.len());
    if let Some(&off) = seen.get(&key) {
        return off;
    }
    let off = blob.len() as i64;
    blob.extend_from_slice(data);
    seen.insert(key, off);
    off
}

impl LresBlobs {
    fn push(&mut self, ctx: &LightArrayCtx<'_>, diff: Option<&[i8]>) -> io::Result<()> {
        let ty = ctx.ty as i32;
        if ty != 0 && ty != 1 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "bad light residual type",
            ));
        }
        if ctx.values.len() % LRES_VOXELS != 0
            || ctx.emission.len() != ctx.values.len()
            || ctx.top.len() != 256
            || ctx.off % LRES_VOXELS != 0
            || ctx.off + LRES_VOXELS > ctx.values.len()
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "bad light residual array context",
            ));
        }
        if ty == 0 {
            if self.n_sky != 0 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "light arrays must be grouped block then sky",
                ));
            }
            self.n_block += 1;
        } else {
            self.n_sky += 1;
        }
        let values_off = lres_intern_u8(&mut self.values, &mut self.seen_values, ctx.values);
        let emission_off =
            lres_intern_u8(&mut self.emission, &mut self.seen_emission, ctx.emission);
        let top_off = lres_intern_i32(&mut self.top, &mut self.seen_top, ctx.top);
        let diff_off = if let Some(diff) = diff {
            if diff.len() != LRES_VOXELS {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "bad light residual diff length",
                ));
            }
            let off = self.diffs.len() as i64;
            self.diffs.extend_from_slice(diff);
            off
        } else {
            (self.arrays.len() * LRES_VOXELS) as i64
        };
        self.arrays.push(LresArrayC {
            ty,
            min_y: ctx.min_y,
            section_y: ctx.section_y,
            off: ctx.off as i32,
            emission_len: ctx.emission.len() as i32,
            values_off,
            emission_off,
            top_off,
            diff_off,
        });
        Ok(())
    }
}

/// Builder for GPU light-residual encoding. Arrays must be pushed in archive
/// order, block light before sky light.
#[derive(Default)]
pub struct LresEncoderInputs {
    blobs: LresBlobs,
}

impl LresEncoderInputs {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push(&mut self, ctx: &LightArrayCtx<'_>, diff: &[i8]) -> io::Result<()> {
        self.blobs.push(ctx, Some(diff))
    }

    /// Encode both light types on the GPU. Returns `(block, sky)` streams.
    pub fn encode(self, lib_path: &Path, device: i32) -> io::Result<(Vec<u8>, Vec<u8>)> {
        lres_encode_blobs(lib_path, &self.blobs, device)
    }
}

/// Builder for GPU light-residual decoding. Arrays must be pushed in the same
/// order the CPU decoder visits them.
#[derive(Default)]
pub struct LresDecoderInputs {
    blobs: LresBlobs,
}

impl LresDecoderInputs {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push(&mut self, ctx: &LightArrayCtx<'_>) -> io::Result<()> {
        self.blobs.push(ctx, None)
    }

    /// Decode both streams on the GPU. Returns the flat per-array diffs in push
    /// order; array `i` occupies `i * 4096 .. (i + 1) * 4096`.
    pub fn decode(
        self,
        lib_path: &Path,
        block_stream: &[u8],
        sky_stream: &[u8],
        device: i32,
    ) -> io::Result<Vec<i8>> {
        lres_decode_blobs(lib_path, &self.blobs, block_stream, sky_stream, device)
    }
}

type LresPrepareFn = unsafe extern "C" fn(
    *const LresArrayC,
    i32,
    i32,
    *const u8,
    u64,
    *const u8,
    u64,
    *const i32,
    u64,
    *const i8,
    u64,
    i32,
    *mut *mut std::ffi::c_void,
    *mut u64,
    *mut u64,
    *mut c_char,
    i32,
) -> i32;

type LresWriteFn = unsafe extern "C" fn(
    *mut std::ffi::c_void,
    *mut u8,
    u64,
    *mut u8,
    u64,
    *mut c_char,
    i32,
) -> i32;

type LresFreeFn = unsafe extern "C" fn(*mut std::ffi::c_void);

type LresDecodeFn = unsafe extern "C" fn(
    *const LresArrayC,
    i32,
    i32,
    *const u8,
    u64,
    *const u8,
    u64,
    *const i32,
    u64,
    *const u8,
    u64,
    *const u8,
    u64,
    *mut i8,
    u64,
    i32,
    *mut c_char,
    i32,
) -> i32;

fn lres_err(err: &[i8], rc: i32) -> io::Error {
    let msg = unsafe { std::ffi::CStr::from_ptr(err.as_ptr()) }
        .to_string_lossy()
        .into_owned();
    io::Error::new(
        io::ErrorKind::Other,
        format!("CUDA light residual failed ({rc}): {msg}"),
    )
}

fn lres_encode_blobs(
    lib_path: &Path,
    blobs: &LresBlobs,
    device: i32,
) -> io::Result<(Vec<u8>, Vec<u8>)> {
    let lib = unsafe { Library::new(lib_path) }.map_err(|e| {
        io::Error::new(
            io::ErrorKind::NotFound,
            format!("cannot load {}: {e}", lib_path.display()),
        )
    })?;
    let prepare: Symbol<LresPrepareFn> = unsafe { lib.get(b"lres_encode_prepare_cuda\0") }
        .map_err(|e| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!("lres_encode_prepare_cuda missing: {e}"),
            )
        })?;
    let write: Symbol<LresWriteFn> =
        unsafe { lib.get(b"lres_encode_write_cuda\0") }.map_err(|e| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!("lres_encode_write_cuda missing: {e}"),
            )
        })?;
    let free: Symbol<LresFreeFn> = unsafe { lib.get(b"lres_encode_free_cuda\0") }.map_err(|e| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            format!("lres_encode_free_cuda missing: {e}"),
        )
    })?;
    let mut handle: *mut std::ffi::c_void = std::ptr::null_mut();
    let mut block_len = 0u64;
    let mut sky_len = 0u64;
    let mut err = [0i8; 512];
    let rc = unsafe {
        prepare(
            blobs.arrays.as_ptr(),
            blobs.n_block as i32,
            blobs.n_sky as i32,
            blobs.values.as_ptr(),
            blobs.values.len() as u64,
            blobs.emission.as_ptr(),
            blobs.emission.len() as u64,
            blobs.top.as_ptr(),
            blobs.top.len() as u64,
            blobs.diffs.as_ptr(),
            blobs.diffs.len() as u64,
            device,
            &mut handle,
            &mut block_len,
            &mut sky_len,
            err.as_mut_ptr() as *mut c_char,
            err.len() as i32,
        )
    };
    if rc != 0 {
        if !handle.is_null() {
            unsafe { free(handle) };
        }
        return Err(lres_err(&err, rc));
    }
    let mut block = vec![0u8; block_len.max(1) as usize];
    let mut sky = vec![0u8; sky_len.max(1) as usize];
    let rc = unsafe {
        write(
            handle,
            block.as_mut_ptr(),
            block_len,
            sky.as_mut_ptr(),
            sky_len,
            err.as_mut_ptr() as *mut c_char,
            err.len() as i32,
        )
    };
    unsafe { free(handle) };
    if rc != 0 {
        return Err(lres_err(&err, rc));
    }
    block.truncate(block_len as usize);
    sky.truncate(sky_len as usize);
    Ok((block, sky))
}

fn lres_decode_blobs(
    lib_path: &Path,
    blobs: &LresBlobs,
    block_stream: &[u8],
    sky_stream: &[u8],
    device: i32,
) -> io::Result<Vec<i8>> {
    let lib = unsafe { Library::new(lib_path) }.map_err(|e| {
        io::Error::new(
            io::ErrorKind::NotFound,
            format!("cannot load {}: {e}", lib_path.display()),
        )
    })?;
    let decode: Symbol<LresDecodeFn> = unsafe { lib.get(b"lres_decode_cuda\0") }.map_err(|e| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            format!("lres_decode_cuda missing: {e}"),
        )
    })?;
    let diff_bytes = blobs.arrays.len() * LRES_VOXELS;
    let mut diffs = vec![0i8; diff_bytes.max(1)];
    let mut err = [0i8; 512];
    let rc = unsafe {
        decode(
            blobs.arrays.as_ptr(),
            blobs.n_block as i32,
            blobs.n_sky as i32,
            blobs.values.as_ptr(),
            blobs.values.len() as u64,
            blobs.emission.as_ptr(),
            blobs.emission.len() as u64,
            blobs.top.as_ptr(),
            blobs.top.len() as u64,
            block_stream.as_ptr(),
            block_stream.len() as u64,
            sky_stream.as_ptr(),
            sky_stream.len() as u64,
            diffs.as_mut_ptr(),
            diff_bytes as u64,
            device,
            err.as_mut_ptr() as *mut c_char,
            err.len() as i32,
        )
    };
    if rc != 0 {
        return Err(lres_err(&err, rc));
    }
    diffs.truncate(diff_bytes);
    Ok(diffs)
}

/// Deterministic xorshift for configuration sampling; no external RNG.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn range(&mut self, lo: u64, hi: u64) -> u64 {
        lo + self.next() % (hi - lo + 1)
    }
    fn choice<T: Copy>(&mut self, v: &[T]) -> T {
        v[(self.next() as usize) % v.len()]
    }
}

/// The baseline configuration, then `n - 1` random GPU-compatible configs.
pub fn random_configs(n: usize, seed: u64) -> Vec<PaqParams> {
    let mut out = Vec::with_capacity(n);
    if n == 0 {
        return out;
    }
    out.push(crate::codec::GPU_PARAMS);
    let mut rng = Rng(seed | 1);
    while out.len() < n {
        out.push(PaqParams {
            table_bits: rng.range(11, 15) as u32,
            orders: rng.range(2, 6) as usize,
            cross: rng.range(0, 4) as usize,
            block_ctx: rng.range(0, 1) == 1,
            lr_shift: rng.range(10, 15) as i32,
            rate_shift: rng.range(1, 4) as i32,
            weight_init: rng.choice(&[0, 2048, 4096, 8192, 12000, 16384]),
            apm: false,
            apm_blend: 0,
            apm_rate_shift: 6,
            match_model: false,
        });
    }
    out
}

/// One configuration's result over the sampled stream.
#[derive(Clone, Debug)]
pub struct SearchRow {
    pub id: usize,
    pub params: PaqParams,
    pub bytes: u64,
    pub items: u64,
}

impl SearchRow {
    pub fn bits_per_item(&self) -> f64 {
        8.0 * self.bytes as f64 / self.items.max(1) as f64
    }
}

/// Encode every config over an explicit chunk/region offset list, split across
/// `gpus` devices, and return rows sorted by compressed size.
pub fn search_offsets(
    lib_path: &Path,
    data: &[u8],
    offsets: &[u64],
    configs: Vec<PaqParams>,
    gpus: usize,
    mode: GpuMode,
) -> io::Result<Vec<SearchRow>> {
    if offsets.len() < 2 {
        return Ok(Vec::new());
    }
    let total_items = offsets[offsets.len() - 1];
    let gpus = gpus.max(1);
    let mut rows = Vec::with_capacity(configs.len());
    std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for g in 0..gpus {
            let slice = &configs[g..];
            let chunk: Vec<(usize, PaqParams)> = slice
                .iter()
                .enumerate()
                .step_by(gpus)
                .map(|(i, &p)| (g + i, p))
                .collect();
            if chunk.is_empty() {
                continue;
            }
            let data = data;
            handles.push(scope.spawn(move || {
                let mut out = Vec::with_capacity(chunk.len());
                for (id, params) in chunk {
                    match encode_chunk_lens(lib_path, data, offsets, g as i32, params, mode) {
                        Ok(lens) => {
                            let bytes: u64 = lens.iter().sum();
                            out.push(Ok(SearchRow {
                                id,
                                params,
                                bytes,
                                items: total_items,
                            }));
                        }
                        Err(e) => out.push(Err(e)),
                    }
                }
                out
            }));
        }
        for h in handles {
            for r in h.join().expect("search thread panicked") {
                rows.push(r?);
            }
        }
        Ok::<(), io::Error>(())
    })?;
    rows.sort_by_key(|r| r.bytes);
    Ok(rows)
}

/// Uniform chunking helper used when no offset file is supplied.
pub fn search(
    lib_path: &Path,
    data: &[u8],
    total_boxes: u64,
    configs: Vec<PaqParams>,
    chunk_boxes: u64,
    gpus: usize,
    mode: GpuMode,
) -> io::Result<Vec<SearchRow>> {
    if chunk_boxes == 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "chunk-boxes must be > 0",
        ));
    }
    let n_chunks = ((total_boxes + chunk_boxes - 1) / chunk_boxes) as usize;
    if n_chunks == 0 {
        return Ok(Vec::new());
    }
    let mut offsets = Vec::with_capacity(n_chunks + 1);
    offsets.push(0);
    for i in 1..n_chunks {
        offsets.push((i as u64 * chunk_boxes).min(total_boxes));
    }
    offsets.push(total_boxes);
    search_offsets(lib_path, data, &offsets, configs, gpus, mode)
}

/// Convenience wrapper used by the CLI: generate configs and search.
pub fn random_search(
    lib_path: &Path,
    data: &[u8],
    n_configs: usize,
    seed: u64,
    chunk_boxes: u64,
    gpus: usize,
    mode: GpuMode,
) -> io::Result<Vec<SearchRow>> {
    let item_size = if mode == GpuMode::Bytes { 1 } else { 8 };
    if data.len() % item_size != 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "input length is not a multiple of the item size",
        ));
    }
    let total_boxes = (data.len() / item_size) as u64;
    let mut configs = random_configs(n_configs, seed);
    if mode == GpuMode::Bytes {
        for c in &mut configs {
            c.block_ctx = false;
            c.apm = false;
        }
    }
    search(
        lib_path,
        data,
        total_boxes,
        configs,
        chunk_boxes,
        gpus,
        mode,
    )
}

/// Generate configs and search over an explicit offset list.
pub fn random_search_offsets(
    lib_path: &Path,
    data: &[u8],
    offsets: &[u64],
    n_configs: usize,
    seed: u64,
    gpus: usize,
    mode: GpuMode,
) -> io::Result<Vec<SearchRow>> {
    let mut configs = random_configs(n_configs, seed);
    if mode == GpuMode::Bytes {
        for c in &mut configs {
            c.block_ctx = false;
            c.apm = false;
        }
    }
    search_offsets(lib_path, data, offsets, configs, gpus, mode)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn random_configs_are_gpu_compatible() {
        let v = random_configs(64, 1234);
        assert_eq!(v.len(), 64);
        assert_eq!(v[0].apm, false);
        for p in &v {
            assert!(!p.apm);
            assert!(p.table_bits >= 11 && p.table_bits <= 15);
            assert!(p.orders >= 2 && p.orders <= 6);
            assert!(p.cross <= 4);
            assert!(p.validate());
        }
    }

    #[test]
    fn missing_library_is_a_clean_error() {
        let r = encode_chunk_lens(
            Path::new("/definitely/not/libpaq_cuda.so"),
            &[0u8; 8],
            &[0, 1],
            0,
            crate::codec::GPU_PARAMS,
            GpuMode::Boxes,
        );
        assert!(r.is_err());
    }
}
