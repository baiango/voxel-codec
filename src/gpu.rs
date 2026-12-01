//! Rust side of the CUDA voxel-PAQ FFI.
//!
//! The CUDA library (`libpaq_cuda.so`) exports one function per device. Rust
//! loads it with `libloading`, so the codec still builds and runs without CUDA
//! installed; the GPU path is opt-in by passing a library path.
//!
//! The GPU implementation covers voxel-PAQ encode, decode and configuration
//! search. Light residuals and the Huffman/box experiments always run on the
//! CPU.

use std::ffi::c_char;
use std::io;
use std::path::Path;

use libloading::{Library, Symbol};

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

type WarpSizeFn = unsafe extern "C" fn(i32, *mut i32, *mut c_char, i32) -> i32;

/// Reported warp/SIMD width for one device.
pub fn vpaq_device_warp_size(lib_path: &Path, device: i32) -> io::Result<usize> {
    let lib = vpaq_lib(lib_path)?;
    let func: Symbol<WarpSizeFn> = unsafe { lib.get(b"vpaq_device_warp_size_cuda\0") }.map_err(|e| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            format!("vpaq_device_warp_size_cuda missing: {e}"),
        )
    })?;
    let mut w = 0i32;
    let mut err = [0i8; 512];
    let rc = unsafe { func(device, &mut w, err.as_mut_ptr() as *mut c_char, err.len() as i32) };
    if rc != 0 {
        return Err(vpaq_err(&err, rc));
    }
    Ok(w.max(1) as usize)
}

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
/// Table stride every search slot is allocated with: the largest `table_bits`
/// among the candidates, so a 2^13 search never pays for 2^15 tables.
const SEARCH_MAX_TBITS: u8 = 15;

fn search_slot_bits(configs: &[crate::vpaq::VpaqParams]) -> io::Result<i32> {
    let bits = configs.iter().map(|c| c.table_bits).max().unwrap_or(8);
    if bits > SEARCH_MAX_TBITS {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!(
                "search configs use table_bits={bits}, above the CUDA limit of {SEARCH_MAX_TBITS}"
            ),
        ));
    }
    Ok(bits.max(8) as i32)
}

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

/// Result of spreading the candidate configurations over GPU warps. Every
/// config is tested on every sampled unit (chunk or region), so each unit sees
/// N configs and keeps its own winner.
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
    /// Runtime device properties and the packing the search actually used.
    /// Empty when the loaded library does not expose the probe entry point.
    pub devices: Vec<DeviceSearchInfo>,
    /// Populated by the global queue scheduler; `None` for the static split.
    pub queue: Option<QueueMetrics>,
}

/// Device properties queried from CUDA by the search. `warp_size`, `sms` and
/// `max_warps_per_sm` come from `cudaDevAttr*`; the packing factors are what
/// the kernel used (`packed == false` means the flat (config, chunk) mapping).
#[derive(Clone, Debug, Default)]
pub struct DeviceSearchInfo {
    pub device: i32,
    pub warp_size: u32,
    pub sms: u32,
    pub max_warps_per_sm: u32,
    pub configs_per_warp: u32,
    pub chunks_per_warp: u32,
    pub packed: bool,
}

/// Measurements from the global atomic (chunk, config-group) queue.
#[derive(Clone, Debug, Default)]
pub struct QueueMetrics {
    /// (Config, chunk) tests completed by each device, in device-list order.
    pub device_jobs: Vec<u64>,
    /// Sum over active lanes of clock cycles spent actually encoding.
    pub device_busy_cycles: Vec<u64>,
    /// Per-device worker wall time in milliseconds.
    pub device_ms: Vec<f64>,
    /// Resident active lanes per device (threads in the mixed-flag fallback).
    pub device_slots: Vec<usize>,
    /// SM clock in kHz, used to turn busy cycles into seconds.
    pub device_clock_khz: Vec<u64>,
    /// Warp jobs per device batch, in device-list order.
    pub device_batch_jobs: Vec<u64>,
    /// Device-local warp-job claims, summed over devices.
    pub worker_claims: u64,
    /// Device clock cycles spent inside the device-local `atomicAdd`.
    pub worker_atomic_cycles: u64,
    /// Host `fetch_add` calls that claimed a job range.
    pub global_claims: u64,
    /// Time spent inside the host atomic `fetch_add`, in milliseconds.
    pub global_atomic_ms: f64,
    /// Warp jobs per resident warp in one device batch (threads in the
    /// mixed-flag fallback).
    pub batch: u32,
}

/// Run `configs` on every sampled unit. The CUDA side assigns one chunk to one
/// warp; lane `l` tests config `l` (in groups of 32 when N exceeds a warp).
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
            devices: Vec::new(),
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
            search_slot_bits(configs)?,
            SEARCH_MAX_TBITS as i32,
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
    let devices = vpaq_search_probe(&lib, device, &cfgs).into_iter().collect();
    Ok(VpaqSearch {
        units,
        ids,
        best,
        global: configs[gi],
        global_bytes: global_totals[gi],
        candidate_bytes: global_totals.clone(),
        candidate_wins,
        devices,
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
    i32,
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

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct VpaqSearchProbeC {
    warp_size: i32,
    sms: i32,
    max_warps_per_sm: i32,
    max_threads_per_sm: i32,
    max_regs_per_sm: i32,
    configs_per_warp: i32,
    chunks_per_warp: i32,
    packed: i32,
}

type VpaqSearchProbeFn = unsafe extern "C" fn(
    i32,
    *const VpaqParamsC,
    i32,
    *mut VpaqSearchProbeC,
    *mut c_char,
    i32,
) -> i32;

/// Query the runtime device properties and the packing the CUDA search used.
/// A missing probe symbol is not fatal: `None` leaves the caller's device list
/// empty so older libraries keep working unchanged.
fn vpaq_search_probe(
    lib: &Library,
    device: i32,
    cfgs: &[VpaqParamsC],
) -> Option<DeviceSearchInfo> {
    let func: Symbol<VpaqSearchProbeFn> =
        unsafe { lib.get(b"vpaq_search_probe_cuda\0") }.ok()?;
    let mut probe = VpaqSearchProbeC::default();
    let mut err = [0i8; 512];
    let rc = unsafe {
        func(
            device,
            cfgs.as_ptr(),
            cfgs.len() as i32,
            &mut probe,
            err.as_mut_ptr() as *mut c_char,
            err.len() as i32,
        )
    };
    if rc != 0 {
        return None;
    }
    Some(DeviceSearchInfo {
        device,
        warp_size: probe.warp_size.max(0) as u32,
        sms: probe.sms.max(0) as u32,
        max_warps_per_sm: probe.max_warps_per_sm.max(0) as u32,
        configs_per_warp: probe.configs_per_warp.max(0) as u32,
        chunks_per_warp: probe.chunks_per_warp.max(0) as u32,
        packed: probe.packed != 0,
    })
}

/// Run the whole config x unit search through one global atomic job queue
/// shared by every device. Each warp claims the next (chunk, config-group) job
/// with a device-local `atomicAdd`, so faster devices and warps take more work
/// and slower jobs do not block them. Results are returned per (config, unit).
/// Candidates with flags other than `DEFAULT_FLAGS` make the CUDA side fall
/// back to the original per-thread scheduler.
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
            devices: Vec::new(),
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
            search_slot_bits(configs)?,
            SEARCH_MAX_TBITS as i32,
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
    let mut device_info: Vec<DeviceSearchInfo> = devices
        .iter()
        .filter_map(|&dev| vpaq_search_probe(&lib, dev, &cfgs))
        .collect();
    // Packing is enabled only when every device reports the validated warp
    // width; otherwise the C scheduler uses the flat mapping. Recompute the
    // effective factors from the probes so the report matches it.
    let all_packed = device_info.len() == devices.len()
        && device_info.iter().all(|d| d.packed);
    if all_packed {
        let min_warp = device_info
            .iter()
            .map(|d| d.warp_size)
            .min()
            .unwrap_or(1)
            .max(1);
        let configs_per_warp = (configs.len() as u32).min(min_warp).max(1);
        let chunks_per_warp = (min_warp / configs_per_warp).max(1);
        for d in &mut device_info {
            d.configs_per_warp = configs_per_warp;
            d.chunks_per_warp = chunks_per_warp;
        }
    } else {
        for d in &mut device_info {
            d.packed = false;
            d.configs_per_warp = 1;
            d.chunks_per_warp = 1;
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
        devices: device_info,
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn missing_library_is_a_clean_error() {
        let r = vpaq_device_count(Path::new("/definitely/not/libpaq_cuda.so"));
        assert!(r.is_err());
    }
}
