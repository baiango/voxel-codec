//! Minimal Metal backend for the voxel-PAQ default model (`flags=60`).
//!
//! This is a port of the chunk-scope encode/decode path in `src/vpaq.rs`: one
//! GPU thread owns one Minecraft chunk and starts from a fresh model, exactly
//! like `VoxelModel::with_params(VpaqParams::default())`. The sixteen voxel
//! contexts, the hash-tag/count probability tables, the indirect bit-history
//! model, the 2x2x2 occupancy input and the carried cross-section below layer
//! are the only inputs enabled by the default flags, so the shader only
//! implements that model. Other model flags and configuration search are out
//! of scope.
//!
//! The stretch/squash tables are precomputed by the Rust model and uploaded, so
//! the logistic arithmetic is bit-identical to the CPU. Tables, indirect state,
//! mixer weights and output streams live in Metal shared buffers.

use std::ffi::c_void;
use std::io;

use metal::{
    CommandQueue, ComputePipelineState, Device, MTLResourceOptions, MTLSize, Buffer,
};

use crate::vpaq::{self, VpaqParams, DEFAULT_FLAGS};

const NCTX: usize = 16;
const OCC_IN: usize = NCTX;
const IND_IN: usize = NCTX + 1;
const NIN: usize = 30;
const NTBL: usize = 18;
const IPROB_N: usize = 8 * 256;
const WN: usize = 8 * NIN;
const SEC_BYTES: usize = 4096;
const VOL: usize = 4096;

const SHADER: &str = include_str!("../gpu/vpaq.metal");

#[repr(C)]
#[derive(Clone, Copy)]
struct Params {
    table_bits: u32,
    ctx_mask: u32,
    table_shift: u32,
    weight_shift: u32,
    weight_init: i32,
    flags: u32,
}

impl From<VpaqParams> for Params {
    fn from(p: VpaqParams) -> Self {
        Params {
            table_bits: p.table_bits as u32,
            ctx_mask: p.ctx_mask as u32,
            table_shift: p.table_shift as u32,
            weight_shift: p.weight_shift as u32,
            weight_init: p.weight_init,
            flags: p.flags as u32,
        }
    }
}

/// Device information reported by the benchmark.
#[derive(Clone, Debug)]
pub struct MetalInfo {
    pub name: String,
    pub core_count: Option<usize>,
    pub max_threads_per_threadgroup: usize,
    pub unified_memory: bool,
}

/// Parse the GPU core count from `system_profiler SPDisplaysDataType`.
pub fn gpu_core_count() -> Option<usize> {
    let out = std::process::Command::new("system_profiler")
        .args(["SPDisplaysDataType"])
        .output()
        .ok()?;
    let text = String::from_utf8_lossy(&out.stdout);
    for line in text.lines() {
        if let Some((k, v)) = line.split_once(':') {
            if k.trim() == "Total Number of Cores" {
                return v.trim().parse().ok();
            }
        }
    }
    None
}

fn buf_len(buf: &Buffer) -> usize {
    buf.length() as usize
}

fn as_bytes<T>(buf: &Buffer) -> &[T] {
    unsafe {
        std::slice::from_raw_parts(buf.contents() as *const T, buf_len(buf) / std::mem::size_of::<T>())
    }
}

fn as_bytes_mut<T>(buf: &Buffer) -> &mut [T] {
    unsafe {
        std::slice::from_raw_parts_mut(
            buf.contents() as *mut T,
            buf_len(buf) / std::mem::size_of::<T>(),
        )
    }
}

fn invalid(msg: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, msg.into())
}

fn gpu_err(msg: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::Other, msg.into())
}

/// A reusable Metal voxel-PAQ encoder/decoder.
pub struct MetalVpaq {
    device: Device,
    queue: CommandQueue,
    encode: ComputePipelineState,
    decode: ComputePipelineState,
    reset: ComputePipelineState,
    params: Params,
    table_size: usize,
    reset_words: usize,
    max_chunks: usize,
    max_sections: usize,
    out_bytes: usize,

    buf_indices: Buffer,
    buf_palettes: Buffer,
    buf_below: Buffer,
    buf_chunk_sections: Buffer,
    buf_tables: Buffer,
    buf_iprob: Buffer,
    buf_weights: Buffer,
    buf_out: Buffer,
    buf_out_offsets: Buffer,
    buf_out_caps: Buffer,
    buf_lens: Buffer,
    buf_errors: Buffer,
    buf_streams: Buffer,
    buf_stream_offsets: Buffer,
    buf_stream_lens: Buffer,
    buf_decoded: Buffer,
    buf_stretch: Buffer,
    buf_squash: Buffer,
}

impl MetalVpaq {
    /// `max_chunks` bounds one Metal dispatch (and therefore the model-table
    /// slice count); `max_sections` bounds the section arrays of one call. The
    /// callers process larger inputs in batches.
    pub fn new(
        params: VpaqParams,
        max_chunks: usize,
        max_sections: usize,
    ) -> io::Result<MetalVpaq> {
        if params.flags != DEFAULT_FLAGS {
            return Err(invalid(format!(
                "Metal backend implements only the default flags={DEFAULT_FLAGS} model, got {}",
                params.flags
            )));
        }
        if !params.validate() {
            return Err(invalid("invalid voxel-PAQ params"));
        }
        if max_chunks == 0 || max_sections == 0 {
            return Err(invalid("Metal backend needs at least one chunk and section"));
        }
        let device = Device::system_default()
            .ok_or_else(|| gpu_err("no Metal device is available"))?;
        let library = device
            .new_library_with_source(SHADER, &metal::CompileOptions::new())
            .map_err(|e| gpu_err(format!("Metal shader compile failed: {e}")))?;
        let make_pipeline = |name: &str| -> io::Result<ComputePipelineState> {
            let f = library
                .get_function(name, None)
                .map_err(|e| gpu_err(format!("Metal function {name} missing: {e}")))?;
            device
                .new_compute_pipeline_state_with_function(&f)
                .map_err(|e| gpu_err(format!("Metal pipeline {name} failed: {e}")))
        };
        let encode = make_pipeline("vpaq_encode")?;
        let decode = make_pipeline("vpaq_decode")?;
        let reset = make_pipeline("vpaq_reset")?;
        let queue = device.new_command_queue();

        let table_size = 1usize << params.table_bits;
        let reset_words = NTBL * table_size + IPROB_N + WN;
        let out_bytes = max_sections
            .checked_mul(SEC_BYTES)
            .and_then(|v| v.checked_add(max_chunks * 64))
            .ok_or_else(|| invalid("Metal output size overflow"))?;
        let shared = MTLResourceOptions::StorageModeShared;
        let mk = |dev: &Device, bytes: usize| -> Buffer {
            dev.new_buffer(bytes.max(4) as u64, shared)
        };

        // Stretch/squash are identical to the CPU tables. `stretch` is private
        // in vpaq.rs, so build it here with the same formula. `squash` is public.
        let mut stretch = vec![0i32; 4096];
        for (i, slot) in stretch.iter_mut().enumerate().skip(1) {
            let p = i as f64 / 4096.0;
            *slot = ((p / (1.0 - p)).ln() * 256.0)
                .round()
                .clamp(-2047.0, 2047.0) as i32;
        }
        let squash: Vec<i32> = (-2047..=2047).map(crate::paq::squash).collect();
        let mut buf_stretch = mk(&device, stretch.len() * 4);
        as_bytes_mut::<i32>(&mut buf_stretch).copy_from_slice(&stretch);
        let mut buf_squash = mk(&device, squash.len() * 4);
        as_bytes_mut::<i32>(&mut buf_squash).copy_from_slice(&squash);

        let buffers = MetalVpaq {
            device: device.clone(),
            queue,
            encode,
            decode,
            reset,
            params: params.into(),
            table_size,
            reset_words,
            max_chunks,
            max_sections,
            out_bytes,
            buf_indices: mk(&device, max_sections * SEC_BYTES),
            buf_palettes: mk(&device, max_sections * 2),
            buf_below: mk(&device, max_sections),
            buf_chunk_sections: mk(&device, (max_chunks + 1) * 4),
            buf_tables: mk(&device, max_chunks * NTBL * table_size * 4),
            buf_iprob: mk(&device, max_chunks * IPROB_N * 4),
            buf_weights: mk(&device, max_chunks * WN * 4),
            buf_out: mk(&device, out_bytes),
            buf_out_offsets: mk(&device, max_chunks * 4),
            buf_out_caps: mk(&device, max_chunks * 4),
            buf_lens: mk(&device, max_chunks * 4),
            buf_errors: mk(&device, max_chunks * 4),
            buf_streams: mk(&device, out_bytes),
            buf_stream_offsets: mk(&device, max_chunks * 4),
            buf_stream_lens: mk(&device, max_chunks * 4),
            buf_decoded: mk(&device, max_sections * SEC_BYTES),
            buf_stretch,
            buf_squash,
        };
        Ok(buffers)
    }

    pub fn info(&self) -> MetalInfo {
        MetalInfo {
            name: self.device.name().to_string(),
            core_count: gpu_core_count(),
            max_threads_per_threadgroup: self
                .encode
                .max_total_threads_per_threadgroup() as usize,
            unified_memory: self.device.has_unified_memory(),
        }
    }

    pub fn params(&self) -> VpaqParams {
        VpaqParams {
            table_bits: self.params.table_bits as u8,
            ctx_mask: self.params.ctx_mask as u16,
            table_shift: self.params.table_shift as u8,
            weight_shift: self.params.weight_shift as u8,
            weight_init: self.params.weight_init,
            flags: self.params.flags as u16,
        }
    }

    fn check_arrays(
        &self,
        indices: &[u8],
        palettes: &[u16],
        below: &[u8],
        chunk_sections: &[u32],
    ) -> io::Result<usize> {
        if chunk_sections.len() < 2 {
            return Err(invalid("no chunks"));
        }
        if chunk_sections[0] != 0 {
            return Err(invalid("chunk offsets must start at zero"));
        }
        if chunk_sections
            .windows(2)
            .any(|w| w[0] > w[1])
        {
            return Err(invalid("chunk offsets must be monotonic"));
        }
        let n_sections = *chunk_sections.last().unwrap() as usize;
        if indices.len() != n_sections * SEC_BYTES {
            return Err(invalid("index array does not match the section count"));
        }
        if palettes.len() != n_sections || below.len() != n_sections {
            return Err(invalid("palette/below arrays do not match the section count"));
        }
        if n_sections > self.max_sections {
            return Err(invalid(format!(
                "call has {n_sections} sections, Metal backend was sized for {}",
                self.max_sections
            )));
        }
        Ok(n_sections)
    }

    fn dispatch_reset(&self, encoder: &metal::ComputeCommandEncoderRef, chunks: usize) {
        let words = (chunks * self.reset_words) as u64;
        let tg = 256u64.min(self.reset.max_total_threads_per_threadgroup() as u64);
        encoder.set_compute_pipeline_state(&self.reset);
        encoder.set_bytes(
            0,
            std::mem::size_of::<Params>() as u64,
            &self.params as *const _ as *const c_void,
        );
        encoder.set_buffer(1, Some(&self.buf_tables), 0);
        encoder.set_buffer(2, Some(&self.buf_iprob), 0);
        encoder.set_buffer(3, Some(&self.buf_weights), 0);
        encoder.dispatch_threads(
            MTLSize::new(words, 1, 1),
            MTLSize::new(tg, 1, 1),
        );
    }

    fn check_errors(&self, chunks: usize) -> io::Result<()> {
        let errors = as_bytes::<u32>(&self.buf_errors);
        let bad: Vec<usize> = (0..chunks).filter(|&i| errors[i] != 0).collect();
        if bad.is_empty() {
            Ok(())
        } else {
            Err(gpu_err(format!(
                "Metal voxel-PAQ reported errors for {} chunk(s): {:?}",
                bad.len(),
                &bad[..bad.len().min(8)]
            )))
        }
    }

    /// Encode every chunk, one GPU thread per chunk, model reset per chunk.
    /// Returns one range-coded stream per chunk in input order.
    pub fn encode_chunks(
        &mut self,
        indices: &[u8],
        palettes: &[u16],
        below: &[u8],
        chunk_sections: &[u32],
    ) -> io::Result<Vec<Vec<u8>>> {
        self.check_arrays(indices, palettes, below, chunk_sections)?;
        let n_chunks = chunk_sections.len() - 1;
        let mut streams = vec![Vec::new(); n_chunks];
        let mut start = 0usize;
        while start < n_chunks {
            let end = (start + self.max_chunks).min(n_chunks);
            let batch = end - start;
            let sec_a = chunk_sections[start] as usize;
            let sec_b = chunk_sections[end] as usize;

            as_bytes_mut::<u8>(&self.buf_indices)
                [..(sec_b - sec_a) * SEC_BYTES]
                .copy_from_slice(&indices[sec_a * SEC_BYTES..sec_b * SEC_BYTES]);
            as_bytes_mut::<u16>(&self.buf_palettes)[..sec_b - sec_a]
                .copy_from_slice(&palettes[sec_a..sec_b]);
            as_bytes_mut::<u8>(&self.buf_below)[..sec_b - sec_a]
                .copy_from_slice(&below[sec_a..sec_b]);

            let sections = as_bytes_mut::<u32>(&self.buf_chunk_sections);
            for i in 0..=batch {
                sections[i] = chunk_sections[start + i] - sec_a as u32;
            }
            let offsets = as_bytes_mut::<u32>(&self.buf_out_offsets);
            let caps = as_bytes_mut::<u32>(&self.buf_out_caps);
            let mut offset = 0u32;
            for i in 0..batch {
                let secs = (chunk_sections[start + i + 1] - chunk_sections[start + i]) as usize;
                let cap = secs * SEC_BYTES + 64;
                offsets[i] = offset;
                caps[i] = cap as u32;
                offset += cap as u32;
            }
            if offset as usize > self.out_bytes {
                return Err(invalid("Metal encode output buffer is too small"));
            }

            let command = self.queue.new_command_buffer();
            let reset = command.new_compute_command_encoder();
            self.dispatch_reset(reset, batch);
            reset.end_encoding();

            let enc = command.new_compute_command_encoder();
            enc.set_compute_pipeline_state(&self.encode);
            enc.set_bytes(
                0,
                std::mem::size_of::<Params>() as u64,
                &self.params as *const _ as *const c_void,
            );
            enc.set_buffer(1, Some(&self.buf_indices), 0);
            enc.set_buffer(2, Some(&self.buf_palettes), 0);
            enc.set_buffer(3, Some(&self.buf_below), 0);
            enc.set_buffer(4, Some(&self.buf_chunk_sections), 0);
            enc.set_buffer(5, Some(&self.buf_tables), 0);
            enc.set_buffer(6, Some(&self.buf_iprob), 0);
            enc.set_buffer(7, Some(&self.buf_weights), 0);
            enc.set_buffer(8, Some(&self.buf_stretch), 0);
            enc.set_buffer(9, Some(&self.buf_squash), 0);
            enc.set_buffer(10, Some(&self.buf_out), 0);
            enc.set_buffer(11, Some(&self.buf_out_offsets), 0);
            enc.set_buffer(12, Some(&self.buf_out_caps), 0);
            enc.set_buffer(13, Some(&self.buf_lens), 0);
            enc.set_buffer(14, Some(&self.buf_errors), 0);
            enc.dispatch_threads(
                MTLSize::new(batch as u64, 1, 1),
                MTLSize::new(1, 1, 1),
            );
            enc.end_encoding();
            command.commit();
            command.wait_until_completed();
            if command.status() == metal::MTLCommandBufferStatus::Error {
                return Err(gpu_err("Metal encode command buffer failed"));
            }
            self.check_errors(batch)?;

            let lens = as_bytes::<u32>(&self.buf_lens);
            let out = as_bytes::<u8>(&self.buf_out);
            for i in 0..batch {
                let a = offsets[i] as usize;
                let b = a + lens[i] as usize;
                if b > out.len() {
                    return Err(gpu_err("Metal encode returned a bad stream length"));
                }
                streams[start + i] = out[a..b].to_vec();
            }
            start = end;
        }
        Ok(streams)
    }

    /// Decode every per-chunk stream. Returns one 4096-byte section buffer per
    /// section, in chunk order.
    pub fn decode_chunks(
        &mut self,
        streams: &[&[u8]],
        palettes: &[u16],
        below: &[u8],
        chunk_sections: &[u32],
    ) -> io::Result<Vec<u8>> {
        let n_chunks = chunk_sections.len().checked_sub(1).ok_or_else(|| invalid("no chunks"))?;
        if streams.len() != n_chunks {
            return Err(invalid("stream count does not match chunk count"));
        }
        let n_sections = *chunk_sections.last().unwrap() as usize;
        if palettes.len() != n_sections || below.len() != n_sections {
            return Err(invalid("palette/below arrays do not match the section count"));
        }
        if n_sections > self.max_sections {
            return Err(invalid(format!(
                "call has {n_sections} sections, Metal backend was sized for {}",
                self.max_sections
            )));
        }
        let mut decoded = vec![0u8; n_sections * SEC_BYTES];
        let mut start = 0usize;
        while start < n_chunks {
            let end = (start + self.max_chunks).min(n_chunks);
            let batch = end - start;
            let sec_a = chunk_sections[start] as usize;
            let sec_b = chunk_sections[end] as usize;

            let mut packed = 0usize;
            {
                let buf = as_bytes_mut::<u8>(&self.buf_streams);
                let offs = as_bytes_mut::<u32>(&self.buf_stream_offsets);
                let lens = as_bytes_mut::<u32>(&self.buf_stream_lens);
                for i in 0..batch {
                    let s = streams[start + i];
                    if packed + s.len() > buf.len() {
                        return Err(invalid("Metal stream buffer is too small"));
                    }
                    buf[packed..packed + s.len()].copy_from_slice(s);
                    offs[i] = packed as u32;
                    lens[i] = s.len() as u32;
                    packed += s.len();
                }
            }
            as_bytes_mut::<u16>(&self.buf_palettes)[..sec_b - sec_a]
                .copy_from_slice(&palettes[sec_a..sec_b]);
            as_bytes_mut::<u8>(&self.buf_below)[..sec_b - sec_a]
                .copy_from_slice(&below[sec_a..sec_b]);
            let sections = as_bytes_mut::<u32>(&self.buf_chunk_sections);
            for i in 0..=batch {
                sections[i] = chunk_sections[start + i] - sec_a as u32;
            }

            let command = self.queue.new_command_buffer();
            let reset = command.new_compute_command_encoder();
            self.dispatch_reset(reset, batch);
            reset.end_encoding();

            let dec = command.new_compute_command_encoder();
            dec.set_compute_pipeline_state(&self.decode);
            dec.set_bytes(
                0,
                std::mem::size_of::<Params>() as u64,
                &self.params as *const _ as *const c_void,
            );
            dec.set_buffer(1, Some(&self.buf_streams), 0);
            dec.set_buffer(2, Some(&self.buf_stream_offsets), 0);
            dec.set_buffer(3, Some(&self.buf_stream_lens), 0);
            dec.set_buffer(4, Some(&self.buf_palettes), 0);
            dec.set_buffer(5, Some(&self.buf_below), 0);
            dec.set_buffer(6, Some(&self.buf_chunk_sections), 0);
            dec.set_buffer(7, Some(&self.buf_tables), 0);
            dec.set_buffer(8, Some(&self.buf_iprob), 0);
            dec.set_buffer(9, Some(&self.buf_weights), 0);
            dec.set_buffer(10, Some(&self.buf_stretch), 0);
            dec.set_buffer(11, Some(&self.buf_squash), 0);
            dec.set_buffer(12, Some(&self.buf_decoded), 0);
            dec.set_buffer(13, Some(&self.buf_errors), 0);
            dec.dispatch_threads(
                MTLSize::new(batch as u64, 1, 1),
                MTLSize::new(1, 1, 1),
            );
            dec.end_encoding();
            command.commit();
            command.wait_until_completed();
            if command.status() == metal::MTLCommandBufferStatus::Error {
                return Err(gpu_err("Metal decode command buffer failed"));
            }
            self.check_errors(batch)?;

            let out = as_bytes::<u8>(&self.buf_decoded);
            let n = (sec_b - sec_a) * SEC_BYTES;
            decoded[sec_a * SEC_BYTES..sec_b * SEC_BYTES].copy_from_slice(&out[..n]);
            start = end;
        }
        Ok(decoded)
    }
}

/// Encode one section with the CPU model, for tests and small callers.
pub fn decode_expected(stream: &[u8], palette_len: usize, below: Option<&[u8; 256]>) -> Vec<u8> {
    let mut model = vpaq::VoxelModel::new();
    let mut dec = crate::paq::RangeDecoder::new(stream);
    let mut out = [0u8; VOL];
    model.decode_section(palette_len, &[], below, &mut dec, &mut out);
    out.to_vec()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::paq::RangeEncoder;
    use crate::vpaq::{idx, top_layer, Layer, Section, SEC};

    fn sample(seed: u32) -> Section {
        let mut sec = [0u8; VOL];
        let mut s = seed | 1;
        for v in sec.iter_mut() {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            *v = (s % 5) as u8;
        }
        for z in 0..SEC {
            for y in 0..SEC {
                for x in 0..SEC {
                    if (x / 3 + y / 4 + z / 5) % 3 == 0 {
                        sec[idx(x, y, z)] = 0;
                    }
                }
            }
        }
        sec
    }

    fn cpu_encode(secs: &[Section], below: &[bool], palette_len: usize) -> Vec<u8> {
        let mut model = vpaq::VoxelModel::new();
        let mut enc = RangeEncoder::new();
        let mut prev: Option<Layer> = None;
        for (i, sec) in secs.iter().enumerate() {
            let layer = if below[i] { prev.as_ref() } else { None };
            model.encode_section(sec, palette_len, &[], layer, &mut enc);
            prev = Some(top_layer(sec));
        }
        enc.finish()
    }

    #[test]
    fn metal_encode_and_decode_match_cpu() {
        let secs: Vec<Section> = (0..3).map(|i| sample(0x1234 + i)).collect();
        let below = [false, true, true];
        let cpu = cpu_encode(&secs, &below, 5);

        let mut indices = Vec::new();
        for s in &secs {
            indices.extend_from_slice(s);
        }
        let palettes = vec![5u16; secs.len()];
        let below_flags = [0u8, 1, 1];
        let chunk_sections = [0u32, 3];
        let mut metal = MetalVpaq::new(VpaqParams::default(), 2, 8).unwrap();
        let streams = metal
            .encode_chunks(&indices, &palettes, &below_flags, &chunk_sections)
            .unwrap();
        assert_eq!(streams.len(), 1);
        assert_eq!(streams[0], cpu, "Metal encode must match the CPU stream");

        let refs: Vec<&[u8]> = streams.iter().map(|s| s.as_slice()).collect();
        let got = metal
            .decode_chunks(&refs, &palettes, &below_flags, &chunk_sections)
            .unwrap();
        assert_eq!(&got[..], &indices[..]);
    }
}
