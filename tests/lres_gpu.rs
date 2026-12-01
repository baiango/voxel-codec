#![cfg(feature = "cuda")]

//! GPU parity test for the dedicated light-residual model. It runs only when
//! `VOXC_PAQ_LIB` points at a CUDA build with the `lres_*` exports.

use voxel_codec::gpu::{LightArrayCtx, LresDecoderInputs, LresEncoderInputs};
use voxel_codec::lres::{ArrayCtx, LightDecoder, LightEncoder, VOXELS};

fn seed(mut x: usize) -> usize {
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    x
}

#[test]
fn gpu_matches_cpu_encode_and_decode() {
    let Ok(lib) = std::env::var("VOXC_PAQ_LIB") else {
        return;
    };
    let lib = std::path::Path::new(&lib);
    let min_y = -4;
    let ny = 8;
    let mut values = vec![0u8; ny * VOXELS];
    let mut emission = vec![0u8; ny * VOXELS];
    let mut top = vec![-65i32; 256];
    for g in 0..values.len() {
        let y = g / 256;
        values[g] = ((g * 7 + y * 3) % 16) as u8;
        emission[g] = ((g / 17) % 16) as u8;
    }
    for col in 0..256 {
        top[col] = 2 * 16 + (col % 7) as i32;
    }

    let mut all_diffs = Vec::new();
    let mut all_ctx = Vec::new();
    for ty in 0..2u8 {
        for a in 0..ny {
            let mut diff = vec![0i8; VOXELS];
            match a % 4 {
                0 => {}
                1 => {
                    let mut i = (a * 37) % 401;
                    while i < VOXELS {
                        diff[i] = ((seed(i + a) % 31) as i8) - 15;
                        i += 61 + a;
                    }
                }
                2 => {
                    for d in &mut diff[100..3000] {
                        *d = ((a % 7) as i8) - 3;
                    }
                }
                _ => {
                    let mut i = 0;
                    let mut d = -4i8;
                    while i < VOXELS {
                        let len = 1 + (seed(i + a) % 80);
                        for x in &mut diff[i..(i + len).min(VOXELS)] {
                            *x = d;
                        }
                        i += len + (seed(i + 99) % 50);
                        d = if d == 7 { -5 } else { d + 1 };
                    }
                }
            }
            all_diffs.push(diff);
            all_ctx.push(LightArrayCtx {
                ty,
                values: &values,
                emission: &emission,
                top: &top,
                min_y,
                section_y: min_y + a as i32,
                off: a * VOXELS,
            });
        }
    }

    let mut cpu_streams = [Vec::new(), Vec::new()];
    for ty in 0..2usize {
        let mut enc = LightEncoder::new(ty as u8);
        for (i, ctx) in all_ctx.iter().enumerate() {
            if ctx.ty as usize != ty {
                continue;
            }
            let lres_ctx = ArrayCtx {
                ty: ctx.ty,
                values: ctx.values,
                emission: ctx.emission,
                top: ctx.top,
                min_y: ctx.min_y,
                section_y: ctx.section_y,
                off: ctx.off,
            };
            enc.encode_array(&lres_ctx, &all_diffs[i]).unwrap();
        }
        cpu_streams[ty] = enc.finish();
    }

    let mut enc = LresEncoderInputs::new();
    for (ctx, diff) in all_ctx.iter().zip(&all_diffs) {
        enc.push(ctx, diff).unwrap();
    }
    let (block, sky) = enc.encode(lib, 0).unwrap();
    assert_eq!(block, cpu_streams[0], "block light stream");
    assert_eq!(sky, cpu_streams[1], "sky light stream");

    let mut dec = LresDecoderInputs::new();
    for ctx in &all_ctx {
        dec.push(ctx).unwrap();
    }
    let diffs = dec.decode(lib, &block, &sky, 0).unwrap();
    assert_eq!(diffs.len(), all_diffs.len() * VOXELS);
    for (i, want) in all_diffs.iter().enumerate() {
        assert_eq!(
            &diffs[i * VOXELS..(i + 1) * VOXELS],
            want.as_slice(),
            "array {i}"
        );
    }

    // The CPU decoder must read the GPU streams as well.
    let mut decoders = [LightDecoder::new(0), LightDecoder::new(1)];
    let mut readers = [
        voxel_codec::paq::RangeDecoder::new(&block),
        voxel_codec::paq::RangeDecoder::new(&sky),
    ];
    let mut payloads = vec![Vec::new(); all_ctx.len()];
    for ty in 0..2usize {
        for (i, ctx) in all_ctx.iter().enumerate() {
            if ctx.ty as usize != ty {
                continue;
            }
            let lres_ctx = ArrayCtx {
                ty: ctx.ty,
                values: ctx.values,
                emission: ctx.emission,
                top: ctx.top,
                min_y: ctx.min_y,
                section_y: ctx.section_y,
                off: ctx.off,
            };
            payloads[i] = decoders[ty]
                .decode_array(&lres_ctx, &mut readers[ty])
                .unwrap();
        }
    }
    for (i, want) in all_diffs.iter().enumerate() {
        assert_eq!(&parse_sparse(&payloads[i]), want, "cpu decode array {i}");
    }
}

fn parse_sparse(payload: &[u8]) -> Vec<i8> {
    assert_eq!(payload[0], 1);
    let mut p = 1usize;
    let mut read = || {
        let mut v = 0u32;
        let mut s = 0;
        loop {
            let b = payload[p];
            p += 1;
            v |= ((b & 0x7f) as u32) << s;
            if b & 0x80 == 0 {
                break;
            }
            s += 7;
        }
        v
    };
    let n = read() as usize;
    let mut out = vec![0i8; VOXELS];
    for _ in 0..n {
        let i = read() as usize;
        let v = read();
        out[i] = ((v >> 1) as i32 ^ -((v & 1) as i32)) as i8;
    }
    out
}
