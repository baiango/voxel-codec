//! Optional Metal implementation of the CNN's per-section 13-tap convolution.
//!
//! The kernel is exact: int8 x int8 -> int32, with the same accumulation order
//! as the scalar Rust path.  A context is created once per worker thread and
//! reused for every section that thread encodes.
//!
//! `VOXC_METAL=0` forces the scalar path.  `VOXC_METAL=1` makes a missing or
//! failed Metal device a hard error instead of a fallback.

use std::sync::Once;

#[cfg(target_os = "macos")]
mod ffi {
    use std::cell::RefCell;

    #[repr(C)]
    pub struct CnnMetal {
        _private: [u8; 0],
    }

    extern "C" {
        pub fn cnn_metal_create() -> *mut CnnMetal;
        pub fn cnn_metal_destroy(ctx: *mut CnnMetal);
        pub fn cnn_metal_conv(
            ctx: *mut CnnMetal,
            a: *const i8,
            w: *const i8,
            out: *mut i32,
            m: i32,
        ) -> i32;
    }

    struct Context(*mut CnnMetal);

    impl Drop for Context {
        fn drop(&mut self) {
            unsafe { cnn_metal_destroy(self.0) };
        }
    }

    thread_local! {
        static CONTEXT: RefCell<Option<Context>> = const { RefCell::new(None) };
    }

    pub fn conv(a: &[i8], w: &[i8], out: &mut [i32], m: usize) -> Result<(), String> {
        CONTEXT.with(|cell| {
            let mut slot = cell.borrow_mut();
            if slot.is_none() {
                let ptr = unsafe { cnn_metal_create() };
                if ptr.is_null() {
                    return Err("Metal device or pipeline unavailable".into());
                }
                *slot = Some(Context(ptr));
            }
            let ctx = slot.as_ref().unwrap().0;
            let rc = unsafe {
                cnn_metal_conv(ctx, a.as_ptr(), w.as_ptr(), out.as_mut_ptr(), m as i32)
            };
            if rc == 0 {
                Ok(())
            } else {
                Err(format!("Metal convolution failed (code {rc})"))
            }
        })
    }
}

#[cfg(not(target_os = "macos"))]
mod ffi {
    pub fn conv(_a: &[i8], _w: &[i8], _out: &mut [i32], _m: usize) -> Result<(), String> {
        Err("Metal is only available on macOS".into())
    }
}

/// Whether the Metal path should be attempted.  Defaults to on for macOS and
/// off elsewhere; `VOXC_METAL=0` disables it explicitly.
pub fn enabled() -> bool {
    match std::env::var("VOXC_METAL").ok().as_deref() {
        Some("0") => false,
        Some("1") => true,
        _ => cfg!(target_os = "macos"),
    }
}

/// Whether a failed Metal attempt must abort rather than fall back.
pub fn required() -> bool {
    matches!(std::env::var("VOXC_METAL"), Ok(v) if v == "1")
}

/// Print the fallback reason once per process.
pub fn warn_fallback(reason: &str) {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| eprintln!("cnn: {reason}; using scalar convolution"));
}

/// Run the int8 convolution for one 4096-voxel section.
pub fn conv(a: &[i8], w: &[i8], out: &mut [i32], m: usize) -> Result<(), String> {
    let k = 416usize;
    let n = 32usize;
    if m % 128 != 0 {
        return Err(format!("section size {m} is not a multiple of 128"));
    }
    if a.len() != m * k || w.len() != k * n || out.len() != m * n {
        return Err("Metal convolution buffer size mismatch".into());
    }
    ffi::conv(a, w, out, m)
}

/// Create the thread-local context and run a zero GEMM. Used by tests and by
/// startup diagnostics to distinguish "Metal works" from "fell back".
pub fn probe() -> Result<(), String> {
    if !enabled() {
        return Err("Metal disabled or not on macOS".into());
    }
    let m = 4096usize;
    let k = 416usize;
    let n = 32usize;
    let a = vec![0i8; m * k];
    let w = vec![0i8; k * n];
    let mut out = vec![0i32; m * n];
    conv(&a, &w, &mut out, m)?;
    if out.iter().any(|&v| v != 0) {
        return Err("Metal zero GEMM produced a non-zero result".into());
    }
    Ok(())
}

