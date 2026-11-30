//! Small scoped worker pool for the CPU codec paths.
//!
//! Work items are claimed from one atomic index, so a slow chunk does not
//! stall a worker that is already free. Results are written into a
//! preallocated slot for every item, so the caller always receives them in
//! index order regardless of which thread finished first. Nothing here uses a
//! global ordering except that result slot, which keeps archives byte-exact.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

/// Number of OS threads to use unless the user asks for something else.
pub fn available() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
}

/// Map `0..n` through `f` on up to `threads` workers and return the results in
/// index order. `threads == 0` (and `1`) runs on the calling thread.
pub fn map_indexed<T, F>(n: usize, threads: usize, f: F) -> Vec<T>
where
    T: Send,
    F: Fn(usize) -> T + Sync,
{
    if n == 0 {
        return Vec::new();
    }
    let workers = threads.min(n);
    if workers <= 1 {
        return (0..n).map(f).collect();
    }

    let next = AtomicUsize::new(0);
    let slots: Mutex<Vec<Option<T>>> = Mutex::new((0..n).map(|_| None).collect());
    std::thread::scope(|scope| {
        for _ in 0..workers {
            scope.spawn(|| loop {
                let i = next.fetch_add(1, Ordering::Relaxed);
                if i >= n {
                    break;
                }
                let value = f(i);
                slots.lock().unwrap()[i] = Some(value);
            });
        }
    });

    slots
        .into_inner()
        .unwrap()
        .into_iter()
        .map(|v| v.expect("worker did not fill every result slot"))
        .collect()
}

/// `map_indexed` for fallible work. Errors are returned in index order, so a
/// pack/unpack run with several workers reports the same first failure as a
/// serial run.
pub fn try_map_indexed<T, E, F>(n: usize, threads: usize, f: F) -> Result<Vec<T>, E>
where
    T: Send,
    E: Send,
    F: Fn(usize) -> Result<T, E> + Sync,
{
    map_indexed(n, threads, f).into_iter().collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keeps_index_order() {
        let out = map_indexed(1000, 8, |i| (i, i * i));
        for (i, (a, b)) in out.into_iter().enumerate() {
            assert_eq!(a, i);
            assert_eq!(b, i * i);
        }
    }

    #[test]
    fn serial_and_parallel_agree() {
        let serial: Vec<usize> = map_indexed(257, 0, |i| i % 17).to_vec();
        let parallel: Vec<usize> = map_indexed(257, 16, |i| i % 17).to_vec();
        assert_eq!(serial, parallel);
    }
}
