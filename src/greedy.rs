//! Constants shared by the voxel-PAQ section coder.
//!
//! Minecraft sections are 16x16x16 palette indices stored in
//! `x + 16 * (z + 16 * y)` order.

pub const SEC: usize = 16;
pub const VOL: usize = SEC * SEC * SEC;

/// Index of a voxel in a section buffer.
#[inline]
pub(crate) fn idx(x: usize, y: usize, z: usize) -> usize {
    x + SEC * (z + SEC * y)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn index_covers_every_voxel_once() {
        let mut seen = [false; VOL];
        for y in 0..SEC {
            for z in 0..SEC {
                for x in 0..SEC {
                    let i = idx(x, y, z);
                    assert!(!seen[i]);
                    seen[i] = true;
                }
            }
        }
        assert!(seen.iter().all(|&v| v));
    }
}
