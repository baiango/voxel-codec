//! Greedy 3-D box decomposition of a 16x16x16 section.
//!
//! A Minecraft section is 4096 palette indices. Even after palette packing
//! that is 4-8 bits per voxel. Most of those voxels belong to a handful of
//! large solid volumes, so the section is instead described as boxes of one
//! block id: grow up in y, then in z, then in x, consuming each voxel once.
//!
//! Air (global block id 0) is never stored. Decoding starts from an all-air
//! section and writes the boxes back, so empty space costs nothing at all.
//!
//! Multi-order greedy and a post-merge pass were measured on the real world:
//! they cut the box count by 2.2% but made the PAQ field stream 13% larger
//! (23.95 MB -> 27.12 MB), because the alternative boxes had less
//! delta-friendly origins/extents. The single Y->Z->X order below is kept.

pub const SEC: usize = 16;
pub const VOL: usize = SEC * SEC * SEC;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct Box3 {
    pub x0: u16,
    pub x1: u16,
    pub y0: u16,
    pub y1: u16,
    pub z0: u16,
    pub z1: u16,
    pub block: u16,
}

#[inline]
pub(crate) fn idx(x: usize, y: usize, z: usize) -> usize {
    x + SEC * (z + SEC * y)
}

/// Decompose `blocks` (indexed `x + 16*(z + 16*y)`) into boxes, skipping air.
pub fn encode(blocks: &[u16; VOL]) -> Vec<Box3> {
    let mut taken = [false; VOL];
    let mut out = Vec::new();

    for z in 0..SEC {
        for x in 0..SEC {
            for y in 0..SEC {
                let i = idx(x, y, z);
                if taken[i] || blocks[i] == 0 {
                    continue;
                }
                let b = blocks[i];

                let mut y1 = y;
                while y1 + 1 < SEC {
                    let j = idx(x, y1 + 1, z);
                    if taken[j] || blocks[j] != b {
                        break;
                    }
                    y1 += 1;
                }

                let mut z1 = z;
                'zg: while z1 + 1 < SEC {
                    for yy in y..=y1 {
                        let j = idx(x, yy, z1 + 1);
                        if taken[j] || blocks[j] != b {
                            break 'zg;
                        }
                    }
                    z1 += 1;
                }

                let mut x1 = x;
                'xg: while x1 + 1 < SEC {
                    for zz in z..=z1 {
                        for yy in y..=y1 {
                            let j = idx(x1 + 1, yy, zz);
                            if taken[j] || blocks[j] != b {
                                break 'xg;
                            }
                        }
                    }
                    x1 += 1;
                }

                for zz in z..=z1 {
                    for yy in y..=y1 {
                        for xx in x..=x1 {
                            taken[idx(xx, yy, zz)] = true;
                        }
                    }
                }
                out.push(Box3 {
                    x0: x as u16,
                    x1: x1 as u16,
                    y0: y as u16,
                    y1: y1 as u16,
                    z0: z as u16,
                    z1: z1 as u16,
                    block: b,
                });
            }
        }
    }
    out
}

/// Fill an all-air section from a box list.
pub fn decode(boxes: &[Box3], out: &mut [u16; VOL]) {
    out.fill(0);
    for b in boxes {
        for z in b.z0..=b.z1 {
            for y in b.y0..=b.y1 {
                let base = idx(b.x0 as usize, y as usize, z as usize);
                let n = (b.x1 - b.x0) as usize;
                for x in 0..=n {
                    out[base + x] = b.block;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn check(blocks: &[u16; VOL]) {
        let boxes = encode(blocks);
        let mut back = [0u16; VOL];
        decode(&boxes, &mut back);
        assert_eq!(&back, blocks, "greedy boxes lost data");
    }

    #[test]
    fn random_sections_round_trip() {
        let mut seed = 0x1234_5678u32;
        let mut rng = move || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed
        };
        for _ in 0..8 {
            let mut blocks = [0u16; VOL];
            for b in blocks.iter_mut() {
                *b = (rng() % 7) as u16;
            }
            check(&blocks);
        }
    }

    #[test]
    fn uniform_and_empty_sections() {
        check(&[0u16; VOL]);
        check(&[7u16; VOL]);
        let mut one = [0u16; VOL];
        one[idx(0, 0, 0)] = 9;
        check(&one);
    }
}
