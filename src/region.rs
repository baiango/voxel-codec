//! Anvil (`.mca`) region container: 8 KiB table header plus zlib chunks.

use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::Path;

use flate2::read::{GzDecoder, ZlibDecoder};
use flate2::write::{GzEncoder, ZlibEncoder};
use flate2::Compression;

pub const SECTOR: usize = 4096;
pub const CHUNKS_PER_REGION: usize = 1024;
pub const COMPRESSION_GZIP: u8 = 1;
pub const COMPRESSION_ZLIB: u8 = 2;
pub const COMPRESSION_NONE: u8 = 3;

/// Largest decompressed chunk NBT accepted from a region file. Vanilla chunks
/// are a few hundred KiB at most; this rejects decompression bombs while
/// staying far above any real chunk.
pub const MAX_CHUNK_NBT: usize = 64 << 20;

#[derive(Debug, Clone, Copy)]
pub struct Header {
    /// 1024 location words, exactly as stored.
    pub locations: [u32; CHUNKS_PER_REGION],
    /// 1024 timestamps, exactly as stored.
    pub timestamps: [u32; CHUNKS_PER_REGION],
}

impl Default for Header {
    fn default() -> Self {
        Header {
            locations: [0; CHUNKS_PER_REGION],
            timestamps: [0; CHUNKS_PER_REGION],
        }
    }
}

pub struct RawChunk {
    pub index: u16,
    pub compression: u8,
    pub nbt: Vec<u8>,
    /// Compressed payload length stored in the region file (includes the
    /// compression-type byte, matching the format's length field).
    pub on_disk: usize,
}

pub struct RawRegion {
    pub header: Header,
    pub chunks: Vec<RawChunk>,
    pub file_bytes: usize,
}

fn decompress(compression: u8, payload: &[u8]) -> std::io::Result<Vec<u8>> {
    let mut out = Vec::new();
    match compression {
        COMPRESSION_GZIP => {
            GzDecoder::new(payload)
                .take(MAX_CHUNK_NBT as u64)
                .read_to_end(&mut out)?;
        }
        COMPRESSION_ZLIB => {
            ZlibDecoder::new(payload)
                .take(MAX_CHUNK_NBT as u64)
                .read_to_end(&mut out)?;
        }
        COMPRESSION_NONE => out.extend_from_slice(payload),
        other => {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("unsupported compression type {other}"),
            ));
        }
    }
    if out.len() >= MAX_CHUNK_NBT {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("chunk decompressed to the {MAX_CHUNK_NBT}-byte limit; refusing"),
        ));
    }
    Ok(out)
}

/// Number of present chunks in a region file, read from the 8 KiB location
/// table only. This avoids decompressing every chunk when a search only needs
/// the global chunk count for sampling.
pub fn chunk_count(path: &Path) -> std::io::Result<usize> {
    let mut file = File::open(path)?;
    let mut header = [0u8; 2 * SECTOR];
    match file.read_exact(&mut header) {
        Ok(()) => {}
        Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => return Ok(0),
        Err(e) => return Err(e),
    }
    let mut n = 0usize;
    for i in 0..CHUNKS_PER_REGION {
        let entry = u32::from_be_bytes(header[4 * i..4 * i + 4].try_into().unwrap());
        let offset = (entry >> 8) as usize;
        let sectors = (entry & 0xff) as usize;
        if offset != 0 && sectors != 0 {
            n += 1;
        }
    }
    Ok(n)
}

pub fn read_region(path: &Path) -> std::io::Result<RawRegion> {
    let buf = fs::read(path)?;
    let file_bytes = buf.len();
    let mut header = Header::default();
    if buf.len() < 2 * SECTOR {
        return Ok(RawRegion {
            header,
            chunks: Vec::new(),
            file_bytes,
        });
    }
    for i in 0..CHUNKS_PER_REGION {
        header.locations[i] = u32::from_be_bytes(buf[4 * i..4 * i + 4].try_into().unwrap());
        header.timestamps[i] =
            u32::from_be_bytes(buf[SECTOR + 4 * i..SECTOR + 4 * i + 4].try_into().unwrap());
    }

    let mut chunks = Vec::new();
    for index in 0..CHUNKS_PER_REGION {
        let entry = header.locations[index];
        let offset = (entry >> 8) as usize;
        let sectors = (entry & 0xff) as usize;
        if offset == 0 || sectors == 0 {
            continue;
        }
        let start = offset * SECTOR;
        let end = start + sectors * SECTOR;
        if start + 5 > buf.len() || end > buf.len() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("chunk {index} in {} is truncated", path.display()),
            ));
        }
        let stored_len = u32::from_be_bytes(buf[start..start + 4].try_into().unwrap()) as usize;
        if stored_len < 1 || start + 4 + stored_len > buf.len() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("chunk {index} in {} has a bad length", path.display()),
            ));
        }
        let compression = buf[start + 4];
        let payload = &buf[start + 5..start + 4 + stored_len];
        let nbt = decompress(compression, payload).map_err(|e| {
            std::io::Error::new(
                e.kind(),
                format!("chunk {index} in {}: {e}", path.display()),
            )
        })?;
        chunks.push(RawChunk {
            index: index as u16,
            compression,
            nbt,
            on_disk: stored_len,
        });
    }
    Ok(RawRegion {
        header,
        chunks,
        file_bytes,
    })
}

fn compress(compression: u8, nbt: &[u8]) -> std::io::Result<Vec<u8>> {
    match compression {
        COMPRESSION_GZIP => {
            let mut enc = GzEncoder::new(Vec::new(), Compression::new(6));
            enc.write_all(nbt)?;
            enc.finish()
        }
        COMPRESSION_NONE => Ok(nbt.to_vec()),
        // Chunk payloads in a 1.21 world are zlib; use it for anything else.
        _ => {
            let mut enc = ZlibEncoder::new(Vec::new(), Compression::new(6));
            enc.write_all(nbt)?;
            enc.finish()
        }
    }
}

/// One chunk to write. `compression` selects the stream type used on disk.
pub struct OutChunk<'a> {
    pub index: u16,
    pub compression: u8,
    pub nbt: &'a [u8],
}

/// Rebuild a region file. The location table is regenerated (chunks are
/// re-compressed, so old sector offsets are meaningless); timestamps and the
/// present-chunk set are preserved by the caller via `header`.
pub fn write_region(
    path: &Path,
    header: &Header,
    chunks: &[OutChunk<'_>],
) -> std::io::Result<usize> {
    let mut locations = [0u32; CHUNKS_PER_REGION];
    let mut body = Vec::new();
    let mut next_sector = 2usize; // first two sectors are the header

    for chunk in chunks.iter() {
        if chunk.index as usize >= CHUNKS_PER_REGION {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!(
                    "chunk index {} is outside the {}-slot Anvil table",
                    chunk.index, CHUNKS_PER_REGION
                ),
            ));
        }
        let compressed = compress(chunk.compression, chunk.nbt)?;
        let stored_len = compressed.len() + 1; // + compression byte
        let total = 4 + stored_len;
        let sectors = total.div_ceil(SECTOR);
        let offset = next_sector;
        next_sector += sectors;

        body.extend_from_slice(&(stored_len as u32).to_be_bytes());
        body.push(chunk.compression);
        body.extend_from_slice(&compressed);
        let padded = sectors * SECTOR;
        body.resize(body.len() + padded - total, 0);

        locations[chunk.index as usize] = ((offset as u32) << 8) | sectors as u32;
    }

    let mut out = Vec::with_capacity(next_sector * SECTOR);
    for &loc in &locations {
        out.extend_from_slice(&loc.to_be_bytes());
    }
    for &ts in &header.timestamps {
        out.extend_from_slice(&ts.to_be_bytes());
    }
    out.extend_from_slice(&body);
    fs::write(path, &out)?;
    Ok(out.len())
}

/// `r.X.Z.mca` -> `(X, Z)`.
pub fn region_coords(path: &Path) -> Option<(i32, i32)> {
    let stem = path.file_stem()?.to_str()?;
    let mut it = stem.split('.');
    if it.next()? != "r" {
        return None;
    }
    Some((it.next()?.parse().ok()?, it.next()?.parse().ok()?))
}

pub fn region_filename(x: i32, z: i32) -> String {
    format!("r.{x}.{z}.mca")
}
