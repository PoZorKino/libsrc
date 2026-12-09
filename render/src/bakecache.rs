use anyhow::{bail, Result};
use half::f16;
use std::path::PathBuf;

const MAGIC: &[u8; 8] = b"SRBAKE01";

pub struct Luxel {
    pub live: [f32; 3],
    pub bounce: [f32; 3],
    pub rest: [f32; 3],
    pub mask: [f32; 4],
    pub state: [u32; 2],
}

pub fn dir() -> PathBuf {
    if let Ok(d) = std::env::var("SRCRENDER_CACHE") {
        return PathBuf::from(d);
    }
    let d = PathBuf::from("D:/srcrender_cache");
    if PathBuf::from("D:/").exists() {
        return d;
    }
    let base = std::env::var("LOCALAPPDATA").map(PathBuf::from).unwrap_or_else(|_| std::env::temp_dir());
    base.join("srcrender").join("bake_cache")
}

pub struct Hasher(u64);

impl Hasher {
    pub fn new() -> Self {
        Hasher(0xcbf2_9ce4_8422_2325)
    }

    pub fn bytes(&mut self, b: &[u8]) {
        for chunk in b.chunks(8) {
            let mut v = [0u8; 8];
            v[..chunk.len()].copy_from_slice(chunk);
            self.0 ^= u64::from_le_bytes(v);
            self.0 = self.0.wrapping_mul(0x0000_0100_0000_01b3).rotate_left(29);
        }
    }

    pub fn finish(&self) -> u64 {
        self.0
    }
}

pub fn path(map: &str, key: u64) -> PathBuf {
    dir().join(format!("{}_{:016x}.srbake", map, key))
}

fn put_f16(out: &mut Vec<u8>, v: &[f32]) {
    for &x in v {
        out.extend_from_slice(&f16::from_f32(x).to_le_bytes());
    }
}

pub fn save(map: &str, key: u64, lux: &[Luxel]) -> Result<(PathBuf, u64)> {
    let mut raw = Vec::with_capacity(lux.len() * 30);
    for l in lux {
        put_f16(&mut raw, &l.live);
        put_f16(&mut raw, &l.bounce);
        put_f16(&mut raw, &l.rest);
        for &m in &l.mask {
            raw.push((m.clamp(0.0, 1.0) * 255.0 + 0.5) as u8);
        }
        raw.extend_from_slice(&l.state[0].to_le_bytes());
        raw.extend_from_slice(&l.state[1].to_le_bytes());
    }
    let packed = lz4_flex::compress_prepend_size(&raw);
    let d = dir();
    std::fs::create_dir_all(&d)?;
    let p = path(map, key);
    let tmp = p.with_extension("tmp");
    let mut file = Vec::with_capacity(packed.len() + 24);
    file.extend_from_slice(MAGIC);
    file.extend_from_slice(&key.to_le_bytes());
    file.extend_from_slice(&(lux.len() as u64).to_le_bytes());
    file.extend_from_slice(&packed);
    std::fs::write(&tmp, &file)?;
    std::fs::rename(&tmp, &p)?;
    Ok((p, file.len() as u64))
}

pub fn load(map: &str, key: u64, count: usize) -> Result<Vec<Luxel>> {
    let p = path(map, key);
    let file = std::fs::read(&p)?;
    if file.len() < 24 || &file[..8] != MAGIC {
        bail!("bad bake cache header");
    }
    let k = u64::from_le_bytes(file[8..16].try_into()?);
    let n = u64::from_le_bytes(file[16..24].try_into()?) as usize;
    if k != key || n != count {
        bail!("bake cache is for another map state");
    }
    let raw = lz4_flex::decompress_size_prepended(&file[24..])?;
    if raw.len() != n * 30 {
        bail!("bake cache size mismatch");
    }
    let h = |b: &[u8], o: usize| f16::from_le_bytes([b[o], b[o + 1]]).to_f32();
    let mut out = Vec::with_capacity(n);
    for c in raw.chunks_exact(30) {
        out.push(Luxel {
            live: [h(c, 0), h(c, 2), h(c, 4)],
            bounce: [h(c, 6), h(c, 8), h(c, 10)],
            rest: [h(c, 12), h(c, 14), h(c, 16)],
            mask: [c[18] as f32 / 255.0, c[19] as f32 / 255.0, c[20] as f32 / 255.0, c[21] as f32 / 255.0],
            state: [u32::from_le_bytes(c[22..26].try_into()?), u32::from_le_bytes(c[26..30].try_into()?)],
        });
    }
    Ok(out)
}
