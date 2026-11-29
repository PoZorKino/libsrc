use anyhow::{bail, Result};
use std::cell::RefCell;
use std::collections::HashMap;
use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

pub struct Gma {
    pub path: PathBuf,
    pub title: String,
    entries: HashMap<String, (u64, u64)>,
    file: RefCell<Option<File>>,
}

fn read_cstr(r: &mut impl Read) -> Result<String> {
    let mut out = Vec::new();
    let mut b = [0u8; 1];
    loop {
        r.read_exact(&mut b)?;
        if b[0] == 0 {
            break;
        }
        out.push(b[0]);
        if out.len() > 4096 {
            bail!("string too long");
        }
    }
    Ok(String::from_utf8_lossy(&out).into_owned())
}

fn rd<const N: usize>(r: &mut impl Read) -> Result<[u8; N]> {
    let mut b = [0u8; N];
    r.read_exact(&mut b)?;
    Ok(b)
}

impl Gma {
    pub fn open(path: &Path) -> Result<Gma> {
        let mut r = BufReader::new(File::open(path)?);
        if &rd::<4>(&mut r)? != b"GMAD" {
            bail!("not a gma");
        }
        let version = rd::<1>(&mut r)?[0];
        rd::<16>(&mut r)?;
        if version > 1 {
            loop {
                if read_cstr(&mut r)?.is_empty() {
                    break;
                }
            }
        }
        let title = read_cstr(&mut r)?;
        read_cstr(&mut r)?;
        read_cstr(&mut r)?;
        rd::<4>(&mut r)?;
        let mut list = Vec::new();
        loop {
            let idx = u32::from_le_bytes(rd::<4>(&mut r)?);
            if idx == 0 {
                break;
            }
            let name = read_cstr(&mut r)?.to_lowercase().replace('\\', "/");
            let size = i64::from_le_bytes(rd::<8>(&mut r)?) as u64;
            rd::<4>(&mut r)?;
            list.push((name, size));
        }
        let mut off = r.stream_position()?;
        let mut entries = HashMap::new();
        for (name, size) in list {
            entries.insert(name, (off, size));
            off += size;
        }
        Ok(Gma { path: path.to_path_buf(), title, entries, file: RefCell::new(None) })
    }

    pub fn contains(&self, name: &str) -> bool {
        self.entries.contains_key(name)
    }

    pub fn names(&self) -> impl Iterator<Item = &String> {
        self.entries.keys()
    }

    pub fn read(&self, name: &str) -> Option<Vec<u8>> {
        let &(off, size) = self.entries.get(name)?;
        let mut f = self.file.borrow_mut();
        if f.is_none() {
            *f = Some(File::open(&self.path).ok()?);
        }
        let f = f.as_mut()?;
        f.seek(SeekFrom::Start(off)).ok()?;
        let mut buf = vec![0u8; size as usize];
        f.read_exact(&mut buf).ok()?;
        Some(buf)
    }
}

pub fn cache_dir() -> PathBuf {
    let base = std::env::var("LOCALAPPDATA").map(PathBuf::from).unwrap_or_else(|_| std::env::temp_dir());
    base.join("srcrender").join("gma_cache")
}

pub fn unpack_bin(bin: &Path) -> Result<PathBuf> {
    let dir = cache_dir();
    std::fs::create_dir_all(&dir)?;
    let id = bin.parent().and_then(|p| p.file_name()).map(|s| s.to_string_lossy().to_string()).unwrap_or_default();
    let stem = bin.file_stem().map(|s| s.to_string_lossy().to_string()).unwrap_or_default();
    let out = dir.join(format!("{}_{}.gma", id, stem));
    if out.exists() {
        return Ok(out);
    }
    let bad = out.with_extension("bad");
    if bad.exists() {
        bail!("{:?} is not a compressed gma", bin);
    }
    let mut r = BufReader::new(File::open(bin)?);
    let mut data = Vec::new();
    lzma_rs::lzma_decompress(&mut r, &mut data).map_err(|e| anyhow::anyhow!("lzma {:?}: {:?}", bin, e))?;
    if data.len() < 4 || &data[0..4] != b"GMAD" {
        std::fs::write(&bad, b"")?;
        bail!("{:?} is not a compressed gma", bin);
    }
    let tmp = out.with_extension("part");
    std::fs::write(&tmp, &data)?;
    std::fs::rename(&tmp, &out)?;
    Ok(out)
}
