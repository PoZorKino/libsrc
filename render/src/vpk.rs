use anyhow::{bail, Result};
use std::cell::RefCell;
use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

struct Entry {
    archive: u16,
    offset: u32,
    len: u32,
    preload: Vec<u8>,
}

pub struct Vpk {
    dir: PathBuf,
    base: String,
    data_start: u64,
    entries: HashMap<String, Entry>,
    handles: RefCell<HashMap<u16, File>>,
}

fn cstr(b: &[u8], p: &mut usize) -> String {
    let s = *p;
    while *p < b.len() && b[*p] != 0 {
        *p += 1;
    }
    let out = String::from_utf8_lossy(&b[s..*p]).into_owned();
    *p += 1;
    out
}

impl Vpk {
    pub fn open(path: &Path) -> Result<Vpk> {
        let data = std::fs::read(path)?;
        if data.len() < 12 || u32::from_le_bytes(data[0..4].try_into()?) != 0x55aa1234 {
            bail!("bad vpk {:?}", path);
        }
        let version = u32::from_le_bytes(data[4..8].try_into()?);
        let tree_size = u32::from_le_bytes(data[8..12].try_into()?) as usize;
        let header = if version == 2 { 28 } else { 12 };
        let tree = &data[header..header + tree_size];
        let mut entries = HashMap::new();
        let mut p = 0;
        loop {
            let ext = cstr(tree, &mut p);
            if ext.is_empty() {
                break;
            }
            loop {
                let dir = cstr(tree, &mut p);
                if dir.is_empty() {
                    break;
                }
                loop {
                    let name = cstr(tree, &mut p);
                    if name.is_empty() {
                        break;
                    }
                    let preload_len = u16::from_le_bytes(tree[p + 4..p + 6].try_into()?) as usize;
                    let archive = u16::from_le_bytes(tree[p + 6..p + 8].try_into()?);
                    let offset = u32::from_le_bytes(tree[p + 8..p + 12].try_into()?);
                    let len = u32::from_le_bytes(tree[p + 12..p + 16].try_into()?);
                    p += 18;
                    let preload = tree[p..p + preload_len].to_vec();
                    p += preload_len;
                    let full = if dir == " " {
                        format!("{}.{}", name, ext)
                    } else {
                        format!("{}/{}.{}", dir, name, ext)
                    };
                    entries.insert(full.to_lowercase(), Entry { archive, offset, len, preload });
                }
            }
        }
        let fname = path.file_name().unwrap().to_string_lossy().to_string();
        let base = fname.trim_end_matches("_dir.vpk").to_string();
        Ok(Vpk {
            dir: path.parent().unwrap().to_path_buf(),
            base,
            data_start: (header + tree_size) as u64,
            entries,
            handles: RefCell::new(HashMap::new()),
        })
    }

    pub fn contains(&self, name: &str) -> bool {
        self.entries.contains_key(name)
    }

    pub fn read(&self, name: &str) -> Option<Vec<u8>> {
        let e = self.entries.get(name)?;
        let mut out = e.preload.clone();
        if e.len > 0 {
            let mut handles = self.handles.borrow_mut();
            let (file_name, off) = if e.archive == 0x7fff {
                (format!("{}_dir.vpk", self.base), self.data_start + e.offset as u64)
            } else {
                (format!("{}_{:03}.vpk", self.base, e.archive), e.offset as u64)
            };
            if !handles.contains_key(&e.archive) {
                let f = File::open(self.dir.join(&file_name)).ok()?;
                handles.insert(e.archive, f);
            }
            let f = handles.get_mut(&e.archive)?;
            f.seek(SeekFrom::Start(off)).ok()?;
            let mut buf = vec![0u8; e.len as usize];
            f.read_exact(&mut buf).ok()?;
            out.extend_from_slice(&buf);
        }
        Some(out)
    }
}
