use std::collections::HashMap;

pub struct Zip {
    data: Vec<u8>,
    entries: HashMap<String, (usize, usize)>,
}

fn u16_at(b: &[u8], o: usize) -> usize {
    u16::from_le_bytes([b[o], b[o + 1]]) as usize
}
fn u32_at(b: &[u8], o: usize) -> usize {
    u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]]) as usize
}

impl Zip {
    pub fn parse(data: Vec<u8>) -> Zip {
        let mut entries = HashMap::new();
        let mut eocd = None;
        if data.len() >= 22 {
            let mut i = data.len() - 22;
            loop {
                if u32_at(&data, i) == 0x06054b50 {
                    eocd = Some(i);
                    break;
                }
                if i == 0 || data.len() - i > 70000 {
                    break;
                }
                i -= 1;
            }
        }
        if let Some(e) = eocd {
            let count = u16_at(&data, e + 10);
            let mut p = u32_at(&data, e + 16);
            for _ in 0..count {
                if p + 46 > data.len() || u32_at(&data, p) != 0x02014b50 {
                    break;
                }
                let method = u16_at(&data, p + 10);
                let csize = u32_at(&data, p + 20);
                let nlen = u16_at(&data, p + 28);
                let xlen = u16_at(&data, p + 30);
                let clen = u16_at(&data, p + 32);
                let local = u32_at(&data, p + 42);
                let name = String::from_utf8_lossy(&data[p + 46..p + 46 + nlen]).to_lowercase().replace('\\', "/");
                if method == 0 && local + 30 <= data.len() {
                    let ln = u16_at(&data, local + 26);
                    let lx = u16_at(&data, local + 28);
                    let start = local + 30 + ln + lx;
                    if start + csize <= data.len() {
                        entries.insert(name, (start, csize));
                    }
                }
                p += 46 + nlen + xlen + clen;
            }
        }
        Zip { data, entries }
    }

    pub fn read(&self, name: &str) -> Option<Vec<u8>> {
        let &(s, l) = self.entries.get(name)?;
        Some(self.data[s..s + l].to_vec())
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }
}
