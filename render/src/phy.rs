use crate::fs::GameFs;
use glam::Vec3;

pub struct Phy {
    pub pieces: Vec<Vec<Vec3>>,
    pub mass: f32,
}

fn i32_at(b: &[u8], o: usize) -> Option<i32> {
    b.get(o..o + 4).map(|x| i32::from_le_bytes([x[0], x[1], x[2], x[3]]))
}

fn u32_at(b: &[u8], o: usize) -> Option<u32> {
    i32_at(b, o).map(|v| v as u32)
}

fn f32_at(b: &[u8], o: usize) -> Option<f32> {
    u32_at(b, o).map(f32::from_bits)
}

const M2I: f32 = 39.370079;

fn parse_ledge(d: &[u8], pos: usize, pieces: &mut Vec<Vec<Vec3>>) -> Option<()> {
    let pt_off = i32_at(d, pos)?;
    let ntri = i32_at(d, pos + 12)? as u32 & 0xffff;
    let mut ids: Vec<u32> = Vec::new();
    for t in 0..ntri as usize {
        let tb = pos + 16 + t * 16;
        for e in 0..3 {
            let pi = u32_at(d, tb + 4 + e * 4)? & 0xffff;
            if !ids.contains(&pi) {
                ids.push(pi);
            }
        }
    }
    let base = (pos as i64 + pt_off as i64) as usize;
    let mut pts = Vec::with_capacity(ids.len());
    for pi in ids {
        let o = base + pi as usize * 16;
        let (x, y, z) = (f32_at(d, o)?, f32_at(d, o + 4)?, f32_at(d, o + 8)?);
        pts.push(Vec3::new(x, z, -y) * M2I);
    }
    if pts.len() >= 4 {
        pieces.push(pts);
    }
    Some(())
}

fn parse_surface(d: &[u8], surf: usize, pieces: &mut Vec<Vec<Vec3>>) -> Option<()> {
    let root = surf + i32_at(d, surf + 32)? as usize;
    let mut stack = vec![root];
    let mut guard = 0;
    while let Some(node) = stack.pop() {
        guard += 1;
        if guard > 100000 {
            break;
        }
        let right = i32_at(d, node)?;
        let ledge = i32_at(d, node + 4)?;
        if right == 0 {
            parse_ledge(d, (node as i64 + ledge as i64) as usize, pieces);
        } else {
            stack.push(node + 28);
            stack.push((node as i64 + right as i64) as usize);
        }
    }
    Some(())
}

pub fn parse(d: &[u8]) -> Option<Phy> {
    let header = i32_at(d, 0)? as usize;
    let count = i32_at(d, 8)?.max(0) as usize;
    let mut off = header;
    let mut pieces = Vec::new();
    let mut solids = 0;
    for _ in 0..count {
        let size = i32_at(d, off)?.max(0) as usize;
        let start = off + 4;
        if start + size > d.len() {
            break;
        }
        let surf = if d.get(start..start + 4) == Some(b"VPHY") { start + 28 } else { start };
        if solids == 0 {
            parse_surface(d, surf, &mut pieces);
        }
        solids += 1;
        off = start + size;
    }
    let text = String::from_utf8_lossy(d.get(off..).unwrap_or(&[]));
    let mut mass = 0.0;
    let mut rest = text.as_ref();
    while let Some(i) = rest.find("\"mass\"") {
        rest = &rest[i + 6..];
        let v: String = rest.trim_start().trim_start_matches('"').chars().take_while(|c| c.is_ascii_digit() || *c == '.' || *c == '-').collect();
        mass += v.parse::<f32>().unwrap_or(0.0);
    }
    if solids > 1 {
        pieces.clear();
    }
    Some(Phy { pieces, mass })
}

pub fn load(fs: &GameFs, mdl_key: &str) -> Option<Phy> {
    let path = format!("{}.phy", mdl_key.trim_end_matches(".mdl"));
    parse(&fs.read(&path)?)
}
