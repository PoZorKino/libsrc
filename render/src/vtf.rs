use anyhow::{bail, Result};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum TexFormat {
    Bc1,
    Bc1a,
    Bc2,
    Bc3,
    Rgba8,
}

pub struct Tex {
    pub width: u32,
    pub height: u32,
    pub format: TexFormat,
    pub mips: Vec<Vec<u8>>,
}

fn fmt_size(fmt: i32, w: u32, h: u32) -> usize {
    let (w, h) = (w as usize, h as usize);
    let blocks = ((w + 3) / 4) * ((h + 3) / 4);
    match fmt {
        13 | 20 => blocks * 8,
        14 | 15 => blocks * 16,
        0 | 1 | 11 | 12 | 16 | 23 | 26 => w * h * 4,
        2 | 3 | 9 | 10 => w * h * 3,
        4 | 6 | 17 | 18 | 19 | 21 | 22 => w * h * 2,
        5 | 8 | 7 => w * h,
        24 | 25 => w * h * 8,
        _ => 0,
    }
}

fn half(h: u16) -> f32 {
    let s = (h >> 15) as u32;
    let e = ((h >> 10) & 0x1f) as i32;
    let m = (h & 0x3ff) as f32;
    let v = if e == 0 {
        m / 1024.0 * 2f32.powi(-14)
    } else if e == 31 {
        65504.0
    } else {
        (1.0 + m / 1024.0) * 2f32.powi(e - 15)
    };
    if s == 1 {
        -v
    } else {
        v
    }
}

fn to_rgba8(fmt: i32, src: &[u8], w: u32, h: u32) -> Option<Vec<u8>> {
    let n = (w * h) as usize;
    let mut out = vec![255u8; n * 4];
    for i in 0..n {
        let o = &mut out[i * 4..i * 4 + 4];
        match fmt {
            0 => o.copy_from_slice(&src[i * 4..i * 4 + 4]),
            1 => {
                let s = &src[i * 4..];
                o[0] = s[3];
                o[1] = s[2];
                o[2] = s[1];
                o[3] = s[0];
            }
            11 => {
                let s = &src[i * 4..];
                o[0] = s[1];
                o[1] = s[2];
                o[2] = s[3];
                o[3] = s[0];
            }
            12 | 16 => {
                let s = &src[i * 4..];
                o[0] = s[2];
                o[1] = s[1];
                o[2] = s[0];
                o[3] = if fmt == 16 { 255 } else { s[3] };
            }
            2 | 9 => {
                let s = &src[i * 3..];
                o[0] = s[0];
                o[1] = s[1];
                o[2] = s[2];
            }
            3 | 10 => {
                let s = &src[i * 3..];
                o[0] = s[2];
                o[1] = s[1];
                o[2] = s[0];
            }
            5 => {
                o[0] = src[i];
                o[1] = src[i];
                o[2] = src[i];
            }
            8 => {
                o[0] = 0;
                o[1] = 0;
                o[2] = 0;
                o[3] = src[i];
            }
            6 => {
                o[0] = src[i * 2];
                o[1] = src[i * 2];
                o[2] = src[i * 2];
                o[3] = src[i * 2 + 1];
            }
            4 | 17 => {
                let v = u16::from_le_bytes([src[i * 2], src[i * 2 + 1]]);
                let r = ((v >> 11) & 31) as u32 * 255 / 31;
                let g = ((v >> 5) & 63) as u32 * 255 / 63;
                let b = (v & 31) as u32 * 255 / 31;
                if fmt == 4 {
                    o[0] = b as u8;
                    o[1] = g as u8;
                    o[2] = r as u8;
                } else {
                    o[0] = r as u8;
                    o[1] = g as u8;
                    o[2] = b as u8;
                }
            }
            19 => {
                let v = u16::from_le_bytes([src[i * 2], src[i * 2 + 1]]);
                o[2] = ((v & 15) * 17) as u8;
                o[1] = (((v >> 4) & 15) * 17) as u8;
                o[0] = (((v >> 8) & 15) * 17) as u8;
                o[3] = (((v >> 12) & 15) * 17) as u8;
            }
            18 | 21 => {
                let v = u16::from_le_bytes([src[i * 2], src[i * 2 + 1]]);
                o[2] = ((v & 31) as u32 * 255 / 31) as u8;
                o[1] = (((v >> 5) & 31) as u32 * 255 / 31) as u8;
                o[0] = (((v >> 10) & 31) as u32 * 255 / 31) as u8;
                o[3] = if fmt == 21 && (v >> 15) == 0 { 0 } else { 255 };
            }
            22 => {
                o[0] = src[i * 2];
                o[1] = src[i * 2 + 1];
                o[2] = 255;
            }
            23 | 26 => o.copy_from_slice(&src[i * 4..i * 4 + 4]),
            24 => {
                for c in 0..4 {
                    let v = half(u16::from_le_bytes([src[i * 8 + c * 2], src[i * 8 + c * 2 + 1]]));
                    let v = if c < 3 { v.max(0.0).powf(1.0 / 2.2) } else { v };
                    o[c] = (v.clamp(0.0, 1.0) * 255.0) as u8;
                }
            }
            25 => {
                for c in 0..4 {
                    o[c] = src[i * 8 + c * 2 + 1];
                }
            }
            _ => return None,
        }
    }
    Some(out)
}

pub fn load(data: &[u8]) -> Result<Tex> {
    if data.len() < 64 || &data[0..4] != b"VTF\0" {
        bail!("not a vtf");
    }
    let rd32 = |o: usize| u32::from_le_bytes(data[o..o + 4].try_into().unwrap());
    let rd16 = |o: usize| u16::from_le_bytes(data[o..o + 2].try_into().unwrap());
    let minor = rd32(8);
    let header_size = rd32(12) as usize;
    let width = rd16(16) as u32;
    let height = rd16(18) as u32;
    let flags = rd32(20);
    let frames = rd16(24).max(1) as usize;
    let hi_fmt = rd32(52) as i32;
    let mip_count = data[56].max(1) as u32;
    let lo_fmt = rd32(57) as i32;
    let lo_w = data[61] as u32;
    let lo_h = data[62] as u32;
    let depth = if minor >= 2 { rd16(63).max(1) as usize } else { 1 };
    let faces = if flags & 0x4000 != 0 { if minor < 5 && minor >= 1 { 7 } else { 6 } } else { 1 };
    let mut start = None;
    if minor >= 3 {
        let nres = rd32(68) as usize;
        for r in 0..nres {
            let o = 80 + r * 8;
            if o + 8 > data.len() {
                break;
            }
            if data[o] == 0x30 && data[o + 1] == 0 && data[o + 2] == 0 {
                start = Some(rd32(o + 4) as usize);
            }
        }
    }
    let start = match start {
        Some(s) => s,
        None => {
            let lo = if lo_fmt >= 0 { fmt_size(lo_fmt, lo_w, lo_h) } else { 0 };
            header_size + lo
        }
    };
    if fmt_size(hi_fmt, 4, 4) == 0 {
        bail!("unsupported vtf format {}", hi_fmt);
    }
    let mut offsets = vec![0usize; mip_count as usize];
    let mut off = start;
    for m in (0..mip_count).rev() {
        let w = (width >> m).max(1);
        let h = (height >> m).max(1);
        offsets[m as usize] = off;
        off += fmt_size(hi_fmt, w, h) * frames * faces * depth;
    }
    let format = match hi_fmt {
        13 => {
            if flags & 0x1000 != 0 {
                TexFormat::Bc1a
            } else {
                TexFormat::Bc1
            }
        }
        20 => TexFormat::Bc1a,
        14 => TexFormat::Bc2,
        15 => TexFormat::Bc3,
        _ => TexFormat::Rgba8,
    };
    let mut mips = Vec::new();
    for m in 0..mip_count {
        let w = (width >> m).max(1);
        let h = (height >> m).max(1);
        let sz = fmt_size(hi_fmt, w, h);
        let o = offsets[m as usize];
        if o + sz > data.len() {
            break;
        }
        let src = &data[o..o + sz];
        if format == TexFormat::Rgba8 {
            match to_rgba8(hi_fmt, src, w, h) {
                Some(px) => mips.push(px),
                None => bail!("unsupported vtf format {}", hi_fmt),
            }
        } else {
            mips.push(src.to_vec());
        }
    }
    if mips.is_empty() {
        bail!("vtf has no readable mips");
    }
    Ok(Tex { width, height, format, mips })
}
