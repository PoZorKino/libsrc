use anyhow::{bail, Result};
use std::collections::HashMap;

pub const SURF_SKY2D: i32 = 0x2;
pub const SURF_SKY: i32 = 0x4;
pub const SURF_WARP: i32 = 0x8;
pub const SURF_TRANS: i32 = 0x10;
pub const SURF_NODRAW: i32 = 0x80;
pub const SURF_HINT: i32 = 0x100;
pub const SURF_SKIP: i32 = 0x200;
pub const SURF_NOLIGHT: i32 = 0x400;
pub const SURF_BUMPLIGHT: i32 = 0x800;

pub fn rd_f32(b: &[u8], o: usize) -> f32 {
    f32::from_le_bytes(b[o..o + 4].try_into().unwrap())
}
pub fn rd_i32(b: &[u8], o: usize) -> i32 {
    i32::from_le_bytes(b[o..o + 4].try_into().unwrap())
}
pub fn rd_u32(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes(b[o..o + 4].try_into().unwrap())
}
pub fn rd_u16(b: &[u8], o: usize) -> u16 {
    u16::from_le_bytes(b[o..o + 2].try_into().unwrap())
}
pub fn rd_i16(b: &[u8], o: usize) -> i16 {
    i16::from_le_bytes(b[o..o + 2].try_into().unwrap())
}
pub fn rd_vec3(b: &[u8], o: usize) -> [f32; 3] {
    [rd_f32(b, o), rd_f32(b, o + 4), rd_f32(b, o + 8)]
}

pub type Entity = HashMap<String, String>;

#[derive(Clone, Copy, Debug)]
pub struct TexInfo {
    pub tex_vecs: [[f32; 4]; 2],
    pub lm_vecs: [[f32; 4]; 2],
    pub flags: i32,
    pub texdata: i32,
}

#[derive(Clone, Copy, Debug)]
pub struct TexData {
    pub reflectivity: [f32; 3],
    pub name_id: i32,
    pub width: i32,
    pub height: i32,
}

#[derive(Clone, Copy, Debug)]
pub struct Face {
    pub plane: u16,
    pub side: u8,
    pub first_edge: i32,
    pub num_edges: i16,
    pub texinfo: i16,
    pub dispinfo: i16,
    pub styles: [u8; 4],
    pub lightofs: i32,
    pub lm_mins: [i32; 2],
    pub lm_size: [i32; 2],
}

#[derive(Clone, Copy, Debug)]
pub struct Model {
    pub mins: [f32; 3],
    pub maxs: [f32; 3],
    pub origin: [f32; 3],
    pub first_face: i32,
    pub num_faces: i32,
    pub headnode: i32,
}

#[derive(Clone, Copy, Debug)]
pub struct Brush {
    pub first_side: i32,
    pub num_sides: i32,
    pub contents: i32,
}

#[derive(Clone, Copy, Debug)]
pub struct Plane {
    pub normal: [f32; 3],
    pub dist: f32,
}

#[derive(Clone, Copy, Debug)]
pub struct WorldLight {
    pub origin: [f32; 3],
    pub intensity: [f32; 3],
    pub normal: [f32; 3],
    pub cluster: i32,
    pub kind: i32,
    pub style: i32,
    pub stopdot: f32,
    pub stopdot2: f32,
    pub exponent: f32,
    pub radius: f32,
    pub constant: f32,
    pub linear: f32,
    pub quadratic: f32,
    pub flags: i32,
    pub texinfo: i32,
    pub owner: i32,
}

#[derive(Clone, Copy, Debug)]
pub struct DispInfo {
    pub start: [f32; 3],
    pub vert_start: i32,
    pub power: i32,
    pub map_face: u16,
    pub lm_alpha_start: i32,
}

#[derive(Clone, Copy, Debug)]
pub struct DispVert {
    pub vec: [f32; 3],
    pub dist: f32,
    pub alpha: f32,
}

#[derive(Clone, Copy, Debug)]
pub struct Node {
    pub plane: i32,
    pub children: [i32; 2],
}

#[derive(Clone, Debug)]
pub struct StaticProp {
    pub solid: u8,
    pub model: String,
    pub origin: [f32; 3],
    pub angles: [f32; 3],
    pub skin: i32,
    pub lighting_origin: Option<[f32; 3]>,
    pub scale: f32,
}

#[derive(Clone, Copy, Debug)]
pub struct Leaf {
    pub mins: [i16; 3],
    pub maxs: [i16; 3],
    pub contents: i32,
    pub cluster: i16,
    pub area: i16,
    pub first_face: u16,
    pub num_faces: u16,
    pub first_brush: u16,
    pub num_brushes: u16,
}

pub struct Bsp {
    pub version: i32,
    pub nodes: Vec<Node>,
    pub leafs: Vec<Leaf>,
    pub leaffaces: Vec<u16>,
    pub static_props: Vec<StaticProp>,
    pub amb_index: Vec<(u16, u16)>,
    pub amb_samples: Vec<u8>,
    pub entities: Vec<Entity>,
    pub planes: Vec<Plane>,
    pub vertices: Vec<[f32; 3]>,
    pub edges: Vec<[u16; 2]>,
    pub surfedges: Vec<i32>,
    pub texinfos: Vec<TexInfo>,
    pub texdatas: Vec<TexData>,
    pub texnames: Vec<String>,
    pub faces: Vec<Face>,
    pub lighting: Vec<u8>,
    pub hdr: bool,
    pub models: Vec<Model>,
    pub brushes: Vec<Brush>,
    pub brush_planes: Vec<u16>,
    pub brush_side_tex: Vec<i16>,
    pub leafbrushes: Vec<u16>,
    pub off_styles: Vec<u8>,
    pub worldlights: Vec<WorldLight>,
    pub dispinfos: Vec<DispInfo>,
    pub dispverts: Vec<DispVert>,
    pub pakfile: Vec<u8>,
}

struct Lumps<'a> {
    data: &'a [u8],
}

impl<'a> Lumps<'a> {
    fn get(&self, i: usize) -> &'a [u8] {
        let o = 8 + i * 16;
        let ofs = rd_i32(self.data, o) as usize;
        let len = rd_i32(self.data, o + 4) as usize;
        if len == 0 || ofs + len > self.data.len() {
            return &[];
        }
        &self.data[ofs..ofs + len]
    }
    fn version(&self, i: usize) -> i32 {
        rd_i32(self.data, 8 + i * 16 + 8)
    }
}

fn parse_entities(text: &str) -> Vec<Entity> {
    let mut out = Vec::new();
    let mut cur: Option<Entity> = None;
    let mut key: Option<String> = None;
    let b = text.as_bytes();
    let mut i = 0;
    while i < b.len() {
        match b[i] {
            b'{' => {
                cur = Some(HashMap::new());
                i += 1;
            }
            b'}' => {
                if let Some(e) = cur.take() {
                    out.push(e);
                }
                i += 1;
            }
            b'"' => {
                let s = i + 1;
                let mut e = s;
                while e < b.len() && b[e] != b'"' {
                    e += 1;
                }
                let tok = String::from_utf8_lossy(&b[s..e]).into_owned();
                i = e + 1;
                if let Some(k) = key.take() {
                    if let Some(c) = cur.as_mut() {
                        c.entry(k).or_insert(tok);
                    }
                } else {
                    key = Some(tok);
                }
            }
            _ => i += 1,
        }
    }
    out
}

fn chunks<T>(b: &[u8], size: usize, f: impl Fn(&[u8]) -> T) -> Vec<T> {
    b.chunks_exact(size).map(f).collect()
}

impl Bsp {
    pub fn load(data: &[u8]) -> Result<Bsp> {
        if data.len() < 1036 || &data[0..4] != b"VBSP" {
            bail!("not a VBSP file");
        }
        let version = rd_i32(data, 4);
        let l = Lumps { data };

        let ent_text = String::from_utf8_lossy(l.get(0)).into_owned();
        let entities = parse_entities(&ent_text);

        let planes = chunks(l.get(1), 20, |c| Plane { normal: rd_vec3(c, 0), dist: rd_f32(c, 12) });
        let texdatas = chunks(l.get(2), 32, |c| TexData {
            reflectivity: rd_vec3(c, 0),
            name_id: rd_i32(c, 12),
            width: rd_i32(c, 16),
            height: rd_i32(c, 20),
        });
        let vertices = chunks(l.get(3), 12, |c| rd_vec3(c, 0));
        let texinfos = chunks(l.get(6), 72, |c| {
            let mut tv = [[0f32; 4]; 2];
            let mut lv = [[0f32; 4]; 2];
            for a in 0..2 {
                for k in 0..4 {
                    tv[a][k] = rd_f32(c, (a * 4 + k) * 4);
                    lv[a][k] = rd_f32(c, 32 + (a * 4 + k) * 4);
                }
            }
            TexInfo { tex_vecs: tv, lm_vecs: lv, flags: rd_i32(c, 64), texdata: rd_i32(c, 68) }
        });
        let parse_faces = |b: &[u8]| {
            chunks(b, 56, |c| Face {
                plane: rd_u16(c, 0),
                side: c[2],
                first_edge: rd_i32(c, 4),
                num_edges: rd_i16(c, 8),
                texinfo: rd_i16(c, 10),
                dispinfo: rd_i16(c, 12),
                styles: [c[16], c[17], c[18], c[19]],
                lightofs: rd_i32(c, 20),
                lm_mins: [rd_i32(c, 28), rd_i32(c, 32)],
                lm_size: [rd_i32(c, 36), rd_i32(c, 40)],
            })
        };
        let ldr_faces = parse_faces(l.get(7));
        let hdr_faces = parse_faces(l.get(58));
        let ldr_light = l.get(8);
        let hdr_light = l.get(53);
        let (faces, lighting, hdr) = if !hdr_light.is_empty() && !hdr_faces.is_empty() {
            (hdr_faces, hdr_light.to_vec(), true)
        } else if !ldr_light.is_empty() {
            (ldr_faces, ldr_light.to_vec(), false)
        } else {
            (ldr_faces, hdr_light.to_vec(), true)
        };

        let edges = chunks(l.get(12), 4, |c| [rd_u16(c, 0), rd_u16(c, 2)]);
        let surfedges = chunks(l.get(13), 4, |c| rd_i32(c, 0));
        let models = chunks(l.get(14), 48, |c| Model {
            mins: rd_vec3(c, 0),
            maxs: rd_vec3(c, 12),
            origin: rd_vec3(c, 24),
            first_face: rd_i32(c, 40),
            num_faces: rd_i32(c, 44),
            headnode: rd_i32(c, 36),
        });
        let brushes = chunks(l.get(18), 12, |c| Brush { first_side: rd_i32(c, 0), num_sides: rd_i32(c, 4), contents: rd_i32(c, 8) });
        let brush_planes = chunks(l.get(19), 8, |c| rd_u16(c, 0));
        let brush_side_tex = chunks(l.get(19), 8, |c| rd_u16(c, 2) as i16);
        let leafbrushes = chunks(l.get(17), 2, |c| rd_u16(c, 0));
        let mut off_styles: Vec<u8> = Vec::new();
        if let Ok(v) = std::env::var("SRCRENDER_OFFSTYLE") {
            off_styles.extend(v.split(',').filter_map(|x| x.trim().parse::<u8>().ok()));
        }

        let wl_lump = if hdr && !l.get(54).is_empty() { 54 } else { 15 };
        let wl_ver = l.version(wl_lump);
        let wl_size = if wl_ver >= 1 { 100 } else { 88 };
        let shift = if wl_ver >= 1 { 12 } else { 0 };
        let worldlights = chunks(l.get(wl_lump), wl_size, |c| WorldLight {
            origin: rd_vec3(c, 0),
            intensity: rd_vec3(c, 12),
            normal: rd_vec3(c, 24),
            cluster: rd_i32(c, 36 + shift),
            kind: rd_i32(c, 40 + shift),
            style: rd_i32(c, 44 + shift),
            stopdot: rd_f32(c, 48 + shift),
            stopdot2: rd_f32(c, 52 + shift),
            exponent: rd_f32(c, 56 + shift),
            radius: rd_f32(c, 60 + shift),
            constant: rd_f32(c, 64 + shift),
            linear: rd_f32(c, 68 + shift),
            quadratic: rd_f32(c, 72 + shift),
            flags: rd_i32(c, 76 + shift),
            texinfo: rd_i32(c, 80 + shift),
            owner: rd_i32(c, 84 + shift),
        });

        for wl in &worldlights {
            if wl.style < 32 || wl.style > 254 || off_styles.contains(&(wl.style as u8)) {
                continue;
            }
            let hit = entities.iter().find(|e| {
                e.get("classname").map(|c| c.starts_with("light")).unwrap_or(false)
                    && e.get("origin").map(|o| {
                        let v: Vec<f32> = o.split_whitespace().filter_map(|x| x.parse().ok()).collect();
                        v.len() == 3 && (v[0] - wl.origin[0]).abs() < 2.0 && (v[1] - wl.origin[1]).abs() < 2.0 && (v[2] - wl.origin[2]).abs() < 2.0
                    }).unwrap_or(false)
            });
            if let Some(e) = hit {
                let sf = e.get("spawnflags").and_then(|s| s.trim().parse::<i64>().ok()).unwrap_or(0);
                if sf & 1 != 0 {
                    off_styles.push(wl.style as u8);
                }
            }
        }
        let dispinfos = chunks(l.get(26), 176, |c| DispInfo {
            start: rd_vec3(c, 0),
            vert_start: rd_i32(c, 12),
            power: rd_i32(c, 20),
            map_face: rd_u16(c, 36),
            lm_alpha_start: rd_i32(c, 40),
        });
        let dispverts = chunks(l.get(33), 20, |c| DispVert {
            vec: rd_vec3(c, 0),
            dist: rd_f32(c, 12),
            alpha: rd_f32(c, 16),
        });

        let strdata = l.get(43);
        let strtab = chunks(l.get(44), 4, |c| rd_i32(c, 0));
        let texnames = strtab
            .iter()
            .map(|&o| {
                let o = o as usize;
                let mut e = o;
                while e < strdata.len() && strdata[e] != 0 {
                    e += 1;
                }
                String::from_utf8_lossy(&strdata[o.min(strdata.len())..e]).into_owned()
            })
            .collect();

        let nodes = chunks(l.get(5), 32, |c| Node { plane: rd_i32(c, 0), children: [rd_i32(c, 4), rd_i32(c, 8)] });
        let leaf_size = if l.version(10) == 0 { 56 } else { 32 };
        let leafs = chunks(l.get(10), leaf_size, |c| Leaf {
            mins: [rd_i16(c, 8), rd_i16(c, 10), rd_i16(c, 12)],
            maxs: [rd_i16(c, 14), rd_i16(c, 16), rd_i16(c, 18)],
            contents: rd_i32(c, 0),
            cluster: rd_i16(c, 4),
            area: rd_i16(c, 6) & 0x1ff,
            first_face: rd_u16(c, 20),
            num_faces: rd_u16(c, 22),
            first_brush: rd_u16(c, 24),
            num_brushes: rd_u16(c, 26),
        });
        let leaffaces = chunks(l.get(16), 2, |c| rd_u16(c, 0));
        let static_props = parse_sprp(data, l.get(35));
        let (ai, asamp) = if hdr { (51, 55) } else { (52, 56) };
        let (ai, asamp) = if l.get(ai).is_empty() { (if hdr { 52 } else { 51 }, if hdr { 56 } else { 55 }) } else { (ai, asamp) };
        let amb_index = chunks(l.get(ai), 4, |c| (rd_u16(c, 0), rd_u16(c, 2)));
        let amb_samples = l.get(asamp).to_vec();
        Ok(Bsp {
            version,
            nodes,
            leafs,
            leaffaces,
            static_props,
            amb_index,
            amb_samples,
            entities,
            planes,
            vertices,
            edges,
            surfedges,
            texinfos,
            texdatas,
            texnames,
            faces,
            lighting,
            hdr,
            models,
            brushes,
            brush_planes,
            brush_side_tex,
            leafbrushes,
            off_styles,
            worldlights,
            dispinfos,
            dispverts,
            pakfile: l.get(40).to_vec(),
        })
    }

    pub fn face_verts(&self, f: &Face) -> Vec<[f32; 3]> {
        (0..f.num_edges as i32)
            .map(|i| {
                let e = self.surfedges[(f.first_edge + i) as usize];
                let v = if e >= 0 {
                    self.edges[e as usize][0]
                } else {
                    self.edges[(-e) as usize][1]
                };
                self.vertices[v as usize]
            })
            .collect()
    }

    pub fn texname(&self, ti: &TexInfo) -> &str {
        if ti.texdata < 0 {
            return "";
        }
        let td = &self.texdatas[ti.texdata as usize];
        self.texnames.get(td.name_id as usize).map(|s| s.as_str()).unwrap_or("")
    }

    pub fn face_luxel(&self, f: &Face, idx: usize) -> Option<[f32; 3]> {
        if f.lightofs < 0 {
            return None;
        }
        let n = ((f.lm_size[0] + 1) * (f.lm_size[1] + 1)) as usize;
        let bump = f.texinfo >= 0 && self.texinfos[f.texinfo as usize].flags & SURF_BUMPLIGHT != 0;
        let per_style = n * if bump { 4 } else { 1 };
        let mut c = [0f32; 3];
        let mut any = false;
        for (k, &st) in f.styles.iter().enumerate() {
            if st == 255 {
                break;
            }
            if self.off_styles.contains(&st) {
                continue;
            }
            let o = f.lightofs as usize + (k * per_style + idx) * 4;
            if o + 4 > self.lighting.len() {
                break;
            }
            let v = self.luxel(o);
            for j in 0..3 {
                c[j] += v[j];
            }
            any = true;
        }
        if any {
            Some(c)
        } else {
            None
        }
    }

    pub fn luxel(&self, ofs: usize) -> [f32; 3] {
        let b = &self.lighting[ofs..ofs + 4];
        let s = 2f32.powi(b[3] as i8 as i32) / 255.0;
        [b[0] as f32 * s, b[1] as f32 * s, b[2] as f32 * s]
    }
}

pub fn parse_vec3(s: &str) -> Option<[f32; 3]> {
    let v: Vec<f32> = s.split_whitespace().filter_map(|t| t.parse().ok()).collect();
    if v.len() >= 3 {
        Some([v[0], v[1], v[2]])
    } else {
        None
    }
}

impl Bsp {
    pub fn leaf_at(&self, p: [f32; 3]) -> Option<usize> {
        let mut n: i32 = 0;
        let mut guard = 0;
        while n >= 0 {
            let node = self.nodes.get(n as usize)?;
            let pl = self.planes.get(node.plane as usize)?;
            let d = pl.normal[0] * p[0] + pl.normal[1] * p[1] + pl.normal[2] * p[2] - pl.dist;
            n = if d >= 0.0 { node.children[0] } else { node.children[1] };
            guard += 1;
            if guard > 100000 {
                return None;
            }
        }
        Some((-n - 1) as usize)
    }

    pub fn skybox_faces(&self) -> std::collections::HashSet<usize> {
        let mut out = std::collections::HashSet::new();
        let Some(cam) = self.entities.iter().find(|e| e.get("classname").map(|c| c == "sky_camera").unwrap_or(false)) else {
            return out;
        };
        let Some(o) = cam.get("origin").and_then(|s| parse_vec3(s)) else { return out };
        let Some(li) = self.leaf_at(o) else { return out };
        let area = self.leafs[li].area;
        if area <= 0 {
            return out;
        }
        for (fi, f) in self.faces.iter().enumerate() {
            if f.dispinfo >= 0 {
                let v = self.face_verts(f);
                if v.is_empty() {
                    continue;
                }
                let mut c = [0f32; 3];
                for p in &v {
                    for k in 0..3 {
                        c[k] += p[k] / v.len() as f32;
                    }
                }
                let pl = &self.planes[f.plane as usize];
                for k in 0..3 {
                    c[k] += pl.normal[k] * if f.side != 0 { -1.0 } else { 1.0 };
                }
                if let Some(li) = self.leaf_at(c) {
                    if self.leafs[li].area == area {
                        out.insert(fi);
                    }
                }
            }
        }
        for l in &self.leafs {
            if l.area == area {
                for k in 0..l.num_faces as usize {
                    if let Some(&f) = self.leaffaces.get(l.first_face as usize + k) {
                        out.insert(f as usize);
                    }
                }
            }
        }
        out
    }
}

fn parse_sprp(file: &[u8], gl: &[u8]) -> Vec<StaticProp> {
    let mut out = Vec::new();
    if gl.len() < 4 {
        return out;
    }
    let n = rd_i32(gl, 0) as usize;
    for i in 0..n {
        let o = 4 + i * 16;
        if o + 16 > gl.len() {
            break;
        }
        let id = rd_i32(gl, o);
        let flags = rd_u16(gl, o + 4);
        let version = rd_u16(gl, o + 6) as i32;
        let ofs = rd_i32(gl, o + 8) as usize;
        let len = rd_i32(gl, o + 12) as usize;
        if id != 0x73707270 || flags & 1 != 0 || ofs + len > file.len() {
            continue;
        }
        let b = &file[ofs..ofs + len];
        let mut p = 0usize;
        let rdi = |p: &mut usize| -> Option<i32> {
            if *p + 4 > b.len() {
                return None;
            }
            let v = rd_i32(b, *p);
            *p += 4;
            Some(v)
        };
        let Some(nd) = rdi(&mut p) else { break };
        let mut names = Vec::new();
        for _ in 0..nd.max(0) {
            if p + 128 > b.len() {
                break;
            }
            let raw = &b[p..p + 128];
            let e = raw.iter().position(|&c| c == 0).unwrap_or(128);
            names.push(String::from_utf8_lossy(&raw[..e]).into_owned());
            p += 128;
        }
        let Some(nl) = rdi(&mut p) else { break };
        p += nl.max(0) as usize * 2;
        let Some(np) = rdi(&mut p) else { break };
        if np <= 0 {
            break;
        }
        let stride = (b.len() - p) / np as usize;
        if stride < 56 {
            break;
        }
        for k in 0..np as usize {
            let q = p + k * stride;
            if q + stride > b.len() {
                break;
            }
            let c = &b[q..q + stride];
            let ty = rd_u16(c, 24) as usize;
            let skin = rd_i32(c, 32);
            let pflags = c[31];
            let lighting_origin = if stride >= 56 && pflags & 2 != 0 { Some(rd_vec3(c, 44)) } else { None };
            let scale = if version >= 11 && stride >= 80 { rd_f32(c, 76) } else { 1.0 };
            out.push(StaticProp {
                solid: c[30],
                model: names.get(ty).cloned().unwrap_or_default(),
                origin: rd_vec3(c, 0),
                angles: rd_vec3(c, 12),
                skin,
                lighting_origin,
                scale: if scale > 0.0 { scale } else { 1.0 },
            });
        }
    }
    out
}

impl Bsp {
    pub fn model_brushes(&self, mi: usize) -> Vec<usize> {
        let Some(m) = self.models.get(mi) else { return vec![] };
        let mut seen = std::collections::HashSet::new();
        let mut stack = vec![m.headnode];
        while let Some(n) = stack.pop() {
            if n < 0 {
                let Some(leaf) = self.leafs.get((-1 - n) as usize) else { continue };
                for k in 0..leaf.num_brushes as usize {
                    if let Some(&b) = self.leafbrushes.get(leaf.first_brush as usize + k) {
                        seen.insert(b as usize);
                    }
                }
            } else if let Some(node) = self.nodes.get(n as usize) {
                stack.push(node.children[0]);
                stack.push(node.children[1]);
            }
        }
        let mut v: Vec<usize> = seen.into_iter().collect();
        v.sort();
        v
    }

    pub fn brush_is_sky(&self, bi: usize) -> bool {
        let Some(b) = self.brushes.get(bi) else { return false };
        (0..b.num_sides.max(0) as usize)
            .filter_map(|k| self.brush_side_tex.get(b.first_side as usize + k))
            .filter(|&&t| t >= 0)
            .filter_map(|&t| self.texinfos.get(t as usize))
            .any(|ti| ti.flags & (SURF_SKY | SURF_SKY2D) != 0)
    }

    pub fn brush_hull(&self, bi: usize) -> Vec<[f32; 3]> {
        let Some(b) = self.brushes.get(bi) else { return vec![] };
        let planes: Vec<([f32; 3], f32)> = (0..b.num_sides.max(0) as usize)
            .filter_map(|k| self.brush_planes.get(b.first_side as usize + k))
            .filter_map(|&pi| self.planes.get(pi as usize))
            .map(|p| (p.normal, p.dist))
            .collect();
        let dot = |a: [f32; 3], b: [f32; 3]| (a[0] as f64) * (b[0] as f64) + (a[1] as f64) * (b[1] as f64) + (a[2] as f64) * (b[2] as f64);
        let cross = |a: [f32; 3], b: [f32; 3]| [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
        let mut pts: Vec<[f32; 3]> = Vec::new();
        let n = planes.len();
        for i in 0..n {
            for j in i + 1..n {
                let c12 = cross(planes[i].0, planes[j].0);
                for k in j + 1..n {
                    let det = dot(planes[k].0, c12);
                    if det.abs() < 1e-6 {
                        continue;
                    }
                    let c23 = cross(planes[j].0, planes[k].0);
                    let c31 = cross(planes[k].0, planes[i].0);
                    let (d1, d2, d3) = (planes[i].1 as f64, planes[j].1 as f64, planes[k].1 as f64);
                    let p = [
                        ((d1 * c23[0] as f64 + d2 * c31[0] as f64 + d3 * c12[0] as f64) / det) as f32,
                        ((d1 * c23[1] as f64 + d2 * c31[1] as f64 + d3 * c12[1] as f64) / det) as f32,
                        ((d1 * c23[2] as f64 + d2 * c31[2] as f64 + d3 * c12[2] as f64) / det) as f32,
                    ];
                    if planes.iter().all(|(nn, d)| dot(*nn, p) - (*d as f64) <= 0.05) && !pts.iter().any(|q| (q[0] - p[0]).abs() + (q[1] - p[1]).abs() + (q[2] - p[2]).abs() < 0.01) {
                        pts.push(p);
                    }
                }
            }
        }
        pts
    }

    pub fn skybox_area(&self) -> i16 {
        let Some(cam) = self.entities.iter().find(|e| e.get("classname").map(|c| c == "sky_camera").unwrap_or(false)) else {
            return -1;
        };
        let Some(o) = cam.get("origin").and_then(|s| parse_vec3(s)) else { return -1 };
        self.leaf_at(o).map(|l| self.leafs[l].area).unwrap_or(-1)
    }

    pub fn ambient_at(&self, p: [f32; 3]) -> Option<[[f32; 3]; 6]> {
        let li = self.leaf_at(p)?;
        let &(count, first) = self.amb_index.get(li)?;
        if count == 0 {
            return None;
        }
        let leaf = &self.leafs[li];
        let mut best = None;
        let mut bd = f32::MAX;
        for s in 0..count as usize {
            let o = (first as usize + s) * 28;
            if o + 28 > self.amb_samples.len() {
                break;
            }
            let b = &self.amb_samples[o..o + 28];
            let mut sp = [0f32; 3];
            for k in 0..3 {
                let t = b[24 + k] as f32 / 255.0;
                sp[k] = leaf.mins[k] as f32 + t * (leaf.maxs[k] as f32 - leaf.mins[k] as f32);
            }
            let d = (0..3).map(|k| (sp[k] - p[k]) * (sp[k] - p[k])).sum::<f32>();
            if d < bd {
                bd = d;
                best = Some(o);
            }
        }
        let o = best?;
        let mut cube = [[0f32; 3]; 6];
        for f in 0..6 {
            let c = &self.amb_samples[o + f * 4..o + f * 4 + 4];
            let sc = 2f32.powi(c[3] as i8 as i32);
            cube[f] = [c[0] as f32 * sc, c[1] as f32 * sc, c[2] as f32 * sc];
        }
        Some(cube)
    }
}

pub fn eval_cube(cube: &[[f32; 3]; 6], n: [f32; 3]) -> [f32; 3] {
    let mut out = [0f32; 3];
    let w = [n[0] * n[0], n[1] * n[1], n[2] * n[2]];
    let face = [
        if n[0] >= 0.0 { 0 } else { 1 },
        if n[1] >= 0.0 { 2 } else { 3 },
        if n[2] >= 0.0 { 4 } else { 5 },
    ];
    for a in 0..3 {
        for k in 0..3 {
            out[k] += w[a] * cube[face[a]][k];
        }
    }
    out
}
