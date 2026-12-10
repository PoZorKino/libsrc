use crate::bsp::*;
use crate::fs::GameFs;
use crate::mdl;
use crate::vmt;
use crate::vtf::{self, Tex, TexFormat};
use bytemuck::{Pod, Zeroable};
use glam::Vec3;
use std::collections::HashMap;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, Default)]
pub struct Vertex {
    pub pos: [f32; 3],
    pub normal: [f32; 3],
    pub uv: [f32; 2],
    pub lmuv: [f32; 2],
    pub alpha: f32,
    pub luv: [f32; 2],
}

pub const MAT_ALPHATEST: u32 = 1;
pub const MAT_UNLIT: u32 = 2;
pub const MAT_TRANSLUCENT: u32 = 4;
pub const MAT_SKYBOX: u32 = 8;
pub const MAT_VERTEXLIT: u32 = 16;
pub const MAT_WATER: u32 = 32;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, Default)]
pub struct Luxel {
    pub pos: [f32; 3],
    pub xy: u32,
    pub n: [f32; 3],
    pub pad: f32,
}

enum LuxKind {
    Brush { poly: Vec<glam::Vec2>, minv: glam::Mat3, pd: f32, mins: [i32; 2], l0w: f32, l1w: f32, origin: Vec3, n: Vec3 },
    Disp { base: u32, ns: usize, n: Vec3 },
}

struct LuxFace {
    ox: u32,
    oy: u32,
    w: u32,
    h: u32,
    lsize: f32,
    vstart: usize,
    vend: usize,
    kind: LuxKind,
}

fn lux_at(lf: &LuxFace, verts: &[Vertex], s: f32, t: f32) -> (Vec3, Vec3, bool) {
    let s = s.clamp(0.0, (lf.w - 1) as f32);
    let t = t.clamp(0.0, (lf.h - 1) as f32);
    match &lf.kind {
        LuxKind::Brush { poly, minv, pd, mins, l0w, l1w, origin, n } => {
            let q0 = glam::Vec2::new(s, t);
            let q = polygon_clamp(poly, q0);
            let rhs = Vec3::new(q.x + mins[0] as f32 - l0w, q.y + mins[1] as f32 - l1w, *pd);
            (*minv * rhs + *origin, *n, q != q0)
        }
        LuxKind::Disp { base, ns, n } => {
            let ns = *ns;
            let gx = if lf.w > 1 { s / (lf.w - 1) as f32 } else { 0.0 } * (ns - 1) as f32;
            let gy = if lf.h > 1 { t / (lf.h - 1) as f32 } else { 0.0 } * (ns - 1) as f32;
            let x0 = (gx.floor() as usize).min(ns - 2);
            let y0 = (gy.floor() as usize).min(ns - 2);
            let fx = gx - x0 as f32;
            let fy = gy - y0 as f32;
            let v = |x: usize, y: usize| verts[*base as usize + y * ns + x];
            let p = |vx: Vertex| Vec3::from(vx.pos);
            let nr = |vx: Vertex| Vec3::from(vx.normal);
            let c0 = v(x0, y0);
            let c1 = v(x0 + 1, y0);
            let c2 = v(x0, y0 + 1);
            let c3 = v(x0 + 1, y0 + 1);
            let (a, b, c, wa, wb, wc) = if (x0 + y0) % 2 == 0 {
                if fx + fy <= 1.0 {
                    (c0, c1, c2, 1.0 - fx - fy, fx, fy)
                } else {
                    (c3, c1, c2, fx + fy - 1.0, 1.0 - fy, 1.0 - fx)
                }
            } else if fx >= fy {
                (c0, c1, c3, 1.0 - fx, fx - fy, fy)
            } else {
                (c0, c2, c3, 1.0 - fy, fy - fx, fx)
            };
            let pp = p(a) * wa + p(b) * wb + p(c) * wc;
            let nn = (nr(a) * wa + nr(b) * wb + nr(c) * wc).normalize_or(*n);
            (pp, nn, false)
        }
    }
}

fn live_k(lf: &LuxFace, dens: f32) -> f32 {
    let want = (lf.lsize / dens).max(1e-3);
    let mut k = 2f32.powf(want.log2().round()).clamp(0.25, 16.0);
    let span = (lf.w.max(lf.h) - 1).max(1) as f32;
    while k > 0.25 && span * k + 4.0 > 4096.0 {
        k *= 0.5;
    }
    k
}

fn polygon_clamp(poly: &[glam::Vec2], q: glam::Vec2) -> glam::Vec2 {
    let n = poly.len();
    let c = poly.iter().fold(glam::Vec2::ZERO, |a, b| a + *b) / n as f32;
    let area: f32 = (0..n).map(|k| poly[k].perp_dot(poly[(k + 1) % n])).sum();
    let sign = if area >= 0.0 { 1.0 } else { -1.0 };
    let inside = (0..n).all(|k| {
        let a = poly[k];
        let b = poly[(k + 1) % n];
        (b - a).perp_dot(q - a) * sign >= -1e-4
    });
    if inside {
        return q;
    }
    let mut best = q;
    let mut bd = f32::MAX;
    for k in 0..n {
        let a = poly[k];
        let b = poly[(k + 1) % n];
        let ab = b - a;
        let t = ((q - a).dot(ab) / ab.length_squared().max(1e-6)).clamp(0.0, 1.0);
        let p = a + ab * t;
        let d = (p - q).length_squared();
        if d < bd {
            bd = d;
            best = p;
        }
    }
    best + (c - best).normalize_or_zero() * 0.25f32.min((c - best).length() * 0.5)
}

pub struct Draw {
    pub obj: u32,
    pub first: u32,
    pub count: u32,
    pub tex: u32,
    pub tex2: u32,
    pub flags: u32,
    pub fog: [f32; 4],
    pub water: [f32; 4],
    pub scroll: [f32; 4],
    pub surf: [u32; 4],
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum LightKind {
    Point,
    Spot,
    Sun,
    Surface,
}

#[derive(Clone, Debug)]
pub struct Light {
    pub kind: LightKind,
    pub pos: Vec3,
    pub dir: Vec3,
    pub color: Vec3,
    pub atten: Vec3,
    pub stopdot: f32,
    pub stopdot2: f32,
    pub exponent: f32,
    pub range: f32,
    pub shadows: bool,
    pub volumetric: bool,
}

#[derive(Clone, Copy, Default)]
pub struct SkyPaint {
    pub top: Vec3,
    pub bottom: Vec3,
    pub fadebias: f32,
    pub duskscale: f32,
    pub dusk: Vec3,
    pub sunnormal: Vec3,
    pub sunsize: f32,
    pub suncolor: Vec3,
    pub starfade: f32,
    pub starscale: f32,
    pub starspeed: f32,
    pub stars: Option<u32>,
}

pub const SOLIDISH: i32 = 0x1 | 0x2 | 0x8 | 0x4000;
pub const PLAYERCLIP: i32 = 0x10000;

#[derive(Clone, Copy, Debug)]
pub enum ObjKind {
    Prop,
    Slide { dir: Vec3, dist: f32, speed: f32 },
    Rotate { axis: Vec3, angle: f32, speed: f32, away: bool },
}

#[derive(Clone, Debug)]
pub struct Obj {
    pub kind: ObjKind,
    pub origin: Vec3,
    pub rot: glam::Quat,
    pub hulls: Vec<Vec<Vec3>>,
    pub mass: f32,
}

fn angle_forward(a: [f32; 3]) -> Vec3 {
    let (p, y) = (a[0].to_radians(), a[1].to_radians());
    Vec3::new(p.cos() * y.cos(), p.cos() * y.sin(), -p.sin()).normalize_or(Vec3::Z)
}

fn hull_mass(h: &[Vec<Vec3>]) -> f32 {
    let mut mn = Vec3::splat(f32::MAX);
    let mut mx = Vec3::splat(f32::MIN);
    for p in h.iter().flatten() {
        mn = mn.min(*p);
        mx = mx.max(*p);
    }
    if mn.x > mx.x {
        return 10.0;
    }
    let s = mx - mn;
    (s.x * s.y * s.z * 1.6e-4).clamp(1.0, 2000.0)
}

pub struct World {
    pub objects: Vec<Obj>,
    pub hulls: Vec<(Vec<Vec3>, bool)>,
    pub col_tris: Vec<[Vec3; 3]>,
    pub occluders: Vec<Vec<Vec3>>,
    pub vertices: Vec<Vertex>,
    pub indices: Vec<u32>,
    pub draws: Vec<Draw>,
    pub textures: Vec<Tex>,
    pub linear: std::collections::HashSet<u32>,
    pub lm_size: (u32, u32),
    pub live_size: (u32, u32),
    pub lm_full: Vec<f32>,
    pub lm_indirect: Option<Vec<f32>>,
    pub live_seed: Vec<f32>,
    pub luxels: Vec<Luxel>,
    pub luxel_face: Vec<u32>,
    pub face_info: Vec<[f32; 8]>,
    pub vert_refl: Vec<[f32; 3]>,
    pub lights: Vec<Light>,
    pub sky_ambient: Vec3,
    pub sun_spread: f32,
    pub sky_faces: Option<[u32; 6]>,
    pub skypaint: Option<SkyPaint>,
    pub sky_cam: Option<(Vec3, f32)>,
    pub sky_fog: Option<([f32; 3], [f32; 3])>,
    pub spawn: (Vec3, f32),
    pub mins: Vec3,
    pub maxs: Vec3,
}

fn solid(c: [u8; 4]) -> Tex {
    Tex { width: 4, height: 4, format: TexFormat::Rgba8, mips: vec![c.repeat(16)] }
}

fn checker() -> Tex {
    let mut px = vec![0u8; 64 * 64 * 4];
    for y in 0..64 {
        for x in 0..64 {
            let on = ((x / 8) + (y / 8)) % 2 == 0;
            let o = (y * 64 + x) * 4;
            let c = if on { [200, 0, 200, 255] } else { [30, 30, 30, 255] };
            px[o..o + 4].copy_from_slice(&c);
        }
    }
    Tex { width: 64, height: 64, format: TexFormat::Rgba8, mips: vec![px] }
}

struct TexCache<'a> {
    fs: &'a GameFs,
    surf: HashMap<u32, [u32; 4]>,
    textures: Vec<Tex>,
    by_name: HashMap<String, u32>,
    missing: Vec<String>,
}

pub const SURF_NONE: [u32; 4] = [u32::MAX, 0x3f4c_cccd, 0x3f00_0000, 0];

impl<'a> TexCache<'a> {
    fn add_surf(&mut self, base: u32, m: &crate::vmt::Material) {
        let bump = match m.bumpmap.as_deref() {
            Some(b) if !m.ssbump => match self.get(b) {
                0 => u32::MAX,
                i => i,
            },
            _ => u32::MAX,
        };
        let (rough, spec, mask) = if m.phong {
            let e = m.phongexponent.unwrap_or(20.0).max(1.0);
            let r = (2.0 / (e + 2.0)).sqrt().clamp(0.08, 1.0);
            (r, 2.0 * m.phongboost.unwrap_or(1.0), if m.base_mask { 1 } else if bump != u32::MAX { 2 } else { 0 })
        } else if m.envmap {
            (0.3, 1.0, if m.base_mask { 1 } else if m.bump_mask && bump != u32::MAX { 2 } else { 0 })
        } else {
            (0.8, 0.5, 0)
        };
        self.surf.entry(base).or_insert([bump, f32::to_bits(rough), f32::to_bits(spec), mask]);
    }

    fn get(&mut self, name: &str) -> u32 {
        let key = name.to_lowercase().replace('\\', "/");
        if let Some(&i) = self.by_name.get(&key) {
            return i;
        }
        let path = format!("materials/{}.vtf", key.trim_end_matches(".vtf"));
        let idx = match self.fs.read(&path).and_then(|d| vtf::load(&d).ok()) {
            Some(t) => {
                if std::env::var("SRCRENDER_TEXLOG").is_ok() {
                    eprintln!("tex {} {} {}x{} {:?}", self.textures.len(), key, t.width, t.height, t.format);
                }
                self.textures.push(t);
                (self.textures.len() - 1) as u32
            }
            None => {
                self.missing.push(key.clone());
                0
            }
        };
        self.by_name.insert(key, idx);
        idx
    }
}

struct Packer {
    width: u32,
    x: u32,
    y: u32,
    row_h: u32,
}

impl Packer {
    fn place(&mut self, w: u32, h: u32) -> (u32, u32) {
        if self.x + w > self.width {
            self.x = 0;
            self.y += self.row_h;
            self.row_h = 0;
        }
        let r = (self.x, self.y);
        self.x += w;
        self.row_h = self.row_h.max(h);
        r
    }
}

fn dot4(v: &[f32; 4], p: [f32; 3]) -> f32 {
    v[0] * p[0] + v[1] * p[1] + v[2] * p[2] + v[3]
}

pub fn light_range(color: Vec3, c: f32, l: f32, q: f32, radius: f32) -> f32 {
    if radius > 0.0 {
        return radius;
    }
    let i = color.max_element();
    let thr = 0.003;
    let target = i / thr;
    let d = if q > 1e-6 {
        (-l + (l * l - 4.0 * q * (c - target)).max(0.0).sqrt()) / (2.0 * q)
    } else if l > 1e-6 {
        (target - c) / l
    } else {
        20000.0
    };
    d.clamp(64.0, 20000.0)
}

pub fn build(bsp: &Bsp, fs: &GameFs, indirect_ref: Option<&Bsp>, live_density: f32) -> World {
    let mut tc = TexCache { fs, surf: HashMap::new(), textures: vec![checker(), solid([22, 38, 40, 255]), solid([200, 210, 220, 60])], by_name: HashMap::new(), missing: vec![] };
    let mut mat_cache: HashMap<String, (u32, u32, u32)> = HashMap::new();

    let mut objects: Vec<Obj> = Vec::new();
    let mut hulls: Vec<(Vec<Vec3>, bool)> = Vec::new();
    let mut col_tris: Vec<[Vec3; 3]> = Vec::new();
    let mut occluders: Vec<Vec<Vec3>> = Vec::new();
    let brush_pts = |bi: usize| -> Vec<Vec3> { bsp.brush_hull(bi).into_iter().map(Vec3::from).collect() };
    for bi in bsp.model_brushes(0) {
        let c = bsp.brushes[bi].contents;
        if c & (SOLIDISH | PLAYERCLIP) != 0 {
            let pts = brush_pts(bi);
            if pts.len() >= 4 {
                if c & 1 != 0 && c & (2 | 8) == 0 && !bsp.brush_is_sky(bi) {
                    occluders.push(pts.clone());
                }
                hulls.push((pts, c & SOLIDISH == 0));
            }
        }
    }
    let mut render_models: Vec<(usize, Vec3, u32)> = vec![(0, Vec3::ZERO, 0)];
    for e in &bsp.entities {
        let cls = e.get("classname").map(|s| s.as_str()).unwrap_or("");
        if let Some(m) = e.get("model") {
            if let Some(n) = m.strip_prefix('*') {
                let skip = cls.starts_with("trigger_")
                    || cls.contains("clip")
                    || cls == "func_areaportal"
                    || cls == "func_occluder"
                    || cls == "func_viscluster"
                    || cls == "func_precipitation"
                    || cls == "func_ladder"
                    || cls == "func_buyzone"
                    || cls == "func_bomb_target";
                if !skip {
                    if let Ok(i) = n.parse::<usize>() {
                        let o = Vec3::from(e.get("origin").and_then(|s| parse_vec3(s)).unwrap_or([0.0; 3]));
                        let fget = |k: &str, d: f32| e.get(k).and_then(|s| s.trim().parse::<f32>().ok()).unwrap_or(d);
                        let flags = e.get("spawnflags").and_then(|s| s.trim().parse::<i64>().ok()).unwrap_or(0);
                        let model_hulls = || -> Vec<Vec<Vec3>> {
                            bsp.model_brushes(i).into_iter().filter(|&bi| bsp.brushes[bi].contents & SOLIDISH != 0).map(brush_pts).filter(|p| p.len() >= 4).collect()
                        };
                        let kind = match cls {
                            "func_door" => {
                                let md = e.get("movedir").and_then(|s| parse_vec3(s)).unwrap_or([0.0; 3]);
                                let dir = angle_forward(md);
                                let mm = &bsp.models[i];
                                let size = Vec3::from(mm.maxs) - Vec3::from(mm.mins);
                                let dist = (dir.abs().dot(size) - fget("lip", 0.0)).max(0.0);
                                Some(ObjKind::Slide { dir, dist, speed: fget("speed", 100.0) })
                            }
                            "func_door_rotating" => {
                                let axis = if flags & 64 != 0 { Vec3::X } else if flags & 128 != 0 { Vec3::Y } else { Vec3::Z };
                                let mut ang = fget("distance", 90.0);
                                if flags & 2 != 0 {
                                    ang = -ang;
                                }
                                Some(ObjKind::Rotate { axis, angle: ang, speed: fget("speed", 100.0), away: flags & 16 == 0 })
                            }
                            "func_physbox" | "func_physbox_multiplayer" => Some(ObjKind::Prop),
                            _ => None,
                        };
                        let mut obj = 0u32;
                        if let Some(kind) = kind {
                            let hl = model_hulls();
                            let mass = if matches!(kind, ObjKind::Prop) { hull_mass(&hl) } else { 0.0 };
                            objects.push(Obj { kind, origin: o, rot: glam::Quat::IDENTITY, hulls: hl, mass });
                            obj = objects.len() as u32;
                        } else if !(cls == "func_illusionary" || (cls == "func_brush" && fget("Solidity", 0.0) == 1.0) || cls.starts_with("func_dust") || cls == "func_smokevolume") {
                            for h in model_hulls() {
                                hulls.push((h.into_iter().map(|q| q + o).collect(), false));
                            }
                        }
                        render_models.push((i, o, obj));
                    }
                }
            }
        }
    }

    let mut packer = Packer { width: 2048, x: 0, y: 0, row_h: 0 };
    struct LmFace {
        face: usize,
        x: u32,
        y: u32,
        w: u32,
        h: u32,
    }
    let mut lm_faces: Vec<LmFace> = Vec::new();
    let mut face_lm: HashMap<usize, usize> = HashMap::new();

    let sky_faces = bsp.skybox_faces();
    eprintln!("3d skybox faces: {}", sky_faces.len());
    let mut batches: HashMap<(u32, u32, u32, u32), Vec<u32>> = HashMap::new();
    let mut luxels: Vec<Luxel> = Vec::new();
    let mut lux_faces: Vec<LuxFace> = Vec::new();
    let mut vert_refl: Vec<[f32; 3]> = Vec::new();
    let mut water_fog: HashMap<u32, [f32; 12]> = HashMap::new();
    let mut vertices: Vec<Vertex> = Vec::new();

    for &(mi, origin, cur_obj) in &render_models {
        let Some(model) = bsp.models.get(mi) else { continue };
        for fi in model.first_face..model.first_face + model.num_faces {
            let fi = fi as usize;
            let f = &bsp.faces[fi];
            let in_skybox = mi == 0 && sky_faces.contains(&fi);
            if f.texinfo < 0 {
                continue;
            }
            let ti = &bsp.texinfos[f.texinfo as usize];
            if ti.flags & (SURF_NODRAW | SURF_SKY | SURF_SKY2D | SURF_HINT | SURF_SKIP) != 0 {
                continue;
            }
            let name = bsp.texname(ti).to_string();
            let lname = name.to_lowercase();
            if lname.starts_with("tools/") {
                continue;
            }
            let key = *mat_cache.entry(lname.clone()).or_insert_with(|| match load_mat(fs, &lname) {
                Some(m) if m.shader.contains("water") => {
                    let nt = m.normalmap.as_deref().map(|b| tc.get(b)).unwrap_or(0);
                    let fc = m.fogcolor.unwrap_or([0.02, 0.04, 0.05]);
                    let s1 = m.scroll1.unwrap_or([0.0; 2]);
                    let s2 = m.scroll2.unwrap_or([0.0; 2]);
                    water_fog.insert(nt, [fc[0], fc[1], fc[2], m.fogend.unwrap_or(256.0), m.fogstart.unwrap_or(0.0), m.refractamount.unwrap_or(0.0), m.reflectamount.unwrap_or(0.8), 0.0, s1[0], s1[1], s2[0], s2[1]]);
                    (nt, u32::MAX, MAT_WATER)
                }
                Some(m) => {
                    let t1 = m.basetexture.as_deref().map(|b| tc.get(b)).unwrap_or(0);
                    tc.add_surf(t1, &m);
                    let t2 = m.basetexture2.as_deref().map(|b| tc.get(b)).unwrap_or(u32::MAX);
                    let mut flags = 0;
                    if m.alphatest {
                        flags |= MAT_ALPHATEST;
                    }
                    if m.translucent {
                        flags |= MAT_TRANSLUCENT | MAT_ALPHATEST;
                    }
                    if m.unlit {
                        flags |= MAT_UNLIT;
                    }
                    let t2 = if m.shader.contains("worldvertextransition") { t2 } else { u32::MAX };
                    (t1, t2, flags)
                }
                None => {
                    tc.missing.push(format!("vmt:{}", lname));
                    (0, u32::MAX, 0)
                }
            });
            let mut flags = key.2;
            let mut key = key;
            if flags & MAT_WATER != 0 && in_skybox {
                key = (1, u32::MAX, MAT_UNLIT);
                flags = MAT_UNLIT;
            }
            if flags & MAT_WATER == 0 && (ti.flags & SURF_NOLIGHT != 0 || f.lightofs < 0) {
                flags |= MAT_UNLIT;
            }
            if in_skybox {
                flags |= MAT_SKYBOX;
            }
            let key = (key.0, key.1, flags);
            if in_skybox && std::env::var("SRCRENDER_SKYDBG").is_ok() {
                let vv = bsp.face_verts(f);
                let mut mn = [f32::MAX; 3];
                let mut mx = [f32::MIN; 3];
                for p in &vv {
                    for k in 0..3 {
                        mn[k] = mn[k].min(p[k]);
                        mx[k] = mx[k].max(p[k]);
                    }
                }
                eprintln!("skyface {} flags {:x} disp {} {:?} {:?}", lname, ti.flags, f.dispinfo, mn, mx);
            }

            let verts = bsp.face_verts(f);
            if verts.len() < 3 {
                continue;
            }
            let pl = &bsp.planes[f.plane as usize];
            let mut n = Vec3::from(pl.normal);
            if f.side != 0 {
                n = -n;
            }
            let wn = {
                let v0 = Vec3::from(verts[0]);
                let mut acc = Vec3::ZERO;
                for k in 1..verts.len() - 1 {
                    acc += (Vec3::from(verts[k]) - v0).cross(Vec3::from(verts[k + 1]) - v0);
                }
                -acc
            };
            if wn.dot(n) < 0.0 {
                n = -n;
            }
            let (tw, th) = if ti.texdata >= 0 {
                let td = &bsp.texdatas[ti.texdata as usize];
                (td.width.max(1) as f32, td.height.max(1) as f32)
            } else {
                (64.0, 64.0)
            };

            let lsize = 1.0 / Vec3::new(ti.lm_vecs[0][0], ti.lm_vecs[0][1], ti.lm_vecs[0][2]).length().max(1e-4);
            let refl = if ti.texdata >= 0 { bsp.texdatas[ti.texdata as usize].reflectivity } else { [0.5; 3] };
            let lm = if f.lightofs >= 0 && flags & MAT_UNLIT == 0 {
                let w = (f.lm_size[0] + 1) as u32;
                let h = (f.lm_size[1] + 1) as u32;
                let (x, y) = packer.place(w + 2, h + 2);
                lm_faces.push(LmFace { face: fi, x, y, w, h });
                face_lm.insert(fi, lm_faces.len() - 1);
                Some((x + 1, y + 1))
            } else {
                None
            };

            if f.dispinfo >= 0 {
                let di = &bsp.dispinfos[f.dispinfo as usize];
                if verts.len() != 4 {
                    continue;
                }
                let start = Vec3::from(di.start);
                let k0 = (0..4)
                    .min_by(|&a, &b| {
                        let da = (Vec3::from(verts[a]) - start).length_squared();
                        let db = (Vec3::from(verts[b]) - start).length_squared();
                        da.partial_cmp(&db).unwrap()
                    })
                    .unwrap();
                let c: Vec<Vec3> = (0..4).map(|i| Vec3::from(verts[(k0 + i) % 4])).collect();
                let ns = (1usize << di.power) + 1;
                let base = vertices.len() as u32;
                for y in 0..ns {
                    let ty = y as f32 / (ns - 1) as f32;
                    let e0 = c[0].lerp(c[1], ty);
                    let e1 = c[3].lerp(c[2], ty);
                    for x in 0..ns {
                        let tx = x as f32 / (ns - 1) as f32;
                        let flat = e0.lerp(e1, tx);
                        let dv = bsp.dispverts.get(di.vert_start as usize + y * ns + x).copied();
                        let (off, alpha) = dv.map(|d| (Vec3::from(d.vec) * d.dist, d.alpha / 255.0)).unwrap_or((Vec3::ZERO, 0.0));
                        let fp: [f32; 3] = flat.into();
                        let u = dot4(&ti.tex_vecs[0], fp) / tw;
                        let vv = dot4(&ti.tex_vecs[1], fp) / th;
                        let lmuv = match lm {
                            Some((ox, oy)) => [
                                ox as f32 + tx * f.lm_size[0] as f32 + 0.5,
                                oy as f32 + ty * f.lm_size[1] as f32 + 0.5,
                            ],
                            None => [-1.0, -1.0],
                        };
                        vert_refl.push(refl);
                        vertices.push(Vertex {
                            pos: (flat + off + origin).into(),
                            normal: [0.0; 3],
                            uv: [u, vv],
                            lmuv,
                            alpha,
                            luv: [-1.0, -1.0],
                        });
                    }
                }
                let mut tris: Vec<u32> = Vec::new();
                for y in 0..ns - 1 {
                    for x in 0..ns - 1 {
                        let i0 = base + (y * ns + x) as u32;
                        let i1 = i0 + 1;
                        let i2 = i0 + ns as u32;
                        let i3 = i2 + 1;
                        if (x + y) % 2 == 0 {
                            tris.extend_from_slice(&[i0, i2, i1, i1, i2, i3]);
                        } else {
                            tris.extend_from_slice(&[i0, i2, i3, i0, i3, i1]);
                        }
                    }
                }
                let mut acc = vec![Vec3::ZERO; ns * ns];
                for t in tris.chunks(3) {
                    let a = Vec3::from(vertices[t[0] as usize].pos);
                    let b = Vec3::from(vertices[t[1] as usize].pos);
                    let cc = Vec3::from(vertices[t[2] as usize].pos);
                    let fnrm = (b - a).cross(cc - a);
                    for &k in t {
                        acc[(k - base) as usize] += fnrm;
                    }
                }
                for (k, a) in acc.iter().enumerate() {
                    let mut nn = a.normalize_or(n);
                    if nn.dot(n) < 0.0 {
                        nn = -nn;
                    }
                    vertices[base as usize + k].normal = nn.into();
                }
                if let (Some((ox, oy)), false) = (lm, in_skybox) {
                    lux_faces.push(LuxFace {
                        ox,
                        oy,
                        w: (f.lm_size[0] + 1) as u32,
                        h: (f.lm_size[1] + 1) as u32,
                        lsize,
                        vstart: base as usize,
                        vend: vertices.len(),
                        kind: LuxKind::Disp { base, ns, n },
                    });
                }
                if mi == 0 && !in_skybox {
                    for t in tris.chunks(3) {
                        col_tris.push([Vec3::from(vertices[t[0] as usize].pos), Vec3::from(vertices[t[1] as usize].pos), Vec3::from(vertices[t[2] as usize].pos)]);
                    }
                }
                batches.entry((key.0, key.1, key.2, cur_obj)).or_default().extend_from_slice(&tris);
                continue;
            }

            let brush_lux = lm.map(|(ox, oy)| {
                let l0 = ti.lm_vecs[0];
                let l1 = ti.lm_vecs[1];
                let m = glam::Mat3::from_cols(Vec3::new(l0[0], l0[1], l0[2]), Vec3::new(l1[0], l1[1], l1[2]), n).transpose();
                let poly: Vec<glam::Vec2> = verts
                    .iter()
                    .map(|v| glam::Vec2::new(dot4(&l0, *v) - f.lm_mins[0] as f32, dot4(&l1, *v) - f.lm_mins[1] as f32))
                    .collect();
                (ox, oy, LuxKind::Brush {
                    poly,
                    minv: m.inverse(),
                    pd: n.dot(Vec3::from(verts[0])),
                    mins: f.lm_mins,
                    l0w: l0[3],
                    l1w: l1[3],
                    origin,
                    n,
                })
            });
            let base = vertices.len() as u32;
            for v in &verts {
                let u = dot4(&ti.tex_vecs[0], *v) / tw;
                let vv = dot4(&ti.tex_vecs[1], *v) / th;
                let lmuv = match lm {
                    Some((ox, oy)) => {
                        let s = dot4(&ti.lm_vecs[0], *v) - f.lm_mins[0] as f32;
                        let t = dot4(&ti.lm_vecs[1], *v) - f.lm_mins[1] as f32;
                        [ox as f32 + s + 0.5, oy as f32 + t + 0.5]
                    }
                    None => [-1.0, -1.0],
                };
                let p = Vec3::from(*v) + origin;
                vert_refl.push(refl);
                vertices.push(Vertex { pos: p.into(), normal: n.into(), uv: [u, vv], lmuv, alpha: 0.0, luv: [-1.0, -1.0] });
            }
            if let (Some((ox, oy, kind)), false) = (brush_lux, in_skybox) {
                lux_faces.push(LuxFace {
                    ox,
                    oy,
                    w: (f.lm_size[0] + 1) as u32,
                    h: (f.lm_size[1] + 1) as u32,
                    lsize,
                    vstart: base as usize,
                    vend: vertices.len(),
                    kind,
                });
            }
            let idx = batches.entry((key.0, key.1, key.2, cur_obj)).or_default();
            for i in 1..verts.len() as u32 - 1 {
                idx.extend_from_slice(&[base, base + i, base + i + 1]);
            }
        }
    }

    let brush_vert_end = vertices.len();
    let sky_area = bsp.skybox_area();
    let mut props: Vec<(String, [f32; 3], [f32; 3], i32, Option<[f32; 3]>, f32, String, u8, Option<usize>)> = bsp
        .static_props
        .iter()
        .map(|p| (p.model.clone(), p.origin, p.angles, p.skin, p.lighting_origin, p.scale, String::new(), p.solid, None))
        .collect();
    for (ei, e) in bsp.entities.iter().enumerate() {
        let cls = e.get("classname").map(|s| s.as_str()).unwrap_or("");
        if !cls.starts_with("prop_") {
            continue;
        }
        let Some(m) = e.get("model") else { continue };
        if !m.to_lowercase().ends_with(".mdl") {
            continue;
        }
        let o = e.get("origin").and_then(|s| parse_vec3(s)).unwrap_or([0.0; 3]);
        let a = e.get("angles").and_then(|s| parse_vec3(s)).unwrap_or([0.0; 3]);
        let skin = e.get("skin").and_then(|s| s.trim().parse().ok()).unwrap_or(0);
        let solid = e.get("solid").and_then(|s| s.trim().parse::<u8>().ok()).unwrap_or(6);
        props.push((m.clone(), o, a, skin, None, 1.0, cls.to_string(), solid, Some(ei)));
    }
    let mut model_cache: HashMap<String, Option<std::rc::Rc<mdl::Model>>> = HashMap::new();
    let mut prop_ok = 0;
    let mut prop_missing: Vec<String> = Vec::new();
    for (name, origin, angles, skin, light_o, scale, cls, solid, ent) in &props {
        let key = name.to_lowercase().replace('\\', "/");
        let model = model_cache
            .entry(key.clone())
            .or_insert_with(|| mdl::load(fs, &key).map(std::rc::Rc::new))
            .clone();
        let Some(model) = model else {
            prop_missing.push(key);
            continue;
        };
        prop_ok += 1;
        let rot = mdl::angle_matrix(*angles);
        let org = Vec3::from(*origin);
        let in_sky = sky_area > 0 && bsp.leaf_at(*origin).map(|l| bsp.leafs[l].area == sky_area).unwrap_or(false);
        if in_sky && std::env::var("SRCRENDER_SKYDBG").is_ok() {
            eprintln!("skyprop {} at {:?} ang {:?} scale {}", key, origin, angles, scale);
        }
        let lo: [f32; 3] = match light_o {
            Some(l) => *l,
            None => (org + rot * (model.illum * *scale)).into(),
        };
        let cube = [
            lo,
            [lo[0], lo[1], lo[2] - 12.0],
            [lo[0], lo[1], lo[2] + 12.0],
            [origin[0], origin[1], origin[2] + 4.0],
            [lo[0], lo[1], lo[2] - 32.0],
            [lo[0] + 16.0, lo[1], lo[2]],
            [lo[0] - 16.0, lo[1], lo[2]],
            [lo[0], lo[1] + 16.0, lo[2]],
            [lo[0], lo[1] - 16.0, lo[2]],
        ]
        .iter()
        .find_map(|q| bsp.ambient_at(*q))
        .unwrap_or([[0.25; 3]; 6]);
        if std::env::var("SRCRENDER_PROPDBG").is_ok() && prop_ok < 6 {
            eprintln!("prop {} at {:?} leaf {:?} amb {:?}", key, lo, bsp.leaf_at(lo).map(|l| (l, bsp.amb_index.get(l).copied(), bsp.leafs[l].contents)), cube[4]);
        }
        let mut cur_obj = 0u32;
        if !in_sky {
            let phy = crate::phy::load(fs, &key);
            let pieces: Vec<Vec<Vec3>> = match &phy {
                Some(ph) if !ph.pieces.is_empty() => ph.pieces.iter().map(|pc| pc.iter().map(|q| *q * *scale).collect()).collect(),
                _ => vec![model.verts.iter().map(|v| v.pos * *scale).collect()],
            };
            if std::env::var("SRCRENDER_PHYDBG").is_ok() && cls.starts_with("prop_physics") {
                let bb = |it: &mut dyn Iterator<Item = Vec3>| it.fold((Vec3::splat(1e9), Vec3::splat(-1e9)), |(a, b), p| (a.min(p), b.max(p)));
                let mb = bb(&mut model.verts.iter().map(|v| v.pos));
                let pb = bb(&mut pieces.iter().flatten().copied());
                eprintln!("phydbg {} mdl {:?} phy {:?} pieces {} mass {:?}", key, mb, pb, pieces.len(), phy.as_ref().map(|p| p.mass));
            }
            let ev = |k: &str, d: f32| ent.and_then(|i| bsp.entities[i].get(k)).and_then(|s| s.trim().parse::<f32>().ok()).unwrap_or(d);
            let kind = if cls.starts_with("prop_physics") {
                Some(ObjKind::Prop)
            } else if cls == "prop_door_rotating" {
                Some(ObjKind::Rotate { axis: Vec3::Z, angle: ev("distance", 90.0), speed: ev("speed", 100.0), away: true })
            } else {
                None
            };
            if let Some(kind) = kind {
                let mass = phy.as_ref().map(|p| p.mass).filter(|m| *m > 0.0).unwrap_or_else(|| hull_mass(&pieces));
                objects.push(Obj { kind, origin: org, rot: glam::Quat::from_mat3(&rot), hulls: pieces, mass });
                cur_obj = objects.len() as u32;
            } else if *solid != 0 {
                for pc in pieces {
                    hulls.push((pc.iter().map(|q| org + rot * *q).collect(), false));
                }
            }
        }
        let base = vertices.len() as u32;
        for v in &model.verts {
            let p = org + rot * (v.pos * *scale);
            let n = (rot * v.normal).normalize_or(Vec3::Z);
            let c = eval_cube(&cube, n.into());
            vertices.push(Vertex { pos: p.into(), normal: n.into(), uv: v.uv, lmuv: [c[0], c[1]], alpha: c[2], luv: [-1.0, -1.0] });
        }
        let fam = model.skins.get((*skin).max(0) as usize).or_else(|| model.skins.first());
        for mesh in &model.meshes {
            let ti = fam.and_then(|f| f.get(mesh.skinref).copied()).unwrap_or(mesh.skinref);
            let tname = model.textures.get(ti).cloned().unwrap_or_default().to_lowercase().replace('\\', "/");
            let mut found = None;
            let mut cds: Vec<String> = model.cdpaths.iter().map(|c| c.to_lowercase().replace('\\', "/")).collect();
            cds.push(String::new());
            for cd in &cds {
                let mut full = format!("{}/{}", cd, tname);
                while full.contains("//") {
                    full = full.replace("//", "/");
                }
                let full = full.trim_start_matches('/').to_string();
                if let Some(k) = mat_cache.get(&full) {
                    found = Some(*k);
                    break;
                }
                if let Some(k) = resolve_mat(fs, &mut tc, &full) {
                    mat_cache.insert(full, k);
                    found = Some(k);
                    break;
                }
            }
            if found.is_none() {
                prop_missing.push(format!("mat:{} cd {:?}", tname, model.cdpaths));
            }
            let (t1, t2, mut flags) = found.unwrap_or((0, u32::MAX, 0));
            if flags & MAT_UNLIT == 0 {
                flags |= MAT_VERTEXLIT;
            }
            if in_sky {
                flags |= MAT_SKYBOX;
            }
            let idx = batches.entry((t1, u32::MAX.min(t2), flags, cur_obj)).or_default();
            idx.extend(mesh.indices.iter().map(|i| base + i));
        }
    }
    prop_missing.sort();
    prop_missing.dedup();
    eprintln!("props: {} placed, {} models, {} missing {:?}", prop_ok, model_cache.len(), prop_missing.len(), &prop_missing[..prop_missing.len().min(6)]);

    let lm_w = packer.width;
    let lm_h = (packer.y + packer.row_h).max(1).next_power_of_two();
    let fill = |src: &Bsp, out: &mut Vec<f32>, sub: Option<&Bsp>| {
        for lf in &lm_faces {
            let f = &src.faces[lf.face];
            if f.lightofs < 0 {
                continue;
            }
            let sf = sub.map(|s| s.faces[lf.face]);
            for y in -1..=lf.h as i32 {
                for x in -1..=lf.w as i32 {
                    let cx = x.clamp(0, lf.w as i32 - 1) as usize;
                    let cy = y.clamp(0, lf.h as i32 - 1) as usize;
                    let li = cy * lf.w as usize + cx;
                    let Some(mut c) = src.face_luxel(f, li) else { continue };
                    if let (Some(s), Some(sf)) = (sub, sf) {
                        if let Some(b) = s.face_luxel(&sf, li) {
                            for k in 0..3 {
                                c[k] = (c[k] - b[k]).max(0.0);
                            }
                        }
                    }
                    let px = (lf.x as i32 + 1 + x) as usize;
                    let py = (lf.y as i32 + 1 + y) as usize;
                    let d = (py * lm_w as usize + px) * 4;
                    out[d..d + 3].copy_from_slice(&c);
                    out[d + 3] = 1.0;
                }
            }
        }
    };
    let mut lm_full = vec![0f32; (lm_w * lm_h * 4) as usize];
    fill(bsp, &mut lm_full, None);
    let lm_indirect = indirect_ref.and_then(|r| {
        if r.faces.len() != bsp.faces.len() {
            eprintln!("indirect ref face count differs, ignoring");
            return None;
        }
        let mut v = vec![0f32; (lm_w * lm_h * 4) as usize];
        fill(bsp, &mut v, Some(r));
        Some(v)
    });

    let want = live_density.max(1.0);
    let count = |d: f32| -> f64 {
        lux_faces
            .iter()
            .map(|lf| {
                let k = live_k(lf, d);
                let lw = ((lf.w - 1) as f32 * k).ceil() as f64 + 3.0;
                let lh = ((lf.h - 1) as f32 * k).ceil() as f64 + 3.0;
                lw * lh
            })
            .sum()
    };
    let mut dens = want;
    while count(dens) > 9.0e6 && dens < 64.0 {
        dens *= 1.25;
    }
    let mut live_packer = Packer { width: 4096, x: 0, y: 0, row_h: 0 };
    let sizes: Vec<(u32, u32, f32)> = lux_faces
        .iter()
        .map(|lf| {
            let k = live_k(lf, dens);
            let lw = ((lf.w - 1) as f32 * k).ceil() as u32 + 1;
            let lh = ((lf.h - 1) as f32 * k).ceil() as u32 + 1;
            (lw, lh, k)
        })
        .collect();
    let mut order: Vec<usize> = (0..sizes.len()).collect();
    order.sort_by_key(|&i| (std::cmp::Reverse(sizes[i].1), std::cmp::Reverse(sizes[i].0)));
    let mut placed: Vec<(u32, u32, u32, u32, f32)> = vec![(0, 0, 0, 0, 0.0); sizes.len()];
    for &i in &order {
        let (lw, lh, k) = sizes[i];
        let (x, y) = live_packer.place(lw + 2, lh + 2);
        placed[i] = (x + 1, y + 1, lw, lh, k);
    }
    let live_w = live_packer.width;
    let live_h = (live_packer.y + live_packer.row_h).max(1).next_multiple_of(64);
    let mut live_seed = vec![0f32; (live_w * live_h * 4) as usize];
    let bake_at = |x: f32, y: f32| -> [f32; 3] {
        let x0 = x.floor().clamp(0.0, (lm_w - 1) as f32);
        let y0 = y.floor().clamp(0.0, (lm_h - 1) as f32);
        let fx = (x - x0).clamp(0.0, 1.0);
        let fy = (y - y0).clamp(0.0, 1.0);
        let x1 = (x0 + 1.0).min((lm_w - 1) as f32);
        let y1 = (y0 + 1.0).min((lm_h - 1) as f32);
        let at = |xx: f32, yy: f32| {
            let d = ((yy as usize) * lm_w as usize + xx as usize) * 4;
            [lm_full[d], lm_full[d + 1], lm_full[d + 2]]
        };
        let (a, b, c, e) = (at(x0, y0), at(x1, y0), at(x0, y1), at(x1, y1));
        let mut o = [0f32; 3];
        for i in 0..3 {
            o[i] = (a[i] * (1.0 - fx) + b[i] * fx) * (1.0 - fy) + (c[i] * (1.0 - fx) + e[i] * fx) * fy;
        }
        o
    };
    let mut luxel_face: Vec<u32> = Vec::new();
    let mut face_info: Vec<[f32; 8]> = Vec::new();
    for (lf, &(lx, ly, lw, lh, k)) in lux_faces.iter().zip(placed.iter()) {
        let size = lf.lsize / k;
        let face_start = luxels.len();
        for by in -1..=lh as i32 {
            for bx in -1..=lw as i32 {
                let cx = bx.clamp(0, lw as i32 - 1) as f32;
                let cy = by.clamp(0, lh as i32 - 1) as f32;
                let (p, n, clamped) = lux_at(lf, &vertices, cx / k, cy / k);
                let ax = (lx as i32 + bx) as u32;
                let ay = (ly as i32 + by) as u32;
                luxels.push(Luxel { pos: p.into(), xy: ax | (ay << 16), n: n.into(), pad: if clamped { size * 0.25 } else { size } });
                let c = bake_at(lf.ox as f32 + cx / k, lf.oy as f32 + cy / k);
                let d = ((ay * live_w + ax) * 4) as usize;
                live_seed[d..d + 3].copy_from_slice(&c);
                live_seed[d + 3] = 1.0;
            }
        }
        let fi = face_info.len() as u32;
        let mut c = Vec3::ZERO;
        let mut nn = Vec3::ZERO;
        for l in &luxels[face_start..] {
            c += Vec3::from(l.pos);
            nn += Vec3::from(l.n);
        }
        let cnt = (luxels.len() - face_start).max(1) as f32;
        c /= cnt;
        let nn = nn.normalize_or(Vec3::Z);
        face_info.push([c.x, c.y, c.z, 0.0, nn.x, nn.y, nn.z, 0.0]);
        luxel_face.extend(std::iter::repeat(fi).take(luxels.len() - face_start));
        for v in vertices[lf.vstart..lf.vend].iter_mut() {
            let s = v.lmuv[0] - lf.ox as f32 - 0.5;
            let t = v.lmuv[1] - lf.oy as f32 - 0.5;
            v.luv = [(lx as f32 + s * k + 0.5) / live_w as f32, (ly as f32 + t * k + 0.5) / live_h as f32];
        }
    }
    eprintln!("live atlas {}x{} at {:.1} units/luxel, {} luxels", live_w, live_h, dens, luxels.len());
    for v in vertices[..brush_vert_end].iter_mut() {
        if v.lmuv[0] >= 0.0 {
            v.lmuv[0] /= lm_w as f32;
            v.lmuv[1] /= lm_h as f32;
        }
    }

    let mut keys: Vec<_> = batches.keys().cloned().collect();
    keys.sort_by_key(|k| (k.2 & MAT_SKYBOX, k.2 & MAT_TRANSLUCENT, k.0, k.1));
    let mut indices = Vec::new();
    let mut draws = Vec::new();
    for k in keys {
        let idx = &batches[&k];
        let wf = if k.2 & MAT_WATER != 0 { water_fog.get(&k.0).copied().unwrap_or([0.02, 0.04, 0.05, 256.0, 0.0, 0.0, 0.8, 0.0, 0.0, 0.0, 0.0, 0.0]) } else { [0.0; 12] };
        draws.push(Draw { obj: k.3, first: indices.len() as u32, count: idx.len() as u32, tex: k.0, tex2: k.1, flags: k.2, fog: [wf[0], wf[1], wf[2], wf[3]], water: [wf[4], wf[5], wf[6], wf[7]], scroll: [wf[8], wf[9], wf[10], wf[11]], surf: if k.2 & MAT_WATER != 0 { SURF_NONE } else { tc.surf.get(&k.0).copied().unwrap_or(SURF_NONE) } });
        indices.extend_from_slice(idx);
    }

    let mut lights = Vec::new();
    let mut sky_ambient = Vec3::ZERO;
    for wl in &bsp.worldlights {
        if wl.style >= 32 && wl.style < 255 && bsp.off_styles.contains(&(wl.style as u8)) {
            continue;
        }
        let color = Vec3::from(wl.intensity);
        let kind = match wl.kind {
            1 | 4 => LightKind::Point,
            2 => LightKind::Spot,
            3 => LightKind::Sun,
            0 => LightKind::Surface,
            5 => {
                sky_ambient += color;
                continue;
            }
            _ => continue,
        };
        let (mut c, mut l, mut q) = (wl.constant, wl.linear, wl.quadratic);
        if c == 0.0 && l == 0.0 && q == 0.0 {
            q = 1.0;
        }
        if kind == LightKind::Surface {
            c = 0.0;
            l = 0.0;
            q = 1.0;
        }
        if wl.kind == 4 {
            c = 0.0;
            l = 1.0;
            q = 0.0;
        }
        lights.push(Light {
            kind,
            pos: Vec3::from(wl.origin),
            dir: Vec3::from(wl.normal).normalize_or(Vec3::NEG_Z),
            color,
            atten: Vec3::new(c, l, q),
            stopdot: wl.stopdot,
            stopdot2: wl.stopdot2,
            exponent: wl.exponent,
            range: if kind == LightKind::Sun { 1e9 } else { light_range(color, c, l, q, wl.radius) },
            shadows: true,
            volumetric: true,
        });
    }

    let sun_spread = bsp
        .entities
        .iter()
        .find(|e| e.get("classname").map(|c| c == "light_environment").unwrap_or(false))
        .and_then(|e| e.get("SunSpreadAngle").and_then(|v| v.trim().parse::<f32>().ok()))
        .unwrap_or(0.0);
    let skyname = bsp
        .entities
        .iter()
        .find(|e| e.get("classname").map(|c| c == "worldspawn").unwrap_or(false))
        .and_then(|e| e.get("skyname").cloned())
        .unwrap_or_default();
    let mut sky_faces = None;
    if !skyname.is_empty() {
        let mut ids = [0u32; 6];
        let mut ok = true;
        for (k, suf) in ["rt", "lf", "bk", "ft", "up", "dn"].iter().enumerate() {
            let tex = vmt::load(fs, &format!("skybox/{}{}", skyname, suf)).and_then(|m| m.basetexture);
            match tex {
                Some(t) => {
                    let id = tc.get(&t);
                    if id == 0 {
                        ok = false;
                    }
                    ids[k] = id;
                }
                None => ok = false,
            }
        }
        eprintln!("skybox {}: {}", skyname, if ok { "loaded" } else { "missing faces" });
        if ok {
            sky_faces = Some(ids);
        }
    }
    let skypaint = bsp
        .entities
        .iter()
        .find(|e| e.get("classname").map(|c| c == "env_skypaint").unwrap_or(false))
        .map(|e| {
            let v3 = |k: &str, d: [f32; 3]| e.get(k).and_then(|s| parse_vec3(s)).map(Vec3::from).unwrap_or(Vec3::from(d));
            let f = |k: &str, d: f32| e.get(k).and_then(|s| s.trim().parse::<f32>().ok()).unwrap_or(d);
            let draw_stars = f("drawstars", 0.0) != 0.0;
            let stars = if draw_stars {
                e.get("startexture").map(|t| tc.get(t)).filter(|&i| i != 0)
            } else {
                None
            };
            SkyPaint {
                top: v3("topcolor", [0.2, 0.5, 1.0]),
                bottom: v3("bottomcolor", [0.8, 1.0, 1.0]),
                fadebias: f("fadebias", 1.0).max(0.01),
                duskscale: f("duskscale", 0.5),
                dusk: v3("duskcolor", [1.0, 0.2, 0.0]) * f("duskintensity", 1.0),
                sunnormal: v3("sunnormal", [0.4, 0.0, 0.01]).normalize_or(Vec3::Z),
                sunsize: f("sunsize", 2.0),
                suncolor: v3("suncolor", [0.2, 0.1, 0.0]),
                starfade: f("starfade", 1.5),
                starscale: f("starscale", 0.5).max(0.01),
                starspeed: f("starspeed", 0.01),
                stars,
            }
        });
    if skypaint.is_some() {
        eprintln!("env_skypaint found, clouds {:?}", skypaint.unwrap().stars);
    }
    let sky_cam = bsp
        .entities
        .iter()
        .find(|e| e.get("classname").map(|c| c == "sky_camera").unwrap_or(false))
        .and_then(|e| {
            let o = e.get("origin").and_then(|s| parse_vec3(s))?;
            let sc = e.get("scale").and_then(|s| s.trim().parse::<f32>().ok()).unwrap_or(16.0).max(1.0);
            Some((Vec3::from(o), sc))
        });
    let sky_fog = bsp
        .entities
        .iter()
        .find(|e| e.get("classname").map(|c| c == "sky_camera").unwrap_or(false))
        .filter(|e| e.get("fogenable").map(|v| v.trim() == "1").unwrap_or(false))
        .map(|e| {
            let f = |k: &str, d: f32| e.get(k).and_then(|s| s.trim().parse::<f32>().ok()).unwrap_or(d);
            let c = e.get("fogcolor").and_then(|s| parse_vec3(s)).unwrap_or([128.0; 3]);
            let lin = |v: f32| (v / 255.0).powf(2.2);
            let maxd = f("fogmaxdensity", 1.0);
            ([lin(c[0]), lin(c[1]), lin(c[2])], [f("fogstart", 0.0), f("fogend", 10000.0).max(1.0), if maxd > 0.0 { maxd } else { 1.0 }])
        });
    let mut spawn = (Vec3::new(0.0, 0.0, 64.0), 0.0);
    for e in &bsp.entities {
        let cls = e.get("classname").map(|s| s.as_str()).unwrap_or("");
        if cls == "info_player_start" || cls == "info_player_terrorist" || cls == "info_player_deathmatch" {
            if let Some(o) = e.get("origin").and_then(|s| parse_vec3(s)) {
                let yaw = e.get("angles").and_then(|s| parse_vec3(s)).map(|a| a[1]).unwrap_or(0.0);
                spawn = (Vec3::from(o) + Vec3::new(0.0, 0.0, 64.0), yaw);
                break;
            }
        }
    }

    let m0 = bsp.models.first().copied().unwrap_or(Model {
        mins: [-1000.0; 3],
        maxs: [1000.0; 3],
        origin: [0.0; 3],
        first_face: 0,
        num_faces: 0,
        headnode: 0,
    });

    let mut gmin = Vec3::splat(f32::MAX);
    let mut gmax = Vec3::splat(f32::MIN);
    for v in draws
        .iter()
        .filter(|d| d.flags & MAT_SKYBOX == 0)
        .flat_map(|d| indices[d.first as usize..(d.first + d.count) as usize].iter())
        .map(|&i| &vertices[i as usize])
    {
        gmin = gmin.min(Vec3::from(v.pos));
        gmax = gmax.max(Vec3::from(v.pos));
    }
    if !tc.missing.is_empty() {
        tc.missing.sort();
        tc.missing.dedup();
        eprintln!("missing {}: {:?}", tc.missing.len(), &tc.missing[..tc.missing.len().min(12)]);
    }
    eprintln!(
        "world: {} verts, {} tris, {} draws, {} textures, lightmap {}x{}, {} lights",
        vertices.len(),
        indices.len() / 3,
        draws.len(),
        tc.textures.len(),
        lm_w,
        lm_h,
        lights.len()
    );

    World {
        vertices,
        indices,
        draws,
        objects,
        hulls,
        col_tris,
        occluders,
        textures: tc.textures,
        lm_size: (lm_w, lm_h),
        live_size: (live_w, live_h),
        linear: tc.surf.values().map(|v| v[0]).filter(|&b| b != u32::MAX).collect(),
        lm_full,
        lm_indirect,
        live_seed,
        luxels,
        luxel_face,
        face_info,
        vert_refl,
        lights,
        sky_ambient,
        sun_spread,
        sky_faces,
        skypaint,
        sky_cam,
        sky_fog,
        spawn,
        mins: if gmin.x <= gmax.x { gmin } else { Vec3::from(m0.mins) },
        maxs: if gmin.x <= gmax.x { gmax } else { Vec3::from(m0.maxs) },
    }
}

fn load_mat(fs: &GameFs, name: &str) -> Option<vmt::Material> {
    if let Some(m) = vmt::load(fs, name) {
        return Some(m);
    }
    let rest = name.strip_prefix("maps/")?.split_once('/')?.1;
    let mut s = rest.trim_end_matches("_wvt_patch").to_string();
    let parts: Vec<&str> = s.rsplitn(4, '_').collect();
    if parts.len() == 4 && parts[..3].iter().all(|p| p.parse::<f32>().is_ok()) {
        s = parts[3].to_string();
    }
    vmt::load(fs, &s)
}

fn resolve_mat(fs: &GameFs, tc: &mut TexCache, lname: &str) -> Option<(u32, u32, u32)> {
    let m = load_mat(fs, lname)?;
    if m.shader.contains("water") {
        return Some((1, u32::MAX, MAT_UNLIT));
    }
    let t1 = m.basetexture.as_deref().map(|b| tc.get(b)).unwrap_or(2);
    tc.add_surf(t1, &m);
    let t2 = m.basetexture2.as_deref().map(|b| tc.get(b)).unwrap_or(u32::MAX);
    let mut flags = 0;
    if m.basetexture.is_none() {
        flags |= MAT_TRANSLUCENT | MAT_ALPHATEST;
    }
    if m.alphatest {
        flags |= MAT_ALPHATEST;
    }
    if m.translucent {
        flags |= MAT_TRANSLUCENT | MAT_ALPHATEST;
    }
    if m.unlit {
        flags |= MAT_UNLIT;
    }
    let t2 = if m.shader.contains("worldvertextransition") { t2 } else { u32::MAX };
    Some((t1, t2, flags))
}
