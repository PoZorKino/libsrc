use crate::bsp::{rd_f32, rd_i16, rd_i32, rd_u16, rd_vec3};
use crate::fs::GameFs;
use glam::Vec3;

#[derive(Clone, Copy)]
pub struct MVert {
    pub pos: Vec3,
    pub normal: Vec3,
    pub uv: [f32; 2],
}

pub struct MMesh {
    pub skinref: usize,
    pub indices: Vec<u32>,
}

pub struct Model {
    pub illum: Vec3,
    pub textures: Vec<String>,
    pub cdpaths: Vec<String>,
    pub skins: Vec<Vec<usize>>,
    pub verts: Vec<MVert>,
    pub meshes: Vec<MMesh>,
}

fn cstr(b: &[u8], o: usize) -> String {
    if o >= b.len() {
        return String::new();
    }
    let mut e = o;
    while e < b.len() && b[e] != 0 {
        e += 1;
    }
    String::from_utf8_lossy(&b[o..e]).into_owned()
}

fn ok(b: &[u8], o: usize, n: usize) -> bool {
    o.checked_add(n).map(|e| e <= b.len()).unwrap_or(false)
}

fn vvd_verts(v: &[u8]) -> Option<Vec<MVert>> {
    if !ok(v, 0, 64) || &v[0..4] != b"IDSV" {
        return None;
    }
    let n_lod0 = rd_i32(v, 16) as usize;
    let n_fix = rd_i32(v, 48) as usize;
    let fix_start = rd_i32(v, 52) as usize;
    let data = rd_i32(v, 56) as usize;
    let read = |i: usize| -> Option<MVert> {
        let o = data + i * 48;
        if !ok(v, o, 48) {
            return None;
        }
        Some(MVert {
            pos: Vec3::from(rd_vec3(v, o + 16)),
            normal: Vec3::from(rd_vec3(v, o + 28)),
            uv: [rd_f32(v, o + 40), rd_f32(v, o + 44)],
        })
    };
    let mut out = Vec::with_capacity(n_lod0);
    if n_fix == 0 {
        for i in 0..n_lod0 {
            out.push(read(i)?);
        }
    } else {
        for f in 0..n_fix {
            let o = fix_start + f * 12;
            if !ok(v, o, 12) {
                return None;
            }
            let lod = rd_i32(v, o);
            let src = rd_i32(v, o + 4) as usize;
            let num = rd_i32(v, o + 8) as usize;
            if lod >= 0 {
                for i in src..src + num {
                    out.push(read(i)?);
                }
            }
        }
    }
    Some(out)
}

pub fn load(fs: &GameFs, path: &str) -> Option<Model> {
    let path = path.to_lowercase().replace('\\', "/");
    let m = fs.read(&path)?;
    if !ok(&m, 0, 240) || &m[0..4] != b"IDST" {
        return None;
    }
    let version = rd_i32(&m, 4);
    let base = path.trim_end_matches(".mdl");
    let vvd = fs.read(&format!("{}.vvd", base))?;
    let vtx = fs
        .read(&format!("{}.dx90.vtx", base))
        .or_else(|| fs.read(&format!("{}.vtx", base)))
        .or_else(|| fs.read(&format!("{}.dx80.vtx", base)))?;
    let verts = vvd_verts(&vvd)?;

    let num_tex = rd_i32(&m, 204) as usize;
    let tex_idx = rd_i32(&m, 208) as usize;
    let num_cd = rd_i32(&m, 212) as usize;
    let cd_idx = rd_i32(&m, 216) as usize;
    let num_skinref = rd_i32(&m, 220) as usize;
    let num_fam = rd_i32(&m, 224) as usize;
    let skin_idx = rd_i32(&m, 228) as usize;
    let num_bp = rd_i32(&m, 232) as usize;
    let bp_idx = rd_i32(&m, 236) as usize;

    let mut textures = Vec::new();
    for i in 0..num_tex.min(1024) {
        let o = tex_idx + i * 64;
        if !ok(&m, o, 64) {
            break;
        }
        textures.push(cstr(&m, o + rd_i32(&m, o) as usize));
    }
    let mut cdpaths = Vec::new();
    for i in 0..num_cd.min(64) {
        let o = cd_idx + i * 4;
        if !ok(&m, o, 4) {
            break;
        }
        cdpaths.push(cstr(&m, rd_i32(&m, o) as usize));
    }
    let mut skins = Vec::new();
    for f in 0..num_fam.min(64) {
        let mut row = Vec::new();
        for r in 0..num_skinref {
            let o = skin_idx + (f * num_skinref + r) * 2;
            if !ok(&m, o, 2) {
                break;
            }
            row.push(rd_i16(&m, o).max(0) as usize);
        }
        skins.push(row);
    }

    let sg_size = if version >= 49 { 33 } else { 25 };
    if !ok(&vtx, 0, 36) {
        return None;
    }
    let vtx_bp_count = rd_i32(&vtx, 28) as usize;
    let vtx_bp_off = rd_i32(&vtx, 32) as usize;
    let mut meshes = Vec::new();

    for bp in 0..num_bp.min(vtx_bp_count) {
        let mbp = bp_idx + bp * 16;
        let vbp = vtx_bp_off + bp * 8;
        if !ok(&m, mbp, 16) || !ok(&vtx, vbp, 8) {
            break;
        }
        let m_models = rd_i32(&m, mbp + 4) as usize;
        let m_model_idx = rd_i32(&m, mbp + 12) as usize;
        let v_models = rd_i32(&vtx, vbp) as usize;
        let v_model_off = rd_i32(&vtx, vbp + 4) as usize;
        if m_models == 0 || v_models == 0 {
            continue;
        }
        let mm = mbp + m_model_idx;
        let vm = vbp + v_model_off;
        if !ok(&m, mm, 148) || !ok(&vtx, vm, 8) {
            continue;
        }
        let n_meshes = rd_i32(&m, mm + 72) as usize;
        let mesh_idx = rd_i32(&m, mm + 76) as usize;
        let model_start = rd_i32(&m, mm + 84) as usize / 48;
        let v_lods = rd_i32(&vtx, vm) as usize;
        let v_lod_off = rd_i32(&vtx, vm + 4) as usize;
        if v_lods == 0 {
            continue;
        }
        let vl = vm + v_lod_off;
        if !ok(&vtx, vl, 12) {
            continue;
        }
        let v_meshes = rd_i32(&vtx, vl) as usize;
        let v_mesh_off = rd_i32(&vtx, vl + 4) as usize;
        for k in 0..n_meshes.min(v_meshes) {
            let mmesh = mm + mesh_idx + k * 116;
            let vmesh = vl + v_mesh_off + k * 9;
            if !ok(&m, mmesh, 116) || !ok(&vtx, vmesh, 9) {
                break;
            }
            let material = rd_i32(&m, mmesh).max(0) as usize;
            let vert_off = rd_i32(&m, mmesh + 12).max(0) as usize;
            let n_sg = rd_i32(&vtx, vmesh) as usize;
            let sg_off = rd_i32(&vtx, vmesh + 4) as usize;
            let mut idx = Vec::new();
            for g in 0..n_sg {
                let sg = vmesh + sg_off + g * sg_size;
                if !ok(&vtx, sg, sg_size) {
                    break;
                }
                let n_v = rd_i32(&vtx, sg) as usize;
                let v_off = rd_i32(&vtx, sg + 4) as usize;
                let n_i = rd_i32(&vtx, sg + 8) as usize;
                let i_off = rd_i32(&vtx, sg + 12) as usize;
                let n_s = rd_i32(&vtx, sg + 16) as usize;
                let s_off = rd_i32(&vtx, sg + 20) as usize;
                let vid = |i: usize| -> Option<u32> {
                    if i >= n_v {
                        return None;
                    }
                    let o = sg + v_off + i * 9;
                    if !ok(&vtx, o, 9) {
                        return None;
                    }
                    let orig = rd_u16(&vtx, o + 4) as usize;
                    let g = model_start + vert_off + orig;
                    if g < verts.len() {
                        Some(g as u32)
                    } else {
                        None
                    }
                };
                let ind = |i: usize| -> Option<usize> {
                    if i >= n_i {
                        return None;
                    }
                    let o = sg + i_off + i * 2;
                    if !ok(&vtx, o, 2) {
                        return None;
                    }
                    Some(rd_u16(&vtx, o) as usize)
                };
                let mut push_tri = |a: usize, b: usize, c: usize, idx: &mut Vec<u32>| {
                    if let (Some(a), Some(b), Some(c)) = (vid(a), vid(b), vid(c)) {
                        idx.extend_from_slice(&[a, b, c]);
                    }
                };
                let mut handled = false;
                for s in 0..n_s {
                    let so = sg + s_off + s * 27;
                    if !ok(&vtx, so, 27) {
                        break;
                    }
                    let sn = rd_i32(&vtx, so) as usize;
                    let si = rd_i32(&vtx, so + 4) as usize;
                    let flags = vtx[so + 18];
                    handled = true;
                    if flags & 2 != 0 {
                        for t in 0..sn.saturating_sub(2) {
                            let (a, b, c) = (ind(si + t), ind(si + t + 1), ind(si + t + 2));
                            if let (Some(a), Some(b), Some(c)) = (a, b, c) {
                                if t % 2 == 0 {
                                    push_tri(a, b, c, &mut idx);
                                } else {
                                    push_tri(b, a, c, &mut idx);
                                }
                            }
                        }
                    } else {
                        for t in (0..sn).step_by(3) {
                            if let (Some(a), Some(b), Some(c)) = (ind(si + t), ind(si + t + 1), ind(si + t + 2)) {
                                push_tri(a, b, c, &mut idx);
                            }
                        }
                    }
                }
                if !handled {
                    for t in (0..n_i).step_by(3) {
                        if let (Some(a), Some(b), Some(c)) = (ind(t), ind(t + 1), ind(t + 2)) {
                            push_tri(a, b, c, &mut idx);
                        }
                    }
                }
            }
            if !idx.is_empty() {
                meshes.push(MMesh { skinref: material, indices: idx });
            }
        }
    }
    if meshes.is_empty() {
        return None;
    }
    Some(Model { illum: Vec3::from(rd_vec3(&m, 92)), textures, cdpaths, skins, verts, meshes })
}

pub fn angle_matrix(a: [f32; 3]) -> glam::Mat3 {
    let (sp, cp) = a[0].to_radians().sin_cos();
    let (sy, cy) = a[1].to_radians().sin_cos();
    let (sr, cr) = a[2].to_radians().sin_cos();
    glam::Mat3::from_cols(
        Vec3::new(cp * cy, cp * sy, -sp),
        Vec3::new(sr * sp * cy - cr * sy, sr * sp * sy + cr * cy, sr * cp),
        Vec3::new(cr * sp * cy + sr * sy, cr * sp * sy - sr * cy, cr * cp),
    )
}
