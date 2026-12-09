use crate::fs::GameFs;

#[derive(Clone, Debug)]
pub enum Kv {
    Str(String),
    Block(Vec<(String, Kv)>),
}

fn tokenize(text: &str) -> Vec<String> {
    let b = text.as_bytes();
    let mut out = Vec::new();
    let mut i = 0;
    while i < b.len() {
        let c = b[i];
        if c.is_ascii_whitespace() {
            i += 1;
        } else if c == b'/' && i + 1 < b.len() && b[i + 1] == b'/' {
            while i < b.len() && b[i] != b'\n' {
                i += 1;
            }
        } else if c == b'{' || c == b'}' {
            out.push((c as char).to_string());
            i += 1;
        } else if c == b'"' {
            let s = i + 1;
            let mut e = s;
            while e < b.len() && b[e] != b'"' {
                e += 1;
            }
            out.push(String::from_utf8_lossy(&b[s..e]).into_owned());
            i = e + 1;
        } else {
            let s = i;
            while i < b.len() && !b[i].is_ascii_whitespace() && b[i] != b'{' && b[i] != b'}' && b[i] != b'"' {
                i += 1;
            }
            out.push(String::from_utf8_lossy(&b[s..i]).into_owned());
        }
    }
    out
}

fn parse_block(t: &[String], p: &mut usize) -> Vec<(String, Kv)> {
    let mut out = Vec::new();
    while *p < t.len() {
        if t[*p] == "}" {
            *p += 1;
            break;
        }
        let key = t[*p].to_lowercase();
        *p += 1;
        if *p >= t.len() {
            break;
        }
        if t[*p] == "{" {
            *p += 1;
            out.push((key, Kv::Block(parse_block(t, p))));
        } else {
            out.push((key, Kv::Str(t[*p].clone())));
            *p += 1;
        }
    }
    out
}

pub fn parse(text: &str) -> Vec<(String, Kv)> {
    let t = tokenize(text);
    let mut p = 0;
    parse_block(&t, &mut p)
}

#[derive(Clone, Debug, Default)]
pub struct Material {
    pub shader: String,
    pub basetexture: Option<String>,
    pub basetexture2: Option<String>,
    pub bumpmap: Option<String>,
    pub alphatest: bool,
    pub translucent: bool,
    pub nocull: bool,
    pub unlit: bool,
    pub selfillum: bool,
    pub normalmap: Option<String>,
    pub fogcolor: Option<[f32; 3]>,
    pub fogend: Option<f32>,
    pub fogstart: Option<f32>,
    pub refractamount: Option<f32>,
    pub reflectamount: Option<f32>,
    pub scroll1: Option<[f32; 2]>,
    pub scroll2: Option<[f32; 2]>,
    pub phong: bool,
    pub phongexponent: Option<f32>,
    pub phongboost: Option<f32>,
    pub ssbump: bool,
    pub envmap: bool,
    pub base_mask: bool,
    pub bump_mask: bool,
}

fn get<'a>(b: &'a [(String, Kv)], k: &str) -> Option<&'a str> {
    b.iter().rev().find_map(|(kk, v)| match v {
        Kv::Str(s) if kk == k => Some(s.as_str()),
        _ => None,
    })
}

fn vec2(s: &str) -> Option<[f32; 2]> {
    let v: Vec<f32> = s
        .trim_matches(|c| c == '[' || c == ']' || c == '{' || c == '}' || c == ' ')
        .split_whitespace()
        .filter_map(|t| t.parse().ok())
        .collect();
    if v.len() >= 2 {
        Some([v[0], v[1]])
    } else {
        None
    }
}

fn flag(b: &[(String, Kv)], k: &str) -> bool {
    get(b, k).map(|s| s.trim() != "0" && !s.trim().is_empty()).unwrap_or(false)
}

fn load_block(fs: &GameFs, path: &str, depth: u32) -> Option<(String, Vec<(String, Kv)>)> {
    if depth > 4 {
        return None;
    }
    let data = fs.read(path)?;
    let text = String::from_utf8_lossy(&data);
    let root = parse(&text);
    let (shader, body) = root.into_iter().find_map(|(k, v)| match v {
        Kv::Block(b) => Some((k, b)),
        _ => None,
    })?;
    if shader == "patch" {
        let inc = get(&body, "include")?.to_string();
        let (s, mut base) = load_block(fs, &inc, depth + 1)?;
        for (k, v) in &body {
            if k == "replace" || k == "insert" {
                if let Kv::Block(items) = v {
                    merge(&mut base, items);
                }
            }
        }
        return Some((s, base));
    }
    Some((shader, body))
}

fn merge(base: &mut Vec<(String, Kv)>, items: &[(String, Kv)]) {
    for (ik, iv) in items {
        let existing = base.iter_mut().find(|(bk, _)| bk == ik);
        match (existing, iv) {
            (Some((_, Kv::Block(bb))), Kv::Block(ib)) => merge(bb, ib),
            (Some(e), _) => e.1 = iv.clone(),
            (None, _) => base.push((ik.clone(), iv.clone())),
        }
    }
}

fn flatten(shader: &str, body: Vec<(String, Kv)>) -> Vec<(String, Kv)> {
    let mut out: Vec<(String, Kv)> = Vec::new();
    let mut late: Vec<(String, Kv)> = Vec::new();
    for (k, v) in body {
        match &v {
            Kv::Block(b) => {
                let take = k.starts_with(">=dx9")
                    || k == "dx9"
                    || k.starts_with("gpu>=")
                    || k == format!("{}_dx9", shader)
                    || k == format!("{}_hdr_dx9", shader)
                    || k == ">dx80";
                if take {
                    late.extend(b.iter().filter(|(_, x)| matches!(x, Kv::Str(_))).cloned());
                }
                out.push((k, v));
            }
            _ => out.push((k, v)),
        }
    }
    out.extend(late);
    out
}

pub fn load(fs: &GameFs, name: &str) -> Option<Material> {
    let n = name.to_lowercase().replace('\\', "/");
    let path = if n.starts_with("materials/") { n.clone() } else { format!("materials/{}", n) };
    let path = if path.ends_with(".vmt") { path } else { format!("{}.vmt", path) };
    let (shader, b) = load_block(fs, &path, 0)?;
    let b = flatten(&shader, b);
    Some(Material {
        unlit: shader.contains("unlit"),
        shader,
        basetexture: get(&b, "$basetexture").map(|s| s.to_string()),
        basetexture2: get(&b, "$basetexture2").map(|s| s.to_string()),
        bumpmap: get(&b, "$bumpmap").map(|s| s.to_string()),
        alphatest: flag(&b, "$alphatest"),
        translucent: flag(&b, "$translucent"),
        nocull: flag(&b, "$nocull"),
        selfillum: flag(&b, "$selfillum"),
        normalmap: get(&b, "$normalmap").or_else(|| get(&b, "$bumpmap")).map(|s| s.to_string()),
        fogcolor: get(&b, "srgb?$fogcolor").or_else(|| get(&b, "$fogcolor")).and_then(|s| {
            let v: Vec<f32> = s.trim_matches(|c| c == '{' || c == '}' || c == '[' || c == ']' || c == ' ').split_whitespace().filter_map(|t| t.parse().ok()).collect();
            if v.len() < 3 {
                return None;
            }
            let sc = if v.iter().any(|x| *x > 1.0) { 1.0 / 255.0 } else { 1.0 };
            Some([(v[0] * sc).powf(2.2), (v[1] * sc).powf(2.2), (v[2] * sc).powf(2.2)])
        }),
        fogend: get(&b, "$fogend").and_then(|s| s.trim().parse().ok()),
        fogstart: get(&b, "$fogstart").and_then(|s| s.trim().parse().ok()),
        refractamount: get(&b, "$refractamount").and_then(|s| s.trim().parse().ok()),
        reflectamount: get(&b, "$reflectamount").and_then(|s| s.trim().parse().ok()),
        scroll1: get(&b, "$scroll1").and_then(vec2),
        scroll2: get(&b, "$scroll2").and_then(vec2),
        phong: flag(&b, "$phong"),
        phongexponent: get(&b, "$phongexponent").and_then(|s| s.trim().parse().ok()),
        phongboost: get(&b, "$phongboost").and_then(|s| s.trim().parse().ok()),
        ssbump: flag(&b, "$ssbump"),
        envmap: get(&b, "$envmap").is_some(),
        base_mask: flag(&b, "$basealphaenvmapmask") || flag(&b, "$basemapalphaphongmask"),
        bump_mask: flag(&b, "$normalmapalphaenvmapmask"),
    })
}
