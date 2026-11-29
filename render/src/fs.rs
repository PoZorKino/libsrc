use crate::vpk::Vpk;
use crate::zip::Zip;
use std::path::{Path, PathBuf};

pub struct GameFs {
    pak: Option<Zip>,
    loose: Vec<PathBuf>,
    vpks: Vec<Vpk>,
}

impl GameFs {
    pub fn new(game_root: &Path, pakfile: Vec<u8>) -> GameFs {
        let pak = if pakfile.is_empty() { None } else { Some(Zip::parse(pakfile)) };
        let gm = game_root.join("garrysmod");
        let se = game_root.join("sourceengine");
        let loose = vec![gm.clone()];
        let mut vpks = Vec::new();
        let mut candidates = vec![
            gm.join("garrysmod_dir.vpk"),
            se.join("hl2_textures_dir.vpk"),
            se.join("hl2_misc_dir.vpk"),
            se.join("content_hl2_dir.vpk"),
            se.join("content_cstrike_dir.vpk"),
            gm.join("fallbacks_dir.vpk"),
        ];
        if let Ok(rd) = std::fs::read_dir(&se) {
            for e in rd.flatten() {
                let p = e.path();
                let n = p.file_name().unwrap().to_string_lossy().to_lowercase();
                if n.ends_with("_dir.vpk") && !n.contains("sound") && !candidates.contains(&p) {
                    candidates.push(p);
                }
            }
        }
        for c in candidates {
            if c.exists() {
                match Vpk::open(&c) {
                    Ok(v) => vpks.push(v),
                    Err(e) => eprintln!("vpk {:?}: {}", c, e),
                }
            }
        }
        eprintln!(
            "fs: {} vpks, pak {} files",
            vpks.len(),
            pak.as_ref().map(|z| z.len()).unwrap_or(0)
        );
        GameFs { pak, loose, vpks }
    }

    pub fn read(&self, path: &str) -> Option<Vec<u8>> {
        let p = path.to_lowercase().replace('\\', "/");
        let p = p.trim_start_matches('/');
        if let Some(z) = &self.pak {
            if let Some(d) = z.read(p) {
                return Some(d);
            }
        }
        for l in &self.loose {
            let f = l.join(p);
            if f.is_file() {
                if let Ok(d) = std::fs::read(&f) {
                    return Some(d);
                }
            }
        }
        for v in &self.vpks {
            if v.contains(p) {
                if let Some(d) = v.read(p) {
                    return Some(d);
                }
            }
        }
        None
    }
}
