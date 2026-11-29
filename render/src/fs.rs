use crate::gma::{self, Gma};
use crate::vpk::Vpk;
use crate::zip::Zip;
use std::path::{Path, PathBuf};
use std::time::Instant;

pub enum Source {
    Loose(PathBuf),
    Vpk(Vpk),
    Gma(Gma),
}

pub struct GameFs {
    pak: Option<Zip>,
    sources: Vec<Source>,
}

pub struct Content {
    pub gmod_vpks: Vec<Vpk>,
    pub gmod_loose: Vec<PathBuf>,
    pub workshop: Vec<Gma>,
    pub addon_dirs: Vec<PathBuf>,
    pub extra_loose: Vec<PathBuf>,
    pub extra_vpks: Vec<Vpk>,
}

fn open_vpks(dir: &Path, out: &mut Vec<Vpk>) {
    let Ok(rd) = std::fs::read_dir(dir) else { return };
    let mut paths: Vec<PathBuf> = rd.flatten().map(|e| e.path()).collect();
    paths.sort();
    for p in paths {
        let n = p.file_name().unwrap().to_string_lossy().to_lowercase();
        if !n.ends_with("_dir.vpk") || n.contains("sound") || n.contains("_vo_") || n.contains("voice") {
            continue;
        }
        if let Ok(v) = Vpk::open(&p) {
            out.push(v);
        }
    }
}

fn library_paths(game_root: &Path) -> Vec<PathBuf> {
    let mut vdfs = vec![PathBuf::from(r"C:\Program Files (x86)\Steam\steamapps\libraryfolders.vdf")];
    if let Some(steamapps) = game_root.parent().and_then(|p| p.parent()) {
        vdfs.push(steamapps.join("libraryfolders.vdf"));
    }
    let mut libs: Vec<PathBuf> = Vec::new();
    for v in vdfs {
        let Ok(text) = std::fs::read_to_string(&v) else { continue };
        for line in text.lines() {
            let t = line.trim();
            if let Some(rest) = t.strip_prefix("\"path\"") {
                let p = rest.trim().trim_matches('"').replace("\\\\", "\\");
                let pb = PathBuf::from(p);
                if !libs.contains(&pb) {
                    libs.push(pb);
                }
            }
        }
    }
    libs
}

fn mount_cfg(game_root: &Path) -> Vec<PathBuf> {
    let Ok(text) = std::fs::read_to_string(game_root.join("garrysmod/cfg/mount.cfg")) else { return vec![] };
    let mut out = Vec::new();
    for line in text.lines() {
        let t = line.trim();
        if t.starts_with("//") {
            continue;
        }
        let parts: Vec<&str> = t.split('"').filter(|s| !s.trim().is_empty()).collect();
        if parts.len() >= 2 {
            let p = PathBuf::from(parts[1]);
            if p.is_dir() {
                out.push(p);
            }
        }
    }
    out
}

impl Content {
    pub fn scan(game_root: &Path, other_games: bool) -> Content {
        let t = Instant::now();
        let gm = game_root.join("garrysmod");
        let se = game_root.join("sourceengine");
        let mut gmod_vpks = Vec::new();
        for p in [gm.join("garrysmod_dir.vpk"), gm.join("fallbacks_dir.vpk")] {
            if let Ok(v) = Vpk::open(&p) {
                gmod_vpks.push(v);
            }
        }
        open_vpks(&se, &mut gmod_vpks);

        let mut gma_paths: Vec<PathBuf> = Vec::new();
        let mut bins: Vec<PathBuf> = Vec::new();
        let mut addon_dirs = Vec::new();
        if let Ok(rd) = std::fs::read_dir(gm.join("addons")) {
            for e in rd.flatten() {
                let p = e.path();
                if p.is_dir() {
                    addon_dirs.push(p);
                } else if p.extension().map(|x| x.eq_ignore_ascii_case("gma")).unwrap_or(false) {
                    gma_paths.push(p);
                }
            }
        }
        if let Some(steamapps) = game_root.parent().and_then(|p| p.parent()) {
            if let Ok(rd) = std::fs::read_dir(steamapps.join("workshop/content/4000")) {
                for e in rd.flatten() {
                    if let Ok(inner) = std::fs::read_dir(e.path()) {
                        for f in inner.flatten() {
                            let p = f.path();
                            match p.extension().map(|x| x.to_string_lossy().to_lowercase()).as_deref() {
                                Some("gma") => gma_paths.push(p),
                                Some("bin") => bins.push(p),
                                _ => {}
                            }
                        }
                    }
                }
            }
        }
        let fresh: Vec<&PathBuf> = bins
            .iter()
            .filter(|b| {
                let id = b.parent().and_then(|p| p.file_name()).map(|s| s.to_string_lossy().to_string()).unwrap_or_default();
                let stem = b.file_stem().map(|s| s.to_string_lossy().to_string()).unwrap_or_default();
                let c = gma::cache_dir().join(format!("{}_{}.gma", id, stem));
                !c.exists() && !c.with_extension("bad").exists()
            })
            .collect();
        if !fresh.is_empty() {
            eprintln!("unpacking {} legacy workshop .bin into {:?} (one time)", fresh.len(), gma::cache_dir());
        }
        for b in &bins {
            match gma::unpack_bin(b) {
                Ok(p) => gma_paths.push(p),
                Err(_) => {}
            }
        }
        let mut workshop = Vec::new();
        for p in &gma_paths {
            match Gma::open(p) {
                Ok(g) => workshop.push(g),
                Err(e) => eprintln!("bad gma {:?}: {}", p, e),
            }
        }

        let mut extra_loose = Vec::new();
        let mut extra_vpks = Vec::new();
        for p in mount_cfg(game_root) {
            open_vpks(&p, &mut extra_vpks);
            extra_loose.push(p);
        }
        let mut games = Vec::new();
        if other_games {
            for lib in library_paths(game_root) {
                let Ok(rd) = std::fs::read_dir(lib.join("steamapps/common")) else { continue };
                for g in rd.flatten() {
                    let gp = g.path();
                    if gp == game_root {
                        continue;
                    }
                    let Ok(sub) = std::fs::read_dir(&gp) else { continue };
                    for s in sub.flatten() {
                        let sp = s.path();
                        if sp.join("gameinfo.txt").is_file() {
                            games.push(sp);
                        }
                    }
                }
            }
            games.sort_by_key(|p| {
                let n = p.file_name().map(|s| s.to_string_lossy().to_lowercase()).unwrap_or_default();
                let rank = match n.as_str() {
                    "hl2" => 0,
                    "episodic" => 1,
                    "ep2" => 2,
                    "cstrike" => 3,
                    "tf" => 4,
                    _ => 10,
                };
                (rank, n)
            });
            for g in &games {
                let before = extra_vpks.len();
                open_vpks(g, &mut extra_vpks);
                if extra_vpks.len() > before {
                    eprintln!("mount game {:?}", g);
                }
            }
        }
        eprintln!(
            "content: {} gmod vpks, {} workshop/addon gmas, {} addon dirs, {} extra vpks from {} games + mount.cfg, {:.2}s",
            gmod_vpks.len(),
            workshop.len(),
            addon_dirs.len(),
            extra_vpks.len(),
            games.len(),
            t.elapsed().as_secs_f32()
        );
        Content { gmod_vpks, gmod_loose: vec![gm], workshop, addon_dirs, extra_loose, extra_vpks }
    }

    pub fn find_map(&self, name: &str) -> Option<(Vec<u8>, Option<usize>)> {
        let n = name.to_lowercase().trim_end_matches(".bsp").to_string();
        let rel = format!("maps/{}.bsp", n);
        for l in self.gmod_loose.iter().chain(self.addon_dirs.iter()) {
            for p in [l.join(&rel), l.join("download").join(&rel)] {
                if let Ok(d) = std::fs::read(&p) {
                    eprintln!("map from {:?}", p);
                    return Some((d, None));
                }
            }
        }
        for (i, g) in self.workshop.iter().enumerate() {
            if g.contains(&rel) {
                eprintln!("map from workshop {:?} ({})", g.path, g.title);
                return g.read(&rel).map(|d| (d, Some(i)));
            }
        }
        None
    }

    pub fn list_maps(&self) -> Vec<String> {
        let mut out = Vec::new();
        for g in &self.workshop {
            for n in g.names() {
                if n.starts_with("maps/") && n.ends_with(".bsp") {
                    out.push(n.trim_start_matches("maps/").trim_end_matches(".bsp").to_string());
                }
            }
        }
        out.sort();
        out.dedup();
        out
    }
}

impl GameFs {
    pub fn new(content: Content, pakfile: Vec<u8>, map_gma: Option<usize>) -> GameFs {
        let pak = if pakfile.is_empty() { None } else { Some(Zip::parse(pakfile)) };
        let mut sources = Vec::new();
        let mut workshop = content.workshop;
        if let Some(i) = map_gma {
            if i < workshop.len() {
                sources.push(Source::Gma(workshop.remove(i)));
            }
        }
        for l in content.gmod_loose {
            sources.push(Source::Loose(l));
        }
        for v in content.gmod_vpks {
            sources.push(Source::Vpk(v));
        }
        for g in workshop {
            sources.push(Source::Gma(g));
        }
        for d in content.addon_dirs {
            sources.push(Source::Loose(d));
        }
        for d in content.extra_loose {
            sources.push(Source::Loose(d));
        }
        for v in content.extra_vpks {
            sources.push(Source::Vpk(v));
        }
        eprintln!("fs: {} sources, pak {} files", sources.len(), pak.as_ref().map(|z| z.len()).unwrap_or(0));
        GameFs { pak, sources }
    }

    pub fn read(&self, path: &str) -> Option<Vec<u8>> {
        let p = path.to_lowercase().replace('\\', "/");
        let p = p.trim_start_matches('/');
        if let Some(z) = &self.pak {
            if let Some(d) = z.read(p) {
                return Some(d);
            }
        }
        for s in &self.sources {
            match s {
                Source::Loose(dir) => {
                    let f = dir.join(p);
                    if f.is_file() {
                        if let Ok(d) = std::fs::read(&f) {
                            return Some(d);
                        }
                    }
                }
                Source::Vpk(v) => {
                    if v.contains(p) {
                        if let Some(d) = v.read(p) {
                            return Some(d);
                        }
                    }
                }
                Source::Gma(g) => {
                    if g.contains(p) {
                        if let Some(d) = g.read(p) {
                            return Some(d);
                        }
                    }
                }
            }
        }
        None
    }
}
