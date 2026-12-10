mod app;
mod bakecache;
mod bsp;
mod editor;
mod fs;
mod ui;
mod gma;
mod mdl;
mod phy;
mod phys;
mod renderer;
mod rt;
mod vkctx;
mod vmt;
mod vpk;
mod vtf;
mod world;
mod zip;

use anyhow::{anyhow, Result};
use ash::vk;
use glam::Vec3;
use gpu_allocator::MemoryLocation;
use renderer::{Camera, Params, Renderer};
use std::path::PathBuf;
use std::time::Instant;
use winit::event_loop::{ControlFlow, EventLoop};

#[derive(Clone)]
pub struct Args {
    map: PathBuf,
    game: PathBuf,
    indirect: Option<PathBuf>,
    shot: Option<PathBuf>,
    width: u32,
    height: u32,
    frames: u32,
    cam: Option<[f32; 5]>,
    params: Params,
    light_moves: Vec<(usize, [f32; 3])>,
    spots: Vec<[f32; 7]>,
    dim: f32,
    sweep: Option<[f32; 7]>,
    info: bool,
    no_games: bool,
    list_maps: bool,
    ui_shot: Option<PathBuf>,
    switch_to: Vec<String>,
    select: Option<usize>,
    pub live_density: f32,
}

fn parse_args() -> Result<Args> {
    let mut a = Args {
        map: PathBuf::from(r"C:\Users\pozo\Projects\srccompile-rs\lab\ref\ttt_traps.bsp"),
        game: PathBuf::from(r"F:\AASTIIM\steamapps\common\GarrysMod"),
        indirect: None,
        shot: None,
        width: 1600,
        height: 900,
        frames: 48,
        cam: None,
        params: Params::default(),
        light_moves: vec![],
        spots: vec![],
        dim: 1.0,
        sweep: None,
        info: false,
        no_games: false,
        list_maps: false,
        ui_shot: None,
        switch_to: vec![],
        select: None,
        live_density: 8.0,
    };
    let v: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    let next = |i: &mut usize| -> Result<String> {
        *i += 1;
        v.get(*i).cloned().ok_or_else(|| anyhow!("missing value for {}", v[*i - 1]))
    };
    let floats = |s: &str| -> Vec<f32> { s.split([',', ' ']).filter_map(|t| t.trim().parse().ok()).collect() };
    while i < v.len() {
        match v[i].as_str() {
            "--game" => a.game = PathBuf::from(next(&mut i)?),
            "--indirect" => a.indirect = Some(PathBuf::from(next(&mut i)?)),
            "--shot" => a.shot = Some(PathBuf::from(next(&mut i)?)),
            "--size" => {
                let f = floats(&next(&mut i)?);
                a.width = f[0] as u32;
                a.height = f[1] as u32;
            }
            "--frames" => a.frames = next(&mut i)?.parse()?,
            "--cam" => {
                let f = floats(&next(&mut i)?);
                if f.len() >= 5 {
                    a.cam = Some([f[0], f[1], f[2], f[3], f[4]]);
                }
            }
            "--mode" => a.params.mode = next(&mut i)?.parse()?,
            "--exposure" => a.params.exposure = next(&mut i)?.parse()?,
            "--fog" => {
                a.params.fog_density = next(&mut i)?.parse()?;
                a.params.fog = true;
            }
            "--nofog" => a.params.fog = false,
            "--raw" => a.params.raw = true,
            "--aces" => a.params.aces = true,
            "--noshadows" => a.params.shadows = false,
            "--exact-lights" => a.params.ris = false,
            "--gi" => a.params.gi = true,
            "--no-gi" => a.params.gi = false,
            "--light-size" => a.params.light_size = next(&mut i)?.parse()?,
            "--indirect-scale" => a.params.indirect_scale = next(&mut i)?.parse()?,
            "--move-light" => {
                let f = floats(&next(&mut i)?);
                if f.len() >= 4 {
                    a.light_moves.push((f[0] as usize, [f[1], f[2], f[3]]));
                }
            }
            "--spot" => {
                let f = floats(&next(&mut i)?);
                if f.len() >= 6 {
                    a.spots.push([f[0], f[1], f[2], f[3], f[4], f[5], f.get(6).copied().unwrap_or(1.0)]);
                }
            }
            "--sweep" => {
                let f = floats(&next(&mut i)?);
                if f.len() >= 7 {
                    a.sweep = Some([f[0], f[1], f[2], f[3], f[4], f[5], f[6]]);
                }
            }
            "--dim" => a.dim = next(&mut i)?.parse()?,
            "--info" => a.info = true,
            "--no-games" => a.no_games = true,
            "--list-maps" => a.list_maps = true,
            "--select" => a.select = Some(next(&mut i)?.parse()?),
            "--live-density" => a.live_density = next(&mut i)?.parse()?,
            "--switch-to" => a.switch_to.push(next(&mut i)?),
            "--ui-shot" => a.ui_shot = Some(PathBuf::from(next(&mut i)?)),
            s if !s.starts_with("--") => a.map = PathBuf::from(s),
            s => return Err(anyhow!("unknown arg {}", s)),
        }
        i += 1;
    }
    Ok(a)
}

pub fn load_world(a: &Args) -> Result<world::World> {
    let t = Instant::now();
    let content = fs::Content::scan(&a.game, !a.no_games);
    if a.list_maps {
        for m in content.list_maps() {
            println!("{}", m);
        }
        std::process::exit(0);
    }
    let (data, map_gma) = if a.map.is_file() {
        (std::fs::read(&a.map)?, None)
    } else {
        let name = a.map.file_stem().map(|s| s.to_string_lossy().to_string()).unwrap_or_default();
        content.find_map(&name).ok_or_else(|| anyhow!("map {:?} not found on disk, in addons or workshop", a.map))?
    };
    let bsp = bsp::Bsp::load(&data)?;
    eprintln!(
        "bsp v{} {} faces, {} texinfo, {} worldlights, hdr={}, {} entities",
        bsp.version,
        bsp.faces.len(),
        bsp.texinfos.len(),
        bsp.worldlights.len(),
        bsp.hdr,
        bsp.entities.len()
    );
    if a.info {
        for (i, l) in bsp.worldlights.iter().enumerate() {
            eprintln!("light {}: {:?}", i, l);
        }
    }
    let ind = match &a.indirect {
        Some(p) => Some(bsp::Bsp::load(&std::fs::read(p)?)?),
        None => None,
    };
    let fs = fs::GameFs::new(content, bsp.pakfile.clone(), map_gma);
    if let Ok(c) = std::env::var("SRCRENDER_RAW") {
        if let Some(d) = fs.read(&c) {
            std::fs::write("shots/raw.bin", d)?;
        }
    }
    if let Ok(c) = std::env::var("SRCRENDER_CAT") {
        for p in c.split(';') {
            eprintln!("=== {}
{}", p, fs.read(p).map(|d| String::from_utf8_lossy(&d).into_owned()).unwrap_or("<none>".into()));
        }
    }
    let mut w = world::build(&bsp, &fs, ind.as_ref(), a.live_density);
    apply_spots(&mut w, &a.spots, a.dim);
    if a.info {
        eprintln!("bounds {:?} {:?} spawn {:?}", w.mins, w.maxs, w.spawn);
    }
    eprintln!("loaded in {:.2}s", t.elapsed().as_secs_f32());
    Ok(w)
}

pub fn initial_camera(a: &Args, w: &world::World) -> Camera {
    match a.cam {
        Some(c) => Camera { pos: Vec3::new(c[0], c[1], c[2]), yaw: c[3], pitch: c[4], fov_y: std::env::var("SRCRENDER_FOV").ok().and_then(|v| v.parse().ok()).unwrap_or(70.0) },
        None => Camera { pos: w.spawn.0, yaw: w.spawn.1, pitch: 0.0, fov_y: std::env::var("SRCRENDER_FOV").ok().and_then(|v| v.parse().ok()).unwrap_or(70.0) },
    }
}

fn apply_spots(w: &mut world::World, spots: &[[f32; 7]], dim: f32) {
    for (i, l) in w.lights.iter_mut().enumerate() {
        if !spots.iter().any(|s| s[0] as usize == i) && l.kind != world::LightKind::Sun {
            l.color *= dim;
        }
    }
    for s in spots {
        let i = s[0] as usize;
        if i < w.lights.len() {
            let l = &mut w.lights[i];
            l.kind = world::LightKind::Spot;
            l.dir = Vec3::new(s[1], s[2], s[3]).normalize_or(Vec3::NEG_Z);
            l.stopdot = s[4].to_radians().cos();
            l.stopdot2 = s[5].to_radians().cos();
            l.exponent = 1.0;
            l.color *= s[6];
            l.range *= s[6].sqrt();
        }
    }
}

pub fn apply_moves(r: &mut Renderer, moves: &[(usize, [f32; 3])]) {
    for &(i, p) in moves {
        if i < r.lights.len() {
            r.lights[i].pos = Vec3::from(p);
            r.dirty[i] = true;
        }
    }
}

fn run_shot(a: &Args) -> Result<()> {
    let w = load_world(a)?;
    let ctx = vkctx::Ctx::new(None)?;
    let fmt = vk::Format::R8G8B8A8_SRGB;
    let mut r = Renderer::new(ctx, &w, a.width, a.height, fmt)?;
    apply_moves(&mut r, &a.light_moves);
    let mut cam = initial_camera(a, &w);
    if std::env::var("SRCRENDER_NEAREST").is_ok() {
        let mut near: Vec<(f32, usize)> = w.lights.iter().enumerate().map(|(i, l)| (l.pos.distance(cam.pos), i)).collect();
        near.sort_by(|x, y| x.0.total_cmp(&y.0));
        eprintln!("camera {:?} yaw {}", cam.pos, cam.yaw);
        for (d, i) in near.iter().take(4) {
            eprintln!("light {} {:?} {:?} at {:.0}", i, w.lights[*i].kind, w.lights[*i].pos, d);
        }
    }
    let mut phys_mats: Option<Vec<glam::Mat4>> = None;
    if std::env::var("SRCRENDER_PROPTEST").is_ok() {
        let mut ph = phys::Physics::new(&w);
        let inp = phys::Input::default();
        let mut last = ph.object_mats();
        for sec in 0..20 {
            let mut moving = 0usize;
            for _ in 0..60 {
                ph.step(1.0 / 60.0, &inp);
                let m = ph.object_mats();
                moving += m.iter().zip(&last).filter(|(a, b)| (a.w_axis - b.w_axis).truncate().length() > 0.01).count();
                last = m;
            }
            eprintln!("t={}s avg props moving per frame {:.1}", sec + 1, moving as f32 / 60.0);
        }
        return Ok(());
    }
    if std::env::var("SRCRENDER_MOVETEST").is_ok() {
        let mut ph = phys::Physics::new(&w);
        if a.cam.is_some() {
            ph.teleport(cam.pos);
        }
        let base = phys::Input { yaw: cam.yaw, pitch: 0.0, ..Default::default() };
        let run = |ph: &mut phys::Physics, n: i32, f: &mut dyn FnMut(i32, &mut phys::Input)| {
            let mut peak = f32::MIN;
            for k in 0..n {
                let mut i = base;
                f(k, &mut i);
                ph.step(1.0 / 60.0, &i);
                peak = peak.max(ph.player.feet().z);
            }
            peak
        };
        run(&mut ph, 90, &mut |_, _| {});
        let z0 = ph.player.feet().z;
        eprintln!("ground z {:.2} on_ground {}", z0, ph.player.on_ground);
        let pk = run(&mut ph, 90, &mut |k, i| i.jump = k < 2);
        eprintln!("jump height {:.2}", pk - z0);
        let pk = run(&mut ph, 90, &mut |k, i| {
            i.jump = k < 2;
            i.crouch = k > 3;
        });
        eprintln!("crouch jump feet height {:.2}", pk - z0);
        run(&mut ph, 60, &mut |_, _| {});
        run(&mut ph, 120, &mut |_, i| i.fwd = 1.0);
        eprintln!("walk speed {:.1}", glam::Vec2::new(ph.player.vel.x, ph.player.vel.y).length());
        run(&mut ph, 120, &mut |_, i| {
            i.fwd = 1.0;
            i.crouch = true;
        });
        eprintln!("crouch speed {:.1} crouched {}", glam::Vec2::new(ph.player.vel.x, ph.player.vel.y).length(), ph.player.crouched);
        run(&mut ph, 60, &mut |_, _| {});
        let mut yaw = cam.yaw;
        let mut best = 0.0f32;
        for k in 0..360 {
            let mut i = base;
            if k < 30 {
                i.fwd = 1.0;
            } else {
                yaw += 3.0;
                i.right = -1.0;
                i.jump = ph.player.on_ground;
            }
            i.yaw = yaw;
            ph.step(1.0 / 60.0, &i);
            best = best.max(glam::Vec2::new(ph.player.vel.x, ph.player.vel.y).length());
        }
        eprintln!("strafe bhop top speed {:.1}", best);
        run(&mut ph, 60, &mut |_, _| {});
        let pk0 = ph.player.feet().z;
        let pk = run(&mut ph, 90, &mut |k, i| {
            i.fwd = 1.0;
            i.jump = k > 20 && k < 24;
        });
        eprintln!("jump while walking height {:.2}", pk - pk0);
        for (name, n, cr) in [("walk+crouch held", 40, true), ("released", 40, false)] {
            run(&mut ph, n, &mut |_, i| {
                i.fwd = 1.0;
                i.crouch = cr;
            });
            eprintln!("{}: crouched {} view {:.1} ground {}", name, ph.player.crouched, ph.player.eye().z - ph.player.feet().z, ph.player.on_ground);
        }
        for (name, n, cr) in [("still crouch held", 40, true), ("released", 40, false)] {
            run(&mut ph, n, &mut |_, i| i.crouch = cr);
            eprintln!("{}: crouched {} view {:.1} ground {}", name, ph.player.crouched, ph.player.eye().z - ph.player.feet().z, ph.player.on_ground);
        }
        return Ok(());
    }
    if let Ok(t) = std::env::var("SRCRENDER_PHYSTEST") {
        let mut ph = phys::Physics::new(&w);
        if a.cam.is_some() {
            ph.teleport(cam.pos);
        }
        let mut inp = phys::Input { yaw: cam.yaw, pitch: cam.pitch, ..Default::default() };
        let steps: Vec<f32> = t.split(',').filter_map(|v| v.trim().parse().ok()).collect();
        let fall = steps.first().copied().unwrap_or(1.0);
        let walk = steps.get(1).copied().unwrap_or(2.0);
        for k in 0..(fall * 60.0) as i32 {
            ph.step(1.0 / 60.0, &inp);
            if k % 20 == 0 {
                eprintln!("fall t={:.2} center {:?} ground {}", k as f32 / 60.0, ph.player.center, ph.player.on_ground);
            }
        }
        inp.fwd = 1.0;
        for k in 0..(walk * 60.0) as i32 {
            ph.step(1.0 / 60.0, &inp);
            if k % 20 == 0 {
                eprintln!("walk t={:.2} center {:?} vel {:?} ground {}", k as f32 / 60.0, ph.player.center, ph.player.vel, ph.player.on_ground);
            }
        }
        inp.fwd = 0.0;
        ph.use_key(&inp);
        eprintln!("use -> holding {}", ph.holding());
        for _ in 0..90 {
            ph.step(1.0 / 60.0, &inp);
        }
        cam.pos = ph.player.eye();
        phys_mats = Some(ph.object_mats());
        let moved = phys_mats.as_ref().unwrap().iter().filter(|m| **m != glam::Mat4::IDENTITY).count();
        eprintln!("objects moved {} eye {:?}", moved, cam.pos);
    }
    if let Some(m) = &phys_mats {
        r.set_objects(m);
    }
    if let Ok(pk) = std::env::var("SRCRENDER_PICK") {
        let f: Vec<f32> = pk.split(',').filter_map(|v| v.trim().parse().ok()).collect();
        let aspect = a.width as f32 / a.height as f32;
        let th = (cam.fov_y.to_radians() * 0.5).tan();
        let nx = (f[0] / a.width as f32 * 2.0 - 1.0) * th * aspect;
        let ny = (1.0 - f[1] / a.height as f32 * 2.0) * th;
        let fw = cam.forward();
        let rt = cam.right();
        let up = rt.cross(fw);
        let dir = (fw + rt * nx + up * ny).normalize();
        let mut best = (f32::MAX, usize::MAX);
        for (di, dr) in w.draws.iter().enumerate() {
            for t in w.indices[dr.first as usize..(dr.first + dr.count) as usize].chunks(3) {
                let p0 = Vec3::from(w.vertices[t[0] as usize].pos);
                let e1 = Vec3::from(w.vertices[t[1] as usize].pos) - p0;
                let e2 = Vec3::from(w.vertices[t[2] as usize].pos) - p0;
                let pv = dir.cross(e2);
                let det = e1.dot(pv);
                if det.abs() < 1e-8 {
                    continue;
                }
                let tv = cam.pos - p0;
                let u = tv.dot(pv) / det;
                let qv = tv.cross(e1);
                let v = dir.dot(qv) / det;
                let tt = e2.dot(qv) / det;
                if u >= 0.0 && v >= 0.0 && u + v <= 1.0 && tt > 0.0 && tt < best.0 {
                    best = (tt, di);
                    let vx = &w.vertices[t[0] as usize];
                    eprintln!("hit t={:.1} draw {} obj {} tex {} tex2 {} flags {} uv {:?}", tt, di, dr.obj, dr.tex, dr.tex2, dr.flags, vx.uv);
                    if let Ok(lt) = std::env::var("SRCRENDER_RAYTO") {
                        let v: Vec<f32> = lt.split(',').filter_map(|x| x.trim().parse().ok()).collect();
                        let hp = cam.pos + dir * tt;
                        let ph = phys::Physics::new(&w);
                        let tgt = Vec3::new(v[0], v[1], v[2]);
                        eprintln!("  hitpos {:?} ray to {:?} dist {:.1} -> {:?}", hp, tgt, (tgt - hp).length(), ph.ray(hp + (cam.pos - hp).normalize() * 1.0, tgt));
                        let o = hp + (cam.pos - hp).normalize() * 1.0;
                        let rd = (tgt - o).normalize();
                        let maxt = (tgt - o).length();
                        for (dj, d2) in w.draws.iter().enumerate() {
                            for t2 in w.indices[d2.first as usize..(d2.first + d2.count) as usize].chunks(3) {
                                let a0 = Vec3::from(w.vertices[t2[0] as usize].pos);
                                let e1 = Vec3::from(w.vertices[t2[1] as usize].pos) - a0;
                                let e2 = Vec3::from(w.vertices[t2[2] as usize].pos) - a0;
                                let pv = rd.cross(e2);
                                let det = e1.dot(pv);
                                if det.abs() < 1e-8 {
                                    continue;
                                }
                                let tv = o - a0;
                                let u = tv.dot(pv) / det;
                                let qv = tv.cross(e1);
                                let vv = rd.dot(qv) / det;
                                let t3 = e2.dot(qv) / det;
                                if u >= 0.0 && vv >= 0.0 && u + vv <= 1.0 && t3 > 0.05 && t3 < maxt {
                                    eprintln!("  seg hit t={:.1} draw {} obj {} tex {} flags {}", t3, dj, d2.obj, d2.tex, d2.flags);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    let mut params = a.params;
    if w.sun_spread > 0.0 {
        params.sun_angle = (w.sun_spread.to_radians() * 0.5).tan();
    }
    let out = r.ctx.image(
        &vkctx::ImageDesc::d2(
            fmt,
            a.width,
            a.height,
            vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
        ),
        "shot",
    )?;
    let t = Instant::now();
    let warm = if a.sweep.is_some() { 24 } else { 0 };
    for f in 0..a.frames + warm {
        if let Some(sw) = a.sweep {
            let i = sw[0] as usize;
            let k = (f.saturating_sub(warm) as f32 / (a.frames - 1).max(1) as f32).min(1.0);
            let p0 = Vec3::new(sw[1], sw[2], sw[3]);
            let p1 = Vec3::new(sw[4], sw[5], sw[6]);
            if i < r.lights.len() {
                r.lights[i].pos = p0.lerp(p1, k);
                r.dirty[i] = true;
            }
        }
        r.render(&cam, &params, out.image, out.view, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, None, None)?;
        unsafe {
            let d = &r.ctx.device;
            d.reset_fences(&[r.fence])?;
            let cmds = [r.cmd];
            d.queue_submit(r.ctx.queue, &[vk::SubmitInfo::default().command_buffers(&cmds)], r.fence)?;
            d.wait_for_fences(&[r.fence], true, u64::MAX)?;
        }
        r.read_timings();
        if a.sweep.is_some() && f >= warm {
            let step = f - warm;
            let every = (a.frames / 4).max(1);
            if step % every == every - 1 {
                let p = a.shot.as_ref().unwrap();
                let stem = p.file_stem().unwrap().to_string_lossy().to_string();
                let path = p.with_file_name(format!("{}_{}.png", stem, step / every));
                save_png(&r, &out, a.width, a.height, &path)?;
            }
        }
    }
    eprintln!("{} frames in {:.2} ms/frame", a.frames + warm, t.elapsed().as_secs_f32() * 1000.0 / (a.frames + warm) as f32);
    eprintln!("gpu ms: shadows {:.2} gbuffer {:.2} volume {:.2} scatter+lighting {:.2} water {:.2} tonemap {:.2}", r.timings[0], r.timings[1], r.timings[2], r.timings[3], r.timings[4], r.timings[5]);
    if a.sweep.is_some() {
        return Ok(());
    }
    if let Ok(l) = std::env::var("SRCRENDER_DUMP_SHADOW") {
        r.dump_shadow_layer(l.parse()?, std::path::Path::new("shots/shadow_dump.png"))?;
    }
    save_png(&r, &out, a.width, a.height, a.shot.as_ref().unwrap())
}

fn save_png(r: &Renderer, out: &vkctx::Image, width: u32, height: u32, path: &std::path::Path) -> Result<()> {
    let a_width = width;
    let a_height = height;
    let size = (a_width * a_height * 4) as u64;
    let buf = r.ctx.buffer(size, vk::BufferUsageFlags::TRANSFER_DST, MemoryLocation::GpuToCpu, "readback")?;
    r.ctx.one_time(|cmd| unsafe {
        r.ctx.device.cmd_copy_image_to_buffer(
            cmd,
            out.image,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            buf.buf,
            &[vk::BufferImageCopy {
                buffer_offset: 0,
                buffer_row_length: 0,
                buffer_image_height: 0,
                image_subresource: vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                },
                image_offset: vk::Offset3D::default(),
                image_extent: vk::Extent3D { width: a_width, height: a_height, depth: 1 },
            }],
        );
    })?;
    let px = unsafe { std::slice::from_raw_parts(buf.ptr(), size as usize) }.to_vec();
    r.ctx.destroy_buffer(buf);
    if let Some(p) = path.parent() {
        std::fs::create_dir_all(p).ok();
    }
    let f = std::fs::File::create(path)?;
    let mut enc = png::Encoder::new(std::io::BufWriter::new(f), a_width, a_height);
    enc.set_color(png::ColorType::Rgba);
    enc.set_depth(png::BitDepth::Eight);
    enc.write_header()?.write_image_data(&px)?;
    eprintln!("wrote {:?}", path);
    Ok(())
}

pub struct Swap {
    surface: vk::SurfaceKHR,
    swapchain: vk::SwapchainKHR,
    images: Vec<vk::Image>,
    views: Vec<vk::ImageView>,
    extent: vk::Extent2D,
    acquire: Vec<vk::Semaphore>,
    done: Vec<vk::Semaphore>,
    next: usize,
}

pub const SWAP_FMT: vk::Format = vk::Format::B8G8R8A8_SRGB;

impl Swap {
    pub fn create(ctx: &vkctx::Ctx, surface: vk::SurfaceKHR, w: u32, h: u32, old: vk::SwapchainKHR) -> Result<Swap> {
        unsafe {
            let si = ctx.surface_i.as_ref().unwrap();
            let sd = ctx.swap_d.as_ref().unwrap();
            let caps = si.get_physical_device_surface_capabilities(ctx.pdev, surface)?;
            if !si.get_physical_device_surface_support(ctx.pdev, ctx.qfam, surface)? {
                return Err(anyhow!("queue cannot present"));
            }
            let extent = if caps.current_extent.width != u32::MAX {
                caps.current_extent
            } else {
                vk::Extent2D { width: w, height: h }
            };
            let modes = si.get_physical_device_surface_present_modes(ctx.pdev, surface)?;
            let mode = if std::env::var("SRCRENDER_NOVSYNC").is_ok() && modes.contains(&vk::PresentModeKHR::MAILBOX) {
                vk::PresentModeKHR::MAILBOX
            } else {
                vk::PresentModeKHR::FIFO
            };
            let count = (caps.min_image_count + 1).min(if caps.max_image_count == 0 { 8 } else { caps.max_image_count });
            let swapchain = sd.create_swapchain(
                &vk::SwapchainCreateInfoKHR::default()
                    .surface(surface)
                    .min_image_count(count)
                    .image_format(SWAP_FMT)
                    .image_color_space(vk::ColorSpaceKHR::SRGB_NONLINEAR)
                    .image_extent(extent)
                    .image_array_layers(1)
                    .image_usage(vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC)
                    .image_sharing_mode(vk::SharingMode::EXCLUSIVE)
                    .pre_transform(caps.current_transform)
                    .composite_alpha(vk::CompositeAlphaFlagsKHR::OPAQUE)
                    .present_mode(mode)
                    .clipped(true)
                    .old_swapchain(old),
                None,
            )?;
            let images = sd.get_swapchain_images(swapchain)?;
            let views = images
                .iter()
                .map(|&img| {
                    ctx.device.create_image_view(
                        &vk::ImageViewCreateInfo::default()
                            .image(img)
                            .view_type(vk::ImageViewType::TYPE_2D)
                            .format(SWAP_FMT)
                            .subresource_range(vk::ImageSubresourceRange {
                                aspect_mask: vk::ImageAspectFlags::COLOR,
                                base_mip_level: 0,
                                level_count: 1,
                                base_array_layer: 0,
                                layer_count: 1,
                            }),
                        None,
                    )
                })
                .collect::<Result<Vec<_>, _>>()?;
            let mk = || ctx.device.create_semaphore(&vk::SemaphoreCreateInfo::default(), None);
            let acquire = (0..images.len() + 1).map(|_| mk()).collect::<Result<Vec<_>, _>>()?;
            let done = (0..images.len()).map(|_| mk()).collect::<Result<Vec<_>, _>>()?;
            Ok(Swap { surface, swapchain, images, views, extent, acquire, done, next: 0 })
        }
    }

    pub fn destroy(&mut self, ctx: &vkctx::Ctx) {
        unsafe {
            for v in self.views.drain(..) {
                ctx.device.destroy_image_view(v, None);
            }
            for s in self.acquire.drain(..).chain(self.done.drain(..)) {
                ctx.device.destroy_semaphore(s, None);
            }
            ctx.swap_d.as_ref().unwrap().destroy_swapchain(self.swapchain, None);
        }
    }
}


fn main() -> Result<()> {
    let args = parse_args()?;
    if args.shot.is_some() {
        return run_shot(&args);
    }
    let world = load_world(&args)?;
    let cam = initial_camera(&args, &world);
    let mut params = args.params;
    if world.sun_spread > 0.0 {
        params.sun_angle = (world.sun_spread.to_radians() * 0.5).tan();
    }
    let maps = app::all_maps(&args.game);
    let el = EventLoop::new()?;
    el.set_control_flow(ControlFlow::Poll);
    let mut app = app::App::new(args, world, cam, params, maps);
    el.run_app(&mut app)?;
    app.shutdown();
    Ok(())
}
