mod bsp;
mod fs;
mod gma;
mod mdl;
mod renderer;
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
use raw_window_handle::{HasDisplayHandle, HasWindowHandle};
use renderer::{Camera, Params, Renderer};
use std::collections::HashSet;
use std::path::PathBuf;
use std::time::Instant;
use winit::application::ApplicationHandler;
use winit::event::{DeviceEvent, ElementState, MouseButton, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{CursorGrabMode, Window, WindowId};

struct Args {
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
            s if !s.starts_with("--") => a.map = PathBuf::from(s),
            s => return Err(anyhow!("unknown arg {}", s)),
        }
        i += 1;
    }
    Ok(a)
}

fn load_world(a: &Args) -> Result<world::World> {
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
    let mut w = world::build(&bsp, &fs, ind.as_ref());
    apply_spots(&mut w, &a.spots, a.dim);
    if a.info {
        eprintln!("bounds {:?} {:?} spawn {:?}", w.mins, w.maxs, w.spawn);
    }
    eprintln!("loaded in {:.2}s", t.elapsed().as_secs_f32());
    Ok(w)
}

fn initial_camera(a: &Args, w: &world::World) -> Camera {
    match a.cam {
        Some(c) => Camera { pos: Vec3::new(c[0], c[1], c[2]), yaw: c[3], pitch: c[4], fov_y: 70.0 },
        None => Camera { pos: w.spawn.0, yaw: w.spawn.1, pitch: 0.0, fov_y: 70.0 },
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

fn apply_moves(r: &mut Renderer, moves: &[(usize, [f32; 3])]) {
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
    let cam = initial_camera(a, &w);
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
        r.render(&cam, &params, out.image, out.view, vk::ImageLayout::TRANSFER_SRC_OPTIMAL)?;
        unsafe {
            let d = &r.ctx.device;
            d.reset_fences(&[r.fence])?;
            let cmds = [r.cmd];
            d.queue_submit(r.ctx.queue, &[vk::SubmitInfo::default().command_buffers(&cmds)], r.fence)?;
            d.wait_for_fences(&[r.fence], true, u64::MAX)?;
        }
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

struct Swap {
    surface: vk::SurfaceKHR,
    swapchain: vk::SwapchainKHR,
    images: Vec<vk::Image>,
    views: Vec<vk::ImageView>,
    extent: vk::Extent2D,
    acquire: Vec<vk::Semaphore>,
    done: Vec<vk::Semaphore>,
    next: usize,
}

const SWAP_FMT: vk::Format = vk::Format::B8G8R8A8_SRGB;

impl Swap {
    fn create(ctx: &vkctx::Ctx, surface: vk::SurfaceKHR, w: u32, h: u32, old: vk::SwapchainKHR) -> Result<Swap> {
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
                    .image_usage(vk::ImageUsageFlags::COLOR_ATTACHMENT)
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

    fn destroy(&mut self, ctx: &vkctx::Ctx) {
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

struct App {
    args: Args,
    world: Option<world::World>,
    window: Option<Window>,
    renderer: Option<Renderer>,
    swap: Option<Swap>,
    cam: Camera,
    params: Params,
    keys: HashSet<KeyCode>,
    look: bool,
    last: Instant,
    fps_t: Instant,
    fps_n: u32,
    selected: usize,
    needs_resize: bool,
}

impl App {
    fn title(&self, fps: f32) -> String {
        let modes = ["baked", "dynamic+ambient", "dynamic+indirect", "lightmap only", "direct only", "indirect only"];
        let r = self.renderer.as_ref().unwrap();
        format!(
            "srcrender | {:.0} fps | mode {} {} | fog {} {:.4} | shadows {} | exp {:.2} | light {}/{} | pos {:.0} {:.0} {:.0} yaw {:.0} pitch {:.0}",
            fps,
            self.params.mode,
            modes.get(self.params.mode as usize).unwrap_or(&"?"),
            if self.params.fog { "on" } else { "off" },
            self.params.fog_density,
            if self.params.shadows { "on" } else { "off" },
            self.params.exposure,
            self.selected,
            r.light_count(),
            self.cam.pos.x,
            self.cam.pos.y,
            self.cam.pos.z,
            self.cam.yaw,
            self.cam.pitch
        )
    }

    fn key_down(&mut self, k: KeyCode) {
        let r = self.renderer.as_mut().unwrap();
        let n = r.light_count();
        match k {
            KeyCode::Digit1 => self.params.mode = 0,
            KeyCode::Digit2 => self.params.mode = 1,
            KeyCode::Digit3 => self.params.mode = 2,
            KeyCode::Digit4 => self.params.mode = 3,
            KeyCode::Digit5 => self.params.mode = 4,
            KeyCode::Digit6 => self.params.mode = 5,
            KeyCode::KeyF => self.params.fog = !self.params.fog,
            KeyCode::KeyT => self.params.shadows = !self.params.shadows,
            KeyCode::KeyY => self.params.aces = !self.params.aces,
            KeyCode::BracketRight => self.params.fog_density *= 1.25,
            KeyCode::BracketLeft => self.params.fog_density /= 1.25,
            KeyCode::Equal => self.params.exposure *= 1.15,
            KeyCode::Minus => self.params.exposure /= 1.15,
            KeyCode::Period => self.params.light_size *= 1.25,
            KeyCode::Comma => self.params.light_size /= 1.25,
            KeyCode::Tab if n > 0 => self.selected = (self.selected + 1) % n,
            KeyCode::KeyG if n > 0 => {
                let i = self.selected;
                r.lights[i].pos = self.cam.pos + self.cam.forward() * 16.0;
                r.dirty[i] = true;
            }
            KeyCode::KeyH if n > 0 => {
                let i = self.selected;
                r.lights[i].dir = self.cam.forward();
                r.dirty[i] = true;
            }
            KeyCode::KeyP => eprintln!(
                "--cam \"{:.1},{:.1},{:.1},{:.1},{:.1}\"",
                self.cam.pos.x, self.cam.pos.y, self.cam.pos.z, self.cam.yaw, self.cam.pitch
            ),
            _ => {}
        }
    }

    fn update(&mut self, dt: f32) {
        let fwd = self.cam.forward();
        let right = self.cam.right();
        let mut speed = 400.0;
        if self.keys.contains(&KeyCode::ShiftLeft) {
            speed *= 4.0;
        }
        if self.keys.contains(&KeyCode::ControlLeft) {
            speed *= 0.25;
        }
        let mut mv = Vec3::ZERO;
        let k = |c| self.keys.contains(&c);
        if k(KeyCode::KeyW) {
            mv += fwd;
        }
        if k(KeyCode::KeyS) {
            mv -= fwd;
        }
        if k(KeyCode::KeyD) {
            mv += right;
        }
        if k(KeyCode::KeyA) {
            mv -= right;
        }
        if k(KeyCode::KeyE) || k(KeyCode::Space) {
            mv += Vec3::Z;
        }
        if k(KeyCode::KeyQ) {
            mv -= Vec3::Z;
        }
        self.cam.pos += mv * speed * dt;

        let r = self.renderer.as_mut().unwrap();
        if r.light_count() > 0 {
            let mut lm = Vec3::ZERO;
            if k(KeyCode::ArrowUp) {
                lm += Vec3::new(fwd.x, fwd.y, 0.0).normalize_or_zero();
            }
            if k(KeyCode::ArrowDown) {
                lm -= Vec3::new(fwd.x, fwd.y, 0.0).normalize_or_zero();
            }
            if k(KeyCode::ArrowRight) {
                lm += right;
            }
            if k(KeyCode::ArrowLeft) {
                lm -= right;
            }
            if k(KeyCode::PageUp) {
                lm += Vec3::Z;
            }
            if k(KeyCode::PageDown) {
                lm -= Vec3::Z;
            }
            if lm != Vec3::ZERO {
                let i = self.selected;
                r.lights[i].pos += lm * 200.0 * dt;
                r.dirty[i] = true;
            }
        }
    }

    fn frame(&mut self) -> Result<()> {
        let now = Instant::now();
        let dt = (now - self.last).as_secs_f32().min(0.1);
        self.last = now;
        self.update(dt);
        let r = self.renderer.as_mut().unwrap();
        let window = self.window.as_ref().unwrap();
        let size = window.inner_size();
        if size.width == 0 || size.height == 0 {
            return Ok(());
        }
        unsafe {
            r.ctx.device.wait_for_fences(&[r.fence], true, u64::MAX)?;
        }
        if self.needs_resize {
            unsafe { r.ctx.device.device_wait_idle()? };
            let old = self.swap.take().unwrap();
            let mut ns = Swap::create(&r.ctx, old.surface, size.width, size.height, old.swapchain)?;
            let mut old = old;
            old.destroy(&r.ctx);
            std::mem::swap(&mut ns.next, &mut 0);
            r.resize(ns.extent.width, ns.extent.height)?;
            self.swap = Some(ns);
            self.needs_resize = false;
        }
        let swap = self.swap.as_mut().unwrap();
        let sd = r.ctx.swap_d.as_ref().unwrap().clone();
        let acq = swap.acquire[swap.next];
        swap.next = (swap.next + 1) % swap.acquire.len();
        let idx = match unsafe { sd.acquire_next_image(swap.swapchain, u64::MAX, acq, vk::Fence::null()) } {
            Ok((i, sub)) => {
                if sub {
                    self.needs_resize = true;
                }
                i as usize
            }
            Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => {
                self.needs_resize = true;
                return Ok(());
            }
            Err(e) => return Err(e.into()),
        };
        r.render(&self.cam, &self.params, swap.images[idx], swap.views[idx], vk::ImageLayout::PRESENT_SRC_KHR)?;
        unsafe {
            let d = &r.ctx.device;
            d.reset_fences(&[r.fence])?;
            let waits = [acq];
            let stages = [vk::PipelineStageFlags::ALL_COMMANDS];
            let sigs = [swap.done[idx]];
            let cmds = [r.cmd];
            d.queue_submit(
                r.ctx.queue,
                &[vk::SubmitInfo::default()
                    .wait_semaphores(&waits)
                    .wait_dst_stage_mask(&stages)
                    .command_buffers(&cmds)
                    .signal_semaphores(&sigs)],
                r.fence,
            )?;
            let scs = [swap.swapchain];
            let ids = [idx as u32];
            match sd.queue_present(r.ctx.queue, &vk::PresentInfoKHR::default().wait_semaphores(&sigs).swapchains(&scs).image_indices(&ids)) {
                Ok(false) => {}
                Ok(true) | Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => self.needs_resize = true,
                Err(e) => return Err(e.into()),
            }
        }
        self.fps_n += 1;
        let el = self.fps_t.elapsed().as_secs_f32();
        if el > 0.5 {
            let t = self.title(self.fps_n as f32 / el);
            self.window.as_ref().unwrap().set_title(&t);
            self.fps_n = 0;
            self.fps_t = Instant::now();
        }
        Ok(())
    }
}

impl ApplicationHandler for App {
    fn resumed(&mut self, el: &ActiveEventLoop) {
        if self.window.is_some() {
            return;
        }
        let window = el
            .create_window(
                Window::default_attributes()
                    .with_title("srcrender")
                    .with_inner_size(winit::dpi::PhysicalSize::new(self.args.width, self.args.height)),
            )
            .unwrap();
        let dh = window.display_handle().unwrap().as_raw();
        let wh = window.window_handle().unwrap().as_raw();
        let ctx = vkctx::Ctx::new(Some(dh)).unwrap();
        let surface = unsafe { ash_window::create_surface(&ctx.entry, &ctx.instance, dh, wh, None).unwrap() };
        let size = window.inner_size();
        let swap = Swap::create(&ctx, surface, size.width, size.height, vk::SwapchainKHR::null()).unwrap();
        let world = self.world.take().unwrap();
        let mut r = Renderer::new(ctx, &world, swap.extent.width, swap.extent.height, SWAP_FMT).unwrap();
        apply_moves(&mut r, &self.args.light_moves);
        self.renderer = Some(r);
        self.swap = Some(swap);
        self.window = Some(window);
    }

    fn window_event(&mut self, el: &ActiveEventLoop, _id: WindowId, ev: WindowEvent) {
        match ev {
            WindowEvent::CloseRequested => el.exit(),
            WindowEvent::Resized(_) => self.needs_resize = true,
            WindowEvent::KeyboardInput { event, .. } => {
                if let PhysicalKey::Code(c) = event.physical_key {
                    if event.state == ElementState::Pressed {
                        if c == KeyCode::Escape {
                            el.exit();
                            return;
                        }
                        if !event.repeat {
                            self.key_down(c);
                        }
                        self.keys.insert(c);
                    } else {
                        self.keys.remove(&c);
                    }
                }
            }
            WindowEvent::MouseInput { state, button: MouseButton::Right, .. } => {
                self.look = state == ElementState::Pressed;
                let w = self.window.as_ref().unwrap();
                if self.look {
                    let _ = w.set_cursor_grab(CursorGrabMode::Confined).or_else(|_| w.set_cursor_grab(CursorGrabMode::Locked));
                    w.set_cursor_visible(false);
                } else {
                    let _ = w.set_cursor_grab(CursorGrabMode::None);
                    w.set_cursor_visible(true);
                }
            }
            WindowEvent::RedrawRequested => {
                if let Err(e) = self.frame() {
                    eprintln!("frame error: {e:?}");
                    el.exit();
                }
                self.window.as_ref().unwrap().request_redraw();
            }
            _ => {}
        }
    }

    fn device_event(&mut self, _el: &ActiveEventLoop, _id: winit::event::DeviceId, ev: DeviceEvent) {
        if let DeviceEvent::MouseMotion { delta } = ev {
            if self.look {
                self.cam.yaw -= delta.0 as f32 * 0.12;
                self.cam.pitch = (self.cam.pitch - delta.1 as f32 * 0.12).clamp(-89.0, 89.0);
            }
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
    let el = EventLoop::new()?;
    el.set_control_flow(ControlFlow::Poll);
    let mut app = App {
        args,
        world: Some(world),
        window: None,
        renderer: None,
        swap: None,
        cam,
        params,
        keys: HashSet::new(),
        look: false,
        last: Instant::now(),
        fps_t: Instant::now(),
        fps_n: 0,
        selected: 0,
        needs_resize: false,
    };
    el.run_app(&mut app)?;
    if let Some(r) = app.renderer.take() {
        if let Some(mut s) = app.swap.take() {
            unsafe { r.ctx.device.device_wait_idle().ok() };
            s.destroy(&r.ctx);
        }
        r.destroy();
    }
    Ok(())
}
