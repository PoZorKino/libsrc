use crate::renderer::{Camera, Params, Renderer};
use crate::{apply_moves, editor, fs, initial_camera, load_world, phys, ui, vkctx, world, Args, Swap, SWAP_FMT};
use anyhow::Result;
use ash::vk;
use glam::Vec3;
use gpu_allocator::MemoryLocation;
use raw_window_handle::{HasDisplayHandle, HasWindowHandle};
use std::collections::HashSet;
use std::path::PathBuf;
use std::time::Instant;
use winit::application::ApplicationHandler;
use winit::event::{DeviceEvent, ElementState, MouseButton, WindowEvent};
use winit::event_loop::ActiveEventLoop;
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{CursorGrabMode, Window, WindowId};

pub fn all_maps(game: &std::path::Path) -> Vec<String> {
    let mut out = Vec::new();
    let gm = game.join("garrysmod");
    for d in [gm.join("maps"), gm.join("download/maps")] {
        if let Ok(rd) = std::fs::read_dir(&d) {
            for e in rd.flatten() {
                let p = e.path();
                if p.extension().map(|x| x.eq_ignore_ascii_case("bsp")).unwrap_or(false) {
                    out.push(p.file_stem().unwrap().to_string_lossy().to_lowercase());
                }
            }
        }
    }
    out.extend(fs::Content::scan(game, false).list_maps());
    out.sort();
    out.dedup();
    out
}

const MODES: [(&str, u32); 8] = [
    ("srcrender bake", 8),
    ("srcrender bake, direct only", 9),
    ("baked (gmod)", 0),
    ("dynamic + ambient", 1),
    ("dynamic + bounce", 2),
    ("lightmap only", 3),
    ("direct only", 4),
    ("bounce only", 5),
];

pub struct App {
    pub args: Args,
    pub world: Option<world::World>,
    pub window: Option<Window>,
    pub renderer: Option<Renderer>,
    pub swap: Option<Swap>,
    pub painter: Option<ui::Painter>,
    pub egui_ctx: egui::Context,
    pub egui_state: Option<egui_winit::State>,
    pub cam: Camera,
    pub params: Params,
    pub keys: HashSet<KeyCode>,
    pub look: bool,
    pub last: Instant,
    pub fps_t: Instant,
    pub fps_n: u32,
    pub fps: f32,
    pub selected: usize,
    pub needs_resize: bool,
    pub show_ui: bool,
    pub maps: Vec<String>,
    pub map_filter: String,
    pub current_map: String,
    pub pending_load: Option<String>,
    pub status: String,
    pub editor: editor::Editor,
    pub cam_speed: f32,
    pub shot_request: bool,
    pub frame_count: u64,
    pub quit: bool,
    pub phys: Option<phys::Physics>,
    pub captured: bool,
    pub rmb: bool,
}

impl App {
    pub fn new(args: Args, world: world::World, cam: Camera, params: Params, maps: Vec<String>) -> App {
        let current_map = args.map.file_stem().map(|s| s.to_string_lossy().to_lowercase()).unwrap_or_default();
        let mut ph = phys::Physics::new(&world);
        if args.cam.is_some() {
            ph.player.noclip = true;
            ph.teleport(cam.pos);
        }
        App {
            phys: Some(ph),
            captured: false,
            rmb: false,
            args,
            world: Some(world),
            window: None,
            renderer: None,
            swap: None,
            painter: None,
            egui_ctx: egui::Context::default(),
            egui_state: None,
            cam,
            params,
            keys: HashSet::new(),
            look: false,
            last: Instant::now(),
            fps_t: Instant::now(),
            fps_n: 0,
            fps: 0.0,
            selected: 0,
            needs_resize: false,
            show_ui: true,
            maps,
            map_filter: String::new(),
            current_map,
            pending_load: None,
            status: String::new(),
            editor: editor::Editor::new(),
            cam_speed: 400.0,
            shot_request: false,
            frame_count: 0,
            quit: false,
        }
    }

    fn reset_lights(&mut self) {
        self.editor.selected = None;
        self.editor.show_props = false;
    }

    fn reload(&mut self, name: String) {
        let mut a = self.args.clone();
        a.map = PathBuf::from(&name);
        a.light_moves.clear();
        a.spots.clear();
        a.indirect = None;
        a.cam = None;
        let t = Instant::now();
        match load_world(&a) {
            Ok(world) => {
                let r = self.renderer.take().unwrap();
                let ctx = r.into_ctx();
                let ext = self.swap.as_ref().unwrap().extent;
                match Renderer::new(ctx, &world, ext.width, ext.height, SWAP_FMT) {
                    Ok(r) => {
                        self.renderer = Some(r);
                        self.phys = Some(phys::Physics::new(&world));
                        self.cam = initial_camera(&a, &world);
                        if world.sun_spread > 0.0 {
                            self.params.sun_angle = (world.sun_spread.to_radians() * 0.5).tan();
                        }
                        self.current_map = name;
                        self.status = format!("loaded in {:.1}s", t.elapsed().as_secs_f32());
                        self.reset_lights();
                    }
                    Err(e) => {
                        eprintln!("renderer failed: {e:?}");
                        std::process::exit(1);
                    }
                }
            }
            Err(e) => self.status = format!("load failed: {e}"),
        }
    }

    fn draw_ui(&mut self, ctx: &egui::Context) {
        {
            let sr = ctx.screen_rect();
            let c = sr.center();
            let p = ctx.layer_painter(egui::LayerId::new(egui::Order::Foreground, egui::Id::new("crosshair")));
            p.circle_filled(c, 2.5, egui::Color32::from_white_alpha(220));
            p.circle_stroke(c, 3.5, egui::Stroke::new(1.0_f32, egui::Color32::from_black_alpha(160)));
            let noclip = self.phys.as_ref().map(|p| p.player.noclip).unwrap_or(false);
            let hint = if self.captured {
                format!("{}  |  E use/grab, LMB throw, V noclip, Esc release mouse", if noclip { "noclip" } else { "walk" })
            } else {
                "click the scene to play  |  RMB hold to look".to_string()
            };
            p.text(egui::pos2(c.x, sr.max.y - 18.0), egui::Align2::CENTER_CENTER, hint, egui::FontId::proportional(13.0), egui::Color32::from_white_alpha(200));
        }
        if let Some(r) = self.renderer.as_mut() {
            self.editor.viewport(ctx, r, &self.cam);
            self.editor.properties(ctx, r, &mut self.cam);
        }
        if !self.show_ui {
            return;
        }
        egui::SidePanel::left("panel").resizable(true).default_width(300.0).show(ctx, |ui| {
            ui.heading("srcrender");
            ui.label(format!("{:.0} fps  |  {}", self.fps, self.current_map));
            if !self.status.is_empty() {
                ui.label(&self.status);
            }
            ui.separator();
            egui::ScrollArea::vertical().show(ui, |ui| {
                egui::CollapsingHeader::new("map").default_open(true).show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.label("search");
                        ui.text_edit_singleline(&mut self.map_filter);
                    });
                    let f = self.map_filter.to_lowercase();
                    egui::ScrollArea::vertical().id_salt("maps").max_height(220.0).show(ui, |ui| {
                        for m in self.maps.iter().filter(|m| f.is_empty() || m.contains(&f)) {
                            if ui.selectable_label(*m == self.current_map, m).clicked() {
                                self.pending_load = Some(m.clone());
                            }
                        }
                    });
                    ui.label(format!("{} maps", self.maps.len()));
                });
                egui::CollapsingHeader::new("lighting").default_open(true).show(ui, |ui| {
                    for (i, (m, v)) in MODES.iter().enumerate() {
                        ui.radio_value(&mut self.params.mode, *v, format!("{}  [{}]", m, i + 1));
                    }
                    ui.add(egui::Slider::new(&mut self.params.exposure, 0.05..=10.0).logarithmic(true).text("exposure"));
                    ui.checkbox(&mut self.params.aces, "aces tonemap  [Y]");
                    ui.checkbox(&mut self.params.shadows, "dynamic shadows  [T]");
                    ui.add(egui::Slider::new(&mut self.params.light_size, 0.5..=64.0).logarithmic(true).text("lamp size"));
                    ui.add(egui::Slider::new(&mut self.params.sun_angle, 0.001..=0.2).logarithmic(true).text("sun softness"));
                    ui.add(egui::Slider::new(&mut self.params.indirect_scale, 0.0..=2.0).text("bounce estimate"));
                    ui.add(egui::Slider::new(&mut self.params.sky, 0.0..=3.0).text("sky brightness"));
                });
                egui::CollapsingHeader::new("fog").default_open(false).show(ui, |ui| {
                    ui.checkbox(&mut self.params.fog, "volumetric fog  [F]");
                    ui.add(egui::Slider::new(&mut self.params.fog_density, 0.000001..=0.01).logarithmic(true).text("density"));
                    ui.add(egui::Slider::new(&mut self.params.fog_g, -0.3..=0.95).text("forward scatter"));
                    ui.add(egui::Slider::new(&mut self.params.fog_ambient, 0.0..=2.0).text("sky in fog"));
                });
                if let Some(r) = self.renderer.as_mut() {
                    let n = r.lights.len();
                    egui::CollapsingHeader::new(format!("lights ({})", n)).default_open(true).show(ui, |ui| {
                        ui.checkbox(&mut self.editor.enabled, "light editor  [L]");
                        if ui.button("add light at camera  [Ins]").clicked() {
                            let l = editor::new_light(&self.cam);
                            self.editor.add(r, l);
                        }
                        match self.editor.selected {
                            Some(sel) if sel < n => {
                                let l = &r.lights[sel];
                                ui.label(format!("selected {}: {:?} at {:.0} {:.0} {:.0}", sel, l.kind, l.pos.x, l.pos.y, l.pos.z));
                                ui.horizontal(|ui| {
                                    if ui.button("properties").clicked() {
                                        self.editor.show_props = true;
                                    }
                                    if ui.button("to camera [G]").clicked() {
                                        r.lights[sel].pos = self.cam.pos + self.cam.forward() * 16.0;
                                        r.dirty[sel] = true;
                                    }
                                    if ui.button("aim [H]").clicked() {
                                        r.lights[sel].dir = self.cam.forward();
                                        r.dirty[sel] = true;
                                    }
                                });
                            }
                            _ => {
                                ui.label("click a light square to select it");
                            }
                        }
                        ui.label("drag the arrows to move, Tab: next, Del: delete");
                    });
                }
                egui::CollapsingHeader::new("camera").default_open(false).show(ui, |ui| {
                    ui.add(egui::Slider::new(&mut self.cam_speed, 50.0..=5000.0).logarithmic(true).text("speed"));
                    ui.add(egui::Slider::new(&mut self.cam.fov_y, 30.0..=110.0).text("fov"));
                    let c = format!("{:.1},{:.1},{:.1},{:.1},{:.1}", self.cam.pos.x, self.cam.pos.y, self.cam.pos.z, self.cam.yaw, self.cam.pitch);
                    ui.label(&c);
                    if ui.button("copy --cam").clicked() {
                        ui.ctx().copy_text(format!("--cam \"{}\"", c));
                    }
                });
                ui.separator();
                if ui.button("screenshot  [F12]").clicked() {
                    self.shot_request = true;
                }
                ui.label("RMB + mouse: look, WASD/QE: fly, Shift: fast, F1: hide panel");
            });
        });
    }

    fn key_down(&mut self, k: KeyCode) {
        match k {
            KeyCode::F1 => self.show_ui = !self.show_ui,
            KeyCode::F12 => self.shot_request = true,
            KeyCode::Digit1 => self.params.mode = MODES[0].1,
            KeyCode::Digit2 => self.params.mode = MODES[1].1,
            KeyCode::Digit3 => self.params.mode = MODES[2].1,
            KeyCode::Digit4 => self.params.mode = MODES[3].1,
            KeyCode::Digit5 => self.params.mode = MODES[4].1,
            KeyCode::Digit6 => self.params.mode = MODES[5].1,
            KeyCode::Digit7 => self.params.mode = MODES[6].1,
            KeyCode::Digit8 => self.params.mode = MODES[7].1,
            KeyCode::KeyF => self.params.fog = !self.params.fog,
            KeyCode::KeyT => self.params.shadows = !self.params.shadows,
            KeyCode::KeyY => self.params.aces = !self.params.aces,
            KeyCode::KeyV => {
                if let Some(p) = self.phys.as_mut() {
                    p.player.noclip = !p.player.noclip;
                    p.player.vel = Vec3::ZERO;
                }
            }
            KeyCode::KeyE => {
                let inp = self.input();
                if let Some(p) = self.phys.as_mut() {
                    p.use_key(&inp);
                }
            }
            _ => {}
        }
        let Some(r) = self.renderer.as_mut() else { return };
        let n = r.light_count();
        if k == KeyCode::Insert {
            let l = editor::new_light(&self.cam);
            self.editor.add(r, l);
            return;
        }
        if k == KeyCode::KeyL {
            self.editor.enabled = !self.editor.enabled;
            return;
        }
        if n == 0 {
            return;
        }
        let i = self.editor.selected.unwrap_or(0).min(n - 1);
        match k {
            KeyCode::Tab => {
                self.editor.selected = Some(if self.editor.selected.is_some() { (i + 1) % n } else { 0 });
                self.editor.show_props = true;
            }
            KeyCode::Delete => self.editor.delete_selected(r),
            KeyCode::KeyG => {
                r.lights[i].pos = self.cam.pos + self.cam.forward() * 16.0;
                r.dirty[i] = true;
            }
            KeyCode::KeyH => {
                r.lights[i].dir = self.cam.forward();
                r.dirty[i] = true;
            }
            _ => {}
        }
    }

    fn input(&self) -> phys::Input {
        let k = |c| self.keys.contains(&c);
        let ax = |a: KeyCode, b: KeyCode| (k(a) as i32 - k(b) as i32) as f32;
        let noclip = self.phys.as_ref().map(|p| p.player.noclip).unwrap_or(false);
        phys::Input {
            fwd: ax(KeyCode::KeyW, KeyCode::KeyS),
            right: ax(KeyCode::KeyD, KeyCode::KeyA),
            up: if noclip { ax(KeyCode::Space, KeyCode::ControlLeft) } else { 0.0 },
            jump: k(KeyCode::Space),
            crouch: k(KeyCode::ControlLeft),
            sprint: k(KeyCode::ShiftLeft),
            walk: k(KeyCode::AltLeft),
            yaw: self.cam.yaw,
            pitch: self.cam.pitch,
        }
    }

    fn set_capture(&mut self, on: bool) {
        self.captured = on;
        self.apply_grab();
    }

    fn apply_grab(&mut self) {
        self.look = self.captured || self.rmb;
        let w = self.window.as_ref().unwrap();
        if self.look {
            let _ = w.set_cursor_grab(CursorGrabMode::Confined).or_else(|_| w.set_cursor_grab(CursorGrabMode::Locked));
            w.set_cursor_visible(false);
        } else {
            let _ = w.set_cursor_grab(CursorGrabMode::None);
            w.set_cursor_visible(true);
        }
    }

    fn update(&mut self, dt: f32) {
        let typing = self.egui_ctx.wants_keyboard_input();
        let inp = if typing { phys::Input { yaw: self.cam.yaw, pitch: self.cam.pitch, ..Default::default() } } else { self.input() };
        if let Some(p) = self.phys.as_mut() {
            p.step(dt, &inp);
            self.cam.pos = p.player.eye();
            let mats = p.object_mats();
            if let Some(r) = self.renderer.as_mut() {
                r.set_objects_vis(&mats, &|a, b| p.sees(a, b));
            }
        }
        if typing {
            return;
        }
        let fwd = self.cam.forward();
        let right = self.cam.right();
        let mut speed = self.cam_speed;
        if self.keys.contains(&KeyCode::ShiftLeft) {
            speed *= 4.0;
        }
        if self.keys.contains(&KeyCode::ControlLeft) {
            speed *= 0.25;
        }
        let keys = &self.keys;
        let k = |c| keys.contains(&c);
        let mut mv = Vec3::ZERO;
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
        let _ = (mv, speed);
        let mut lm = Vec3::ZERO;
        let flat = Vec3::new(fwd.x, fwd.y, 0.0).normalize_or_zero();
        if k(KeyCode::ArrowUp) {
            lm += flat;
        }
        if k(KeyCode::ArrowDown) {
            lm -= flat;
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
        let sel = self.editor.selected;
        let Some(r) = self.renderer.as_mut() else { return };
        if let (true, Some(i)) = (lm != Vec3::ZERO, sel.filter(|&i| i < r.light_count())) {
            r.lights[i].pos += lm * 200.0 * dt;
            r.dirty[i] = true;
        }
    }

    fn save_capture(&mut self, buf: vkctx::Buffer, w: u32, h: u32) -> Result<()> {
        let r = self.renderer.as_ref().unwrap();
        unsafe { r.ctx.device.wait_for_fences(&[r.fence], true, u64::MAX)? };
        let mut px = unsafe { std::slice::from_raw_parts(buf.ptr(), (w * h * 4) as usize) }.to_vec();
        r.ctx.destroy_buffer(buf);
        for c in px.chunks_exact_mut(4) {
            c.swap(0, 2);
            c[3] = 255;
        }
        let stamp = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
        let dir = PathBuf::from("shots");
        std::fs::create_dir_all(&dir).ok();
        let path = self.args.ui_shot.clone().unwrap_or_else(|| dir.join(format!("{}_{}.png", self.current_map, stamp)));
        let f = std::fs::File::create(&path)?;
        let mut enc = png::Encoder::new(std::io::BufWriter::new(f), w, h);
        enc.set_color(png::ColorType::Rgba);
        enc.set_depth(png::BitDepth::Eight);
        enc.write_header()?.write_image_data(&px)?;
        self.status = format!("saved {}", path.display());
        Ok(())
    }

    fn frame(&mut self) -> Result<()> {
        let now = Instant::now();
        let dt = (now - self.last).as_secs_f32().min(0.1);
        self.last = now;
        self.update(dt);
        let size = self.window.as_ref().unwrap().inner_size();
        if size.width == 0 || size.height == 0 {
            return Ok(());
        }
        {
            let r = self.renderer.as_ref().unwrap();
            unsafe { r.ctx.device.wait_for_fences(&[r.fence], true, u64::MAX)? };
        }
        if let Some(name) = self.pending_load.take() {
            self.reload(name);
        }
        if self.needs_resize {
            let r = self.renderer.as_mut().unwrap();
            unsafe { r.ctx.device.device_wait_idle()? };
            let mut old = self.swap.take().unwrap();
            let ns = Swap::create(&r.ctx, old.surface, size.width, size.height, old.swapchain)?;
            old.destroy(&r.ctx);
            r.resize(ns.extent.width, ns.extent.height)?;
            self.swap = Some(ns);
            self.needs_resize = false;
        }

        let raw = self.egui_state.as_mut().unwrap().take_egui_input(self.window.as_ref().unwrap());
        let ectx = self.egui_ctx.clone();
        let out = ectx.run(raw, |c| self.draw_ui(c));
        self.egui_state.as_mut().unwrap().handle_platform_output(self.window.as_ref().unwrap(), out.platform_output);
        let ppp = out.pixels_per_point;
        let prims = ectx.tessellate(out.shapes, ppp);

        let r = self.renderer.as_mut().unwrap();
        self.painter.as_mut().unwrap().update(&r.ctx, &out.textures_delta, &prims)?;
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
        let (w, h) = (swap.extent.width, swap.extent.height);
        let capture = if self.shot_request {
            Some(r.ctx.buffer((w * h * 4) as u64, vk::BufferUsageFlags::TRANSFER_DST, MemoryLocation::GpuToCpu, "capture")?)
        } else {
            None
        };
        r.capture_ui = self.args.ui_shot.is_some();
        let painter = self.painter.as_ref().unwrap();
        let mut draw_ui = |cmd: vk::CommandBuffer, w: u32, h: u32| painter.record(cmd, &prims, ppp, w, h);
        r.render(
            &self.cam,
            &self.params,
            swap.images[idx],
            swap.views[idx],
            vk::ImageLayout::PRESENT_SRC_KHR,
            capture.as_ref().map(|b| b.buf),
            Some(&mut draw_ui),
        )?;
        unsafe {
            let d = &r.ctx.device;
            d.reset_fences(&[r.fence])?;
            let waits = [acq];
            let stages = [vk::PipelineStageFlags::ALL_COMMANDS];
            let sigs = [swap.done[idx]];
            let cmds = [r.cmd];
            d.queue_submit(
                r.ctx.queue,
                &[vk::SubmitInfo::default().wait_semaphores(&waits).wait_dst_stage_mask(&stages).command_buffers(&cmds).signal_semaphores(&sigs)],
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
        if let Some(buf) = capture {
            self.shot_request = false;
            self.save_capture(buf, w, h)?;
            if self.args.ui_shot.is_some() {
                self.quit = true;
            }
        }
        self.frame_count += 1;
        if self.frame_count % 15 == 0 && (self.frame_count / 15) as usize <= self.args.switch_to.len() {
            self.pending_load = Some(self.args.switch_to[(self.frame_count / 15) as usize - 1].clone());
        }
        if self.args.ui_shot.is_some() && self.frame_count == 60 + 15 * self.args.switch_to.len() as u64 {
            self.shot_request = true;
        }
        self.fps_n += 1;
        let el = self.fps_t.elapsed().as_secs_f32();
        if el > 0.5 {
            self.fps = self.fps_n as f32 / el;
            self.fps_n = 0;
            self.fps_t = Instant::now();
            self.window.as_ref().unwrap().set_title(&format!("srcrender | {} | {:.0} fps", self.current_map, self.fps));
        }
        Ok(())
    }

    pub fn shutdown(&mut self) {
        if let Some(r) = self.renderer.take() {
            if let Some(mut s) = self.swap.take() {
                unsafe { r.ctx.device.device_wait_idle().ok() };
                s.destroy(&r.ctx);
            }
            let _ = r.into_ctx();
        }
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
        let painter = ui::Painter::new(&ctx, SWAP_FMT).unwrap();
        let mut r = Renderer::new(ctx, &world, swap.extent.width, swap.extent.height, SWAP_FMT).unwrap();
        apply_moves(&mut r, &self.args.light_moves);
        self.egui_state = Some(egui_winit::State::new(
            self.egui_ctx.clone(),
            egui::ViewportId::ROOT,
            &window,
            Some(window.scale_factor() as f32),
            None,
            None,
        ));
        self.renderer = Some(r);
        self.painter = Some(painter);
        self.swap = Some(swap);
        self.window = Some(window);
        self.reset_lights();
        if let Some(s) = self.args.select {
            self.editor.selected = Some(s);
            self.editor.show_props = true;
        }
    }

    fn window_event(&mut self, el: &ActiveEventLoop, _id: WindowId, ev: WindowEvent) {
        let consumed = match (self.egui_state.as_mut(), self.window.as_ref()) {
            (Some(s), Some(w)) if !self.look => s.on_window_event(w, &ev).consumed,
            _ => false,
        };
        match ev {
            WindowEvent::CloseRequested => el.exit(),
            WindowEvent::Resized(_) => self.needs_resize = true,
            WindowEvent::KeyboardInput { event, .. } => {
                if let PhysicalKey::Code(c) = event.physical_key {
                    if event.state == ElementState::Pressed {
                        if consumed || self.egui_ctx.wants_keyboard_input() {
                            return;
                        }
                        if c == KeyCode::Escape {
                            if self.captured {
                                self.set_capture(false);
                            } else {
                                el.exit();
                            }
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
                if consumed && state == ElementState::Pressed {
                    return;
                }
                self.rmb = state == ElementState::Pressed;
                self.apply_grab();
            }
            WindowEvent::MouseInput { state: ElementState::Pressed, button: MouseButton::Left, .. } => {
                if self.captured {
                    let inp = self.input();
                    if let Some(p) = self.phys.as_mut() {
                        p.throw(&inp);
                    }
                } else if !consumed && !self.egui_ctx.is_pointer_over_area() && !self.editor.enabled {
                    self.set_capture(true);
                }
            }
            WindowEvent::RedrawRequested => {
                if let Err(e) = self.frame() {
                    eprintln!("frame error: {e:?}");
                    el.exit();
                }
                if self.quit {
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
