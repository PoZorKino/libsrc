use crate::renderer::{Camera, Renderer};
use crate::world::{light_range, Light, LightKind};
use egui::{Color32, Pos2, Stroke};
use glam::{Mat4, Vec3};

#[derive(Default)]
pub struct Editor {
    pub enabled: bool,
    pub selected: Option<usize>,
    pub show_props: bool,
    drag: Option<usize>,
}

const AXES: [(Vec3, Color32); 3] = [
    (Vec3::X, Color32::from_rgb(230, 60, 60)),
    (Vec3::Y, Color32::from_rgb(60, 210, 60)),
    (Vec3::Z, Color32::from_rgb(70, 110, 255)),
];

fn project(vp: &Mat4, size: egui::Vec2, p: Vec3) -> Option<Pos2> {
    let c = *vp * p.extend(1.0);
    if c.w <= 1.0 {
        return None;
    }
    let n = c.truncate() / c.w;
    Some(Pos2::new((n.x * 0.5 + 0.5) * size.x, (n.y * 0.5 + 0.5) * size.y))
}

fn seg_dist(p: Pos2, a: Pos2, b: Pos2) -> f32 {
    let ab = b - a;
    let t = ((p - a).dot(ab) / ab.length_sq().max(1e-6)).clamp(0.0, 1.0);
    (a + ab * t - p).length()
}

fn light_color(l: &Light) -> Color32 {
    let m = l.color.max_element().max(1e-6);
    let c = l.color / m;
    Color32::from_rgb((c.x * 255.0) as u8, (c.y * 255.0) as u8, (c.z * 255.0) as u8)
}

pub fn new_light(cam: &Camera) -> Light {
    let color = Vec3::splat(7843.0);
    Light {
        kind: LightKind::Point,
        pos: cam.pos + cam.forward() * 96.0,
        dir: Vec3::NEG_Z,
        color,
        atten: Vec3::new(0.0, 0.0, 1.0),
        stopdot: 30f32.to_radians().cos(),
        stopdot2: 45f32.to_radians().cos(),
        exponent: 1.0,
        range: light_range(color, 0.0, 0.0, 1.0, 0.0),
        shadows: true,
        volumetric: true,
    }
}

impl Editor {
    pub fn new() -> Editor {
        Editor { enabled: true, ..Default::default() }
    }

    pub fn add(&mut self, r: &mut Renderer, l: Light) {
        if let Some(i) = r.add_light(l) {
            self.selected = Some(i);
            self.show_props = true;
        }
    }

    pub fn delete_selected(&mut self, r: &mut Renderer) {
        if let Some(i) = self.selected {
            r.remove_light(i);
            self.selected = None;
            self.drag = None;
        }
    }

    pub fn viewport(&mut self, ctx: &egui::Context, r: &mut Renderer, cam: &Camera) {
        if !self.enabled {
            return;
        }
        if let Some(s) = self.selected {
            if s >= r.lights.len() {
                self.selected = None;
            }
        }
        let vp = r.view_proj(cam);
        let size = ctx.screen_rect().size();
        let painter = ctx.layer_painter(egui::LayerId::new(egui::Order::Background, egui::Id::new("light_gizmos")));
        let mut icons: Vec<(usize, Pos2)> = Vec::new();
        for (i, l) in r.lights.iter().enumerate() {
            let p = if l.kind == LightKind::Sun { cam.pos - l.dir * 2000.0 } else { l.pos };
            let dist = (p - cam.pos).length();
            if l.kind != LightKind::Sun && dist > 8000.0 {
                continue;
            }
            let Some(s) = project(&vp, size, p) else { continue };
            let half = (1600.0 / dist.max(1.0)).clamp(4.0, 11.0);
            let sel = self.selected == Some(i);
            let rect = egui::Rect::from_center_size(s, egui::vec2(half * 2.0, half * 2.0));
            painter.rect_filled(rect, 2.0, light_color(l).gamma_multiply(0.85));
            painter.rect_stroke(
                rect,
                2.0,
                if sel { Stroke::new(2.5, Color32::YELLOW) } else { Stroke::new(1.0, Color32::from_black_alpha(200)) },
                egui::StrokeKind::Outside,
            );
            if matches!(l.kind, LightKind::Spot | LightKind::Surface) || (sel && l.kind == LightKind::Sun) {
                if let Some(t) = project(&vp, size, p + l.dir * (dist * 0.08).clamp(16.0, 256.0)) {
                    painter.line_segment([s, t], Stroke::new(1.5, light_color(l)));
                }
            }
            icons.push((i, s));
        }

        let (pressed, down, released, pos, delta) = ctx.input(|i| {
            (
                i.pointer.primary_pressed(),
                i.pointer.primary_down(),
                i.pointer.primary_released(),
                i.pointer.interact_pos(),
                i.pointer.delta(),
            )
        });
        let over_ui = ctx.is_pointer_over_area();

        let mut axes_screen: Vec<(usize, Pos2, Pos2, f32)> = Vec::new();
        if let Some(i) = self.selected {
            let l = &r.lights[i];
            if l.kind != LightKind::Sun {
                let dist = (l.pos - cam.pos).length().max(1.0);
                let len = dist * 0.15;
                if let Some(o) = project(&vp, size, l.pos) {
                    for (k, (axis, col)) in AXES.iter().enumerate() {
                        if let Some(t) = project(&vp, size, l.pos + *axis * len) {
                            let hot = self.drag == Some(k);
                            painter.line_segment([o, t], Stroke::new(if hot { 5.0 } else { 3.0 }, *col));
                            painter.circle_filled(t, if hot { 7.0 } else { 5.0 }, *col);
                            axes_screen.push((k, o, t, len));
                        }
                    }
                }
            }
        }

        if pressed && !over_ui {
            if let Some(m) = pos {
                let mut grabbed = false;
                for (k, o, t, _) in &axes_screen {
                    if seg_dist(m, *o, *t) < 9.0 {
                        self.drag = Some(*k);
                        grabbed = true;
                        break;
                    }
                }
                if !grabbed {
                    let best = icons
                        .iter()
                        .map(|(i, s)| (*i, (*s - m).length()))
                        .filter(|(_, d)| *d < 16.0)
                        .min_by(|a, b| a.1.partial_cmp(&b.1).unwrap());
                    if let Some((i, _)) = best {
                        self.selected = Some(i);
                        self.show_props = true;
                    }
                }
            }
        }
        if let (Some(k), true) = (self.drag, down) {
            if let (Some(i), Some((_, o, t, len))) = (self.selected, axes_screen.iter().find(|a| a.0 == k)) {
                let a = *t - *o;
                let la = a.length_sq();
                if la > 1.0 {
                    let tmove = delta.dot(a) / la;
                    r.lights[i].pos += AXES[k].0 * (*len * tmove);
                    r.dirty[i] = true;
                }
            }
        }
        if released || !down {
            self.drag = None;
        }
    }

    pub fn properties(&mut self, ctx: &egui::Context, r: &mut Renderer, cam: &mut Camera) {
        if !self.enabled || !self.show_props {
            return;
        }
        let Some(i) = self.selected else { return };
        if i >= r.lights.len() {
            return;
        }
        let mut open = true;
        let mut delete = false;
        let mut duplicate = false;
        let screen = ctx.screen_rect();
        egui::Window::new("light properties")
            .open(&mut open)
            .default_pos(egui::pos2(screen.max.x - 330.0, 60.0))
            .default_width(300.0)
            .resizable(false)
            .show(ctx, |ui| {
                let has_slot = r.has_shadow_slot(i);
                let n = r.lights.len();
                let l = &mut r.lights[i];
                let before = l.clone();
                ui.label(format!("light {} of {}", i, n));
                egui::Grid::new("lp").num_columns(2).spacing([8.0, 4.0]).show(ui, |ui| {
                    ui.label("type");
                    egui::ComboBox::from_id_salt("kind").selected_text(format!("{:?}", l.kind)).show_ui(ui, |ui| {
                        for k in [LightKind::Point, LightKind::Spot, LightKind::Sun, LightKind::Surface] {
                            ui.selectable_value(&mut l.kind, k, format!("{:?}", k));
                        }
                    });
                    ui.end_row();
                    ui.label("origin");
                    ui.horizontal(|ui| {
                        ui.add(egui::DragValue::new(&mut l.pos.x).speed(1.0));
                        ui.add(egui::DragValue::new(&mut l.pos.y).speed(1.0));
                        ui.add(egui::DragValue::new(&mut l.pos.z).speed(1.0));
                    });
                    ui.end_row();
                    let mut yaw = l.dir.y.atan2(l.dir.x).to_degrees();
                    let mut pitch = l.dir.z.clamp(-1.0, 1.0).asin().to_degrees();
                    ui.label("direction");
                    let mut dch = false;
                    ui.horizontal(|ui| {
                        dch |= ui.add(egui::DragValue::new(&mut pitch).speed(0.5).range(-90.0..=90.0).prefix("pitch ")).changed();
                        dch |= ui.add(egui::DragValue::new(&mut yaw).speed(0.5).prefix("yaw ")).changed();
                    });
                    if dch {
                        let (sp, cp) = pitch.to_radians().sin_cos();
                        let (sy, cy) = yaw.to_radians().sin_cos();
                        l.dir = Vec3::new(cp * cy, cp * sy, sp);
                    }
                    ui.end_row();
                    let mx = l.color.max_element().max(1e-6);
                    let mut rgb = [l.color.x / mx, l.color.y / mx, l.color.z / mx];
                    let mut inten = mx;
                    ui.label("color");
                    let mut cch = ui.color_edit_button_rgb(&mut rgb).changed();
                    ui.end_row();
                    ui.label("intensity");
                    let sp = inten as f64 * 0.01 + 0.01;
                    cch |= ui.add(egui::DragValue::new(&mut inten).speed(sp).range(0.0..=1e7)).changed();
                    ui.end_row();
                    if cch {
                        l.color = Vec3::from(rgb) * inten;
                    }
                    ui.label("range");
                    ui.add(egui::DragValue::new(&mut l.range).speed(4.0).range(8.0..=1e9));
                    ui.end_row();
                    ui.label("falloff c/l/q");
                    ui.horizontal(|ui| {
                        ui.add(egui::DragValue::new(&mut l.atten.x).speed(0.01).range(0.0..=1e6));
                        ui.add(egui::DragValue::new(&mut l.atten.y).speed(0.001).range(0.0..=1e6));
                        ui.add(egui::DragValue::new(&mut l.atten.z).speed(0.001).range(0.0..=1e6));
                    });
                    ui.end_row();
                    if l.kind == LightKind::Spot {
                        let mut inner = l.stopdot.clamp(-1.0, 1.0).acos().to_degrees();
                        let mut outer = l.stopdot2.clamp(-1.0, 1.0).acos().to_degrees();
                        ui.label("cone in/out");
                        ui.horizontal(|ui| {
                            if ui.add(egui::DragValue::new(&mut inner).speed(0.25).range(0.0..=89.0).suffix("°")).changed() {
                                l.stopdot = inner.to_radians().cos();
                            }
                            if ui.add(egui::DragValue::new(&mut outer).speed(0.25).range(0.0..=89.5).suffix("°")).changed() {
                                l.stopdot2 = outer.to_radians().cos();
                            }
                        });
                        ui.end_row();
                        ui.label("exponent");
                        ui.add(egui::DragValue::new(&mut l.exponent).speed(0.05).range(0.0..=64.0));
                        ui.end_row();
                    }
                    ui.label("");
                    ui.checkbox(&mut l.shadows, "cast shadows");
                    ui.end_row();
                    ui.label("");
                    ui.checkbox(&mut l.volumetric, "volumetric fog");
                    ui.end_row();
                });
                if l.shadows && !has_slot {
                    ui.colored_label(Color32::from_rgb(240, 180, 60), "no free shadow slot, light is unshadowed");
                }
                let moved = l.pos != before.pos || l.dir != before.dir || l.kind != before.kind || l.range != before.range || l.stopdot2 != before.stopdot2;
                ui.horizontal(|ui| {
                    if ui.button("duplicate").clicked() {
                        duplicate = true;
                    }
                    if ui.button("delete").clicked() {
                        delete = true;
                    }
                    if ui.button("fly to").clicked() {
                        cam.pos = l.pos - cam.forward() * 160.0;
                    }
                });
                if moved {
                    r.dirty[i] = true;
                }
            });
        if duplicate {
            let mut l = r.lights[i].clone();
            l.pos += Vec3::new(32.0, 0.0, 0.0);
            self.add(r, l);
        }
        if delete {
            self.delete_selected(r);
        }
        if !open {
            self.show_props = false;
        }
    }
}
