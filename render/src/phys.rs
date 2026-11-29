use crate::world::{ObjKind, World};
use glam::{Mat4, Quat, Vec3};
use rapier3d::control::{CharacterAutostep, CharacterLength, KinematicCharacterController};
use rapier3d::prelude::*;

const TICK: f32 = 1.0 / 66.0;
const STAND_H: f32 = 36.0;
const CROUCH_H: f32 = 18.0;
const HALF_W: f32 = 15.5;
const GRAVITY: f32 = 600.0;
const PICKUP_MASS: f32 = 35.0;

const G_WORLD: Group = Group::GROUP_1;
const G_CLIP: Group = Group::GROUP_2;
const G_OBJ: Group = Group::GROUP_3;
const G_PLAYER: Group = Group::GROUP_4;

fn rv(v: Vec3) -> Vector {
    Vector::new(v.x, v.y, v.z)
}

fn gv(v: Vector) -> Vec3 {
    Vec3::new(v.x, v.y, v.z)
}

fn rq(q: Quat) -> Rotation {
    Rotation::from_xyzw(q.x, q.y, q.z, q.w)
}

fn gq(q: Rotation) -> Quat {
    Quat::from_xyzw(q.x, q.y, q.z, q.w)
}

fn groups(m: Group, f: Group) -> InteractionGroups {
    InteractionGroups::new(m, f, InteractionTestMode::And)
}

#[derive(Default, Clone, Copy)]
pub struct Input {
    pub fwd: f32,
    pub right: f32,
    pub up: f32,
    pub jump: bool,
    pub crouch: bool,
    pub sprint: bool,
    pub walk: bool,
    pub yaw: f32,
    pub pitch: f32,
}

pub struct Player {
    pub center: Vec3,
    pub vel: Vec3,
    pub on_ground: bool,
    pub crouched: bool,
    pub noclip: bool,
}

impl Player {
    pub fn half_h(&self) -> f32 {
        if self.crouched {
            CROUCH_H
        } else {
            STAND_H
        }
    }
    pub fn eye(&self) -> Vec3 {
        let feet = self.center.z - self.half_h();
        Vec3::new(self.center.x, self.center.y, feet + if self.crouched { 28.0 } else { 64.0 })
    }
}

struct ObjState {
    body: RigidBodyHandle,
    kind: ObjKind,
    origin: Vec3,
    rot0: Quat,
    init_inv: Mat4,
    center_local: Vec3,
    open: f32,
    target: f32,
    sign: f32,
    mass: f32,
}

pub struct Physics {
    pw: PhysicsWorld,
    objs: Vec<ObjState>,
    pub player: Player,
    held: Option<usize>,
    hold_dist: f32,
    acc: f32,
    kcc: KinematicCharacterController,
    jump_latch: bool,
}

fn angle_vectors(yaw: f32, pitch: f32) -> (Vec3, Vec3) {
    let (y, p) = (yaw.to_radians(), pitch.to_radians());
    let fwd = Vec3::new(p.cos() * y.cos(), p.cos() * y.sin(), p.sin());
    let right = fwd.cross(Vec3::Z).normalize_or(Vec3::X);
    (fwd, right)
}

impl Physics {
    pub fn new(world: &World) -> Physics {
        let mut pw = PhysicsWorld::new();
        pw.gravity = Vector::new(0.0, 0.0, -GRAVITY);
        pw.integration_parameters.length_unit = 40.0;
        pw.integration_parameters.dt = TICK;
        let mut nh = 0;
        for (pts, clip) in &world.hulls {
            let p: Vec<Vector> = pts.iter().map(|q| rv(*q)).collect();
            if let Some(cb) = ColliderBuilder::convex_hull(&p) {
                let g = if *clip { groups(G_CLIP, G_PLAYER) } else { groups(G_WORLD, Group::ALL) };
                pw.insert_collider(cb.collision_groups(g).friction(0.8), None);
                nh += 1;
            }
        }
        if !world.col_tris.is_empty() {
            let mut verts = Vec::with_capacity(world.col_tris.len() * 3);
            let mut idx = Vec::with_capacity(world.col_tris.len());
            for t in &world.col_tris {
                let b = verts.len() as u32;
                verts.extend(t.iter().map(|q| rv(*q)));
                idx.push([b, b + 1, b + 2]);
            }
            if let Ok(cb) = ColliderBuilder::trimesh(verts, idx) {
                pw.insert_collider(cb.collision_groups(groups(G_WORLD, Group::ALL)).friction(0.8), None);
            }
        }
        let mut objs = Vec::new();
        for (i, o) in world.objects.iter().enumerate() {
            let dynamic = matches!(o.kind, ObjKind::Prop);
            let rb = if dynamic { RigidBodyBuilder::dynamic().ccd_enabled(true).angular_damping(0.4).linear_damping(0.05) } else { RigidBodyBuilder::kinematic_position_based() };
            let body = pw.insert_body(rb.pose(Pose::from_parts(rv(o.origin), rq(o.rot))).user_data(i as u128 + 1));
            let pieces = o.hulls.iter().filter(|h| h.len() >= 4).count().max(1);
            let mut pts_all = Vec::new();
            for h in &o.hulls {
                let p: Vec<Vector> = h.iter().map(|q| rv(*q)).collect();
                pts_all.extend(h.iter().copied());
                if let Some(cb) = ColliderBuilder::convex_hull(&p) {
                    let cb = cb.collision_groups(groups(G_OBJ, G_WORLD | G_OBJ | G_PLAYER)).friction(0.7);
                    let cb = if dynamic { cb.mass(o.mass.max(0.5) / pieces as f32) } else { cb };
                    pw.insert_collider(cb, Some(body));
                }
            }
            let center_local = if pts_all.is_empty() { Vec3::ZERO } else { pts_all.iter().fold(Vec3::ZERO, |a, b| a + *b) / pts_all.len() as f32 };
            let init = Mat4::from_rotation_translation(o.rot, o.origin);
            objs.push(ObjState { body, kind: o.kind, origin: o.origin, rot0: o.rot, init_inv: init.inverse(), center_local, open: 0.0, target: 0.0, sign: 1.0, mass: o.mass });
        }
        eprintln!("physics: {} hulls, {} disp tris, {} objects", nh, world.col_tris.len(), objs.len());
        let feet = world.spawn.0 - Vec3::new(0.0, 0.0, 64.0);
        let kcc = KinematicCharacterController {
            up: Vector::Z,
            offset: CharacterLength::Absolute(0.25),
            slide: true,
            autostep: Some(CharacterAutostep { max_height: CharacterLength::Absolute(18.0), min_width: CharacterLength::Absolute(2.0), include_dynamic_bodies: false }),
            max_slope_climb_angle: 45.57f32.to_radians(),
            min_slope_slide_angle: 45.57f32.to_radians(),
            snap_to_ground: Some(CharacterLength::Absolute(6.0)),
            ..Default::default()
        };
        Physics {
            pw,
            objs,
            player: Player { center: feet + Vec3::new(0.0, 0.0, STAND_H + 1.0), vel: Vec3::ZERO, on_ground: false, crouched: false, noclip: false },
            held: None,
            hold_dist: 60.0,
            acc: 0.0,
            kcc,
            jump_latch: false,
        }
    }

    pub fn teleport(&mut self, eye: Vec3) {
        let hh = self.player.half_h();
        let feet = eye.z - if self.player.crouched { 28.0 } else { 64.0 };
        self.player.center = Vec3::new(eye.x, eye.y, feet + hh);
        self.player.vel = Vec3::ZERO;
    }

    fn shape(&self) -> Cuboid {
        Cuboid::new(Vector::new(HALF_W, HALF_W, self.player.half_h()))
    }

    fn player_filter<'a>(&self) -> QueryFilter<'a> {
        let mut f = QueryFilter::default().exclude_sensors().groups(groups(G_PLAYER, G_WORLD | G_CLIP | G_OBJ));
        if let Some(h) = self.held {
            f = f.exclude_rigid_body(self.objs[h].body);
        }
        f
    }

    fn move_player(&mut self, inp: &Input) {
        let (fwd, right) = angle_vectors(inp.yaw, inp.pitch);
        if self.player.noclip {
            let speed = if inp.sprint { 1600.0 } else { 600.0 };
            let up = right.cross(fwd);
            let d = fwd * inp.fwd + right * inp.right + Vec3::Z * inp.up;
            self.player.center += d * speed * TICK;
            let _ = up;
            self.player.vel = Vec3::ZERO;
            return;
        }
        let want_crouch = inp.crouch;
        if want_crouch && !self.player.crouched {
            self.player.crouched = true;
            self.player.center.z -= STAND_H - CROUCH_H;
        } else if !want_crouch && self.player.crouched {
            let probe = Cuboid::new(Vector::new(HALF_W, HALF_W, CROUCH_H));
            let qp = self.pw.query_pipeline_with_filter(self.player_filter());
            let pose = Pose::from_translation(rv(self.player.center));
            let mv = self.kcc.move_shape(TICK, &qp, &probe, &pose, Vector::new(0.0, 0.0, (STAND_H - CROUCH_H) * 2.0), |_| {});
            if mv.translation.z >= (STAND_H - CROUCH_H) * 2.0 - 0.5 {
                self.player.crouched = false;
                self.player.center.z += STAND_H - CROUCH_H;
            }
        }
        let fh = Vec3::new(fwd.x, fwd.y, 0.0).normalize_or(Vec3::X);
        let rh = Vec3::new(right.x, right.y, 0.0).normalize_or(Vec3::Y);
        let mut wish = fh * inp.fwd + rh * inp.right;
        let wl = wish.length();
        if wl > 1e-3 {
            wish /= wl;
        }
        let maxspeed = if self.player.crouched {
            70.0
        } else if inp.sprint {
            400.0
        } else if inp.walk {
            100.0
        } else {
            200.0
        };
        let v = &mut self.player.vel;
        if self.player.on_ground {
            let sp = Vec3::new(v.x, v.y, 0.0).length();
            if sp > 0.1 {
                let drop = sp.max(100.0) * 8.0 * TICK;
                let ns = (sp - drop).max(0.0) / sp;
                v.x *= ns;
                v.y *= ns;
            }
        }
        if wl > 1e-3 {
            let ws = if self.player.on_ground { maxspeed } else { maxspeed.min(30.0) };
            let cur = v.dot(wish);
            let add = ws - cur;
            if add > 0.0 {
                let a = (10.0 * TICK * maxspeed).min(add);
                *v += wish * a;
            }
        }
        if inp.jump && self.player.on_ground && !self.jump_latch {
            v.z = 200.0;
            self.player.on_ground = false;
            self.jump_latch = true;
        }
        if !inp.jump {
            self.jump_latch = false;
        }
        if !self.player.on_ground {
            v.z -= GRAVITY * TICK;
        }
        let desired = *v * TICK;
        let shape = self.shape();
        let pose = Pose::from_translation(rv(self.player.center));
        let mut hits: Vec<ColliderHandle> = Vec::new();
        let mv = {
            let qp = self.pw.query_pipeline_with_filter(self.player_filter());
            self.kcc.move_shape(TICK, &qp, &shape, &pose, rv(desired), |c| hits.push(c.handle))
        };
        let t = gv(mv.translation);
        self.player.center += t;
        let was_falling = self.player.vel.z <= 0.0;
        self.player.on_ground = mv.grounded && was_falling;
        if self.player.on_ground {
            self.player.vel.z = 0.0;
        } else if desired.z > 0.0 && t.z < desired.z * 0.5 {
            self.player.vel.z = 0.0;
        }
        let dxy = Vec3::new(desired.x, desired.y, 0.0);
        if dxy.length() > 1e-4 {
            let txy = Vec3::new(t.x, t.y, 0.0);
            let keep = txy.length() / dxy.length();
            if keep < 0.999 {
                self.player.vel.x = t.x / TICK;
                self.player.vel.y = t.y / TICK;
            }
        }
        let push = Vec3::new(self.player.vel.x, self.player.vel.y, 0.0);
        for h in hits {
            let Some(c) = self.pw.colliders.get(h) else { continue };
            let Some(bh) = c.parent() else { continue };
            if Some(bh) == self.held.map(|i| self.objs[i].body) {
                continue;
            }
            if let Some(b) = self.pw.bodies.get_mut(bh) {
                if b.is_dynamic() {
                    let m = b.mass().max(1.0);
                    let dv = push.normalize_or_zero() * (push.length().min(200.0) * 0.6);
                    b.apply_impulse(rv(dv * m.min(80.0) * TICK * 6.0), true);
                }
            }
        }
    }

    fn update_doors(&mut self) {
        for o in self.objs.iter_mut() {
            let (rate, pose) = match o.kind {
                ObjKind::Prop => continue,
                ObjKind::Slide { dir, dist, speed } => {
                    let rate = if dist > 0.0 { speed / dist } else { 10.0 };
                    let p = o.origin + dir * dist * o.open;
                    (rate, Pose::from_parts(rv(p), rq(o.rot0)))
                }
                ObjKind::Rotate { axis, angle, speed, .. } => {
                    let rate = if angle.abs() > 0.0 { speed / angle.abs() } else { 10.0 };
                    let r = Quat::from_axis_angle(axis, (angle * o.open * o.sign).to_radians()) * o.rot0;
                    (rate, Pose::from_parts(rv(o.origin), rq(r)))
                }
            };
            if (o.open - o.target).abs() > 1e-4 {
                let step = rate * TICK;
                o.open = if o.target > o.open { (o.open + step).min(o.target) } else { (o.open - step).max(o.target) };
            }
            if let Some(b) = self.pw.bodies.get_mut(o.body) {
                b.set_next_kinematic_position(pose);
            }
        }
    }

    fn update_held(&mut self, inp: &Input) {
        let Some(i) = self.held else { return };
        let (fwd, _) = angle_vectors(inp.yaw, inp.pitch);
        let target = self.player.eye() + fwd * self.hold_dist;
        let body = self.objs[i].body;
        let cl = self.objs[i].center_local;
        let Some(b) = self.pw.bodies.get_mut(body) else {
            self.held = None;
            return;
        };
        let pos = b.position();
        let c = gv(pos.translation) + gq(pos.rotation) * cl;
        let d = target - c;
        if d.length() > 200.0 {
            b.set_gravity_scale(1.0, true);
            self.held = None;
            return;
        }
        let v = (d / TICK * 0.5).clamp_length_max(1500.0);
        b.set_linvel(rv(v), true);
        let av = gv(b.angvel()) * 0.6;
        b.set_angvel(rv(av), true);
    }

    pub fn step(&mut self, dt: f32, inp: &Input) {
        self.acc = (self.acc + dt).min(TICK * 6.0);
        while self.acc >= TICK {
            self.acc -= TICK;
            self.move_player(inp);
            self.update_doors();
            self.update_held(inp);
            self.pw.step();
        }
    }

    pub fn use_key(&mut self, inp: &Input) {
        if let Some(i) = self.held.take() {
            if let Some(b) = self.pw.bodies.get_mut(self.objs[i].body) {
                b.set_gravity_scale(1.0, true);
            }
            return;
        }
        let (fwd, _) = angle_vectors(inp.yaw, inp.pitch);
        let eye = self.player.eye();
        let ray = Ray::new(rv(eye), rv(fwd));
        let filter = QueryFilter::default().exclude_sensors().groups(groups(G_PLAYER, G_WORLD | G_OBJ));
        let hit = self.pw.query_pipeline_with_filter(filter).cast_ray(&ray, 110.0, true);
        let Some((ch, toi)) = hit else { return };
        let Some(bh) = self.pw.colliders.get(ch).and_then(|c| c.parent()) else { return };
        let Some(b) = self.pw.bodies.get(bh) else { return };
        let oi = b.user_data as usize;
        if oi == 0 {
            return;
        }
        let i = oi - 1;
        let o = &mut self.objs[i];
        match o.kind {
            ObjKind::Prop => {
                if o.mass <= PICKUP_MASS {
                    self.hold_dist = (toi + 10.0).clamp(40.0, 90.0);
                    if let Some(b) = self.pw.bodies.get_mut(bh) {
                        b.set_gravity_scale(0.0, true);
                    }
                    self.held = Some(i);
                }
            }
            ObjKind::Slide { .. } => {
                o.target = if o.target > 0.5 { 0.0 } else { 1.0 };
            }
            ObjKind::Rotate { axis, away, .. } => {
                if o.target < 0.5 && o.open < 0.01 {
                    o.sign = 1.0;
                    if away {
                        let c = o.origin + o.rot0 * o.center_local;
                        let r = c - o.origin;
                        let vel = axis.cross(r);
                        let to_door = c - eye;
                        if vel.dot(to_door) < 0.0 {
                            o.sign = -1.0;
                        }
                    }
                }
                o.target = if o.target > 0.5 { 0.0 } else { 1.0 };
            }
        }
    }

    pub fn throw(&mut self, inp: &Input) {
        let Some(i) = self.held.take() else { return };
        let (fwd, _) = angle_vectors(inp.yaw, inp.pitch);
        if let Some(b) = self.pw.bodies.get_mut(self.objs[i].body) {
            b.set_gravity_scale(1.0, true);
            let m = b.mass().max(1.0);
            let speed = (24000.0 / m).clamp(200.0, 1000.0);
            b.set_linvel(rv(fwd * speed + self.player.vel), true);
        }
    }

    pub fn ray(&self, from: Vec3, to: Vec3) -> Option<f32> {
        let d = to - from;
        let len = d.length();
        let ray = Ray::new(rv(from), rv(d / len));
        let filter = QueryFilter::default().groups(groups(G_PLAYER, G_WORLD | G_OBJ));
        self.pw.query_pipeline_with_filter(filter).cast_ray(&ray, len, true).map(|h| h.1)
    }

    pub fn holding(&self) -> bool {
        self.held.is_some()
    }

    pub fn object_mats(&self) -> Vec<Mat4> {
        self.objs
            .iter()
            .map(|o| {
                let Some(b) = self.pw.bodies.get(o.body) else { return Mat4::IDENTITY };
                let p = b.position();
                Mat4::from_rotation_translation(gq(p.rotation), gv(p.translation)) * o.init_inv
            })
            .collect()
    }
}
