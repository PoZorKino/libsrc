use crate::world::{ObjKind, World};
use glam::{Mat4, Quat, Vec3};
use rapier3d::prelude::*;

const TICK: f32 = 1.0 / 60.0;
const HULL_W: f32 = 16.0;
const STAND_HULL: f32 = 72.0;
const DUCK_HULL: f32 = 36.0;
const VIEW_STAND: f32 = 64.0;
const VIEW_DUCK: f32 = 28.0;
const GRAVITY: f32 = 600.0;
const MAXSPEED: f32 = 175.0;
const MOVE_SPEED: f32 = 450.0;
const ACCELERATE: f32 = 10.0;
const AIR_ACCELERATE: f32 = 5.0;
const AIR_WISH_CAP: f32 = 60.0;
const FRICTION: f32 = 4.0;
const EDGE_FRICTION: f32 = 2.0;
const STOPSPEED: f32 = 100.0;
const STEPSIZE: f32 = 18.0;
const MAXVELOCITY: f32 = 3500.0;
const NORMAL_MAXSPEED: f32 = 320.0;
const CRITICAL_SLOPE: f32 = 0.7;
const NON_JUMP_VELOCITY: f32 = 140.0;
const DIST_EPSILON: f32 = 0.03125;
const COORD_RESOLUTION: f32 = 1.0 / 32.0;
const JUMP_HEIGHT: f32 = 45.0;
const DUCK_TIME: i32 = 1000;
const TIME_TO_DUCK: i32 = 400;
const TIME_TO_UNDUCK: i32 = 200;
const MAX_CLIP_PLANES: usize = 5;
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
    origin: Vec3,
    view_z: f32,
    ducking: bool,
    ducked: bool,
    duck_ms: i32,
    air_duck: bool,
    old_jump: bool,
    old_duck: bool,
    surface_friction: f32,
    prev_ground_n: Vec3,
}

impl Player {
    fn new(feet: Vec3) -> Player {
        let mut p = Player {
            center: Vec3::ZERO,
            vel: Vec3::ZERO,
            on_ground: false,
            crouched: false,
            noclip: false,
            origin: feet,
            view_z: VIEW_STAND,
            ducking: false,
            ducked: false,
            duck_ms: 0,
            air_duck: false,
            old_jump: false,
            old_duck: false,
            surface_friction: 1.0,
            prev_ground_n: Vec3::Z,
        };
        p.sync();
        p
    }
    fn hull(&self) -> f32 {
        if self.crouched {
            DUCK_HULL
        } else {
            STAND_HULL
        }
    }
    fn sync(&mut self) {
        self.center = self.origin + Vec3::Z * (self.hull() * 0.5);
    }
    pub fn half_h(&self) -> f32 {
        self.hull() * 0.5
    }
    pub fn eye(&self) -> Vec3 {
        self.origin + Vec3::Z * self.view_z
    }
    pub fn feet(&self) -> Vec3 {
        self.origin
    }
}

struct Tr {
    frac: f32,
    end: Vec3,
    n: Vec3,
    startsolid: bool,
    allsolid: bool,
    hit: Option<ColliderHandle>,
}

fn simple_spline(v: f32) -> f32 {
    let s = v * v;
    3.0 * s - 2.0 * s * v
}

fn frac_ducked(ms: i32) -> f32 {
    (ms as f32 / TIME_TO_DUCK as f32).clamp(0.0, 1.0)
}

fn frac_unducked(ms: i32) -> f32 {
    (ms as f32 / TIME_TO_UNDUCK as f32).clamp(0.0, 1.0)
}

fn clip_velocity(v: Vec3, n: Vec3, overbounce: f32) -> Vec3 {
    let backoff = v.dot(n) * overbounce;
    let mut out = v - n * backoff;
    let adjust = out.dot(n);
    if adjust < 0.0 {
        out -= n * adjust;
    }
    out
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
    calm: f32,
}

pub struct Physics {
    pw: PhysicsWorld,
    objs: Vec<ObjState>,
    pub player: Player,
    held: Option<usize>,
    hold_dist: f32,
    acc: f32,
    touched: Vec<ColliderHandle>,
    pub autohop: bool,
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
            if dynamic {
                if let Some(b) = pw.bodies.get_mut(body) {
                    let a = b.activation_mut();
                    a.normalized_linear_threshold = 1.0;
                    a.angular_threshold = 1.0;
                    a.time_until_sleep = 0.5;
                }
            }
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
            objs.push(ObjState { body, kind: o.kind, origin: o.origin, rot0: o.rot, init_inv: init.inverse(), center_local, open: 0.0, target: 0.0, sign: 1.0, mass: o.mass, calm: 0.0 });
        }
        eprintln!("physics: {} hulls, {} disp tris, {} objects", nh, world.col_tris.len(), objs.len());
        let feet = world.spawn.0 - Vec3::new(0.0, 0.0, VIEW_STAND);
        Physics { pw, objs, player: Player::new(feet + Vec3::Z), held: None, hold_dist: 60.0, acc: 0.0, touched: Vec::new(), autohop: true }
    }

    pub fn teleport(&mut self, eye: Vec3) {
        self.player.origin = eye - Vec3::Z * self.player.view_z;
        self.player.vel = Vec3::ZERO;
        self.player.sync();
    }

    fn player_filter<'a>(&self) -> QueryFilter<'a> {
        let mut f = QueryFilter::default().exclude_sensors().groups(groups(G_PLAYER, G_WORLD | G_CLIP | G_OBJ));
        if let Some(h) = self.held {
            f = f.exclude_rigid_body(self.objs[h].body);
        }
        f
    }

    fn trace_hull(&self, start: Vec3, end: Vec3, ducked: bool) -> Tr {
        let h = if ducked { DUCK_HULL } else { STAND_HULL };
        let shape = Cuboid::new(Vector::new(HULL_W, HULL_W, h * 0.5));
        let off = Vec3::Z * (h * 0.5);
        let qp = self.pw.query_pipeline_with_filter(self.player_filter());
        let pose = Pose::from_translation(rv(start + off));
        let startsolid = qp.intersect_shape(pose, &shape).any(|(_, c)| match rapier3d::parry::query::contact(&pose, &shape, c.position(), c.shape(), 0.0) {
            Ok(Some(k)) => k.dist < -0.01,
            Ok(None) => false,
            Err(_) => true,
        });
        let d = end - start;
        let len = d.length();
        if len < 1e-6 {
            return Tr { frac: if startsolid { 0.0 } else { 1.0 }, end: start, n: Vec3::ZERO, startsolid, allsolid: startsolid, hit: None };
        }
        let opts = rapier3d::parry::query::ShapeCastOptions { max_time_of_impact: 1.0, target_distance: 0.0, stop_at_penetration: false, compute_impact_geometry_on_penetration: true };
        match qp.cast_shape(&pose, rv(d), &shape, opts) {
            None => Tr { frac: 1.0, end, n: Vec3::ZERO, startsolid, allsolid: false, hit: None },
            Some((ch, hit)) => {
                let toi = hit.time_of_impact;
                let mut n = gv(hit.normal1).normalize_or_zero();
                if n.dot(d) > 0.0 {
                    n = -n;
                }
                let into = (-d.dot(n)).max(1e-6);
                let back = (DIST_EPSILON / into).min(toi);
                let frac = (toi - back).clamp(0.0, 1.0);
                Tr { frac, end: start + d * frac, n, startsolid, allsolid: startsolid && toi <= 0.0, hit: Some(ch) }
            }
        }
    }

    fn trace(&self, start: Vec3, end: Vec3) -> Tr {
        self.trace_hull(start, end, self.player.crouched)
    }

    fn check_stuck(&mut self) {
        let o = self.player.origin;
        if !self.trace(o, o).startsolid {
            return;
        }
        let offs = [Vec3::Z, Vec3::X, -Vec3::X, Vec3::Y, -Vec3::Y, -Vec3::Z];
        for step in 1..=36 {
            for d in offs {
                let t = o + d * step as f32;
                if !self.trace(t, t).startsolid {
                    self.player.origin = t;
                    return;
                }
            }
        }
    }

    fn try_player_move(&mut self) -> u32 {
        let mut planes: Vec<Vec3> = Vec::new();
        let primal = self.player.vel;
        let mut original = self.player.vel;
        let mut time_left = TICK;
        let mut all_fraction = 0.0;
        let mut blocked = 0u32;
        for _ in 0..4 {
            if self.player.vel.length() == 0.0 {
                break;
            }
            let end = self.player.origin + self.player.vel * time_left;
            let pm = self.trace(self.player.origin, end);
            all_fraction += pm.frac;
            if pm.allsolid {
                self.player.vel = Vec3::ZERO;
                return 4;
            }
            if pm.frac > 0.0 {
                self.player.origin = pm.end;
                original = self.player.vel;
                planes.clear();
            }
            if pm.frac == 1.0 {
                break;
            }
            if let Some(h) = pm.hit {
                self.touched.push(h);
            }
            if pm.n.z > CRITICAL_SLOPE {
                blocked |= 1;
            }
            if pm.n.z == 0.0 {
                blocked |= 2;
            }
            time_left -= time_left * pm.frac;
            if planes.len() >= MAX_CLIP_PLANES {
                self.player.vel = Vec3::ZERO;
                break;
            }
            planes.push(pm.n);
            if planes.len() == 1 && !self.player.on_ground {
                let nv = clip_velocity(original, planes[0], 1.0);
                self.player.vel = nv;
                original = nv;
            } else {
                let mut ok = None;
                for i in 0..planes.len() {
                    let v = clip_velocity(original, planes[i], 1.0);
                    if (0..planes.len()).all(|j| j == i || v.dot(planes[j]) >= 0.0) {
                        ok = Some(v);
                        break;
                    }
                }
                match ok {
                    Some(v) => self.player.vel = v,
                    None => {
                        if planes.len() != 2 {
                            self.player.vel = Vec3::ZERO;
                            break;
                        }
                        let dir = planes[0].cross(planes[1]).normalize_or_zero();
                        self.player.vel = dir * dir.dot(self.player.vel);
                    }
                }
                if self.player.vel.dot(primal) <= 0.0 {
                    self.player.vel = Vec3::ZERO;
                    break;
                }
            }
        }
        if all_fraction == 0.0 {
            self.player.vel = Vec3::ZERO;
        }
        blocked
    }

    fn accelerate(&mut self, wishdir: Vec3, wishspeed: f32, accel: f32) {
        let add = wishspeed - self.player.vel.dot(wishdir);
        if add <= 0.0 {
            return;
        }
        let a = (accel * TICK * wishspeed * self.player.surface_friction).min(add);
        self.player.vel += wishdir * a;
    }

    fn air_accelerate(&mut self, wishdir: Vec3, wishspeed: f32, accel: f32) {
        let wishspd = wishspeed.min(AIR_WISH_CAP);
        let add = wishspd - self.player.vel.dot(wishdir);
        if add <= 0.0 {
            return;
        }
        let a = (accel * wishspeed * TICK * self.player.surface_friction).min(add);
        self.player.vel += wishdir * a;
    }

    fn friction(&mut self) {
        let speed = self.player.vel.length();
        if speed < 0.1 {
            return;
        }
        let mut drop = 0.0;
        if self.player.on_ground {
            let mut friction = FRICTION * self.player.surface_friction;
            let dir = Vec3::new(self.player.vel.x, self.player.vel.y, 0.0).normalize_or_zero();
            let start = self.player.origin + dir * 16.0 + Vec3::Z;
            let stop = start - Vec3::Z * 49.0;
            if self.trace_hull(start, stop, self.player.crouched).frac == 1.0 {
                friction *= EDGE_FRICTION;
            }
            let control = if speed < STOPSPEED { STOPSPEED } else { speed };
            drop += control * friction * TICK;
        }
        let ns = (speed - drop).max(0.0);
        if ns != speed {
            self.player.vel *= ns / speed;
        }
    }

    fn check_velocity(&mut self) {
        let v = &mut self.player.vel;
        for c in [&mut v.x, &mut v.y, &mut v.z] {
            if !c.is_finite() {
                *c = 0.0;
            }
            *c = c.clamp(-MAXVELOCITY, MAXVELOCITY);
        }
    }

    fn stay_on_ground(&mut self) {
        let o = self.player.origin;
        let up = self.trace(o, o + Vec3::Z);
        let start = up.end;
        let tr = self.trace(start, o - Vec3::Z * STEPSIZE);
        if tr.frac > 0.0 && tr.frac < 1.0 && !tr.startsolid && tr.n.z >= CRITICAL_SLOPE {
            let delta = tr.end.z - o.z;
            if delta.abs() > 0.5 * COORD_RESOLUTION {
                self.player.origin = tr.end;
            }
        }
    }

    fn step_move(&mut self, dest: Vec3) {
        let _ = dest;
        let pos = self.player.origin;
        let vel = self.player.vel;
        self.try_player_move();
        let down_pos = self.player.origin;
        let down_vel = self.player.vel;
        self.player.origin = pos;
        self.player.vel = vel;
        let up = self.trace(pos, pos + Vec3::Z * (STEPSIZE + DIST_EPSILON));
        if !up.startsolid && !up.allsolid {
            self.player.origin = up.end;
        }
        self.try_player_move();
        let o = self.player.origin;
        let down = self.trace(o, o - Vec3::Z * (STEPSIZE + DIST_EPSILON));
        if down.n.z < CRITICAL_SLOPE {
            self.player.origin = down_pos;
            self.player.vel = down_vel;
            return;
        }
        if !down.startsolid && !down.allsolid {
            self.player.origin = down.end;
        }
        let up_pos = self.player.origin;
        if (down_pos - pos).length_squared() > (up_pos - pos).length_squared() {
            self.player.origin = down_pos;
            self.player.vel = down_vel;
        } else {
            self.player.vel.z = down_vel.z;
        }
    }

    fn wish(&self, inp: &Input, ground: bool) -> (Vec3, Vec3, f32) {
        let (mut fwd, right) = angle_vectors(inp.yaw, inp.pitch);
        let mut right = Vec3::new(right.x, right.y, 0.0);
        if ground || (fwd.z < 0.5 && fwd.z > -0.5) {
            fwd = Vec3::new(fwd.x, fwd.y, 0.0).normalize_or_zero();
        } else {
            fwd.z = 0.0;
        }
        right = right.normalize_or_zero();
        let mut fmove = inp.fwd * MOVE_SPEED;
        let mut smove = inp.right * MOVE_SPEED;
        let mag = (fmove * fmove + smove * smove).sqrt();
        if mag > MAXSPEED {
            fmove *= MAXSPEED / mag;
            smove *= MAXSPEED / mag;
        }
        if self.player.crouched && self.player.on_ground {
            fmove *= 1.0 / 3.0;
            smove *= 1.0 / 3.0;
        }
        let mut wishvel = fwd * fmove + right * smove;
        wishvel.z = 0.0;
        let mut wishdir = wishvel;
        let mut wishspeed = wishdir.length();
        if wishspeed > 0.0 {
            wishdir /= wishspeed;
        }
        if wishspeed > MAXSPEED {
            wishvel *= MAXSPEED / wishspeed;
            wishspeed = MAXSPEED;
        }
        (wishvel, wishdir, wishspeed)
    }

    fn walk_move(&mut self, inp: &Input) {
        let (_, wishdir, wishspeed) = self.wish(inp, true);
        self.accelerate(wishdir, wishspeed, ACCELERATE);
        if self.player.vel.length() < 1.0 {
            self.player.vel = Vec3::ZERO;
            return;
        }
        let dest = self.player.origin + self.player.vel * TICK;
        let pm = self.trace(self.player.origin, dest);
        if pm.frac == 1.0 {
            self.player.origin = pm.end;
            self.stay_on_ground();
            return;
        }
        if let Some(h) = pm.hit {
            self.touched.push(h);
        }
        if pm.n.z > CRITICAL_SLOPE {
            let speed = self.player.vel.length();
            let wd = self.player.vel / speed;
            let tr = wd.cross(pm.n);
            let tf = pm.n.cross(tr).normalize_or_zero();
            let end = self.player.origin + (self.player.vel * pm.frac + tf * (1.0 - pm.frac) * speed) * TICK;
            if !self.trace(end, end).startsolid {
                self.player.origin = end;
            } else {
                self.step_move(dest);
            }
        } else {
            self.step_move(dest);
        }
        self.stay_on_ground();
    }

    fn air_move(&mut self, inp: &Input) {
        let (_, wishdir, wishspeed) = self.wish(inp, false);
        self.air_accelerate(wishdir, wishspeed, AIR_ACCELERATE);
        self.try_player_move();
    }

    fn categorize_position(&mut self) {
        self.player.surface_friction = 1.0;
        let o = self.player.origin;
        let mut point = o - Vec3::Z * 2.0;
        let normal_vel = self.player.vel.z;
        let moving_up_rapidly = normal_vel > NON_JUMP_VELOCITY;
        let mut move_to_end = false;
        if self.player.on_ground {
            move_to_end = true;
            point -= Vec3::Z * STEPSIZE;
        }
        if moving_up_rapidly {
            self.player.on_ground = false;
            return;
        }
        let pm = self.trace(o, point);
        let did_hit = pm.frac < 1.0;
        let speed = self.player.vel.length();
        let mut ramp_launch = false;
        if self.player.on_ground && speed > NORMAL_MAXSPEED && (self.player.prev_ground_n.dot(pm.n) < 1.0 || !did_hit) {
            let vel_cross_up = (self.player.vel / speed).cross(Vec3::Z);
            let nn = pm.n.cross(self.player.prev_ground_n);
            let prev2d = Vec3::new(self.player.prev_ground_n.x, self.player.prev_ground_n.y, 0.0).length_squared();
            if vel_cross_up.dot(nn) > 1e-3 || (prev2d > 0.0 && !did_hit) {
                ramp_launch = true;
                let tr = self.player.vel.cross(self.player.prev_ground_n);
                let tf = self.player.prev_ground_n.cross(tr).normalize_or_zero();
                self.player.vel = tf * speed;
            }
        }
        if !did_hit || pm.n.z < CRITICAL_SLOPE || ramp_launch {
            self.player.on_ground = false;
            if normal_vel > 0.0 && !self.player.noclip {
                self.player.surface_friction = 0.25;
            }
            move_to_end = false;
        } else {
            self.player.on_ground = true;
        }
        if move_to_end && !pm.startsolid && pm.frac > 0.0 && pm.frac < 1.0 {
            self.player.origin = pm.end;
        }
        if self.player.on_ground && did_hit {
            self.player.prev_ground_n = pm.n;
        }
    }

    fn check_jump(&mut self) {
        if !self.player.on_ground {
            self.player.old_jump = true;
            return;
        }
        if self.player.old_jump && !self.autohop {
            return;
        }
        self.player.on_ground = false;
        let mul = (2.0 * GRAVITY * JUMP_HEIGHT).sqrt();
        if self.player.ducking || self.player.crouched {
            self.player.vel.z = mul;
        } else {
            self.player.vel.z += mul;
        }
        self.player.vel.z -= GRAVITY * 0.5 * TICK;
        self.check_velocity();
        self.player.old_jump = true;
    }

    fn set_duck_view(&mut self, frac: f32) {
        let mut duck_view = VIEW_DUCK;
        let mut stand_view = VIEW_STAND;
        let in_air = !self.player.on_ground;
        if in_air && self.player.ducking && !self.player.air_duck {
            self.player.air_duck = true;
        }
        let delta = STAND_HULL - DUCK_HULL;
        if self.player.air_duck && (self.player.crouched || self.player.ducking) && !self.player.ducked && in_air {
            duck_view += delta;
        } else if self.player.air_duck && (self.player.crouched || self.player.ducking || self.player.ducked) && in_air {
            stand_view -= delta;
        }
        self.player.view_z = duck_view * frac + stand_view * (1.0 - frac);
    }

    fn fix_crouch_stuck(&mut self) {
        let o = self.player.origin;
        if !self.trace(o, o).startsolid {
            return;
        }
        for i in 1..=36 {
            let t = o + Vec3::Z * i as f32;
            if !self.trace(t, t).startsolid {
                self.player.origin = t;
                return;
            }
        }
    }

    fn finish_duck(&mut self) {
        let was = self.player.crouched;
        self.player.crouched = true;
        self.player.ducked = true;
        self.player.ducking = false;
        self.player.view_z = VIEW_DUCK;
        if !self.player.on_ground && !was {
            self.player.origin.z += STAND_HULL - DUCK_HULL;
        }
        self.fix_crouch_stuck();
        self.categorize_position();
    }

    fn unduck_origin(&self) -> Vec3 {
        let mut o = self.player.origin;
        if !self.player.on_ground && self.player.ducked {
            o.z -= STAND_HULL - DUCK_HULL;
        }
        o
    }

    fn can_unduck(&self) -> bool {
        let to = self.unduck_origin();
        let tr = self.trace_hull(self.player.origin, to, false);
        !tr.startsolid && tr.frac == 1.0 && !self.trace_hull(to, to, false).startsolid
    }

    fn finish_unduck(&mut self) {
        self.player.origin = self.unduck_origin();
        self.player.air_duck = false;
        self.player.ducked = false;
        self.player.crouched = false;
        self.player.ducking = false;
        self.player.view_z = VIEW_STAND;
        self.player.duck_ms = 0;
        self.categorize_position();
    }

    fn duck(&mut self, inp: &Input) {
        let pressed = inp.crouch && !self.player.old_duck;
        let released = !inp.crouch && self.player.old_duck;
        self.player.old_duck = inp.crouch;
        let in_air = !self.player.on_ground;
        let in_duck = self.player.crouched;
        if !(inp.crouch || self.player.ducking || in_duck) {
            if (self.player.view_z - VIEW_STAND).abs() > 0.1 {
                self.set_duck_view(0.0);
            }
            return;
        }
        if inp.crouch {
            if pressed && !in_duck {
                self.player.duck_ms = DUCK_TIME;
                self.player.ducking = true;
                self.player.air_duck = in_air;
            }
            if self.player.ducking {
                let ms = (DUCK_TIME - self.player.duck_ms).max(0);
                if ms > TIME_TO_DUCK || in_duck || in_air {
                    self.finish_duck();
                } else {
                    self.set_duck_view(simple_spline(frac_ducked(ms)));
                }
            }
            return;
        }
        if released {
            if in_duck {
                self.player.duck_ms = DUCK_TIME;
            } else if self.player.ducking && !self.player.ducked {
                let elapsed = DUCK_TIME - self.player.duck_ms;
                let rem = (frac_ducked(elapsed) * TIME_TO_UNDUCK as f32) as i32;
                self.player.duck_ms = DUCK_TIME - TIME_TO_UNDUCK + rem;
            }
        }
        if self.can_unduck() {
            if self.player.ducking || self.player.ducked {
                let ms = (DUCK_TIME - self.player.duck_ms).max(0);
                if ms > TIME_TO_UNDUCK || in_air {
                    self.finish_unduck();
                } else {
                    self.set_duck_view(simple_spline(1.0 - frac_unducked(ms)));
                    self.player.ducking = true;
                }
            }
        } else if self.player.duck_ms != DUCK_TIME {
            self.set_duck_view(1.0);
            self.player.duck_ms = DUCK_TIME;
            self.player.ducked = true;
            self.player.ducking = false;
            self.player.crouched = true;
        } else {
            let ms = (DUCK_TIME - self.player.duck_ms).max(0);
            if ms <= TIME_TO_UNDUCK {
                self.set_duck_view(simple_spline(1.0 - frac_unducked(ms)));
                self.player.ducking = true;
            }
        }
    }

    fn move_player(&mut self, inp: &Input) {
        let (fwd, right) = angle_vectors(inp.yaw, inp.pitch);
        if self.player.noclip {
            let speed = if inp.sprint { 1600.0 } else { 600.0 };
            let d = fwd * inp.fwd + right * inp.right + Vec3::Z * inp.up;
            self.player.origin += d * speed * TICK;
            self.player.vel = Vec3::ZERO;
            self.player.sync();
            return;
        }
        self.player.duck_ms = (self.player.duck_ms - (TICK * 1000.0) as i32).max(0);
        self.touched.clear();
        self.check_stuck();
        self.categorize_position();
        self.duck(inp);
        self.player.vel.z -= GRAVITY * 0.5 * TICK;
        self.check_velocity();
        if inp.jump {
            self.check_jump();
        } else {
            self.player.old_jump = false;
        }
        if self.player.on_ground {
            self.player.vel.z = 0.0;
            self.friction();
        }
        self.check_velocity();
        if self.player.on_ground {
            self.walk_move(inp);
        } else {
            self.air_move(inp);
        }
        self.categorize_position();
        self.check_velocity();
        self.player.vel.z -= GRAVITY * 0.5 * TICK;
        self.check_velocity();
        if self.player.on_ground {
            self.player.vel.z = 0.0;
        }
        self.player.sync();
        let push = Vec3::new(self.player.vel.x, self.player.vel.y, 0.0);
        let hits = std::mem::take(&mut self.touched);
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
            let moving = (o.open - o.target).abs() > 1e-4;
            if moving {
                let step = rate * TICK;
                o.open = if o.target > o.open { (o.open + step).min(o.target) } else { (o.open - step).max(o.target) };
            }
            if moving || o.calm >= 0.0 {
                if let Some(b) = self.pw.bodies.get_mut(o.body) {
                    b.set_next_kinematic_position(pose);
                }
                o.calm = if moving { 0.0 } else { -1.0 };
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

    fn settle_props(&mut self) {
        let held = self.held.map(|i| self.objs[i].body);
        for o in self.objs.iter_mut() {
            if !matches!(o.kind, ObjKind::Prop) || Some(o.body) == held {
                continue;
            }
            let Some(b) = self.pw.bodies.get_mut(o.body) else { continue };
            if b.is_sleeping() {
                o.calm = 0.0;
                continue;
            }
            if gv(b.linvel()).length() < 20.0 && gv(b.angvel()).length() < 0.6 {
                o.calm += TICK;
                if o.calm > 1.0 {
                    b.sleep();
                    o.calm = 0.0;
                }
            } else {
                o.calm = 0.0;
            }
        }
    }

    pub fn step(&mut self, dt: f32, inp: &Input) {
        self.acc = (self.acc + dt).min(TICK * 6.0);
        while self.acc >= TICK {
            self.acc -= TICK;
            self.move_player(inp);
            self.update_doors();
            self.update_held(inp);
            self.pw.step();
            self.settle_props();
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

    pub fn sees(&self, from: Vec3, to: Vec3) -> bool {
        let d = to - from;
        let len = d.length();
        if len < 1.0 {
            return true;
        }
        let ray = Ray::new(rv(from), rv(d / len));
        let filter = QueryFilter::default().groups(groups(G_PLAYER, G_WORLD));
        self.pw.query_pipeline_with_filter(filter).cast_ray(&ray, len - 8.0, true).is_none()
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
