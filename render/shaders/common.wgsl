struct Frame {
    view_proj: mat4x4f,
    inv_view_proj: mat4x4f,
    prev_view_proj: mat4x4f,
    view: mat4x4f,
    cam_pos: vec4f,
    cam_fwd: vec4f,
    screen: vec4f,
    params: vec4f,
    vol: vec4f,
    counts: vec4u,
    cascade_splits: vec4f,
    fog_color: vec4f,
    shadow_params: vec4f,
    sky_ambient: vec4f,
    fog_height: vec4f,
    sky_tex0: vec4u,
    sky_tex1: vec4u,
    sp0: vec4f,
    sp1: vec4f,
    sp2: vec4f,
    sp3: vec4f,
    sp4: vec4f,
    extra: vec4u,
    sky_fog: vec4f,
    sky_fog_color: vec4f,
}

struct Light {
    pos: vec3f,
    kind: u32,
    color: vec3f,
    range: f32,
    dir: vec3f,
    exponent: f32,
    atten: vec3f,
    shadow: i32,
    cone: vec4f,
    extra: vec4f,
}

@group(0) @binding(0) var<uniform> frame: Frame;
@group(0) @binding(1) var<storage, read> lights: array<Light>;
@group(0) @binding(2) var<storage, read> shadow_mats: array<mat4x4f>;
@group(0) @binding(3) var shadow_2d: texture_depth_2d_array;
@group(0) @binding(4) var shadow_cube: texture_depth_cube_array;
@group(0) @binding(5) var samp_cmp: sampler_comparison;
@group(0) @binding(6) var samp_wrap: sampler;
@group(0) @binding(7) var samp_point: sampler;
@group(0) @binding(8) var gb_albedo: texture_2d<f32>;
@group(0) @binding(9) var gb_normal: texture_2d<f32>;
@group(0) @binding(10) var gb_lmuv: texture_2d<f32>;
@group(0) @binding(11) var gb_depth: texture_depth_2d;
@group(0) @binding(12) var lm_full: texture_2d<f32>;
@group(0) @binding(13) var lm_indirect: texture_2d<f32>;
@group(0) @binding(14) var vol_inject_out: texture_storage_3d<rgba16float, write>;
@group(0) @binding(15) var vol_history: texture_3d<f32>;
@group(0) @binding(16) var vol_inject_in: texture_3d<f32>;
@group(0) @binding(17) var vol_integrated_out: texture_storage_3d<rgba16float, write>;
@group(0) @binding(18) var vol_integrated: texture_3d<f32>;
@group(0) @binding(19) var hdr_out: texture_storage_2d<rgba16float, write>;
@group(0) @binding(20) var hdr_in: texture_2d<f32>;
@group(0) @binding(21) var samp_clamp: sampler;
@group(0) @binding(22) var scatter_out: texture_storage_2d<rgba16float, write>;
@group(0) @binding(23) var scatter_in: texture_2d<f32>;
@group(0) @binding(24) var hdr_copy: texture_2d<f32>;
@group(0) @binding(25) var refl_tex: texture_2d<f32>;
@group(0) @binding(29) var live_in: texture_2d<f32>;
@group(0) @binding(32) var bounce_in: texture_2d<f32>;
@group(0) @binding(40) var<storage, read> objs: array<mat4x4f>;
@group(0) @binding(42) var skyvis_in: texture_2d<f32>;
@group(0) @binding(35) var lstate_in: texture_2d<u32>;
@group(0) @binding(37) var lmask_in: texture_2d<f32>;
@group(0) @binding(39) var lrest_in: texture_2d<f32>;

fn slot_of(st: vec2u, j: u32) -> u32 {
    let w = select(st.y, st.x, j < 2u);
    return (w >> (16u * (j & 1u))) & 0xffffu;
}

fn unshadowed(l: Light, p: vec3f, n: vec3f) -> vec3f {
    if (l.kind == KIND_SUN) {
        return l.color * max(dot(n, -l.dir), 0.0);
    }
    let dv = l.pos - p;
    if (dot(dv, dv) > l.range * l.range) {
        return vec3f(0.0);
    }
    let lf = light_falloff(l, p);
    if (lf.w <= 0.0) {
        return vec3f(0.0);
    }
    return l.color * (lf.w * max(dot(n, lf.xyz), 0.0));
}

const PI: f32 = 3.14159265;
const KIND_POINT: u32 = 0u;
const KIND_SPOT: u32 = 1u;
const KIND_SUN: u32 = 2u;
const KIND_SURFACE: u32 = 3u;

const POISSON: array<vec2f, 16> = array<vec2f, 16>(
    vec2f(-0.94201624, -0.39906216), vec2f(0.94558609, -0.76890725),
    vec2f(-0.09418410, -0.92938870), vec2f(0.34495938, 0.29387760),
    vec2f(-0.91588581, 0.45771432), vec2f(-0.81544232, -0.87912464),
    vec2f(-0.38277543, 0.27676845), vec2f(0.97484398, 0.75648379),
    vec2f(0.44323325, -0.97511554), vec2f(0.53742981, -0.47373420),
    vec2f(-0.26496911, -0.41893023), vec2f(0.79197514, 0.19090188),
    vec2f(-0.24188840, 0.99706507), vec2f(-0.81409955, 0.91437590),
    vec2f(0.19984126, 0.78641367), vec2f(0.14383161, -0.14100790)
);

fn ign(p: vec2f) -> f32 {
    return fract(52.9829189 * fract(dot(p, vec2f(0.06711056, 0.00583715))));
}

fn rot2(v: vec2f, a: f32) -> vec2f {
    let c = cos(a);
    let s = sin(a);
    return vec2f(c * v.x - s * v.y, s * v.x + c * v.y);
}

fn light_falloff(l: Light, p: vec3f) -> vec4f {
    if (l.kind == KIND_SUN) {
        return vec4f(-l.dir, 1.0);
    }
    let d = l.pos - p;
    let dist = max(length(d), 1.0);
    let ld = d / dist;
    if (dist > l.range) {
        return vec4f(ld, 0.0);
    }
    let d2 = dist * dist + 4.0;
    var f = 1.0 / max(l.atten.x + l.atten.y * sqrt(d2) + l.atten.z * d2, 1e-4);
    f *= saturate((1.0 - dist / l.range) / 0.15);
    if (l.kind == KIND_SPOT) {
        let sd = dot(-ld, l.dir);
        if (sd <= l.cone.y) {
            return vec4f(ld, 0.0);
        }
        f *= sd;
        if (sd < l.cone.x) {
            var mult = saturate((sd - l.cone.y) / max(l.cone.x - l.cone.y, 1e-4));
            if (l.exponent != 0.0 && l.exponent != 1.0) {
                mult = pow(mult, l.exponent);
            }
            f *= mult;
        }
    }
    if (l.kind == KIND_SURFACE) {
        f *= max(dot(-ld, l.dir), 0.0);
    }
    return vec4f(ld, f);
}

fn cube_ref(l: Light, d: vec3f) -> f32 {
    let ad = abs(d);
    let ma = max(ad.x, max(ad.y, ad.z));
    let n = l.cone.z;
    let f = l.cone.w;
    return f * (ma - n) / ((f - n) * ma);
}

fn cube_linear(l: Light, depth: f32) -> f32 {
    let n = l.cone.z;
    let f = l.cone.w;
    return n * f / (f - depth * (f - n));
}

fn persp_linear(depth: f32, n: f32, f: f32) -> f32 {
    return n * f / (f - depth * (f - n));
}

fn basis(n: vec3f) -> mat2x3f {
    var up = vec3f(0.0, 0.0, 1.0);
    if (abs(n.z) > 0.9) {
        up = vec3f(1.0, 0.0, 0.0);
    }
    let t = normalize(cross(up, n));
    let b = cross(n, t);
    return mat2x3f(t, b);
}

fn sun_cascade(p: vec3f) -> i32 {
    let vz = dot(p - frame.cam_pos.xyz, frame.cam_fwd.xyz);
    for (var i = 0; i < 4; i++) {
        if (vz < frame.cascade_splits[i]) {
            return i;
        }
    }
    return -1;
}

fn row_len(m: mat4x4f, r: i32) -> f32 {
    return length(vec3f(m[0][r], m[1][r], m[2][r]));
}

fn shadow_spot_soft(l: Light, p: vec3f, n: vec3f, noise: f32) -> f32 {
    let layer = l.shadow;
    let m = shadow_mats[layer];
    let m11 = row_len(m, 1);
    let res = f32(textureDimensions(shadow_2d).x);
    let c0 = m * vec4f(p, 1.0);
    let texel_world = 2.0 * max(c0.w, 1.0) / (m11 * res);
    let pb = p + n * texel_world * 1.5;
    let c = m * vec4f(pb, 1.0);
    if (c.w <= 0.0) {
        return 1.0;
    }
    let ndc = c.xyz / c.w;
    if (abs(ndc.x) > 1.0 || abs(ndc.y) > 1.0 || ndc.z > 1.0 || ndc.z < 0.0) {
        return 1.0;
    }
    let uv = ndc.xy * 0.5 + 0.5;
    let zr = c.w;
    let near = l.cone.z;
    let far = l.cone.w;
    let ls = frame.shadow_params.x;
    let uv_per_world = m11 / (2.0 * zr);
    let search = clamp(ls * uv_per_world * 2.0, 2.0 / res, 0.03);
    var blockers = 0.0;
    var zb_sum = 0.0;
    for (var i = 0; i < 16; i += 2) {
        let o = rot2(POISSON[i], noise * 6.2831853) * search;
        let tc = vec2i(clamp((uv + o) * res, vec2f(0.0), vec2f(res - 1.0)));
        let d = textureLoad(shadow_2d, tc, layer, 0);
        if (d < ndc.z) {
            let zb = persp_linear(d, near, far);
            zb_sum += zb;
            blockers += 1.0;
        }
    }
    if (blockers < 0.5) {
        return 1.0;
    }
    let zb = zb_sum / blockers;
    let pen_world = ls * max(zr - zb, 0.0) / max(zb, 1.0);
    let radius = clamp(pen_world * uv_per_world, 1.0 / res, 0.03);
    var sum = 0.0;
    for (var i = 0; i < 12; i++) {
        let o = rot2(POISSON[i], noise * 6.2831853 + 1.7) * radius;
        sum += textureSampleCompareLevel(shadow_2d, samp_cmp, uv + o, layer, ndc.z);
    }
    return sum / 12.0;
}

fn shadow_cube_soft(l: Light, p: vec3f, n: vec3f, noise: f32) -> f32 {
    let res = f32(textureDimensions(shadow_cube).x);
    let d0 = p - l.pos;
    let ad0 = abs(d0);
    let ma0 = max(ad0.x, max(ad0.y, ad0.z));
    let pb = p + n * (2.0 * ma0 / res) * 1.5;
    let d = pb - l.pos;
    let ad = abs(d);
    let ma = max(ad.x, max(ad.y, ad.z));
    let rf = cube_ref(l, d);
    let dir = d / ma;
    let bs = basis(normalize(d));
    let ls = frame.shadow_params.x;
    let search = clamp(ls / ma * 1.5, 2.0 / res, 0.08);
    var blockers = 0.0;
    var zb_sum = 0.0;
    for (var i = 0; i < 16; i += 2) {
        let o = rot2(POISSON[i], noise * 6.2831853) * search;
        let sd = dir + bs[0] * o.x + bs[1] * o.y;
        let bd = textureSampleLevel(shadow_cube, samp_point, sd, l.shadow, 0);
        if (bd < rf) {
            zb_sum += cube_linear(l, bd);
            blockers += 1.0;
        }
    }
    if (blockers < 0.5) {
        return 1.0;
    }
    let zb = zb_sum / blockers;
    let pen = ls * max(ma - zb, 0.0) / (max(zb, 1.0) * ma);
    let radius = clamp(pen, 1.5 / res, 0.08);
    var sum = 0.0;
    for (var i = 0; i < 12; i++) {
        let o = rot2(POISSON[i], noise * 6.2831853 + 1.7) * radius;
        let sd = dir + bs[0] * o.x + bs[1] * o.y;
        sum += textureSampleCompareLevel(shadow_cube, samp_cmp, sd, l.shadow, rf);
    }
    return sum / 12.0;
}

fn shadow_sun_soft(l: Light, p: vec3f, n: vec3f, noise: f32) -> f32 {
    let ci = sun_cascade(p);
    if (ci < 0) {
        return 1.0;
    }
    let s0 = shadow_sun_cascade(l, p, n, noise, ci);
    if (ci >= 3) {
        return s0;
    }
    let vz = dot(p - frame.cam_pos.xyz, frame.cam_fwd.xyz);
    var z0 = 0.0;
    if (ci > 0) {
        z0 = frame.cascade_splits[ci - 1];
    }
    let z1 = frame.cascade_splits[ci];
    let f = (vz - z0) / max(z1 - z0, 1e-3);
    if (f < 0.8) {
        return s0;
    }
    let s1 = shadow_sun_cascade(l, p, n, noise, ci + 1);
    return mix(s0, s1, smoothstep(0.8, 1.0, f));
}

fn shadow_sun_cascade(l: Light, p: vec3f, n: vec3f, noise: f32, ci: i32) -> f32 {
    let layer = l.shadow + ci;
    let m = shadow_mats[layer];
    let res = f32(textureDimensions(shadow_2d).x);
    let m00 = row_len(m, 0);
    let texel_world = 2.0 / (m00 * res);
    let pb = p + n * texel_world * 1.5;
    let c = m * vec4f(pb, 1.0);
    let uv = c.xy * 0.5 + 0.5;
    if (any(uv < vec2f(0.0)) || any(uv > vec2f(1.0)) || c.z > 1.0) {
        return 1.0;
    }
    let range = 1.0 / row_len(m, 2);
    let uv_per_world = m00 * 0.5;
    let ang = frame.shadow_params.y;
    let search = clamp(ang * 800.0 * uv_per_world, 2.0 / res, 48.0 / res);
    var blockers = 0.0;
    var db_sum = 0.0;
    for (var i = 0; i < 16; i += 2) {
        let o = rot2(POISSON[i], noise * 6.2831853) * search;
        let tc = vec2i(clamp((uv + o) * res, vec2f(0.0), vec2f(res - 1.0)));
        let d = textureLoad(shadow_2d, tc, layer, 0);
        if (d < c.z) {
            db_sum += d;
            blockers += 1.0;
        }
    }
    if (blockers < 0.5) {
        return 1.0;
    }
    let dist = (c.z - db_sum / blockers) * range;
    let radius = clamp(dist * ang * uv_per_world, 1.0 / res, 48.0 / res);
    var sum = 0.0;
    for (var i = 0; i < 12; i++) {
        let o = rot2(POISSON[i], noise * 6.2831853 + 1.7) * radius;
        sum += textureSampleCompareLevel(shadow_2d, samp_cmp, uv + o, layer, c.z);
    }
    return sum / 12.0;
}

fn shadow_soft(l: Light, p: vec3f, n: vec3f, noise: f32) -> f32 {
    if (l.shadow < 0 || (frame.counts.w & 2u) == 0u) {
        return 1.0;
    }
    if (l.kind == KIND_SUN) {
        return shadow_sun_soft(l, p, n, noise);
    }
    if (l.kind == KIND_SPOT && l.cone.y > 0.05) {
        return shadow_spot_soft(l, p, n, noise);
    }
    return shadow_cube_soft(l, p, n, noise);
}

fn shadow_hard(l: Light, p: vec3f) -> f32 {
    if (l.shadow < 0 || (frame.counts.w & 2u) == 0u) {
        return 1.0;
    }
    if (l.kind == KIND_SUN) {
        let ci = sun_cascade(p);
        if (ci < 0) {
            return 1.0;
        }
        let c = shadow_mats[l.shadow + ci] * vec4f(p, 1.0);
        let uv = c.xy * 0.5 + 0.5;
        if (any(uv < vec2f(0.0)) || any(uv > vec2f(1.0)) || c.z > 1.0) {
            return 1.0;
        }
        return textureSampleCompareLevel(shadow_2d, samp_cmp, uv, l.shadow + ci, c.z - 0.0005);
    }
    if (l.kind == KIND_SPOT && l.cone.y > 0.05) {
        let c = shadow_mats[l.shadow] * vec4f(p, 1.0);
        if (c.w <= 0.0) {
            return 1.0;
        }
        let ndc = c.xyz / c.w;
        if (abs(ndc.x) > 1.0 || abs(ndc.y) > 1.0 || ndc.z > 1.0) {
            return 1.0;
        }
        return textureSampleCompareLevel(shadow_2d, samp_cmp, ndc.xy * 0.5 + 0.5, l.shadow, ndc.z - 0.00002);
    }
    let d = p - l.pos;
    return textureSampleCompareLevel(shadow_cube, samp_cmp, d, l.shadow, cube_ref(l, d) - 0.00002);
}

fn slice_depth(s: f32) -> f32 {
    return frame.vol.x * pow(frame.vol.y / frame.vol.x, s);
}

fn depth_slice(d: f32) -> f32 {
    return log(max(d, frame.vol.x) / frame.vol.x) / log(frame.vol.y / frame.vol.x);
}

fn hg(cos_t: f32, g: f32) -> f32 {
    let g2 = g * g;
    return (1.0 - g2) / (4.0 * PI * pow(max(1.0 + g2 - 2.0 * g * cos_t, 1e-4), 1.5));
}

fn scatter_light(l: Light, o: vec3f, rd: vec3f, tmax: f32, noise: f32) -> vec3f {
    let sigma = frame.params.z;
    if (l.shadow < 0 || l.extra.x < 0.5) {
        return vec3f(0.0);
    }
    let oc = o - l.pos;
    let b = dot(oc, rd);
    let c = dot(oc, oc) - l.range * l.range;
    let h2 = b * b - c;
    if (h2 <= 0.0) {
        return vec3f(0.0);
    }
    let h = sqrt(h2);
    let t0 = max(-b - h, 0.0);
    let t1 = min(-b + h, tmax);
    if (t1 <= t0) {
        return vec3f(0.0);
    }
    let delta = dot(l.pos - o, rd);
    let dd = max(length(o + rd * delta - l.pos), max(frame.shadow_params.x * 2.0, 12.0));
    let ta = atan2(t0 - delta, dd);
    let tb = atan2(t1 - delta, dd);
    let g = frame.params.w;
    let hg_max = (1.0 + g) / (4.0 * PI * (1.0 - g) * (1.0 - g));
    let fpk = 1.0 / max(l.atten.x + l.atten.y * dd + l.atten.z * dd * dd, 1e-4);
    let est = max(l.color.x, max(l.color.y, l.color.z)) * sigma * hg_max * fpk * dd * (tb - ta);
    if (est < 0.0004) {
        return vec3f(0.0);
    }
    var steps = 16u;
    if (est > 0.05) {
        steps = 32u;
    }
    var acc = 0.0;
    for (var k = 0u; k < steps; k++) {
        let u = (f32(k) + noise) / f32(steps);
        let th = mix(ta, tb, u);
        let tt = dd * tan(th);
        let t = delta + tt;
        let x = o + rd * t;
        let lf = light_falloff(l, x);
        if (lf.w <= 0.0) {
            continue;
        }
        let vis = shadow_hard(l, x);
        if (vis <= 0.0) {
            continue;
        }
        let inv_pdf = (tb - ta) * (dd * dd + tt * tt) / dd;
        acc += lf.w * vis * hg(dot(lf.xyz, rd), g) * exp(-sigma * t) * inv_pdf;
    }
    return l.color * acc * sigma / f32(steps);
}

fn light_in_tile(l: Light, rmin: vec2f, rmax: vec2f, zmax: f32) -> bool {
    return light_in_tile_z(l, rmin, rmax, 0.0, zmax);
}

fn light_in_tile_z(l: Light, rmin: vec2f, rmax: vec2f, zmin: f32, zmax: f32) -> bool {
    if (l.kind == KIND_SUN) {
        return true;
    }
    let vc = (frame.view * vec4f(l.pos, 1.0)).xyz;
    let depth = -vc.z;
    let r = l.range;
    if (depth + r < max(frame.vol.x, zmin) || depth - r > zmax) {
        return false;
    }
    if (depth - r <= frame.vol.x * 2.0) {
        return true;
    }
    let c = frame.view_proj * vec4f(l.pos, 1.0);
    let cn = c.xy / c.w;
    let f = frame.cam_fwd.w;
    let aspect = frame.screen.x / frame.screen.y;
    let ext = vec2f(r * f / aspect, r * f) / (depth - r);
    return all(cn + ext >= rmin) && all(cn - ext <= rmax);
}

fn sky_visibility(p: vec3f, n: vec3f, noise: f32) -> f32 {
    let cnt = i32(frame.fog_height.w);
    if (cnt == 0 || (frame.counts.w & 2u) == 0u) {
        return max(n.z * 0.5 + 0.5, 0.0);
    }
    let base = i32(frame.counts.z);
    let res = f32(textureDimensions(shadow_2d).x);
    var num = 0.0;
    var den = 0.0;
    for (var i = 0; i < cnt; i++) {
        let m = shadow_mats[base + i];
        let d = -normalize(vec3f(m[0][2], m[1][2], m[2][2]));
        den += max(d.z, 0.0);
        let w = max(dot(n, d), 0.0);
        if (w <= 0.0) {
            continue;
        }
        let tw = 2.0 / (row_len(m, 0) * res);
        let pb = p + n * tw * 2.0 + d * tw * 2.0;
        let c = m * vec4f(pb, 1.0);
        let uv = c.xy * 0.5 + 0.5;
        var v = 1.0;
        if (all(uv >= vec2f(0.0)) && all(uv <= vec2f(1.0)) && c.z <= 1.0) {
            let a = (noise + f32(i) * 0.37) * 6.2831853;
            let o = vec2f(cos(a), sin(a)) * (4.0 / res);
            v = textureSampleCompareLevel(shadow_2d, samp_cmp, uv + o, base + i, c.z);
        }
        num += w * v;
    }
    return num / max(den, 1e-4);
}

@group(1) @binding(0) var mat_tex: binding_array<texture_2d<f32>>;

fn sky_sample(d: vec3f) -> vec3f {
    let a = abs(d);
    var idx = 0u;
    var uv = vec2f(0.5);
    if (a.x >= a.y && a.x >= a.z) {
        if (d.x > 0.0) {
            idx = frame.sky_tex0.x;
            uv = vec2f(-d.y, -d.z) / a.x;
        } else {
            idx = frame.sky_tex0.y;
            uv = vec2f(d.y, -d.z) / a.x;
        }
    } else if (a.y >= a.z) {
        if (d.y > 0.0) {
            idx = frame.sky_tex0.z;
            uv = vec2f(d.x, -d.z) / a.y;
        } else {
            idx = frame.sky_tex0.w;
            uv = vec2f(-d.x, -d.z) / a.y;
        }
    } else {
        if (d.z > 0.0) {
            idx = frame.sky_tex1.x;
            uv = vec2f(-d.y, d.x) / a.z;
        } else {
            idx = frame.sky_tex1.y;
            uv = vec2f(-d.y, -d.x) / a.z;
        }
    }
    var t = uv * 0.5 + 0.5;
    let dims = vec2f(textureDimensions(mat_tex[idx]));
    if (a.z < max(a.x, a.y) && dims.y < dims.x) {
        t.y = min(t.y * dims.x / dims.y, 1.0);
    }
    return textureSampleLevel(mat_tex[idx], samp_clamp, t, 0.0).rgb;
}

fn sky_paint(d: vec3f) -> vec3f {
    let up = saturate(d.z);
    var c = mix(frame.sp1.xyz, frame.sp0.xyz, pow(up, frame.sp0.w));
    let horizon = pow(1.0 - abs(d.z), 8.0 / max(frame.sp1.w, 0.05));
    let sun_h = normalize(vec2f(frame.sp3.x, frame.sp3.y) + vec2f(1e-4, 0.0));
    let toward = dot(normalize(d.xy + vec2f(1e-5, 0.0)), sun_h) * 0.5 + 0.5;
    c += frame.sp2.xyz * horizon * mix(0.35, 1.0, toward) * 0.25;
    if (frame.sp3.w > 0.0) {
        let s = dot(d, frame.sp3.xyz);
        c += frame.sp4.xyz * pow(saturate(s), 2000.0 / frame.sp3.w);
    }
    if (frame.sky_tex1.w != 0u && d.z > 0.0) {
        let p = d.xy / (d.z + 0.25) * frame.sp2.w * 0.5 + vec2f(frame.cam_pos.w, frame.cam_pos.w * 0.3);
        let cl = textureSampleLevel(mat_tex[frame.sky_tex1.w], samp_wrap, p, 0.0);
        c += cl.rgb * (frame.sp4.w * 6.0) * saturate(d.z * 4.0);
    }
    return c;
}


fn sky_color(d: vec3f) -> vec3f {
    if (frame.sky_tex1.z == 1u) {
        return sky_sample(d);
    }
    if (frame.sky_tex1.z == 2u) {
        return sky_paint(d);
    }
    return mix(vec3f(0.62, 0.70, 0.82), vec3f(0.22, 0.38, 0.72), sqrt(saturate(d.z * 1.5)));
}
