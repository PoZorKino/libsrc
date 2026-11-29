struct Luxel {
    pos: vec3f,
    xy: u32,
    n: vec3f,
    pad: f32,
}

struct LPC {
    count: u32,
    stride: u32,
    sky_rays: u32,
    seed: u32,
}

var<push_constant> lpc: LPC;

@group(0) @binding(26) var acc: acceleration_structure;
@group(0) @binding(27) var<storage, read> luxels: array<Luxel>;
@group(0) @binding(28) var live_out: texture_storage_2d<rgba32float, read_write>;

struct Tri {
    uv01: vec4f,
    uv2: vec2f,
    pad0: vec2f,
    refl: vec4f,
}

@group(0) @binding(30) var<storage, read> tris: array<Tri>;
@group(0) @binding(31) var bounce_out: texture_storage_2d<rgba32float, read_write>;

fn visible(o: vec3f, d: vec3f, tmax: f32) -> bool {
    var rq: ray_query;
    rayQueryInitialize(&rq, acc, RayDesc(RAY_FLAG_TERMINATE_ON_FIRST_HIT | RAY_FLAG_FORCE_OPAQUE, 0xFFu, 0.1, tmax, o, d));
    rayQueryProceed(&rq);
    let h = rayQueryGetCommittedIntersection(&rq);
    return h.kind == RAY_QUERY_INTERSECTION_NONE;
}

fn snap(p: vec3f, n: vec3f) -> vec3f {
    var rq: ray_query;
    let o = p + n * 24.0;
    rayQueryInitialize(&rq, acc, RayDesc(RAY_FLAG_FORCE_OPAQUE, 0xFFu, 0.0, 30.0, o, -n));
    rayQueryProceed(&rq);
    let h = rayQueryGetCommittedIntersection(&rq);
    if (h.kind == RAY_QUERY_INTERSECTION_NONE) {
        return p + n * 2.0;
    }
    return o - n * h.t + n * 1.0;
}

fn hash(x: u32) -> u32 {
    var v = x;
    v ^= v >> 16u;
    v *= 0x7feb352du;
    v ^= v >> 15u;
    v *= 0x846ca68bu;
    v ^= v >> 16u;
    return v;
}

fn rnd(s: ptr<function, u32>) -> f32 {
    *s = hash(*s);
    return f32(*s & 0xffffffu) / 16777216.0;
}

fn basis_of(n: vec3f) -> mat3x3f {
    var t = vec3f(1.0, 0.0, 0.0);
    if (abs(n.x) > 0.9) {
        t = vec3f(0.0, 1.0, 0.0);
    }
    let tu = normalize(cross(n, t));
    let tv = cross(n, tu);
    return mat3x3f(tu, tv, n);
}

@compute @workgroup_size(64, 1, 1)
fn direct(@builtin(global_invocation_id) id: vec3u) {
    let idx = id.x + id.y * lpc.stride;
    if (idx >= lpc.count) {
        return;
    }
    let lx = luxels[idx];
    let px = vec2i(i32(lx.xy & 0xffffu), i32(lx.xy >> 16u));
    let n = lx.n;
    var seed = hash(idx * 9781u + lpc.seed * 6151u + 3u);
    let tb = basis_of(n);
    let jx = (rnd(&seed) - 0.5) * lx.pad;
    let jy = (rnd(&seed) - 0.5) * lx.pad;
    let p = lx.pos + tb[0] * jx + tb[1] * jy;
    let ro = snap(p, n);
    var c = vec3f(0.0);
    let nl = frame.counts.x;
    let spread = frame.shadow_params.y;
    let lsz = frame.shadow_params.x;
    for (var i = 0u; i < nl; i++) {
        let l = lights[i];
        if (l.kind == KIND_SUN) {
            let b = basis_of(-l.dir);
            let r = sqrt(rnd(&seed)) * spread;
            let ph = 6.2831853 * rnd(&seed);
            let d = normalize(b[2] + b[0] * (r * cos(ph)) + b[1] * (r * sin(ph)));
            let ndl = dot(n, -l.dir);
            if (ndl > 0.0 && visible(ro, d, 1e5)) {
                c += l.color * ndl;
            }
            continue;
        }
        let dv = l.pos - p;
        let dist2 = dot(dv, dv);
        if (dist2 > l.range * l.range) {
            continue;
        }
        let lf = light_falloff(l, p);
        if (lf.w <= 0.0) {
            continue;
        }
        let ndl = dot(n, lf.xyz);
        if (ndl <= 0.0) {
            continue;
        }
        let jit = (vec3f(rnd(&seed), rnd(&seed), rnd(&seed)) - 0.5) * lsz;
        let tp = l.pos + jit;
        if (visible(ro, normalize(tp - ro), max(length(tp - ro) - 1.0, 0.2))) {
            c += l.color * (lf.w * ndl);
        }
    }
    let sky = frame.sky_ambient.rgb;
    if (max(sky.x, max(sky.y, sky.z)) > 0.0) {
        let b = basis_of(n);
        let rays = 8u;
        var hits = 0.0;
        for (var k = 0u; k < rays; k++) {
            let r1 = rnd(&seed);
            let r2 = rnd(&seed);
            let rr = sqrt(r1);
            let ph = 6.2831853 * r2;
            let d = normalize(b[0] * (rr * cos(ph)) + b[1] * (rr * sin(ph)) + n * sqrt(max(1.0 - r1, 0.0)));
            if (visible(ro, d, 1e5)) {
                hits += 1.0;
            }
        }
        c += sky * (hits / f32(rays));
    }
    let k = f32(lpc.sky_rays);
    var res = c;
    if (lpc.sky_rays > 0u) {
        res = mix(textureLoad(live_out, px).rgb, c, 1.0 / (k + 1.0));
    }
    textureStore(live_out, px, vec4f(res, 1.0));
}

fn total_at(uv: vec2f) -> vec3f {
    return textureSampleLevel(live_in, samp_clamp, uv, 0.0).rgb + textureSampleLevel(bounce_in, samp_clamp, uv, 0.0).rgb;
}

@compute @workgroup_size(64, 1, 1)
fn bounce(@builtin(global_invocation_id) id: vec3u) {
    let idx = id.x + id.y * lpc.stride;
    if (idx >= lpc.count) {
        return;
    }
    let lx = luxels[idx];
    let p = lx.pos;
    let n = lx.n;
    let ro = snap(p, n);
    var seed = hash(idx * 7919u + lpc.seed * 104729u + 17u);
    var t = vec3f(1.0, 0.0, 0.0);
    if (abs(n.x) > 0.9) {
        t = vec3f(0.0, 1.0, 0.0);
    }
    let tu = normalize(cross(n, t));
    let tv = cross(n, tu);
    let rays = 32u;
    var sum = vec3f(0.0);
    for (var k = 0u; k < rays; k++) {
        let r1 = rnd(&seed);
        let r2 = rnd(&seed);
        let rr = sqrt(r1);
        let ph = 6.2831853 * r2;
        let d = normalize(tu * (rr * cos(ph)) + tv * (rr * sin(ph)) + n * sqrt(max(1.0 - r1, 0.0)));
        var rq: ray_query;
        rayQueryInitialize(&rq, acc, RayDesc(RAY_FLAG_FORCE_OPAQUE, 0xFFu, 0.1, 1e5, ro, d));
        rayQueryProceed(&rq);
        let h = rayQueryGetCommittedIntersection(&rq);
        if (h.kind == RAY_QUERY_INTERSECTION_NONE) {
            sum += frame.sky_ambient.rgb * 0.0;
            continue;
        }
        let tr = tris[h.primitive_index];
        if (tr.uv01.x < 0.0) {
            continue;
        }
        let b = h.barycentrics;
        let uv = tr.uv01.xy * (1.0 - b.x - b.y) + tr.uv01.zw * b.x + tr.uv2 * b.y;
        sum += total_at(uv) * tr.refl.rgb;
    }
    let cur = sum / f32(rays);
    let px = vec2i(i32(lx.xy & 0xffffu), i32(lx.xy >> 16u));
    let prev = textureLoad(bounce_out, px);
    let k = f32(lpc.sky_rays);
    let blend = 1.0 / (k + 1.0);
    var res = cur;
    if (lpc.sky_rays > 0u) {
        res = mix(prev.rgb, cur, blend);
    }
    textureStore(bounce_out, px, vec4f(res, 1.0));
}
