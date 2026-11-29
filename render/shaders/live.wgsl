struct Luxel {
    pos: vec3f,
    xy: u32,
    n: vec3f,
    pad: f32,
}

struct LPC {
    count: u32,
    stride: u32,
    seed: u32,
    nsph: u32,
    budget: u32,
    tier: u32,
    goal: u32,
    period: u32,
    sph: array<vec4f, 6>,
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
@group(0) @binding(33) var<storage, read_write> budget_ctr: array<atomic<u32>, 4>;
@group(0) @binding(34) var lstate_out: texture_storage_2d<rg32uint, read_write>;
@group(0) @binding(36) var lmask_out: texture_storage_2d<rgba32float, read_write>;
@group(0) @binding(38) var lrest_out: texture_storage_2d<rgba32float, read_write>;
@group(0) @binding(41) var skyvis_out: texture_storage_2d<r32float, write>;

fn visible(o: vec3f, d: vec3f, tmax: f32) -> bool {
    var rq: ray_query;
    rayQueryInitialize(&rq, acc, RayDesc(RAY_FLAG_TERMINATE_ON_FIRST_HIT | RAY_FLAG_FORCE_OPAQUE, 0xFFu, 0.1, tmax, o, d));
    rayQueryProceed(&rq);
    let h = rayQueryGetCommittedIntersection(&rq);
    return h.kind == RAY_QUERY_INTERSECTION_NONE;
}

fn snap(p: vec3f, n: vec3f, base: vec3f) -> vec3f {
    var rq: ray_query;
    let o = p + n * 4.0;
    rayQueryInitialize(&rq, acc, RayDesc(RAY_FLAG_FORCE_OPAQUE, 0xFFu, 0.0, 8.0, o, -n));
    rayQueryProceed(&rq);
    let h = rayQueryGetCommittedIntersection(&rq);
    if (h.kind == RAY_QUERY_INTERSECTION_NONE || abs(h.t - 4.0) > 1.5) {
        return base + n * 1.0;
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

fn lum(c: vec3f) -> f32 {
    return max(c.x, max(c.y, c.z));
}

fn light_vis(l: Light, ro: vec3f, n: vec3f, seed: ptr<function, u32>) -> f32 {
    if (l.kind == KIND_SUN) {
        if (dot(n, -l.dir) <= -0.05) {
            return 0.0;
        }
        let b = basis_of(-l.dir);
        let r = sqrt(rnd(seed)) * frame.shadow_params.y;
        let ph = 6.2831853 * rnd(seed);
        let d = normalize(b[2] + b[0] * (r * cos(ph)) + b[1] * (r * sin(ph)));
        return select(0.0, 1.0, visible(ro, d, 1e5));
    }
    let dv = l.pos - ro;
    if (dot(dv, dv) > l.range * l.range || dot(n, dv) <= 0.0) {
        return 0.0;
    }
    let jit = (vec3f(rnd(seed), rnd(seed), rnd(seed)) - 0.5) * frame.shadow_params.x;
    let tp = l.pos + jit;
    return select(0.0, 1.0, visible(ro, normalize(tp - ro), max(length(tp - ro) - 1.0, 0.2)));
}

@compute @workgroup_size(64, 1, 1)
fn direct(@builtin(global_invocation_id) id: vec3u) {
    let idx = id.x + id.y * lpc.stride;
    if (idx >= lpc.count) {
        return;
    }
    let lx = luxels[idx];
    let px = vec2i(i32(lx.xy & 0xffffu), i32(lx.xy >> 16u));
    let rest0 = textureLoad(lrest_out, px);
    var cnt = u32(max(rest0.a, 0.0) + 0.5);
    var reset = (lpc.nsph & 0x100u) != 0u;
    let ns = min(lpc.nsph & 0xffu, 6u);
    for (var i = 0u; i < ns; i++) {
        let sp = lpc.sph[i];
        if (distance(lx.pos, sp.xyz) < sp.w + lx.pad + 4.0) {
            reset = true;
        }
    }
    if (reset) {
        cnt = 0u;
    }
    if (cnt >= lpc.goal || cnt > lpc.tier) {
        return;
    }
    if (atomicAdd(&budget_ctr[0], 1u) >= lpc.budget) {
        if (reset) {
            textureStore(lrest_out, px, vec4f(rest0.rgb, -max(abs(rest0.a), 1.0)));
        }
        return;
    }
    let n = lx.n;
    let nl = frame.counts.x;
    var st = textureLoad(lstate_out, px).xy;
    if (cnt == 0u) {
        var bi = vec4u(0xffffu);
        var bs = vec4f(0.0);
        let ro0 = snap(lx.pos, n, lx.pos);
        for (var i = 0u; i < min(nl, 0xffffu); i++) {
            let l = lights[i];
            var sc = lum(unshadowed(l, lx.pos, n));
            if (sc <= bs.w) {
                continue;
            }
            var vis = 0.0;
            if (l.kind == KIND_SUN) {
                vis = select(0.0, 1.0, visible(ro0, -l.dir, 1e5));
            } else {
                vis = select(0.0, 1.0, visible(ro0, normalize(l.pos - ro0), max(length(l.pos - ro0) - 1.0, 0.2)));
            }
            sc *= 0.05 + vis;
            if (sc <= bs.w) {
                continue;
            }
            if (sc > bs.x) {
                bs = vec4f(sc, bs.xyz);
                bi = vec4u(i, bi.xyz);
            } else if (sc > bs.y) {
                bs = vec4f(bs.x, sc, bs.yz);
                bi = vec4u(bi.x, i, bi.yz);
            } else if (sc > bs.z) {
                bs = vec4f(bs.xy, sc, bs.z);
                bi = vec4u(bi.xy, i, bi.z);
            } else {
                bs.w = sc;
                bi.w = i;
            }
        }
        st = vec2u(bi.x | (bi.y << 16u), bi.z | (bi.w << 16u));
        textureStore(lstate_out, px, vec4u(st, 0u, 0u));
    }
    var seed = hash(idx * 9781u + lpc.seed * 6151u + 3u);
    let tb = basis_of(n);
    let jx = (rnd(&seed) - 0.5) * lx.pad;
    let jy = (rnd(&seed) - 0.5) * lx.pad;
    let p = lx.pos + tb[0] * jx + tb[1] * jy;
    let ro = snap(p, n, lx.pos);
    let wgt = 1.0 / f32(cnt + 1u);
    var mk = textureLoad(lmask_out, px);
    if (cnt == 0u) {
        mk = vec4f(0.0);
    }
    var c = vec3f(0.0);
    for (var i = 0u; i < nl; i++) {
        let l = lights[i];
        var slot = 4u;
        for (var j = 0u; j < 4u; j++) {
            if (slot_of(st, j) == i) {
                slot = j;
            }
        }
        if (slot < 4u) {
            mk[slot] = mix(mk[slot], light_vis(l, ro, n, &seed), wgt);
            continue;
        }
        let u = unshadowed(l, p, n);
        if (lum(u) <= 0.0) {
            continue;
        }
        c += u * light_vis(l, ro, n, &seed);
    }
    let sky = frame.sky_ambient.rgb;
    if (max(sky.x, max(sky.y, sky.z)) > 0.0) {
        let rays = 8u;
        var hits = 0.0;
        for (var k = 0u; k < rays; k++) {
            let r1 = rnd(&seed);
            let r2 = rnd(&seed);
            let rr = sqrt(r1);
            let ph = 6.2831853 * r2;
            let d = normalize(tb[0] * (rr * cos(ph)) + tb[1] * (rr * sin(ph)) + n * sqrt(max(1.0 - r1, 0.0)));
            if (visible(ro, d, 1e5)) {
                hits += 1.0;
            }
        }
        c += sky * (hits / f32(rays));
    }
    var rest = c;
    if (cnt > 0u) {
        rest = mix(rest0.rgb, c, wgt);
    }
    var tot = rest;
    for (var j = 0u; j < 4u; j++) {
        let li = slot_of(st, j);
        if (li < nl) {
            tot += unshadowed(lights[li], lx.pos, n) * mk[j];
        }
    }
    textureStore(lmask_out, px, mk);
    textureStore(lrest_out, px, vec4f(rest, f32(cnt + 1u)));
    textureStore(live_out, px, vec4f(tot, 1.0));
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
    var breset = (lpc.nsph & 0x100u) != 0u;
    let bns = min(lpc.nsph & 0xffu, 6u);
    for (var i = 0u; i < bns; i++) {
        let sp = lpc.sph[i];
        if (distance(lx.pos, sp.xyz) < sp.w * 1.5 + lx.pad + 32.0) {
            breset = true;
        }
    }
    let bpx = vec2i(i32(lx.xy & 0xffffu), i32(lx.xy >> 16u));
    if (breset) {
        let pv = textureLoad(bounce_out, bpx);
        textureStore(bounce_out, bpx, vec4f(pv.rgb, 0.0));
    }
    if (((idx / 64u + lpc.seed) % lpc.period) != 0u) {
        return;
    }
    let p = lx.pos;
    let n = lx.n;
    let ro = snap(p, n, p);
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
    var prev = textureLoad(bounce_out, px);
    if (breset) {
        prev.a = 0.0;
    }
    let blend = max(1.0 / (prev.a + 1.0), 1.0 / 64.0);
    let res = mix(prev.rgb, cur, blend);
    textureStore(bounce_out, px, vec4f(res, min(prev.a + 1.0, 1000.0)));
}

@compute @workgroup_size(64, 1, 1)
fn skybake(@builtin(global_invocation_id) id: vec3u) {
    let idx = id.x + id.y * lpc.stride + lpc.seed;
    if (idx >= lpc.count) {
        return;
    }
    let lx = luxels[idx];
    let px = vec2i(i32(lx.xy & 0xffffu), i32(lx.xy >> 16u));
    let n = lx.n;
    let ro = snap(lx.pos, n, lx.pos);
    let tb = basis_of(n);
    var seed = hash(idx * 2654435761u + 77u);
    let rays = 48u;
    var hits = 0.0;
    for (var k = 0u; k < rays; k++) {
        let r1 = (f32(k) + rnd(&seed)) / f32(rays);
        let r2 = rnd(&seed);
        let rr = sqrt(r1);
        let ph = 6.2831853 * r2;
        let d = normalize(tb[0] * (rr * cos(ph)) + tb[1] * (rr * sin(ph)) + n * sqrt(max(1.0 - r1, 0.0)));
        if (visible(ro, d, 1e5)) {
            hits += 1.0;
        }
    }
    textureStore(skyvis_out, px, vec4f(hits / f32(rays), 0.0, 0.0, 1.0));
}
