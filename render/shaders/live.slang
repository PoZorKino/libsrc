#include "common.slang"

struct Luxel {
    float3 pos;
    uint xy;
    float3 n;
    float pad;
};

struct LPC {
    uint count;
    uint stride;
    uint seed;
    uint nsph;
    uint budget;
    uint tier;
    uint goal;
    uint period;
    float4 sph[6];
};

[[vk::push_constant]] ConstantBuffer<LPC> lpc;

struct Tri {
    float4 uv01;
    float2 uv2;
    float2 pad0;
    float4 refl;
};

[[vk::binding(26, 0)]] RaytracingAccelerationStructure acc;
[[vk::binding(27, 0)]] StructuredBuffer<Luxel> luxels;
[[vk::binding(28, 0)]] [[vk::image_format("rgba32f")]] RWTexture2D<float4> live_out;
[[vk::binding(30, 0)]] StructuredBuffer<Tri> tris;
[[vk::binding(31, 0)]] [[vk::image_format("rgba32f")]] RWTexture2D<float4> bounce_out;
[[vk::binding(33, 0)]] RWStructuredBuffer<uint> budget_ctr;
[[vk::binding(34, 0)]] [[vk::image_format("rg32ui")]] RWTexture2D<uint2> lstate_out;
[[vk::binding(36, 0)]] [[vk::image_format("rgba32f")]] RWTexture2D<float4> lmask_out;
[[vk::binding(38, 0)]] [[vk::image_format("rgba32f")]] RWTexture2D<float4> lrest_out;
[[vk::binding(41, 0)]] [[vk::image_format("r32f")]] RWTexture2D<float> skyvis_out;
[[vk::binding(52, 0)]] StructuredBuffer<uint> luxel_face;
[[vk::binding(53, 0)]] StructuredBuffer<float4> face_info;

bool visible(float3 o, float3 d, float tmax) {
    RayDesc r;
    r.Origin = o;
    r.Direction = d;
    r.TMin = 0.1;
    r.TMax = tmax;
    RayQuery<RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH | RAY_FLAG_FORCE_OPAQUE> rq;
    rq.TraceRayInline(acc, RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH | RAY_FLAG_FORCE_OPAQUE, 0xFF, r);
    rq.Proceed();
    return rq.CommittedStatus() == COMMITTED_NOTHING;
}

float3 snap(float3 p, float3 n, float3 base) {
    float3 o = p + n * 4.0;
    RayDesc r;
    r.Origin = o;
    r.Direction = -n;
    r.TMin = 0.0;
    r.TMax = 8.0;
    RayQuery<RAY_FLAG_FORCE_OPAQUE> rq;
    rq.TraceRayInline(acc, RAY_FLAG_FORCE_OPAQUE, 0xFF, r);
    rq.Proceed();
    if (rq.CommittedStatus() == COMMITTED_NOTHING || abs(rq.CommittedRayT() - 4.0) > 1.5) {
        return base + n * 1.0;
    }
    return o - n * rq.CommittedRayT() + n * 1.0;
}

uint hash(uint x) {
    uint v = x;
    v ^= v >> 16u;
    v *= 0x7feb352du;
    v ^= v >> 15u;
    v *= 0x846ca68bu;
    v ^= v >> 16u;
    return v;
}

float rnd(inout uint s) {
    s = hash(s);
    return float(s & 0xffffffu) / 16777216.0;
}

float3x3 basis_of(float3 n) {
    float3 t = float3(1.0, 0.0, 0.0);
    if (abs(n.x) > 0.9) {
        t = float3(0.0, 1.0, 0.0);
    }
    float3 tu = normalize(cross(n, t));
    float3 tv = cross(n, tu);
    return float3x3(tu, tv, n);
}

float lum(float3 c) {
    return max(c.x, max(c.y, c.z));
}

float light_vis(Light l, float3 ro, float3 n, inout uint seed) {
    if (l.kind == KIND_SUN) {
        if (dot(n, -l.dir) <= -0.05) {
            return 0.0;
        }
        float3x3 b = basis_of(-l.dir);
        float r = sqrt(rnd(seed)) * frame.shadow_params.y;
        float ph = 6.2831853 * rnd(seed);
        float3 d = normalize(b[2] + b[0] * (r * cos(ph)) + b[1] * (r * sin(ph)));
        return visible(ro, d, 1e5) ? 1.0 : 0.0;
    }
    float3 dv = l.pos - ro;
    if (dot(dv, dv) > l.range * l.range || dot(n, dv) <= 0.0) {
        return 0.0;
    }
    float jx = rnd(seed);
    float jy = rnd(seed);
    float jz = rnd(seed);
    float3 jit = (float3(jx, jy, jz) - 0.5) * frame.shadow_params.x;
    float3 tp = l.pos + jit;
    return visible(ro, normalize(tp - ro), max(length(tp - ro) - 1.0, 0.2)) ? 1.0 : 0.0;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void direct(uint3 id : SV_DispatchThreadID) {
    uint idx = id.x + id.y * lpc.stride;
    if (idx >= lpc.count) {
        return;
    }
    Luxel lx = luxels[idx];
    int2 px = int2(int(lx.xy & 0xffffu), int(lx.xy >> 16u));
    float4 rest0 = lrest_out[px];
    uint cnt = uint(max(rest0.a, 0.0) + 0.5);
    bool reset = (lpc.nsph & 0x100u) != 0u;
    uint ns = min(lpc.nsph & 0xffu, 6u);
    for (uint i = 0u; i < ns; i++) {
        float4 sp = lpc.sph[i];
        if (distance(lx.pos, sp.xyz) < sp.w * 1.5 + lx.pad + 32.0) {
            reset = true;
        }
    }
    if (reset) {
        cnt = 0u;
    }
    if (cnt >= lpc.goal || cnt > lpc.tier) {
        return;
    }
    uint prev_budget;
    InterlockedAdd(budget_ctr[0], 1u, prev_budget);
    if (prev_budget >= lpc.budget) {
        if (reset) {
            lrest_out[px] = float4(rest0.rgb, -max(abs(rest0.a), 1.0));
        }
        return;
    }
    float3 n = lx.n;
    uint nl = frame.counts.x;
    uint2 st = lstate_out[px];
    if (cnt == 0u) {
        uint4 bi = uint4(0xffffu);
        float4 bs = float4(0.0);
        uint fid = luxel_face[idx];
        float3 fc = face_info[fid * 2u].xyz;
        float3 fn = face_info[fid * 2u + 1u].xyz;
        float3 ro0 = snap(fc, fn, fc);
        for (uint i = 0u; i < min(nl, 0xffffu); i++) {
            Light l = lights[i];
            float sc = lum(unshadowed(l, fc, fn));
            if (sc <= bs.w) {
                continue;
            }
            float vis = 0.0;
            if (l.kind == KIND_SUN) {
                vis = visible(ro0, -l.dir, 1e5) ? 1.0 : 0.0;
            } else {
                vis = visible(ro0, normalize(l.pos - ro0), max(length(l.pos - ro0) - 1.0, 0.2)) ? 1.0 : 0.0;
            }
            sc *= 0.05 + vis;
            if (sc <= bs.w) {
                continue;
            }
            if (sc > bs.x) {
                bs = float4(sc, bs.xyz);
                bi = uint4(i, bi.xyz);
            } else if (sc > bs.y) {
                bs = float4(bs.x, sc, bs.yz);
                bi = uint4(bi.x, i, bi.yz);
            } else if (sc > bs.z) {
                bs = float4(bs.xy, sc, bs.z);
                bi = uint4(bi.xy, i, bi.z);
            } else {
                bs.w = sc;
                bi.w = i;
            }
        }
        st = uint2(bi.x | (bi.y << 16u), bi.z | (bi.w << 16u));
        lstate_out[px] = st;
    }
    uint seed = hash(idx * 9781u + lpc.seed * 6151u + 3u);
    float3x3 tb = basis_of(n);
    float jx = (rnd(seed) - 0.5) * lx.pad;
    float jy = (rnd(seed) - 0.5) * lx.pad;
    float3 p = lx.pos + tb[0] * jx + tb[1] * jy;
    float3 ro = snap(p, n, lx.pos);
    float wgt = 1.0 / float(cnt + 1u);
    float4 mk = lmask_out[px];
    if (cnt == 0u) {
        mk = float4(0.0);
    }
    float3 c = float3(0.0);
    float wsum = 0.0;
    for (uint i = 0u; i < nl; i++) {
        Light l = lights[i];
        uint slot = 4u;
        for (uint j = 0u; j < 4u; j++) {
            if (slot_of(st, j) == i) {
                slot = j;
            }
        }
        if (slot < 4u) {
            mk[slot] = lerp(mk[slot], light_vis(l, ro, n, seed), wgt);
            continue;
        }
        wsum += lum(unshadowed(l, p, n));
    }
    if (wsum > 0.0) {
        uint picks = 4u;
        float step = wsum / float(picks);
        float target = rnd(seed) * step;
        float acc = 0.0;
        uint k = 0u;
        for (uint i = 0u; i < nl && k < picks; i++) {
            bool is_slot = false;
            for (uint j = 0u; j < 4u; j++) {
                if (slot_of(st, j) == i) {
                    is_slot = true;
                }
            }
            if (is_slot) {
                continue;
            }
            Light l = lights[i];
            float3 u = unshadowed(l, p, n);
            float w = lum(u);
            if (w <= 0.0) {
                continue;
            }
            acc += w;
            float hits = 0.0;
            while (k < picks && target < acc) {
                hits += 1.0;
                target += step;
                k++;
            }
            if (hits > 0.0) {
                c += u * (light_vis(l, ro, n, seed) * hits * step / w);
            }
        }
    }
    float3 sky = frame.sky_ambient.rgb;
    if (max(sky.x, max(sky.y, sky.z)) > 0.0) {
        uint rays = 8u;
        float hits = 0.0;
        for (uint k = 0u; k < rays; k++) {
            float r1 = rnd(seed);
            float r2 = rnd(seed);
            float rr = sqrt(r1);
            float ph = 6.2831853 * r2;
            float3 d = normalize(tb[0] * (rr * cos(ph)) + tb[1] * (rr * sin(ph)) + n * sqrt(max(1.0 - r1, 0.0)));
            if (visible(ro, d, 1e5)) {
                hits += 1.0;
            }
        }
        c += sky * (hits / float(rays));
    }
    float3 rest = c;
    if (cnt > 0u) {
        rest = lerp(rest0.rgb, c, wgt);
    }
    float3 tot = rest;
    for (uint j = 0u; j < 4u; j++) {
        uint lj = slot_of(st, j);
        if (lj < nl) {
            tot += unshadowed(lights[lj], lx.pos, n) * mk[j];
        }
    }
    lmask_out[px] = mk;
    lrest_out[px] = float4(rest, float(cnt + 1u));
    live_out[px] = float4(tot, 1.0);
}

float3 total_at(float2 uv) {
    return max(live_in.SampleLevel(samp_clamp, uv, 0.0).rgb, float3(0.0)) + bounce_in.SampleLevel(samp_clamp, uv, 0.0).rgb;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void bounce(uint3 id : SV_DispatchThreadID) {
    uint idx = id.x + id.y * lpc.stride;
    if (idx >= lpc.count) {
        return;
    }
    Luxel lx = luxels[idx];
    bool breset = (lpc.nsph & 0x100u) != 0u;
    uint bns = min(lpc.nsph & 0xffu, 6u);
    for (uint i = 0u; i < bns; i++) {
        float4 sp = lpc.sph[i];
        if (distance(lx.pos, sp.xyz) < sp.w * 1.5 + lx.pad + 32.0) {
            breset = true;
        }
    }
    int2 bpx = int2(int(lx.xy & 0xffffu), int(lx.xy >> 16u));
    if (breset) {
        float4 pv = bounce_out[bpx];
        bounce_out[bpx] = float4(pv.rgb, 0.0);
    }
    float4 pv0 = bounce_out[bpx];
    if (!breset && pv0.a < 0.0) {
        return;
    }
    bool fast = (lpc.nsph & 0x200u) != 0u && pv0.a < 64.0;
    if (!fast && ((idx / 64u + lpc.seed) % lpc.period) != 0u) {
        return;
    }
    float3 p = lx.pos;
    float3 n = lx.n;
    float3 ro = snap(p, n, p);
    uint seed = hash(idx * 7919u + lpc.seed * 104729u + 17u);
    float3 t = float3(1.0, 0.0, 0.0);
    if (abs(n.x) > 0.9) {
        t = float3(0.0, 1.0, 0.0);
    }
    float3 tu = normalize(cross(n, t));
    float3 tv = cross(n, tu);
    uint rays = 32u;
    float3 sum = float3(0.0);
    for (uint k = 0u; k < rays; k++) {
        float r1 = rnd(seed);
        float r2 = rnd(seed);
        float rr = sqrt(r1);
        float ph = 6.2831853 * r2;
        float3 d = normalize(tu * (rr * cos(ph)) + tv * (rr * sin(ph)) + n * sqrt(max(1.0 - r1, 0.0)));
        RayDesc r;
        r.Origin = ro;
        r.Direction = d;
        r.TMin = 0.1;
        r.TMax = 1e5;
        RayQuery<RAY_FLAG_FORCE_OPAQUE> rq;
        rq.TraceRayInline(acc, RAY_FLAG_FORCE_OPAQUE, 0xFF, r);
        rq.Proceed();
        if (rq.CommittedStatus() == COMMITTED_NOTHING) {
            continue;
        }
        Tri tr = tris[rq.CommittedPrimitiveIndex()];
        if (tr.uv01.x < -1.5) {
            sum += tr.uv01.yzw * tr.refl.rgb;
            continue;
        }
        if (tr.uv01.x < 0.0) {
            continue;
        }
        float2 b = rq.CommittedTriangleBarycentrics();
        float2 uv = tr.uv01.xy * (1.0 - b.x - b.y) + tr.uv01.zw * b.x + tr.uv2 * b.y;
        sum += total_at(uv) * tr.refl.rgb;
    }
    float3 cur = sum / float(rays);
    int2 px = int2(int(lx.xy & 0xffffu), int(lx.xy >> 16u));
    float4 prev = bounce_out[px];
    if (breset) {
        prev.a = 0.0;
    }
    float blend = max(1.0 / (prev.a + 1.0), 1.0 / 64.0);
    float3 res = lerp(prev.rgb, cur, blend);
    bounce_out[px] = float4(res, min(prev.a + 1.0, 1000.0));
}

[shader("compute")]
[numthreads(64, 1, 1)]
void skybake(uint3 id : SV_DispatchThreadID) {
    uint idx = id.x + id.y * lpc.stride + lpc.seed;
    if (idx >= lpc.count) {
        return;
    }
    Luxel lx = luxels[idx];
    int2 px = int2(int(lx.xy & 0xffffu), int(lx.xy >> 16u));
    float3 n = lx.n;
    float3 ro = snap(lx.pos, n, lx.pos);
    float3x3 tb = basis_of(n);
    uint seed = hash(idx * 2654435761u + 77u);
    uint side = 16u;
    uint rays = side * side;
    float hits = 0.0;
    for (uint k = 0u; k < rays; k++) {
        float r1 = (float(k / side) + rnd(seed)) / float(side);
        float r2 = (float(k % side) + rnd(seed)) / float(side);
        float rr = sqrt(r1);
        float ph = 6.2831853 * r2;
        float3 d = normalize(tb[0] * (rr * cos(ph)) + tb[1] * (rr * sin(ph)) + n * sqrt(max(1.0 - r1, 0.0)));
        if (visible(ro, d, 1e5)) {
            hits += 1.0;
        }
    }
    skyvis_out[px] = hits / float(rays);
}

uint changed_light(uint k) {
    float4 v = lpc.sph[k / 4u];
    return asuint(v[k % 4u]);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void delta(uint3 id : SV_DispatchThreadID) {
    uint idx = id.x + id.y * lpc.stride;
    if (idx >= lpc.count) {
        return;
    }
    Luxel lx = luxels[idx];
    int2 px = int2(int(lx.xy & 0xffffu), int(lx.xy >> 16u));
    if (bounce_out[px].a >= 0.0) {
        return;
    }
    float3 n = lx.n;
    uint nch = min(lpc.nsph & 0xffu, 24u);
    bool restart = (lpc.nsph & 0x400u) != 0u;
    float4 mk = lmask_out[px];
    if (restart) {
        bool sig = false;
        for (uint k = 0u; k < nch; k++) {
            Light cur = lights[changed_light(k)];
            Light old = lights[lpc.tier + k];
            if (lum(unshadowed(cur, lx.pos, n)) > 1e-3 || lum(unshadowed(old, lx.pos, n)) > 1e-3) {
                sig = true;
            }
        }
        if (sig) {
            mk.a = 0.0;
        } else {
            if (any(mk.rgb != float3(0.0))) {
                float4 lv = live_out[px];
                live_out[px] = float4(lv.rgb - mk.rgb, lv.a);
            }
            mk = float4(0.0, 0.0, 0.0, float(lpc.goal));
        }
        lmask_out[px] = mk;
    }
    if (mk.a >= float(lpc.goal)) {
        return;
    }
    uint prev_budget;
    InterlockedAdd(budget_ctr[0], 1u, prev_budget);
    if (prev_budget >= lpc.budget) {
        return;
    }
    uint seed = hash(idx * 9781u + lpc.seed * 6151u + 11u);
    float3x3 tb = basis_of(n);
    float jx = (rnd(seed) - 0.5) * lx.pad;
    float jy = (rnd(seed) - 0.5) * lx.pad;
    float3 p = lx.pos + tb[0] * jx + tb[1] * jy;
    float3 ro = snap(p, n, lx.pos);
    float3 d = float3(0.0);
    for (uint k = 0u; k < nch; k++) {
        Light cur = lights[changed_light(k)];
        Light old = lights[lpc.tier + k];
        float3 uc = unshadowed(cur, p, n);
        if (lum(uc) > 0.0) {
            d += uc * light_vis(cur, ro, n, seed);
        }
        float3 uo = unshadowed(old, p, n);
        if (lum(uo) > 0.0) {
            d -= uo * light_vis(old, ro, n, seed);
        }
    }
    float3 nm = lerp(mk.rgb, d, 1.0 / (mk.a + 1.0));
    float4 lv = live_out[px];
    live_out[px] = float4(lv.rgb + nm - mk.rgb, lv.a);
    lmask_out[px] = float4(nm, mk.a + 1.0);
}

[[vk::binding(50, 0)]] [[vk::image_format("rgba32f")]] RWTexture2D<float4> ldelta_out;

[shader("compute")]
[numthreads(64, 1, 1)]
void relight(uint3 id : SV_DispatchThreadID) {
    uint idx = id.x + id.y * lpc.stride;
    if (idx >= lpc.count) {
        return;
    }
    Luxel lx = luxels[idx];
    int2 px = int2(int(lx.xy & 0xffffu), int(lx.xy >> 16u));
    float3 n = lx.n;
    uint nch = min(lpc.nsph & 0xffu, 24u);
    bool restart = (lpc.nsph & 0x400u) != 0u;
    float4 dl = ldelta_out[px];
    uint2 st = lstate_out[px];
    if (restart) {
        bool sig = false;
        for (uint k = 0u; k < nch; k++) {
            Light cur = lights[changed_light(k)];
            Light old = lights[lpc.tier + k];
            if (lum(unshadowed(cur, lx.pos, n)) > 5e-3 || lum(unshadowed(old, lx.pos, n)) > 5e-3) {
                sig = true;
            }
        }
        if (sig) {
            dl.a = min(dl.a, 2.0);
        } else {
            if (any(dl.rgb != float3(0.0))) {
                float4 r = lrest_out[px];
                lrest_out[px] = float4(r.rgb - dl.rgb, r.a);
            }
            dl = float4(0.0, 0.0, 0.0, float(lpc.goal));
        }
        ldelta_out[px] = dl;
    }
    if (dl.a >= float(lpc.goal)) {
        return;
    }
    uint prev_budget;
    InterlockedAdd(budget_ctr[0], 1u, prev_budget);
    if (prev_budget >= lpc.budget) {
        return;
    }
    uint seed = hash(idx * 9781u + lpc.seed * 6151u + 23u);
    float3x3 tb = basis_of(n);
    float jx = (rnd(seed) - 0.5) * lx.pad;
    float jy = (rnd(seed) - 0.5) * lx.pad;
    float3 p = lx.pos + tb[0] * jx + tb[1] * jy;
    float3 ro = snap(p, n, lx.pos);
    float w = 1.0 / (dl.a + 1.0);
    float4 mk = lmask_out[px];
    float3 d = float3(0.0);
    for (uint k = 0u; k < nch; k++) {
        uint li = changed_light(k);
        Light cur = lights[li];
        uint slot = 4u;
        for (uint j = 0u; j < 4u; j++) {
            if (slot_of(st, j) == li) {
                slot = j;
            }
        }
        if (slot < 4u) {
            mk[slot] = lerp(mk[slot], light_vis(cur, ro, n, seed), w);
            continue;
        }
        Light old = lights[lpc.tier + k];
        float3 uo = unshadowed(old, p, n);
        if (lum(uo) > 0.0) {
            d -= uo * light_vis(old, ro, n, seed);
        }
    }
    float3 nm = lerp(dl.rgb, d, w);
    float4 r = lrest_out[px];
    float3 rest = r.rgb + nm - dl.rgb;
    lrest_out[px] = float4(rest, r.a);
    ldelta_out[px] = float4(nm, dl.a + 1.0);
    lmask_out[px] = mk;
    float3 tot = rest;
    uint nl = frame.counts.x;
    for (uint j = 0u; j < 4u; j++) {
        uint lj = slot_of(st, j);
        if (lj < nl) {
            tot += unshadowed(lights[lj], lx.pos, n) * mk[j];
        }
    }
    live_out[px] = float4(max(tot, float3(0.0)), 1.0);
}

[[vk::binding(51, 0)]] [[vk::image_format("r32ui")]] RWTexture2D<uint> lidx_img;

[shader("compute")]
[numthreads(64, 1, 1)]
void atlas_filter(uint3 id : SV_DispatchThreadID) {
    uint idx = id.x + id.y * lpc.stride;
    if (idx >= lpc.count) {
        return;
    }
    Luxel lx = luxels[idx];
    int2 px = int2(int(lx.xy & 0xffffu), int(lx.xy >> 16u));
    bool bnc = lpc.nsph == 1u;
    int st = int(lpc.tier);
    uint aw;
    uint ah;
    lidx_img.GetDimensions(aw, ah);
    float sig = max(lx.pad, 1.0) * 1.5 * float(st);
    float3 sum = float3(0.0);
    float ws = 0.0;
    for (int y = -2; y <= 2; y++) {
        for (int x = -2; x <= 2; x++) {
            int2 q = px + int2(x, y) * st;
            if (any(q < int2(0)) || q.x >= int(aw) || q.y >= int(ah)) {
                continue;
            }
            uint j = lidx_img[q];
            if (j == 0xffffffffu) {
                continue;
            }
            Luxel ln = luxels[j];
            float nd = dot(ln.n, lx.n);
            if (nd < 0.9) {
                continue;
            }
            float3 dp = ln.pos - lx.pos;
            if (abs(dot(dp, lx.n)) > lx.pad * 0.5 + 1.0) {
                continue;
            }
            float w = exp(-dot(dp, dp) / (2.0 * sig * sig)) * pow(nd, 8.0);
            float3 v = bnc ? bounce_out[q].rgb : lrest_out[q].rgb;
            sum += v * w;
            ws += w;
        }
    }
    float4 cur = ldelta_out[px];
    float3 own = bnc ? bounce_out[px].rgb : lrest_out[px].rgb;
    ldelta_out[px] = float4(ws > 0.0 ? sum / ws : own, cur.a);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void atlas_copy(uint3 id : SV_DispatchThreadID) {
    uint idx = id.x + id.y * lpc.stride;
    if (idx >= lpc.count) {
        return;
    }
    Luxel lx = luxels[idx];
    int2 px = int2(int(lx.xy & 0xffffu), int(lx.xy >> 16u));
    float3 f = ldelta_out[px].rgb;
    if (lpc.nsph == 1u) {
        float4 b = bounce_out[px];
        bounce_out[px] = float4(f, b.a);
    } else {
        float4 r = lrest_out[px];
        lrest_out[px] = float4(f, r.a);
        uint2 st = lstate_out[px];
        float4 mk = lmask_out[px];
        float3 tot = f;
        uint nl = frame.counts.x;
        for (uint j = 0u; j < 4u; j++) {
            uint lj = slot_of(st, j);
            if (lj < nl) {
                tot += unshadowed(lights[lj], lx.pos, lx.n) * mk[j];
            }
        }
        live_out[px] = float4(max(tot, float3(0.0)), 1.0);
    }
    ldelta_out[px] = float4(0.0, 0.0, 0.0, float(lpc.goal));
}
