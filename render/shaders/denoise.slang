#include "common.slang"

struct Hist {
    float3 pos;
    uint nrm;
    uint4 ds;
    uint4 ga;
};

float3 h_d(Hist h) {
    return float3(f16tof32(h.ds.x), f16tof32(h.ds.x >> 16u), f16tof32(h.ds.y));
}

float3 h_s(Hist h) {
    return float3(f16tof32(h.ds.y >> 16u), f16tof32(h.ds.z), f16tof32(h.ds.z >> 16u));
}

float3 h_g(Hist h) {
    return float3(f16tof32(h.ga.x), f16tof32(h.ga.x >> 16u), f16tof32(h.ga.y));
}

float h_age(Hist h) {
    return asfloat(h.ga.z);
}

struct Comp {
    float3 r;
    uint flag;
    float tr;
    float pad0;
    float pad1;
    float pad2;
};

struct DPC {
    uint step;
    uint src;
    uint dst;
    uint pad;
};

[[vk::push_constant]] ConstantBuffer<DPC> dpc;

[[vk::binding(43, 0)]] RWStructuredBuffer<Hist> hist_cur;
[[vk::binding(45, 0)]] RWStructuredBuffer<Comp> comp;
[[vk::binding(46, 0)]] RWStructuredBuffer<uint4> filt0;
[[vk::binding(47, 0)]] RWStructuredBuffer<uint4> filt1;
[[vk::binding(48, 0)]] RWStructuredBuffer<uint> tile_ris;
[[vk::binding(49, 0)]] RWStructuredBuffer<uint> tile_list;

uint2 tile_px(uint3 gid, uint3 lid) {
    uint t = tile_list[4u + gid.x];
    uint tx = (uint(frame.screen.x) + 15u) / 16u;
    return uint2(t % tx, t / tx) * 16u + lid.xy;
}

bool ris_at(int2 q) {
    return tile_ris[uint(q.y / 16) * ((uint(frame.screen.x) + 15u) / 16u) + uint(q.x / 16)] != 0u;
}

uint gofs() {
    return uint(frame.screen.x) * uint(frame.screen.y);
}

uint4 fetch(uint src, uint i) {
    return src == 0u ? filt0[i] : filt1[i];
}

uint4 fetch_g(uint src, uint i) {
    return src == 0u ? filt0[gofs() + i] : filt1[gofs() + i];
}

float3 unpack_g(uint4 v) {
    return float3(f16tof32(v.x), f16tof32(v.x >> 16u), f16tof32(v.y));
}

void store(uint dst, uint i, uint4 a, uint4 g) {
    if (dst == 0u) {
        filt0[i] = a;
        filt0[gofs() + i] = g;
    } else {
        filt1[i] = a;
        filt1[gofs() + i] = g;
    }
}

float3 unpack_d(uint4 v) {
    return float3(f16tof32(v.x), f16tof32(v.x >> 16u), f16tof32(v.y));
}

float3 unpack_s(uint4 v) {
    return float3(f16tof32(v.y >> 16u), f16tof32(v.z), f16tof32(v.z >> 16u));
}

uint4 pack_ds(float3 d, float3 s, uint flag) {
    return uint4(f32tof16(d.x) | (f32tof16(d.y) << 16u), f32tof16(d.z) | (f32tof16(s.x) << 16u), f32tof16(s.y) | (f32tof16(s.z) << 16u), flag);
}

float lin_depth(int2 q) {
    float z = gb_depth.Load(int3(q, 0));
    return z > 0.0 ? frame.shadow_params.w / z : 1e9;
}

[shader("compute")]
[numthreads(16, 16, 1)]
void atrous(uint3 gid : SV_GroupID, uint3 lid : SV_GroupThreadID) {
    uint3 id = uint3(tile_px(gid, lid), 0u);
    uint2 size = uint2(frame.screen.xy);
    if (id.x >= size.x || id.y >= size.y) {
        return;
    }
    uint i = id.y * size.x + id.x;
    if (!ris_at(int2(id.xy))) {
        return;
    }
    uint4 c = fetch(dpc.src, i);
    bool gi = frame.extra.w != 0u;
    uint4 cgv = gi ? fetch_g(dpc.src, i) : uint4(0u, 0u, 0u, 0u);
    if (c.w == 0u) {
        if (gi) {
            store(dpc.dst, i, c, cgv);
        } else if (dpc.dst == 0u) {
            filt0[i] = c;
        } else {
            filt1[i] = c;
        }
        return;
    }
    int2 px = int2(id.xy);
    float3 n = normalize(gb_normal.Load(int3(px, 0)).xyz);
    float z = lin_depth(px);
    float kw[3] = { 0.25, 0.5, 0.25 };
    float3 sd = float3(0.0);
    float3 ss = float3(0.0);
    float3 sg = float3(0.0);
    float sw = 0.0;
    for (int y = -1; y <= 1; y++) {
        for (int x = -1; x <= 1; x++) {
            int2 q = px + int2(x, y) * int(dpc.step);
            if (any(q < 0) || any(q >= int2(size))) {
                continue;
            }
            if (!ris_at(q)) {
                continue;
            }
            uint j = uint(q.y) * size.x + uint(q.x);
            uint4 v = fetch(dpc.src, j);
            if (v.w == 0u) {
                continue;
            }
            float wn = pow(saturate(dot(n, normalize(gb_normal.Load(int3(q, 0)).xyz))), 32.0);
            float wz = exp(-abs(lin_depth(q) - z) / (0.01 * z * float(dpc.step) + 0.5));
            float w = kw[x + 1] * kw[y + 1] * wn * wz;
            sd += unpack_d(v) * w;
            ss += unpack_s(v) * w;
            if (frame.extra.w != 0u) {
                sg += unpack_g(fetch_g(dpc.src, j)) * w;
            }
            sw += w;
        }
    }
    uint4 o = sw > 0.0 ? pack_ds(sd / sw, ss / sw, 1u) : c;
    float3 gg = sw > 0.0 ? sg / sw : unpack_g(cgv);
    if (gi) {
        store(dpc.dst, i, o, uint4(f32tof16(gg.x) | (f32tof16(gg.y) << 16u), f32tof16(gg.z), 0u, 0u));
    } else if (dpc.dst == 0u) {
        filt0[i] = o;
    } else {
        filt1[i] = o;
    }
}

[shader("compute")]
[numthreads(16, 16, 1)]
void composite(uint3 gid : SV_GroupID, uint3 lid : SV_GroupThreadID) {
    uint3 id = uint3(tile_px(gid, lid), 0u);
    uint2 size = uint2(frame.screen.xy);
    if (id.x >= size.x || id.y >= size.y) {
        return;
    }
    uint i = id.y * size.x + id.x;
    if (!ris_at(int2(id.xy))) {
        return;
    }
    Comp cp = comp[i];
    if ((cp.flag & 1u) == 0u) {
        return;
    }
    Hist h = hist_cur[i];
    uint4 f = fetch(dpc.src, i);
    float k = saturate(h_age(h) / 32.0) * 0.6;
    float3 d = lerp(unpack_d(f), h_d(h), k);
    float3 s = lerp(unpack_s(f), h_s(h), k);
    float3 albedo = gb_albedo.Load(int3(int2(id.xy), 0)).rgb;
    float3 g = frame.extra.w != 0u ? lerp(unpack_g(fetch_g(dpc.src, i)), h_g(h), saturate(h_age(h) / 32.0) * 0.25) : float3(0.0);
    float3 ind = (cp.flag & 2u) != 0u ? max(cp.r - d, float3(0.0)) * frame.params.y : g * frame.params.y;
    float4 c = hdr_out[int2(id.xy)];
    hdr_out[int2(id.xy)] = float4(c.rgb + (albedo * (d + ind) + s) * cp.tr, c.a);
}
