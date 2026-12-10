#include "common.slang"

[[vk::binding(26, 0)]] RaytracingAccelerationStructure acc_l;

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

struct Tri {
    float4 uv01;
    float2 uv2;
    float2 pad0;
    float4 refl;
};

[[vk::binding(30, 0)]] StructuredBuffer<Tri> tris;

static const uint RIS_CANDIDATES = 8u;

[[vk::binding(43, 0)]] RWStructuredBuffer<Hist> hist_out;
[[vk::binding(44, 0)]] StructuredBuffer<Hist> hist_in;

struct Comp {
    float3 r;
    uint flag;
    float tr;
    float pad0;
    float pad1;
    float pad2;
};

[[vk::binding(45, 0)]] RWStructuredBuffer<Comp> comp_out;
[[vk::binding(46, 0)]] RWStructuredBuffer<uint4> noisy_out;
[[vk::binding(48, 0)]] RWStructuredBuffer<uint> tile_ris;
[[vk::binding(49, 0)]] RWStructuredBuffer<uint> tile_list;

uint pcg(inout uint st) {
    st = st * 747796405u + 2891336453u;
    uint w = ((st >> ((st >> 28u) + 4u)) ^ st) * 277803737u;
    return (w >> 22u) ^ w;
}

float rnd(inout uint st) {
    return float(pcg(st)) * (1.0 / 4294967296.0);
}

float lum(float3 c) {
    return dot(c, float3(0.2126, 0.7152, 0.0722));
}

uint pack_nrm(float3 n) {
    float2 o = n.xy / (abs(n.x) + abs(n.y) + abs(n.z));
    if (n.z < 0.0) {
        o = (1.0 - abs(o.yx)) * select(o >= 0.0, float2(1.0), float2(-1.0));
    }
    uint2 q = uint2(saturate(o * 0.5 + 0.5) * 65535.0 + 0.5);
    return q.x | (q.y << 16u);
}

float3 unpack_nrm(uint v) {
    float2 o = float2(float(v & 0xffffu), float(v >> 16u)) / 65535.0 * 2.0 - 1.0;
    float3 n = float3(o, 1.0 - abs(o.x) - abs(o.y));
    if (n.z < 0.0) {
        n.xy = (1.0 - abs(n.yx)) * select(n.xy >= 0.0, float2(1.0), float2(-1.0));
    }
    return normalize(n);
}

float3 rs_irr(Light l, float3 p, float3 n, float3 ng, out float3 ld) {
    float4 lf = light_falloff(l, p);
    ld = lf.xyz;
    if (l.kind == KIND_SUN || lf.w <= 0.0) {
        return float3(0.0);
    }
    float ndl = dot(n, lf.xyz);
    if (ndl <= 0.0) {
        return float3(0.0);
    }
    float term = smoothstep(0.0, 0.08, dot(ng, lf.xyz));
    return l.color * (lf.w * ndl * term);
}

float rs_target(uint li, float3 p, float3 n, float3 ng, float3 v, float3 albedo, float rough, float f0) {
    float3 ld;
    float3 e = rs_irr(lights[li], p, n, ng, ld);
    if (all(e <= 0.0)) {
        return 0.0;
    }
    float s = f0 > 0.0 ? spec_ggx(n, v, ld, rough, f0) : 0.0;
    return lum(e * (albedo + s));
}

float ray_vis(Light l, float3 p, float3 ng, float3 ld, float reach) {
    float tmax = reach;
    if (l.kind != KIND_SUN) {
        tmax = min(tmax, length(l.pos - p) - 2.0);
    }
    if (tmax <= 0.5) {
        return 1.0;
    }
    RayDesc r;
    r.Origin = p + ng * 0.75;
    r.Direction = ld;
    r.TMin = 0.05;
    r.TMax = tmax;
    RayQuery<RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH | RAY_FLAG_FORCE_OPAQUE> rq;
    rq.TraceRayInline(acc_l, RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH | RAY_FLAG_FORCE_OPAQUE, 0xFF, r);
    rq.Proceed();
    return rq.CommittedStatus() == COMMITTED_NOTHING ? 1.0 : 0.0;
}

bool light_moved(uint li) {
    if (frame.shadow_params.z < 0.0) {
        return false;
    }
    uint tb = uint(frame.shadow_params.z);
    for (uint k = 0u; k < 24u; k++) {
        Light ol = lights[tb + k];
        if (ol.extra.y < 0.5) {
            return false;
        }
        if (uint(ol.extra.x + 0.5) == li) {
            return true;
        }
    }
    return false;
}

float rt_soft(Light l, float3 p, float3 ng) {
    float3 d = l.pos - p;
    float3 dn = normalize(d);
    float3 t = normalize(cross(dn, abs(dn.z) < 0.9 ? float3(0.0, 0.0, 1.0) : float3(1.0, 0.0, 0.0)));
    float3 b = cross(dn, t);
    float s = 0.0;
    for (int i = 0; i < 4; i++) {
        float2 o = vogel(i, 4, 0.0) * frame.shadow_params.x;
        float3 tp = l.pos + t * o.x + b * o.y;
        s += ray_vis(l, p, ng, normalize(tp - p), 1e5);
    }
    return s * 0.25;
}

float contact(Light l, float3 p, float3 ng, float3 ld) {
    if (l.kind == KIND_SUN) {
        return ray_vis(l, p, ng, ld, 96.0);
    }
    return ray_vis(l, p, ng, ld, 1e5);
}

float4 wpos_at(int2 q, uint2 size) {
    int2 c = clamp(q, int2(0), int2(size) - 1);
    float dd = gb_depth.Load(int3(c, 0));
    float2 u = (float2(c) + 0.5) * frame.screen.zw * 2.0 - 1.0;
    float4 w = mul(frame.inv_view_proj, float4(u, max(dd, 1e-7), 1.0));
    return float4(w.xyz / w.w, dd);
}

bool sun_map_ok(Light l, float3 p) {
    int ci = sun_cascade(p);
    if (ci < 0) {
        return false;
    }
    float4 c = mul(shadow_mats[l.shadow + ci], float4(p, 1.0));
    float2 uv = c.xy * 0.5 + 0.5;
    return all(uv >= float2(0.0)) && all(uv <= float2(1.0)) && c.z <= 1.0;
}

float3 geo_normal(int2 px, float3 p, uint2 size, float3 fallback) {
    float4 r = wpos_at(px + int2(1, 0), size);
    float4 l = wpos_at(px - int2(1, 0), size);
    float4 u = wpos_at(px + int2(0, 1), size);
    float4 d = wpos_at(px - int2(0, 1), size);
    float3 dx = r.xyz - p;
    if (length(p - l.xyz) < length(dx) || r.w <= 0.0) {
        dx = p - l.xyz;
    }
    float3 dy = u.xyz - p;
    if (length(p - d.xyz) < length(dy) || u.w <= 0.0) {
        dy = p - d.xyz;
    }
    float3 g = cross(dx, dy);
    if (length(g) < 1e-8) {
        return fallback;
    }
    g = normalize(g);
    if (dot(g, fallback) < 0.0) {
        g = -g;
    }
    if (dot(g, fallback) < 0.9) {
        return fallback;
    }
    return g;
}

groupshared uint tile_max;
groupshared uint tile_min;
groupshared uint tile_count;
groupshared uint tile_lights[1024];
groupshared uint spec_hist[32];
groupshared uint spec_bucket[1024];
groupshared uint spec_list[48];
groupshared uint spec_n;
groupshared uint spec_thr;
groupshared float3 tile_c;

[shader("compute")]
[numthreads(16, 16, 1)]
void main(uint3 id : SV_DispatchThreadID, uint li : SV_GroupIndex, uint3 wg : SV_GroupID) {
    uint2 size = uint2(frame.screen.xy);
    if (li == 0u) {
        tile_max = 0u;
        tile_min = 0x7f7fffffu;
        tile_count = 0u;
    }
    GroupMemoryBarrierWithGroupSync();
    bool inside = id.x < size.x && id.y < size.y;
    int2 px = int2(min(id.xy, size - 1u));
    float d = gb_depth.Load(int3(px, 0));
    float lin = 1e9;
    if (d > 0.0) {
        lin = frame.shadow_params.w / d;
    }
    InterlockedMax(tile_max, asuint(min(lin, 1e8)));
    if (inside && d > 0.0) {
        InterlockedMin(tile_min, asuint(lin));
    }
    GroupMemoryBarrierWithGroupSync();
    float zmax = asfloat(tile_max);
    float zmin = min(asfloat(tile_min), zmax);
    float2 t0 = float2(wg.xy * 16u) * frame.screen.zw * 2.0 - 1.0;
    float2 t1 = float2(wg.xy * 16u + 16u) * frame.screen.zw * 2.0 - 1.0;
    uint nl = frame.counts.x;
    for (uint i = li; i < nl; i += 256u) {
        if (light_in_tile_z(lights[i], t0, t1, zmin, zmax)) {
            uint k;
            InterlockedAdd(tile_count, 1u, k);
            if (k < 1024u) {
                tile_lights[k] = i;
            }
        }
    }
    GroupMemoryBarrierWithGroupSync();
    uint tn = min(tile_count, 1024u);
    if (frame.counts.y >= 8u) {
        if (li < 32u) {
            spec_hist[li] = 0u;
        }
        if (li == 0u) {
            spec_n = 0u;
            uint2 cq = min(wg.xy * 16u + 8u, size - 1u);
            tile_c = wpos_at(int2(cq), size).xyz;
        }
        GroupMemoryBarrierWithGroupSync();
        for (uint j = li; j < tn; j += 256u) {
            Light l = lights[tile_lights[j]];
            float e = l.kind == KIND_SUN ? 1e6 : lum(l.color) * light_falloff(l, tile_c).w;
            uint b = uint(clamp(log2(max(e, 1e-8)) * 2.0 + 40.0, 0.0, 31.0));
            spec_bucket[j] = b;
            InterlockedAdd(spec_hist[b], 1u);
        }
        GroupMemoryBarrierWithGroupSync();
        if (li == 0u) {
            uint acc = 0u;
            uint t = 0u;
            for (int b = 31; b >= 0; b--) {
                uint h = spec_hist[b];
                if (acc + h > 48u) {
                    t = acc == 0u ? uint(b) : uint(b) + 1u;
                    break;
                }
                acc += h;
            }
            spec_thr = t;
        }
        GroupMemoryBarrierWithGroupSync();
        for (uint j = li; j < tn; j += 256u) {
            if (spec_bucket[j] >= spec_thr) {
                uint k;
                InterlockedAdd(spec_n, 1u, k);
                if (k < 48u) {
                    spec_list[k] = tile_lights[j];
                }
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }
    bool gi_on = frame.extra.w != 0u && frame.counts.y == 2u;
    bool tile_has_ris = (frame.extra.z != 0u && tn > 64u && frame.counts.y == 2u) || gi_on;
    if (li == 0u) {
        uint tix = wg.y * ((uint(frame.screen.x) + 15u) / 16u) + wg.x;
        tile_ris[tix] = tile_has_ris ? 1u : 0u;
        if (tile_has_ris) {
            uint k;
            InterlockedAdd(tile_list[0], 1u, k);
            tile_list[4u + k] = tix;
        }
    }
    if (!inside) {
        return;
    }
    uint cflag = 0u;
    float3 cr = float3(0.0);
    float ctr = 1.0;
    float3 nd = float3(0.0);
    float3 nsp = float3(0.0);
    float3 ngi = float3(0.0);

    float2 uv = (float2(id.xy) + 0.5) * frame.screen.zw;
    float2 ndc = uv * 2.0 - 1.0;
    uint mode = frame.counts.y;
    float4 pn0 = mul(frame.inv_view_proj, float4(ndc, 1.0, 1.0));
    float3 ray = normalize(pn0.xyz / pn0.w - frame.cam_pos.xyz);
    float sky_t = saturate(ray.z * 1.5);
    float3 color = lerp(float3(0.62, 0.70, 0.82), float3(0.22, 0.38, 0.72), sqrt(sky_t)) * frame.sky_ambient.w;
    if (frame.sky_tex1.z == 1u) {
        color = sky_sample(ray) * frame.sky_ambient.w;
    } else if (frame.sky_tex1.z == 2u) {
        color = sky_paint(ray) * frame.sky_ambient.w;
    }
    if (d > 0.0) {
        float4 wp = mul(frame.inv_view_proj, float4(ndc, d, 1.0));
        float3 p = wp.xyz / wp.w;
        float4 ab = gb_albedo.Load(int3(px, 0));
        float3 albedo = ab.rgb;
        uint spk = uint(round(ab.a * 255.0));
        float f0 = 0.08 * float(spk >> 4) / 15.0;
        float rough = max(float(spk & 15u) / 15.0, 0.08);
        float3 vdir = -ray;
        float4 nf = gb_normal.Load(int3(px, 0));
        uint flags = uint(nf.w + 0.5);
        if ((flags & 8u) != 0u) {
            lin = 1e9;
        }
        float3 n = normalize(nf.xyz);
        if (dot(n, -ray) < 0.0) {
            n = -n;
        }
        float4 lmv = gb_lmuv.Load(int3(px, 0));
        float2 lmuv = lmv.xy;
        if ((flags & 2u) != 0u) {
            color = albedo;
        } else if ((flags & 8u) != 0u) {
            if ((flags & 16u) != 0u) {
                color = albedo * lmv.xyz;
            } else {
                color = albedo * lm_full.SampleLevel(samp_clamp, lmuv, 0.0).rgb;
            }
            color = lerp(color, frame.sky_fog_color.rgb, lmv.w);
        } else {
            float3 baked = float3(0.0);
            float3 indirect = float3(0.0);
            float3 spec = float3(0.0);
            bool estimate = false;
            if ((flags & 16u) != 0u) {
                baked = lmv.xyz;
                estimate = true;
            } else if (lmuv.x >= 0.0) {
                baked = lm_full.SampleLevel(samp_clamp, lmuv, 0.0).rgb;
                if ((frame.counts.w & 4u) != 0u) {
                    indirect = lm_indirect.SampleLevel(samp_clamp, lmuv, 0.0).rgb;
                } else {
                    estimate = true;
                }
            }
            float3 direct = float3(0.0);
            if ((mode != 0u && mode != 3u && mode < 8u) || mode == 12u) {
                float noise = ign(float2(id.xy));
                float3 ng = geo_normal(px, p, size, n);
                bool ris = frame.extra.z != 0u && tn > 64u && mode == 2u;
                for (uint j = 0u; j < tn; j++) {
                    Light l = lights[tile_lights[j]];
                    if (ris && l.kind != KIND_SUN) {
                        continue;
                    }
                    float4 lf = light_falloff(l, p);
                    if (lf.w <= 0.0) {
                        continue;
                    }
                    float ndl = dot(n, lf.xyz);
                    if (ndl <= 0.0) {
                        continue;
                    }
                    float term = smoothstep(0.0, 0.08, dot(ng, lf.xyz));
                    if (term <= 0.0) {
                        continue;
                    }
                    float contrib = max(l.color.x, max(l.color.y, l.color.z)) * lf.w * ndl;
                    float sh = 0.0;
                    if (contrib < 0.0004) {
                        sh = term;
                    } else if (l.shadow < 0 || contrib < 0.03) {
                        sh = ray_vis(l, p, ng, lf.xyz, 1e5) * term;
                    } else {
                        sh = shadow_soft(l, p, ng, noise) * term;
                        if (sh > 0.0) {
                            sh *= contact(l, p, ng, lf.xyz);
                        }
                    }
                    direct += l.color * (lf.w * ndl * sh);
                    if (f0 > 0.0 && sh > 0.0) {
                        spec += l.color * (lf.w * ndl * sh * spec_light(l, p, n, vdir, lf.xyz, rough, f0));
                    }
                }
                float3 cd = float3(0.0);
                float3 cs = float3(0.0);
                bool ris_px = false;
                if (ris) {
                    ris_px = true;
                    uint seed = (id.x * 1973u + id.y * 9277u + frame.extra.y * 26699u) | 1u;
                    pcg(seed);
                    uint sel = 0xffffffffu;
                    float wsum = 0.0;
                    float psel = 0.0;
                    uint nc = min(tn, RIS_CANDIDATES);
                    for (uint k = 0u; k < nc; k++) {
                        uint li = tile_lights[min(uint(rnd(seed) * float(tn)), tn - 1u)];
                        float ph = rs_target(li, p, n, ng, vdir, albedo, rough, f0);
                        float w = ph * float(tn);
                        wsum += w;
                        if (w > 0.0 && rnd(seed) * wsum < w) {
                            sel = li;
                            psel = ph;
                        }
                    }
                    if (sel != 0xffffffffu && psel > 0.0) {
                        float wt = wsum / (float(nc) * psel);
                        Light l = lights[sel];
                        float3 ld;
                        float3 e = rs_irr(l, p, n, ng, ld);
                        float3 jp = float3(rnd(seed), rnd(seed), rnd(seed)) * 2.0 - 1.0;
                        float3 tp = l.pos + normalize(jp + 1e-4) * frame.shadow_params.x * rnd(seed);
                        float vis = ray_vis(l, p, ng, normalize(tp - p), 1e5);
                        cd = e * (vis * wt);
                        if (f0 > 0.0) {
                            cs = e * (vis * wt * spec_light(l, p, n, vdir, ld, rough, f0));
                        }
                    }
                    if (mode != 2u) {
                        direct += cd;
                        spec += cs;
                    }
                }
                float sv = sky_visibility(p, n, noise);
                if ((flags & 24u) == 0u && lmuv.x >= 0.0) {
                    sv = skyvis_in.SampleLevel(samp_clamp, lmv.zw, 0.0).r;
                }
                direct += frame.sky_ambient.rgb * sv;
                if (mode == 12u) {
                    direct = float3(sv, frac(lmv.z * 512.0), frac(lmv.w * 512.0));
                }
                if (gi_on) {
                    indirect = float3(0.0);
                } else if (estimate) {
                    if (ris_px && mode == 2u) {
                        cr = baked - direct;
                        cflag |= 2u;
                    } else {
                        indirect = max(baked - direct, float3(0.0)) * frame.params.y;
                    }
                }
                if (tile_has_ris && mode == 2u) {
                    uint gseed = (id.x * 7919u + id.y * 104729u + frame.extra.y * 15485863u) | 1u;
                    pcg(gseed);
                    float3 cg = float3(0.0);
                    if (gi_on) {
                        float3 tb = abs(ng.z) < 0.9 ? float3(0.0, 0.0, 1.0) : float3(1.0, 0.0, 0.0);
                        float3 tu = normalize(cross(ng, tb));
                        float3 tv = cross(ng, tu);
                        float r1 = rnd(gseed);
                        float r2 = rnd(gseed);
                        float rr = sqrt(r1);
                        float phi = 6.2831853 * r2;
                        float3 gd = normalize(tu * (rr * cos(phi)) + tv * (rr * sin(phi)) + ng * sqrt(max(1.0 - r1, 0.0)));
                        RayDesc gr;
                        gr.Origin = p + ng * 0.75;
                        gr.Direction = gd;
                        gr.TMin = 0.1;
                        gr.TMax = 1e5;
                        RayQuery<RAY_FLAG_FORCE_OPAQUE> gq;
                        gq.TraceRayInline(acc_l, RAY_FLAG_FORCE_OPAQUE, 0xFF, gr);
                        gq.Proceed();
                        if (gq.CommittedStatus() != COMMITTED_NOTHING) {
                            Tri tr = tris[gq.CommittedPrimitiveIndex()];
                            if (tr.uv01.x < -1.5) {
                                cg = tr.uv01.yzw * tr.refl.rgb * max(dot(n, gd), 0.0) / max(dot(ng, gd), 1e-3);
                            } else if (tr.uv01.x >= 0.0) {
                                float2 b = gq.CommittedTriangleBarycentrics();
                                float2 tuv = tr.uv01.xy * (1.0 - b.x - b.y) + tr.uv01.zw * b.x + tr.uv2 * b.y;
                                float3 tot = max(live_in.SampleLevel(samp_clamp, tuv, 0.0).rgb, float3(0.0)) + bounce_in.SampleLevel(samp_clamp, tuv, 0.0).rgb;
                                cg = tot * tr.refl.rgb * max(dot(n, gd), 0.0) / max(dot(ng, gd), 1e-3);
                            }
                        }
                    }
                    float dcam = length(p - frame.cam_pos.xyz);
                    float4 pc = mul(frame.prev_view_proj, float4(p, 1.0));
                    float3 hd = float3(0.0);
                    float3 hs = float3(0.0);
                    float3 hg = float3(0.0);
                    float age = 0.0;
                    if (frame.extra.y > 0u && pc.w > 0.0) {
                        int2 pp = int2((pc.xy / pc.w * 0.5 + 0.5) * frame.screen.xy);
                        if (all(pp >= 0) && all(pp < int2(size))) {
                            Hist h0 = hist_in[uint(pp.y) * size.x + uint(pp.x)];
                            if (h_age(h0) > 0.0 && h_age(h0) < 1e4 && length(h0.pos - p) <= 0.03 * dcam + 2.0 && dot(unpack_nrm(h0.nrm), n) >= 0.9 && all(isfinite(h_d(h0))) && all(isfinite(h_s(h0))) && all(isfinite(h_g(h0)))) {
                                hd = h_d(h0);
                                hs = h_s(h0);
                                hg = h_g(h0);
                                age = h_age(h0);
                            }
                        }
                    }
                    float ha = max(1.0 / (age + 1.0), 0.05);
                    hd = lerp(hd, cd, ha);
                    hs = lerp(hs, cs, ha);
                    hg = lerp(hg, cg, ha);
                    age = min(age + 1.0, 64.0);
                    Hist o;
                    o.pos = p;
                    o.nrm = pack_nrm(n);
                    o.ds = uint4(f32tof16(hd.x) | (f32tof16(hd.y) << 16u), f32tof16(hd.z) | (f32tof16(hs.x) << 16u), f32tof16(hs.y) | (f32tof16(hs.z) << 16u), 0u);
                    o.ga = uint4(f32tof16(hg.x) | (f32tof16(hg.y) << 16u), f32tof16(hg.z), asuint(age), 0u);
                    hist_out[uint(px.y) * size.x + uint(px.x)] = o;
                    nd = hd;
                    nsp = hs;
                    ngi = hg;
                    cflag |= 1u;
                }
            }
            if (mode >= 8u && mode != 12u) {
                float3 rest = baked;
                float3 slots = float3(0.0);
                float3 dbg = float3(0.0);
                float3 bounce = float3(0.0);
                if ((flags & 16u) == 0u && lmuv.x >= 0.0) {
                    float2 lsz = float2(dims2(lrest_in));
                    int2 lim = int2(lsz) - 1;
                    float2 fp = lmv.zw * lsz - 0.5;
                    float2 b0 = floor(fp);
                    float2 fr = fp - b0;
                    uint2 st0 = lstate_in.Load(int3(clamp(int2(round(fp)), int2(0), lim), 0)).xy;
                    float4 mw = float4(0.0);
                    float4 ww = float4(0.0);
                    float4 miss = float4(0.0);
                    float3 rs = float3(0.0);
                    float rw = 0.0;
                    for (int k = 0; k < 4; k++) {
                        int2 o = int2(k & 1, k >> 1);
                        int2 q = clamp(int2(b0) + o, int2(0), lim);
                        float4 rv = lrest_in.Load(int3(q, 0));
                        if (abs(rv.a) < 0.5) {
                            continue;
                        }
                        float w = (o.x == 1 ? fr.x : 1.0 - fr.x) * (o.y == 1 ? fr.y : 1.0 - fr.y) + 1e-4;
                        uint2 st = lstate_in.Load(int3(q, 0)).xy;
                        float4 m = lmask_in.Load(int3(q, 0));
                        float3 r = rv.rgb;
                        for (uint t = 0u; t < 4u; t++) {
                            uint lt = slot_of(st, t);
                            if (lt >= nl) {
                                continue;
                            }
                            bool in0 = false;
                            for (uint j = 0u; j < 4u; j++) {
                                if (slot_of(st0, j) == lt) {
                                    in0 = true;
                                }
                            }
                            if (!in0) {
                                r += unshadowed(lights[lt], p, n) * m[t];
                            }
                        }
                        for (uint j = 0u; j < 4u; j++) {
                            uint lj = slot_of(st0, j);
                            if (lj == 0xffffu) {
                                continue;
                            }
                            bool found = false;
                            for (uint t = 0u; t < 4u; t++) {
                                if (slot_of(st, t) == lj) {
                                    mw[j] += m[t] * w;
                                    ww[j] += w;
                                    found = true;
                                }
                            }
                            if (!found) {
                                miss[j] += w;
                            }
                        }
                        rs += r * w;
                        rw += w;
                    }
                    float noise = ign(float2(id.xy));
                    float3 ng = geo_normal(px, p, size, n);
                    float3 sub = float3(0.0);
                    for (uint j = 0u; j < 4u; j++) {
                        uint lj = slot_of(st0, j);
                        if (lj >= nl) {
                            continue;
                        }
                        Light l = lights[lj];
                        float3 u = unshadowed(l, p, n);
                        float mm = mw[j] / max(ww[j], 1e-6);
                        if (ww[j] <= 0.0) {
                            mm = 0.0;
                        }
                        sub += u * mm * miss[j];
                        float ms = mm;
                        float smw = 0.0;
                        if (l.shadow >= 0 && (frame.counts.w & 2u) != 0u) {
                            if (l.kind == KIND_SUN) {
                                if (sun_map_ok(l, p)) {
                                    float vz = dot(p - frame.cam_pos.xyz, frame.cam_fwd.xyz);
                                    float far = frame.cascade_splits[3];
                                    smw = 1.0 - smoothstep(far * 0.8, far, vz);
                                }
                            } else {
                                smw = 1.0;
                            }
                        }
                        bool moved = light_moved(lj);
                        if (moved) {
                            smw = 1.0;
                        }
                        if (smw > 0.0) {
                            float4 lf = light_falloff(l, p);
                            float sm = (moved ? rt_soft(l, p, ng) : shadow_soft(l, p, ng, noise)) * smoothstep(0.0, 0.08, dot(ng, lf.xyz));
                            if (sm > 0.0) {
                                sm *= contact(l, p, ng, lf.xyz);
                            }
                            ms = lerp(mm, sm, smw);
                        }
                        if (ww[j] <= 0.0 && smw <= 0.0) {
                            continue;
                        }
                        slots += u * ms;
                        if (f0 > 0.0) {
                            float3 ldir = light_falloff(l, p).xyz;
                            float3 sg = u * spec_light(l, p, n, vdir, ldir, rough, f0);
                            float sv = ms;
                            if (smw <= 0.0 && lum(sg) > 0.002) {
                                sv = ray_vis(l, p, ng, ldir, 1e5);
                            }
                            spec += sg * sv;
                        }
                        if (j < 3u) {
                            dbg[j] = ms;
                        }
                    }
                    rest = max((rs - sub) / max(rw, 1e-4), float3(0.0));
                    if (frame.shadow_params.z >= 0.0) {
                        uint tb = uint(frame.shadow_params.z);
                        for (uint k = 0u; k < 24u; k++) {
                            Light ol = lights[tb + k];
                            if (ol.extra.y < 0.5) {
                                break;
                            }
                            uint li3 = uint(ol.extra.x + 0.5);
                            bool in_slot = false;
                            for (uint j = 0u; j < 4u; j++) {
                                if (slot_of(st0, j) == li3) {
                                    in_slot = true;
                                }
                            }
                            if (in_slot || li3 >= nl) {
                                continue;
                            }
                            Light l = lights[li3];
                            float4 lf = light_falloff(l, p);
                            float ndl = dot(n, lf.xyz);
                            if (lf.w <= 0.0 || ndl <= 0.0) {
                                continue;
                            }
                            float sh = smoothstep(0.0, 0.08, dot(ng, lf.xyz));
                            if (sh > 0.0) {
                                sh *= rt_soft(l, p, ng);
                            }
                            slots += l.color * (lf.w * ndl * sh);
                        }
                    }
                    if (f0 > 0.0) {
                        uint sn = min(spec_n, 48u);
                        for (uint tj = 0u; tj < sn; tj++) {
                            uint li2 = spec_list[tj];
                            bool in_slot = false;
                            for (uint j = 0u; j < 4u; j++) {
                                if (slot_of(st0, j) == li2) {
                                    in_slot = true;
                                }
                            }
                            if (in_slot) {
                                continue;
                            }
                            Light l = lights[li2];
                            float4 lf = light_falloff(l, p);
                            float ndl = dot(n, lf.xyz);
                            if (lf.w <= 0.0 || ndl <= 0.0) {
                                continue;
                            }
                            float3 u = l.color * (lf.w * ndl);
                            float3 sg = u * spec_light(l, p, n, vdir, lf.xyz, rough, f0);
                            if (lum(sg) < 0.002) {
                                continue;
                            }
                            float vis = smoothstep(0.0, 0.08, dot(ng, lf.xyz));
                            if (vis > 0.0) {
                                if (l.shadow >= 0 && (frame.counts.w & 2u) != 0u) {
                                    vis *= shadow_hard(l, p + ng * 2.0);
                                } else {
                                    vis *= ray_vis(l, p, ng, lf.xyz, 1e5);
                                }
                            }
                            spec += sg * vis;
                        }
                    }
                    float2 ts = 1.0 / lsz;
                    float3 bs = float3(0.0);
                    float bw = 0.0;
                    for (int by = -1; by <= 1; by++) {
                        for (int bx = -1; bx <= 1; bx++) {
                            float2 q = lmv.zw + float2(float(bx), float(by)) * ts * 0.75;
                            float4 lv = lrest_in.SampleLevel(samp_clamp, q, 0.0);
                            if (abs(lv.a) <= 0.5) {
                                continue;
                            }
                            float w = (bx == 0 && by == 0) ? 1.0 : 0.6;
                            bs += bounce_in.SampleLevel(samp_clamp, q, 0.0).rgb * w;
                            bw += w;
                        }
                    }
                    bounce = bs / max(bw, 1e-4) * frame.params.y;
                }
                if (mode == 8u) {
                    color = albedo * (rest + slots + bounce) + spec;
                } else if (mode == 10u) {
                    color = dbg;
                } else if (mode == 11u) {
                    color = bounce;
                } else {
                    color = rest + slots;
                }
            } else if (mode == 0u) {
                color = albedo * baked;
            } else if (mode == 1u) {
                color = albedo * (direct + frame.fog_color.w) + spec;
            } else if (mode == 2u) {
                color = albedo * (direct + indirect) + spec;
            } else if (mode == 3u) {
                color = baked;
            } else if (mode == 4u || mode == 12u) {
                color = direct;
            } else if (mode == 7u) {
                color = float3(0.0);
                if (frame.extra.x != 0xffffffffu) {
                    Light l = lights[frame.extra.x];
                    float3 ng2 = geo_normal(px, p, size, n);
                    color = float3(shadow_soft(l, p, ng2, 0.5), shadow_hard(l, p), float(sun_cascade(p) + 1) * 0.25);
                }
            } else if (mode == 6u) {
                int ci = sun_cascade(p);
                float3 cc = float3(0.3);
                if (ci == 0) { cc = float3(1.0, 0.2, 0.2); }
                if (ci == 1) { cc = float3(0.2, 1.0, 0.2); }
                if (ci == 2) { cc = float3(0.2, 0.2, 1.0); }
                if (ci == 3) { cc = float3(1.0, 1.0, 0.2); }
                color = cc * (0.3 + 0.7 * direct.y / max(direct.y + 0.5, 0.01));
            } else {
                color = indirect;
            }
        }
    }
    if ((frame.counts.w & 1u) != 0u) {
        float w = depth_slice(lin) - 0.5 / float(dims3(vol_integrated).z);
        float4 fv = vol_integrated.SampleLevel(samp_clamp, float3(uv, clamp(w, 0.0, 1.0)), 0.0);
        color = color * fv.a + fv.rgb;
        ctr = fv.a;
        if (frame.params.z > 0.0) {
            float2 sts = 1.0 / float2(dims2(scatter_in));
            float3 sc = float3(0.0);
            float gk[5] = { 1.0, 4.0, 6.0, 4.0, 1.0 };
            for (int sy = -2; sy <= 2; sy++) {
                for (int sx = -2; sx <= 2; sx++) {
                    float sw = gk[sx + 2] * gk[sy + 2];
                    sc += scatter_in.SampleLevel(samp_clamp, uv + float2(float(sx), float(sy)) * sts, 0.0).rgb * sw;
                }
            }
            color += sc / 256.0;
        }
    }
    hdr_out[px] = float4(color, 1.0);
    Comp co;
    co.r = cr;
    co.flag = cflag;
    co.tr = ctr;
    co.pad0 = 0.0;
    co.pad1 = 0.0;
    co.pad2 = 0.0;
    if (tile_has_ris) {
        comp_out[uint(px.y) * size.x + uint(px.x)] = co;
        uint ni = uint(px.y) * size.x + uint(px.x);
        noisy_out[ni] = uint4(f32tof16(nd.x) | (f32tof16(nd.y) << 16u), f32tof16(nd.z) | (f32tof16(nsp.x) << 16u), f32tof16(nsp.y) | (f32tof16(nsp.z) << 16u), cflag & 1u);
        if (gi_on) {
            noisy_out[size.x * size.y + ni] = uint4(f32tof16(ngi.x) | (f32tof16(ngi.y) << 16u), f32tof16(ngi.z), 0u, 0u);
        }
    }
}

[shader("compute")]
[numthreads(16, 16, 1)]
void scatter(uint3 id : SV_DispatchThreadID, uint li : SV_GroupIndex, uint3 wg : SV_GroupID) {
    uint hw, hh;
    scatter_out.GetDimensions(hw, hh);
    uint2 hs = uint2(hw, hh);
    uint2 size = uint2(frame.screen.xy);
    if (li == 0u) {
        tile_max = 0u;
        tile_count = 0u;
    }
    GroupMemoryBarrierWithGroupSync();
    bool inside = id.x < hs.x && id.y < hs.y;
    int2 fp = int2(min(id.xy * 2u + 1u, size - 1u));
    float d = gb_depth.Load(int3(fp, 0));
    float lin = 1e9;
    if (d > 0.0) {
        lin = frame.shadow_params.w / d;
    }
    InterlockedMax(tile_max, asuint(min(lin, 1e8)));
    GroupMemoryBarrierWithGroupSync();
    float zmax = asfloat(tile_max);
    float2 t0 = float2(wg.xy * 32u) * frame.screen.zw * 2.0 - 1.0;
    float2 t1 = float2(wg.xy * 32u + 32u) * frame.screen.zw * 2.0 - 1.0;
    uint nl = frame.counts.x;
    for (uint i = li; i < nl; i += 256u) {
        Light l = lights[i];
        if (l.kind != KIND_SUN && l.shadow >= 0 && light_in_tile(l, t0, t1, zmax)) {
            uint k;
            InterlockedAdd(tile_count, 1u, k);
            if (k < 1024u) {
                tile_lights[k] = i;
            }
        }
    }
    GroupMemoryBarrierWithGroupSync();
    uint tn = min(tile_count, 1024u);
    if (!inside) {
        return;
    }
    float2 uv = (float2(fp) + 0.5) * frame.screen.zw;
    float2 ndc = uv * 2.0 - 1.0;
    float4 pn0 = mul(frame.inv_view_proj, float4(ndc, 1.0, 1.0));
    float3 ray = normalize(pn0.xyz / pn0.w - frame.cam_pos.xyz);
    float tmax = 4000.0;
    if (d > 0.0) {
        uint flags = uint(gb_normal.Load(int3(fp, 0)).w + 0.5);
        if ((flags & 8u) == 0u) {
            float4 wp = mul(frame.inv_view_proj, float4(ndc, d, 1.0));
            tmax = length(wp.xyz / wp.w - frame.cam_pos.xyz);
        }
    }
    float sn = ign(float2(id.xy) + float2(17.0, 59.0));
    float3 sum = float3(0.0);
    for (uint j = 0u; j < tn; j++) {
        sum += scatter_light(lights[tile_lights[j]], frame.cam_pos.xyz, ray, tmax, sn);
    }
    scatter_out[id.xy] = float4(sum, 1.0);
}
