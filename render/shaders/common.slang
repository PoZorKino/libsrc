struct Frame {
    float4x4 view_proj;
    float4x4 inv_view_proj;
    float4x4 prev_view_proj;
    float4x4 view;
    float4 cam_pos;
    float4 cam_fwd;
    float4 screen;
    float4 params;
    float4 vol;
    uint4 counts;
    float4 cascade_splits;
    float4 fog_color;
    float4 shadow_params;
    float4 sky_ambient;
    float4 fog_height;
    uint4 sky_tex0;
    uint4 sky_tex1;
    float4 sp0;
    float4 sp1;
    float4 sp2;
    float4 sp3;
    float4 sp4;
    uint4 extra;
    float4 sky_fog;
    float4 sky_fog_color;
};

struct Light {
    float3 pos;
    uint kind;
    float3 color;
    float range;
    float3 dir;
    float exponent;
    float3 atten;
    int shadow;
    float4 cone;
    float4 extra;
};

[[vk::binding(0, 0)]] ConstantBuffer<Frame> frame;
[[vk::binding(1, 0)]] StructuredBuffer<Light> lights;
[[vk::binding(2, 0)]] StructuredBuffer<float4x4> shadow_mats;
[[vk::binding(3, 0)]] Texture2DArray<float> shadow_2d;
[[vk::binding(4, 0)]] TextureCubeArray<float> shadow_cube;
[[vk::binding(5, 0)]] SamplerComparisonState samp_cmp;
[[vk::binding(6, 0)]] SamplerState samp_wrap;
[[vk::binding(7, 0)]] SamplerState samp_point;
[[vk::binding(8, 0)]] Texture2D<float4> gb_albedo;
[[vk::binding(9, 0)]] Texture2D<float4> gb_normal;
[[vk::binding(10, 0)]] Texture2D<float4> gb_lmuv;
[[vk::binding(11, 0)]] Texture2D<float> gb_depth;
[[vk::binding(12, 0)]] Texture2D<float4> lm_full;
[[vk::binding(13, 0)]] Texture2D<float4> lm_indirect;
[[vk::binding(14, 0)]] [[vk::image_format("rgba16f")]] RWTexture3D<float4> vol_inject_out;
[[vk::binding(15, 0)]] Texture3D<float4> vol_history;
[[vk::binding(16, 0)]] Texture3D<float4> vol_inject_in;
[[vk::binding(17, 0)]] [[vk::image_format("rgba16f")]] RWTexture3D<float4> vol_integrated_out;
[[vk::binding(18, 0)]] Texture3D<float4> vol_integrated;
[[vk::binding(19, 0)]] [[vk::image_format("rgba16f")]] RWTexture2D<float4> hdr_out;
[[vk::binding(20, 0)]] Texture2D<float4> hdr_in;
[[vk::binding(21, 0)]] SamplerState samp_clamp;
[[vk::binding(22, 0)]] [[vk::image_format("rgba16f")]] RWTexture2D<float4> scatter_out;
[[vk::binding(23, 0)]] Texture2D<float4> scatter_in;
[[vk::binding(24, 0)]] Texture2D<float4> hdr_copy;
[[vk::binding(25, 0)]] Texture2D<float4> refl_tex;
[[vk::binding(29, 0)]] Texture2D<float4> live_in;
[[vk::binding(32, 0)]] Texture2D<float4> bounce_in;
[[vk::binding(40, 0)]] StructuredBuffer<float4x4> objs;
[[vk::binding(42, 0)]] Texture2D<float4> skyvis_in;
[[vk::binding(35, 0)]] Texture2D<uint4> lstate_in;
[[vk::binding(37, 0)]] Texture2D<float4> lmask_in;
[[vk::binding(39, 0)]] Texture2D<float4> lrest_in;

[[vk::binding(0, 1)]] Texture2D<float4> mat_tex[];

static const float PI = 3.14159265;
static const uint KIND_POINT = 0u;
static const uint KIND_SPOT = 1u;
static const uint KIND_SUN = 2u;
static const uint KIND_SURFACE = 3u;

static const float2 POISSON[16] = {
    float2(-0.94201624, -0.39906216), float2(0.94558609, -0.76890725),
    float2(-0.09418410, -0.92938870), float2(0.34495938, 0.29387760),
    float2(-0.91588581, 0.45771432), float2(-0.81544232, -0.87912464),
    float2(-0.38277543, 0.27676845), float2(0.97484398, 0.75648379),
    float2(0.44323325, -0.97511554), float2(0.53742981, -0.47373420),
    float2(-0.26496911, -0.41893023), float2(0.79197514, 0.19090188),
    float2(-0.24188840, 0.99706507), float2(-0.81409955, 0.91437590),
    float2(0.19984126, 0.78641367), float2(0.14383161, -0.14100790)
};

uint2 dims2(Texture2D<float4> t) {
    uint w, h;
    t.GetDimensions(w, h);
    return uint2(w, h);
}

uint3 dims3(Texture3D<float4> t) {
    uint w, h, d;
    t.GetDimensions(w, h, d);
    return uint3(w, h, d);
}

float shadow_2d_res() {
    uint w, h, e;
    shadow_2d.GetDimensions(w, h, e);
    return float(w);
}

float shadow_cube_res() {
    uint w, h, e;
    shadow_cube.GetDimensions(w, h, e);
    return float(w);
}

uint slot_of(uint2 st, uint j) {
    uint w = j < 2u ? st.x : st.y;
    return (w >> (16u * (j & 1u))) & 0xffffu;
}

float3 unshadowed(Light l, float3 p, float3 n) {
    if (l.kind == KIND_SUN) {
        return l.color * max(dot(n, -l.dir), 0.0);
    }
    float3 dv = l.pos - p;
    if (dot(dv, dv) > l.range * l.range) {
        return float3(0.0);
    }
    float4 lf = light_falloff(l, p);
    if (lf.w <= 0.0) {
        return float3(0.0);
    }
    return l.color * (lf.w * max(dot(n, lf.xyz), 0.0));
}

float ign(float2 p) {
    return frac(52.9829189 * frac(dot(p, float2(0.06711056, 0.00583715))));
}

float2 rot2(float2 v, float a) {
    float c = cos(a);
    float s = sin(a);
    return float2(c * v.x - s * v.y, s * v.x + c * v.y);
}

float4 light_falloff(Light l, float3 p) {
    if (l.kind == KIND_SUN) {
        return float4(-l.dir, 1.0);
    }
    float3 d = l.pos - p;
    float dist = max(length(d), 1.0);
    float3 ld = d / dist;
    if (dist > l.range) {
        return float4(ld, 0.0);
    }
    float d2 = dist * dist + 4.0;
    float f = 1.0 / max(l.atten.x + l.atten.y * sqrt(d2) + l.atten.z * d2, 1e-4);
    f *= saturate((1.0 - dist / l.range) / 0.15);
    if (l.kind == KIND_SPOT) {
        float sd = dot(-ld, l.dir);
        if (sd <= l.cone.y) {
            return float4(ld, 0.0);
        }
        f *= sd;
        if (sd < l.cone.x) {
            float mult = smoothstep(0.0, 1.0, (sd - l.cone.y) / max(l.cone.x - l.cone.y, 1e-4));
            if (l.exponent != 0.0 && l.exponent != 1.0) {
                mult = pow(mult, l.exponent);
            }
            f *= mult;
        }
    }
    if (l.kind == KIND_SURFACE) {
        f *= max(dot(-ld, l.dir), 0.0);
    }
    return float4(ld, f);
}

float cube_ref(Light l, float3 d) {
    float3 ad = abs(d);
    float ma = max(ad.x, max(ad.y, ad.z));
    float n = l.cone.z;
    float f = l.cone.w;
    return f * (ma - n) / ((f - n) * ma);
}

float cube_linear(Light l, float depth) {
    float n = l.cone.z;
    float f = l.cone.w;
    return n * f / (f - depth * (f - n));
}

float persp_linear(float depth, float n, float f) {
    return n * f / (f - depth * (f - n));
}

float2x3 basis(float3 n) {
    float3 up = float3(0.0, 0.0, 1.0);
    if (abs(n.z) > 0.9) {
        up = float3(1.0, 0.0, 0.0);
    }
    float3 t = normalize(cross(up, n));
    float3 b = cross(n, t);
    return float2x3(t, b);
}

int sun_cascade(float3 p) {
    float vz = dot(p - frame.cam_pos.xyz, frame.cam_fwd.xyz);
    for (int i = 0; i < 4; i++) {
        if (vz < frame.cascade_splits[i]) {
            return i;
        }
    }
    return -1;
}

float row_len(float4x4 m, int r) {
    return length(m[r].xyz);
}

float4 xform(float4x4 m, float4 v) {
    return mul(m, v);
}

float2 vogel(int i, int n, float rot) {
    float r = sqrt((float(i) + 0.5) / float(n));
    float a = float(i) * 2.39996323 + rot;
    return float2(cos(a), sin(a)) * r;
}

float shadow_spot_soft(Light l, float3 p, float3 n, float noise) {
    int layer = l.shadow;
    float4x4 m = shadow_mats[layer];
    float m11 = row_len(m, 1);
    float res = shadow_2d_res();
    float4 c0 = xform(m, float4(p, 1.0));
    float texel_world = 2.0 * max(c0.w, 1.0) / (m11 * res);
    float cosl = max(dot(n, normalize(l.pos - p)), 0.1);
    float slope = min(sqrt(max(1.0 - cosl * cosl, 0.0)) / cosl, 8.0);
    float3 pb = p + n * texel_world * (1.5 + slope);
    float4 c = xform(m, float4(pb, 1.0));
    if (c.w <= 0.0) {
        return 1.0;
    }
    float3 ndc = c.xyz / c.w;
    if (abs(ndc.x) > 1.0 || abs(ndc.y) > 1.0 || ndc.z > 1.0 || ndc.z < 0.0) {
        return 1.0;
    }
    float2 uv = ndc.xy * 0.5 + 0.5;
    float zr = c.w;
    float near = l.cone.z;
    float far = l.cone.w;
    float ls = frame.shadow_params.x;
    float uv_per_world = m11 / (2.0 * zr);
    float search = clamp(ls * uv_per_world * 2.0, 2.0 / res, 0.03);
    float blockers = 0.0;
    float zb_sum = 0.0;
    for (int i = 0; i < 16; i += 2) {
        float2 o = rot2(POISSON[i], noise * 6.2831853) * search;
        int2 tc = int2(clamp((uv + o) * res, float2(0.0), float2(res - 1.0)));
        float d = shadow_2d.Load(int4(tc, layer, 0));
        if (d < ndc.z) {
            zb_sum += persp_linear(d, near, far);
            blockers += 1.0;
        }
    }
    if (blockers < 0.5) {
        return 1.0;
    }
    float zb = zb_sum / blockers;
    float pen_world = ls * max(zr - zb, 0.0) / max(zb, 1.0);
    float radius = clamp(pen_world * uv_per_world, 1.0 / res, 0.03);
    int taps = clamp(int(radius * res), 12, 32);
    float sum = 0.0;
    for (int i = 0; i < taps; i++) {
        float2 o = vogel(i, taps, noise * 6.2831853) * radius;
        sum += shadow_2d.SampleCmpLevelZero(samp_cmp, float3(uv + o, float(layer)), ndc.z);
    }
    return sum / float(taps);
}

float shadow_cube_soft(Light l, float3 p, float3 n, float noise) {
    float res = shadow_cube_res();
    float3 d0 = p - l.pos;
    float3 ad0 = abs(d0);
    float ma0 = max(ad0.x, max(ad0.y, ad0.z));
    float cosl = max(dot(n, normalize(l.pos - p)), 0.1);
    float slope = min(sqrt(max(1.0 - cosl * cosl, 0.0)) / cosl, 8.0);
    float3 pb = p + n * (2.0 * ma0 / res) * (1.5 + slope);
    float3 d = pb - l.pos;
    float3 ad = abs(d);
    float ma = max(ad.x, max(ad.y, ad.z));
    float rf = cube_ref(l, d);
    float dlen = length(d);
    float3 dir = d / ma;
    float2x3 bs = basis(normalize(d));
    float ls = frame.shadow_params.x;
    float search = clamp(ls / ma * 1.5, 2.0 / res, 0.08);
    float layer = float(l.shadow);
    float blockers = 0.0;
    float zb_sum = 0.0;
    for (int i = 0; i < 16; i += 2) {
        float2 o = rot2(POISSON[i], noise * 6.2831853) * search;
        float3 sd = dir + bs[0] * o.x + bs[1] * o.y;
        float bd = shadow_cube.SampleLevel(samp_point, float4(sd, layer), 0.0);
        if (bd < cube_ref(l, normalize(sd) * dlen)) {
            zb_sum += cube_linear(l, bd);
            blockers += 1.0;
        }
    }
    if (blockers < 0.5) {
        return 1.0;
    }
    float zb = zb_sum / blockers;
    float pen = ls * max(ma - zb, 0.0) / (max(zb, 1.0) * ma);
    float radius = clamp(pen, 1.5 / res, 0.08);
    int taps = clamp(int(radius * res * 0.5), 12, 32);
    float sum = 0.0;
    for (int i = 0; i < taps; i++) {
        float2 o = vogel(i, taps, noise * 6.2831853) * radius;
        float3 sd = dir + bs[0] * o.x + bs[1] * o.y;
        sum += shadow_cube.SampleCmpLevelZero(samp_cmp, float4(sd, layer), cube_ref(l, normalize(sd) * dlen));
    }
    return sum / float(taps);
}

float shadow_sun_cascade(Light l, float3 p, float3 n, float noise, int ci) {
    int layer = l.shadow + ci;
    float4x4 m = shadow_mats[layer];
    float res = shadow_2d_res();
    float m00 = row_len(m, 0);
    float texel_world = 2.0 / (m00 * res);
    float3 pb = p + n * texel_world * 1.5;
    float4 c = xform(m, float4(pb, 1.0));
    float2 uv = c.xy * 0.5 + 0.5;
    if (any(uv < float2(0.0)) || any(uv > float2(1.0)) || c.z > 1.0) {
        return 1.0;
    }
    float range = 1.0 / row_len(m, 2);
    float uv_per_world = m00 * 0.5;
    float ang = frame.shadow_params.y;
    float search = clamp(ang * 800.0 * uv_per_world, 2.0 / res, 48.0 / res);
    float blockers = 0.0;
    float db_sum = 0.0;
    for (int i = 0; i < 16; i += 2) {
        float2 o = rot2(POISSON[i], noise * 6.2831853) * search;
        int2 tc = int2(clamp((uv + o) * res, float2(0.0), float2(res - 1.0)));
        float d = shadow_2d.Load(int4(tc, layer, 0));
        if (d < c.z) {
            db_sum += d;
            blockers += 1.0;
        }
    }
    if (blockers < 0.5) {
        return 1.0;
    }
    float dist = (c.z - db_sum / blockers) * range;
    float radius = clamp(dist * ang * uv_per_world, 1.0 / res, 48.0 / res);
    int taps = clamp(int(radius * res), 12, 32);
    float sum = 0.0;
    float rot = noise * 6.2831853;
    for (int i = 0; i < taps; i++) {
        float r = sqrt((float(i) + 0.5) / float(taps));
        float a = float(i) * 2.39996323 + rot;
        float2 o = float2(cos(a), sin(a)) * (r * radius);
        sum += shadow_2d.SampleCmpLevelZero(samp_cmp, float3(uv + o, float(layer)), c.z);
    }
    return sum / float(taps);
}

float shadow_sun_soft(Light l, float3 p, float3 n, float noise) {
    int ci = sun_cascade(p);
    if (ci < 0) {
        return 1.0;
    }
    float s0 = shadow_sun_cascade(l, p, n, noise, ci);
    if (ci >= 3) {
        return s0;
    }
    float vz = dot(p - frame.cam_pos.xyz, frame.cam_fwd.xyz);
    float z0 = 0.0;
    if (ci > 0) {
        z0 = frame.cascade_splits[ci - 1];
    }
    float z1 = frame.cascade_splits[ci];
    float f = (vz - z0) / max(z1 - z0, 1e-3);
    if (f < 0.8) {
        return s0;
    }
    float s1 = shadow_sun_cascade(l, p, n, noise, ci + 1);
    return lerp(s0, s1, smoothstep(0.8, 1.0, f));
}

float shadow_soft(Light l, float3 p, float3 n, float noise) {
    if (l.shadow < 0 || (frame.counts.w & 2u) == 0u) {
        return 1.0;
    }
    if (l.kind == KIND_SUN) {
        return shadow_sun_soft(l, p, n, 0.0);
    }
    if (l.kind == KIND_SPOT && l.cone.y > 0.05) {
        return shadow_spot_soft(l, p, n, 0.0);
    }
    return shadow_cube_soft(l, p, n, 0.0);
}

float shadow_hard(Light l, float3 p) {
    if (l.shadow < 0 || (frame.counts.w & 2u) == 0u) {
        return 1.0;
    }
    if (l.kind == KIND_SUN) {
        int ci = sun_cascade(p);
        if (ci < 0) {
            return 1.0;
        }
        float4 c = xform(shadow_mats[l.shadow + ci], float4(p, 1.0));
        float2 uv = c.xy * 0.5 + 0.5;
        if (any(uv < float2(0.0)) || any(uv > float2(1.0)) || c.z > 1.0) {
            return 1.0;
        }
        return shadow_2d.SampleCmpLevelZero(samp_cmp, float3(uv, float(l.shadow + ci)), c.z - 0.0005);
    }
    if (l.kind == KIND_SPOT && l.cone.y > 0.05) {
        float4 c = xform(shadow_mats[l.shadow], float4(p, 1.0));
        if (c.w <= 0.0) {
            return 1.0;
        }
        float3 ndc = c.xyz / c.w;
        if (abs(ndc.x) > 1.0 || abs(ndc.y) > 1.0 || ndc.z > 1.0) {
            return 1.0;
        }
        return shadow_2d.SampleCmpLevelZero(samp_cmp, float3(ndc.xy * 0.5 + 0.5, float(l.shadow)), ndc.z - 0.00002);
    }
    float3 d = p - l.pos;
    return shadow_cube.SampleCmpLevelZero(samp_cmp, float4(d, float(l.shadow)), cube_ref(l, d) - 0.00002);
}

float slice_depth(float s) {
    return frame.vol.x * pow(frame.vol.y / frame.vol.x, s);
}

float depth_slice(float d) {
    return log(max(d, frame.vol.x) / frame.vol.x) / log(frame.vol.y / frame.vol.x);
}

float hg(float cos_t, float g) {
    float g2 = g * g;
    return (1.0 - g2) / (4.0 * PI * pow(max(1.0 + g2 - 2.0 * g * cos_t, 1e-4), 1.5));
}

float3 scatter_light(Light l, float3 o, float3 rd, float tmax, float noise) {
    float sigma = frame.params.z;
    if (l.shadow < 0 || l.extra.x < 0.5) {
        return float3(0.0);
    }
    float3 oc = o - l.pos;
    float b = dot(oc, rd);
    float c = dot(oc, oc) - l.range * l.range;
    float h2 = b * b - c;
    if (h2 <= 0.0) {
        return float3(0.0);
    }
    float h = sqrt(h2);
    float t0 = max(-b - h, 0.0);
    float t1 = min(-b + h, tmax);
    if (t1 <= t0) {
        return float3(0.0);
    }
    float delta = dot(l.pos - o, rd);
    float dd = max(length(o + rd * delta - l.pos), max(frame.shadow_params.x * 2.0, 12.0));
    float ta = atan2(t0 - delta, dd);
    float tb = atan2(t1 - delta, dd);
    float g = frame.params.w;
    float hg_max = (1.0 + g) / (4.0 * PI * (1.0 - g) * (1.0 - g));
    float fpk = 1.0 / max(l.atten.x + l.atten.y * dd + l.atten.z * dd * dd, 1e-4);
    float est = max(l.color.x, max(l.color.y, l.color.z)) * sigma * hg_max * fpk * dd * (tb - ta);
    if (est < 0.0004) {
        return float3(0.0);
    }
    uint steps = 16u;
    if (est > 0.05) {
        steps = 32u;
    }
    float acc = 0.0;
    for (uint k = 0u; k < steps; k++) {
        float u = (float(k) + noise) / float(steps);
        float th = lerp(ta, tb, u);
        float tt = dd * tan(th);
        float t = delta + tt;
        float3 x = o + rd * t;
        float4 lf = light_falloff(l, x);
        if (lf.w <= 0.0) {
            continue;
        }
        float vis = shadow_hard(l, x);
        if (vis <= 0.0) {
            continue;
        }
        float inv_pdf = (tb - ta) * (dd * dd + tt * tt) / dd;
        acc += lf.w * vis * hg(dot(lf.xyz, rd), g) * exp(-sigma * t) * inv_pdf;
    }
    return l.color * acc * sigma / float(steps);
}

bool light_in_tile_z(Light l, float2 rmin, float2 rmax, float zmin, float zmax) {
    if (l.kind == KIND_SUN) {
        return true;
    }
    float3 vc = xform(frame.view, float4(l.pos, 1.0)).xyz;
    float depth = -vc.z;
    float r = l.range;
    if (depth + r < max(frame.vol.x, zmin) || depth - r > zmax) {
        return false;
    }
    if (depth - r <= frame.vol.x * 2.0) {
        return true;
    }
    float4 c = xform(frame.view_proj, float4(l.pos, 1.0));
    float2 cn = c.xy / c.w;
    float f = frame.cam_fwd.w;
    float aspect = frame.screen.x / frame.screen.y;
    float2 ext = float2(r * f / aspect, r * f) / (depth - r);
    return all(cn + ext >= rmin) && all(cn - ext <= rmax);
}

bool light_in_tile(Light l, float2 rmin, float2 rmax, float zmax) {
    return light_in_tile_z(l, rmin, rmax, 0.0, zmax);
}

float sky_visibility(float3 p, float3 n, float noise) {
    int cnt = int(frame.fog_height.w);
    if (cnt == 0 || (frame.counts.w & 2u) == 0u) {
        return max(n.z * 0.5 + 0.5, 0.0);
    }
    int base = int(frame.counts.z);
    float res = shadow_2d_res();
    float num = 0.0;
    float den = 0.0;
    for (int i = 0; i < cnt; i++) {
        float4x4 m = shadow_mats[base + i];
        float3 d = -normalize(m[2].xyz);
        den += max(d.z, 0.0);
        float w = max(dot(n, d), 0.0);
        if (w <= 0.0) {
            continue;
        }
        float tw = 2.0 / (row_len(m, 0) * res);
        float3 pb = p + n * tw * 2.0 + d * tw * 2.0;
        float4 c = xform(m, float4(pb, 1.0));
        float2 uv = c.xy * 0.5 + 0.5;
        float v = 1.0;
        if (all(uv >= float2(0.0)) && all(uv <= float2(1.0)) && c.z <= 1.0) {
            float a = (noise + float(i) * 0.37) * 6.2831853;
            float2 o = float2(cos(a), sin(a)) * (4.0 / res);
            v = shadow_2d.SampleCmpLevelZero(samp_cmp, float3(uv + o, float(base + i)), c.z);
        }
        num += w * v;
    }
    return num / max(den, 1e-4);
}

float3 sky_sample(float3 d) {
    float3 a = abs(d);
    uint idx = 0u;
    float2 uv = float2(0.5);
    if (a.x >= a.y && a.x >= a.z) {
        if (d.x > 0.0) {
            idx = frame.sky_tex0.x;
            uv = float2(-d.y, -d.z) / a.x;
        } else {
            idx = frame.sky_tex0.y;
            uv = float2(d.y, -d.z) / a.x;
        }
    } else if (a.y >= a.z) {
        if (d.y > 0.0) {
            idx = frame.sky_tex0.z;
            uv = float2(d.x, -d.z) / a.y;
        } else {
            idx = frame.sky_tex0.w;
            uv = float2(-d.x, -d.z) / a.y;
        }
    } else {
        if (d.z > 0.0) {
            idx = frame.sky_tex1.x;
            uv = float2(-d.y, d.x) / a.z;
        } else {
            idx = frame.sky_tex1.y;
            uv = float2(-d.y, -d.x) / a.z;
        }
    }
    float2 t = uv * 0.5 + 0.5;
    float2 dims = float2(dims2(mat_tex[NonUniformResourceIndex(idx)]));
    if (a.z < max(a.x, a.y) && dims.y < dims.x) {
        t.y = min(t.y * dims.x / dims.y, 1.0);
    }
    return mat_tex[NonUniformResourceIndex(idx)].SampleLevel(samp_clamp, t, 0.0).rgb;
}

float3 sky_paint(float3 d) {
    float up = saturate(d.z);
    float3 c = lerp(frame.sp1.xyz, frame.sp0.xyz, pow(up, frame.sp0.w));
    float horizon = pow(1.0 - abs(d.z), 8.0 / max(frame.sp1.w, 0.05));
    float2 sun_h = normalize(float2(frame.sp3.x, frame.sp3.y) + float2(1e-4, 0.0));
    float toward = dot(normalize(d.xy + float2(1e-5, 0.0)), sun_h) * 0.5 + 0.5;
    c += frame.sp2.xyz * horizon * lerp(0.35, 1.0, toward) * 0.25;
    if (frame.sp3.w > 0.0) {
        float s = dot(d, frame.sp3.xyz);
        c += frame.sp4.xyz * pow(saturate(s), 2000.0 / frame.sp3.w);
    }
    if (frame.sky_tex1.w != 0u && d.z > 0.0) {
        float2 p = d.xy / (d.z + 0.25) * frame.sp2.w * 0.5 + float2(frame.cam_pos.w, frame.cam_pos.w * 0.3);
        float4 cl = mat_tex[frame.sky_tex1.w].SampleLevel(samp_wrap, p, 0.0);
        c += cl.rgb * (frame.sp4.w * 6.0) * saturate(d.z * 4.0);
    }
    return c;
}

float3 sky_color(float3 d) {
    if (frame.sky_tex1.z == 1u) {
        return sky_sample(d);
    }
    if (frame.sky_tex1.z == 2u) {
        return sky_paint(d);
    }
    return lerp(float3(0.62, 0.70, 0.82), float3(0.22, 0.38, 0.72), sqrt(saturate(d.z * 1.5)));
}

float spec_ggx(float3 n, float3 v, float3 l, float rough, float f0) {
    float3 h = normalize(v + l);
    float ndl = saturate(dot(n, l));
    float ndv = max(dot(n, v), 1e-4);
    float ndh = saturate(dot(n, h));
    float vdh = saturate(dot(v, h));
    float a = rough * rough;
    float a2 = a * a;
    float dd = ndh * ndh * (a2 - 1.0) + 1.0;
    float dist = a2 / (PI * dd * dd);
    float k = a * 0.5;
    float vis = 0.25 / ((ndl * (1.0 - k) + k) * (ndv * (1.0 - k) + k));
    float fr = f0 + (1.0 - f0) * pow(1.0 - vdh, 5.0);
    return dist * vis * fr * PI;
}

float spec_light(Light l, float3 p, float3 n, float3 v, float3 ld, float rough, float f0) {
    if (l.kind == KIND_SUN) {
        return spec_ggx(n, v, ld, rough, f0);
    }
    float a = rough * rough;
    float ap = saturate(a + frame.shadow_params.x / (2.0 * max(length(l.pos - p), 1.0)));
    float norm = (a / ap) * (a / ap);
    return spec_ggx(n, v, ld, sqrt(ap), f0) * norm;
}
