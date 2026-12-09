#include "common.slang"

uint3 wdims3(RWTexture3D<float4> t) {
    uint w, h, d;
    t.GetDimensions(w, h, d);
    return uint3(w, h, d);
}

[shader("compute")]
[numthreads(4, 4, 4)]
void inject(uint3 id : SV_DispatchThreadID) {
    uint3 dims = wdims3(vol_inject_out);
    if (id.x >= dims.x || id.y >= dims.y || id.z >= dims.z) {
        return;
    }
    float j = frac(ign(float2(id.xy) + float2(float(id.z) * 5.588, float(id.z) * 2.31)) + frame.vol.z * 0.61803398875);
    float s = (float(id.z) + j) / float(dims.z);
    float depth = slice_depth(s);
    float jx = frac(frame.vol.z * 0.7548776662 + ign(float2(id.yz) * 1.37)) - 0.5;
    float jy = frac(frame.vol.z * 0.5698402910 + ign(float2(id.zx) * 2.11)) - 0.5;
    float2 uv = (float2(id.xy) + 0.5 + float2(jx, jy) * 0.9) / float2(dims.xy);
    float4 pn = mul(frame.inv_view_proj, float4(uv * 2.0 - 1.0, 1.0, 1.0));
    float3 ray = normalize(pn.xyz / pn.w - frame.cam_pos.xyz);
    float3 p = frame.cam_pos.xyz + ray * (depth / max(dot(ray, frame.cam_fwd.xyz), 0.05));
    float3 v = -ray;
    float density = frame.params.z * exp(-max(p.z - frame.fog_height.x, 0.0) * frame.fog_height.y);
    float3 scat = frame.fog_height.z * frame.sky_ambient.rgb / (4.0 * PI);
    if (frame.extra.x != 0xffffffffu) {
        Light l = lights[frame.extra.x];
        float4 lf = light_falloff(l, p);
        float vis = shadow_hard(l, p);
        scat += l.color * lf.w * vis * hg(dot(-lf.xyz, v), frame.params.w);
    }
    float4 cur = float4(scat * density, density);
    float4 pc = mul(frame.prev_view_proj, float4(p, 1.0));
    if (pc.w > 0.0 && frame.vol.w < 1.0) {
        float2 puv = (pc.xy / pc.w) * 0.5 + 0.5;
        float ps = depth_slice(pc.w);
        if (all(puv >= float2(0.0)) && all(puv <= float2(1.0)) && ps <= 1.0) {
            float4 hist = vol_history.SampleLevel(samp_clamp, float3(puv, ps), 0.0);
            cur = lerp(hist, cur, frame.vol.w);
        }
    }
    vol_inject_out[id] = cur;
}

[shader("compute")]
[numthreads(8, 8, 1)]
void integrate(uint3 id : SV_DispatchThreadID) {
    uint3 dims = wdims3(vol_integrated_out);
    if (id.x >= dims.x || id.y >= dims.y) {
        return;
    }
    float3 accum = float3(0.0);
    float t = 1.0;
    float d0 = 0.0;
    for (uint z = 0u; z < dims.z; z++) {
        float d1 = slice_depth(float(z + 1u) / float(dims.z));
        float thick = d1 - d0;
        d0 = d1;
        float4 s = vol_inject_in.Load(int4(int2(id.xy), int(z), 0));
        float sigma = max(s.a, 1e-7);
        float tr = exp(-sigma * thick);
        accum += t * (s.rgb - s.rgb * tr) / sigma;
        t *= tr;
        vol_integrated_out[uint3(id.xy, z)] = float4(accum, t);
    }
}
