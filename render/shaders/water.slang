#include "common.slang"

struct WPC {
    float4x4 vp;
    float4 fog;
    float4 prm;
    uint4 tex;
    float4 wat;
};

[[vk::push_constant]] ConstantBuffer<WPC> wpc;

struct WIn {
    [[vk::location(0)]] float3 pos;
    [[vk::location(1)]] float3 normal;
    [[vk::location(2)]] float2 uv;
    [[vk::location(3)]] float2 lmuv;
    [[vk::location(4)]] float alpha;
};

struct WOut {
    float4 clip : SV_Position;
    [[vk::location(0)]] float3 wp;
    [[vk::location(1)]] float2 uv;
};

[shader("vertex")]
WOut vs(WIn v) {
    WOut o;
    o.clip = mul(wpc.vp, float4(v.pos, 1.0));
    o.wp = v.pos;
    o.uv = v.uv;
    return o;
}

float depth_px(float2 uv) {
    float2 size = frame.screen.xy;
    int2 p = int2(clamp(uv * size, float2(0.0), size - 1.0));
    return gb_depth.Load(int3(p, 0));
}

float4 bump(float2 uv) {
    float4 s = mat_tex[wpc.tex.x].Sample(samp_wrap, uv);
    float3 g = pow(max(s.rgb, float3(0.0)), float3(1.0 / 2.2));
    return float4(g * 2.0 - 1.0, s.a);
}

float fog_alpha(float2 suv, float lin_s) {
    float d = depth_px(suv);
    float lin_b = d > 0.0 ? frame.shadow_params.w / d : 1e9;
    float range = max(wpc.fog.w - wpc.wat.x, 1.0);
    return saturate(max(lin_b - lin_s, 0.0) / range);
}

[shader("fragment")]
float4 fs(WOut i) : SV_Target0 {
    float t = wpc.prm.x;
    float near = frame.shadow_params.w;
    float2 scroll1 = float2(wpc.prm.y, wpc.prm.z);
    float2 scroll2 = float2(asfloat(wpc.tex.y), asfloat(wpc.tex.z));

    float4 nrm = bump(i.uv);
    if (abs(scroll1.x) > 0.0) {
        float2 f45 = float2(i.uv.x + i.uv.y, i.uv.y - i.uv.x);
        float4 n1 = bump(f45 * 0.1 + t * scroll1);
        float4 n2 = bump(float2(i.uv.y, i.uv.x) * 0.45 + t * scroll2);
        nrm = 0.33 * (nrm + n1 + n2);
    }

    float2 suv = i.clip.xy * frame.screen.zw;
    float lin_s = near / max(i.clip.z, 1e-7);
    float fog_d = fog_alpha(suv, lin_s);

    float2 ofs = nrm.xy * nrm.w * fog_d;
    float2 refl_uv = suv + ofs * wpc.wat.z;
    float2 refr_uv = suv + ofs * wpc.wat.y;
    float db = depth_px(refr_uv);
    float lin_b = db > 0.0 ? near / db : 1e9;
    if (lin_b < lin_s) {
        refr_uv = suv;
    } else {
        fog_d = fog_alpha(refr_uv, lin_s);
    }

    float4 rs = refl_tex.SampleLevel(samp_clamp, refl_uv, 0.0);
    float3 eye = normalize(frame.cam_pos.xyz - i.wp);
    float3 rdir = reflect(-eye, normalize(float3(nrm.xy, max(nrm.z, 0.2))));
    float3 sky = sky_color(normalize(float3(rdir.xy, max(rdir.z, 0.05)))) * frame.sky_ambient.w;
    float3 refl = lerp(sky, rs.rgb, rs.a);

    float3 refr = hdr_copy.SampleLevel(samp_clamp, refr_uv, 0.0).rgb;
    refr = lerp(refr, wpc.fog.rgb * frame.sky_ambient.w, saturate(fog_d - 0.05));

    float ndv = saturate(dot(eye, nrm.xyz));
    float f = pow(1.0 - ndv, 5.0);
    f *= saturate((fog_d - 0.05) * 20.0);
    float3 col = lerp(refr, refl, f);

    if (wpc.prm.w > 0.5 && wpc.prm.w < 1.5) {
        col = refr;
    } else if (wpc.prm.w > 1.5 && wpc.prm.w < 2.5) {
        col = refl;
    } else if (wpc.prm.w > 2.5) {
        col = float3(f, rs.a, fog_d);
    }

    if ((frame.counts.w & 1u) != 0u) {
        float w = depth_slice(lin_s) - 0.5 / float(dims3(vol_integrated).z);
        float4 fv = vol_integrated.SampleLevel(samp_clamp, float3(suv, clamp(w, 0.0, 1.0)), 0.0);
        col = col * fv.a + fv.rgb;
    }
    return float4(col, 1.0);
}
