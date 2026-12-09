#include "common.slang"

struct GPC {
    uint tex;
    uint tex2;
    uint flags;
    uint pad;
    float4x4 vp;
    uint bump;
    float rough;
    float spec;
    uint mask;
};

[[vk::push_constant]] ConstantBuffer<GPC> gpc;

struct VIn {
    [[vk::location(0)]] float3 pos;
    [[vk::location(1)]] float3 normal;
    [[vk::location(2)]] float2 uv;
    [[vk::location(3)]] float2 lmuv;
    [[vk::location(4)]] float alpha;
    [[vk::location(5)]] float2 luv;
};

struct VOut {
    float4 clip : SV_Position;
    [[vk::location(0)]] float3 normal;
    [[vk::location(1)]] float2 uv;
    [[vk::location(2)]] float2 lmuv;
    [[vk::location(3)]] float alpha;
    [[vk::location(4)]] float vdepth;
    [[vk::location(5)]] float2 luv;
    [[vk::location(6)]] float3 wpos;
};

struct GOut {
    float4 albedo : SV_Target0;
    float4 normal : SV_Target1;
    float4 lmuv : SV_Target2;
};

[shader("vertex")]
VOut vs(VIn v) {
    VOut o;
    float4x4 om = objs[gpc.pad];
    float4 wp = mul(om, float4(v.pos, 1.0));
    o.clip = mul(gpc.vp, wp);
    o.wpos = wp.xyz;
    o.normal = mul(om, float4(v.normal, 0.0)).xyz;
    o.uv = v.uv;
    o.lmuv = v.lmuv;
    o.alpha = v.alpha;
    o.vdepth = o.clip.w;
    o.luv = v.luv;
    return o;
}

[shader("fragment")]
GOut fs(VOut i) {
    float4 c1 = mat_tex[gpc.tex].Sample(samp_wrap, i.uv);
    float4 c2 = c1;
    if (gpc.tex2 != 0xffffffffu) {
        c2 = mat_tex[gpc.tex2].Sample(samp_wrap, i.uv);
    }
    float4 c = lerp(c1, c2, i.alpha);
    float ab = mat_tex[gpc.tex].SampleBias(samp_wrap, i.uv, -2.0).a;
    float a = (ab - 0.5) / max(fwidth(ab), 1e-4) + 0.5;
    if ((gpc.flags & 1u) != 0u && a < 0.5) {
        discard;
    }
    float3 nrm = normalize(i.normal);
    float bmask = 1.0;
    if (gpc.bump != 0xffffffffu) {
        float4 bt = mat_tex[gpc.bump].Sample(samp_wrap, i.uv);
        float3 dp1 = ddx(i.wpos);
        float3 dp2 = ddy(i.wpos);
        float2 du1 = ddx(i.uv);
        float2 du2 = ddy(i.uv);
        float3 p2 = cross(dp2, nrm);
        float3 p1 = cross(nrm, dp1);
        float3 t = p2 * du1.x + p1 * du2.x;
        float3 b = p2 * du1.y + p1 * du2.y;
        float im = rsqrt(max(max(dot(t, t), dot(b, b)), 1e-20));
        float3 ts = bt.xyz * 2.0 - 1.0;
        float3 pn = t * im * ts.x + b * im * ts.y + nrm * max(ts.z, 0.05);
        if (all(isfinite(pn)) && dot(pn, pn) > 1e-8) {
            nrm = normalize(pn);
        }
        bmask = bt.a;
    }
    float sm = gpc.mask == 1u ? c.a : (gpc.mask == 2u ? bmask : 1.0);
    float sv = saturate(gpc.spec * 0.5 * sm);
    float rv = saturate(gpc.rough);
    GOut o;
    o.albedo = float4(c.rgb, (round(sv * 15.0) * 16.0 + round(rv * 15.0)) / 255.0);
    o.normal = float4(nrm, float(gpc.flags));
    float fogf = 0.0;
    if ((gpc.flags & 8u) != 0u && frame.sky_fog.w > 0.5) {
        fogf = saturate((i.vdepth - frame.sky_fog.x) / max(frame.sky_fog.y - frame.sky_fog.x, 1.0)) * frame.sky_fog.z;
    }
    o.lmuv = float4(i.lmuv, i.alpha, fogf);
    if ((gpc.flags & 24u) == 0u) {
        o.lmuv = float4(i.lmuv, i.luv);
    }
    return o;
}
