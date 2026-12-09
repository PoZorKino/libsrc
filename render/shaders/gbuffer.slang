#include "common.slang"

struct GPC {
    uint tex;
    uint tex2;
    uint flags;
    uint pad;
    float4x4 vp;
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
    o.clip = mul(gpc.vp, mul(om, float4(v.pos, 1.0)));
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
    GOut o;
    o.albedo = float4(c.rgb, 1.0);
    o.normal = float4(normalize(i.normal), float(gpc.flags));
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
