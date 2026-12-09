#include "common.slang"

struct RPC {
    float4x4 vp;
    uint tex;
    uint tex2;
    uint flags;
    float h;
    uint obj;
};

[[vk::push_constant]] ConstantBuffer<RPC> rpc;

struct RIn {
    [[vk::location(0)]] float3 pos;
    [[vk::location(1)]] float3 normal;
    [[vk::location(2)]] float2 uv;
    [[vk::location(3)]] float2 lmuv;
    [[vk::location(4)]] float alpha;
};

struct ROut {
    float4 clip : SV_Position;
    [[vk::location(0)]] float3 wp;
    [[vk::location(1)]] float2 uv;
    [[vk::location(2)]] float2 lmuv;
    [[vk::location(3)]] float alpha;
};

[shader("vertex")]
ROut vs(RIn v) {
    ROut o;
    float3 wp = mul(objs[rpc.obj], float4(v.pos, 1.0)).xyz;
    o.clip = mul(rpc.vp, float4(wp, 1.0));
    o.wp = wp;
    o.uv = v.uv;
    o.lmuv = v.lmuv;
    o.alpha = v.alpha;
    return o;
}

[shader("fragment")]
float4 fs(ROut i) : SV_Target0 {
    float4 c1 = mat_tex[rpc.tex].Sample(samp_wrap, i.uv);
    float4 c2 = c1;
    if (rpc.tex2 != 0xffffffffu) {
        c2 = mat_tex[rpc.tex2].Sample(samp_wrap, i.uv);
    }
    float4 c = c1;
    if ((rpc.flags & 16u) == 0u) {
        c = lerp(c1, c2, i.alpha);
    }
    if (i.wp.z < rpc.h - 0.5) {
        discard;
    }
    if ((rpc.flags & 1u) != 0u && c.a < 0.5) {
        discard;
    }
    float3 col = c.rgb;
    if ((rpc.flags & 2u) != 0u) {
        col = c.rgb;
    } else if ((rpc.flags & 16u) != 0u) {
        col = c.rgb * float3(i.lmuv, i.alpha);
    } else if (i.lmuv.x >= 0.0) {
        col = c.rgb * lm_full.SampleLevel(samp_clamp, i.lmuv, 0.0).rgb;
    }
    return float4(col, 1.0);
}
