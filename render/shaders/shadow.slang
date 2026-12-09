#include "common.slang"

struct SPC {
    float4x4 vp;
    uint obj;
};

[[vk::push_constant]] ConstantBuffer<SPC> spc;

[shader("vertex")]
float4 vs([[vk::location(0)]] float3 pos : POSITION) : SV_Position {
    return mul(spc.vp, mul(objs[spc.obj], float4(pos, 1.0)));
}

struct SPCA {
    float4x4 vp;
    uint obj;
    uint tex;
};

[[vk::push_constant]] ConstantBuffer<SPCA> spca;

struct AOut {
    float4 pos : SV_Position;
    [[vk::location(0)]] float2 uv;
};

[shader("vertex")]
AOut vs_alpha([[vk::location(0)]] float3 pos : POSITION, [[vk::location(2)]] float2 uv : TEXCOORD0) {
    AOut o;
    o.pos = mul(spca.vp, mul(objs[spca.obj], float4(pos, 1.0)));
    o.uv = uv;
    return o;
}

[shader("fragment")]
void fs_alpha(AOut i) {
    if (mat_tex[spca.tex].Sample(samp_wrap, i.uv).a < 0.5) {
        discard;
    }
}
