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
