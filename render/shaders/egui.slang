struct EPC {
    float2 screen;
    float2 pad;
};

[[vk::push_constant]] ConstantBuffer<EPC> epc;

[[vk::binding(0, 2)]] Texture2D<float4> etex;
[[vk::binding(1, 2)]] SamplerState esamp;

struct EIn {
    [[vk::location(0)]] float2 pos;
    [[vk::location(1)]] float2 uv;
    [[vk::location(2)]] float4 color;
};

struct EOut {
    float4 p : SV_Position;
    [[vk::location(0)]] float2 uv;
    [[vk::location(1)]] float4 color;
};

float3 to_linear(float3 c) {
    float3 lo = c / 12.92;
    float3 hi = pow((c + 0.055) / 1.055, float3(2.4));
    return select(c <= float3(0.04045), lo, hi);
}

[shader("vertex")]
EOut vs(EIn v) {
    EOut o;
    o.p = float4(2.0 * v.pos.x / epc.screen.x - 1.0, 2.0 * v.pos.y / epc.screen.y - 1.0, 0.0, 1.0);
    o.uv = v.uv;
    o.color = float4(to_linear(v.color.rgb), v.color.a);
    return o;
}

[shader("fragment")]
float4 fs(EOut i) : SV_Target0 {
    return i.color * etex.Sample(esamp, i.uv);
}
