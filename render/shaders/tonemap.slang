#include "common.slang"

struct TOut {
    float4 pos : SV_Position;
};

[shader("vertex")]
TOut vs(uint i : SV_VulkanVertexID) {
    float2 p = float2(float((i << 1u) & 2u), float(i & 2u));
    TOut o;
    o.pos = float4(p * 2.0 - 1.0, 0.0, 1.0);
    return o;
}

float3 aces(float3 x) {
    return saturate((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14));
}

[shader("fragment")]
float4 fs(TOut i) : SV_Target0 {
    float3 raw = hdr_in.Load(int3(int2(i.pos.xy), 0)).rgb;
    if (frame.counts.y == 6u) {
        return float4(raw, 1.0);
    }
    if ((frame.counts.w & 8u) != 0u) {
        return float4(raw * frame.params.x, 1.0);
    }
    float3 c = raw * frame.params.x;
    if ((frame.counts.w & 16u) != 0u) {
        return float4(aces(c), 1.0);
    }
    return float4(saturate(c), 1.0);
}
