#include <metal_stdlib>
using namespace metal;

struct PresentUniforms {
    float2 scale;
    float2 offset;
    float  splitX;
    int    isGenerated;
};

struct VertexOut {
    float4 position [[position]];
    float2 uv;
};

vertex VertexOut present_vs(uint vid [[vertex_id]]) {
    float2 pos = float2((vid << 1) & 2, vid & 2);
    VertexOut out;
    out.position = float4(pos * float2(2.0f, -2.0f) + float2(-1.0f, 1.0f), 0.0f, 1.0f);
    out.uv = pos;
    return out;
}

fragment float4 present_fs(
    VertexOut in                          [[stage_in]],
    texture2d<float, access::sample> tex  [[texture(0)]],
    texture2d<float, access::sample> orig [[texture(1)]],
    sampler samLinear                     [[sampler(0)]],
    constant PresentUniforms& u           [[buffer(0)]])
{
    float2 uv = (in.uv - u.offset) / u.scale;
    float3 baseColor = float3(0.0f);
    if (uv.x >= 0.0f && uv.x <= 1.0f && uv.y >= 0.0f && uv.y <= 1.0f) {
        if (in.uv.x < u.splitX) {
            baseColor = orig.sample(samLinear, uv, level(0.0f)).rgb;
        } else {
            baseColor = tex.sample(samLinear, uv, level(0.0f)).rgb;
        }
    }

    if (u.splitX > 0.01f && abs(in.uv.x - u.splitX) < 0.0015f) {
        baseColor = float3(1.0f);
    }

    return float4(baseColor, 1.0f);
}
