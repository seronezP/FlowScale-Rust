#include <metal_stdlib>
using namespace metal;

struct PresentUniforms {
    float2 scale;
    float2 offset;
};

struct VertexOut {
    float4 position [[position]];
    float2 uv;
};

// Fullscreen triangle without vertex buffer (3 vertices cover the entire screen)
vertex VertexOut present_vs(uint vid [[vertex_id]]) {
    float2 pos = float2((vid << 1) & 2, vid & 2);
    VertexOut out;
    out.position = float4(pos * float2(2.0f, -2.0f) + float2(-1.0f, 1.0f), 0.0f, 1.0f);
    out.uv = pos;
    return out;
}

fragment float4 present_fs(
    VertexOut in                       [[stage_in]],
    texture2d<float, access::sample> tex [[texture(0)]],
    sampler samLinear                  [[sampler(0)]],
    constant PresentUniforms& u        [[buffer(0)]])
{
    // Convert screen UV [0..1] to texture coordinates accounting for black bars (aspect-fit)
    float2 uv = (in.uv - u.offset) / u.scale;
    if (uv.x < 0.0f || uv.x > 1.0f || uv.y < 0.0f || uv.y > 1.0f) {
        return float4(0.0f, 0.0f, 0.0f, 1.0f);
    }
    return float4(tex.sample(samLinear, uv, level(0.0f)).rgb, 1.0f);
}
