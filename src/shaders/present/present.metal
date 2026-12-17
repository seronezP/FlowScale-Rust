#include <metal_stdlib>
using namespace metal;

struct PresentUniforms {
    // Optional fitted-quad NDC transform (identity when the presenter uses
    // an exact pixel-aligned MTLViewport for aspect fitting).
    float2 scale;
    float2 offset;
    float  splitX;
    int    isGenerated;
    // Top UV fraction skipped to crop the macOS window titlebar / traffic
    // lights when upscaling a windowed capture (0.0 = no crop).
    float  cropTop;
};

struct VertexOut {
    float4 position [[position]];
    float2 uv;
};

vertex VertexOut present_vs(
    uint vid [[vertex_id]],
    constant PresentUniforms& u [[buffer(0)]])
{
    // Full-screen triangle in clip space, optionally aspect-fitted via
    // `scale` / `offset`. Clipping keeps `in.uv` normalized in [0, 1].
    float2 pos = float2((vid << 1) & 2, vid & 2);
    float2 ndc = pos * float2(2.0f, -2.0f) + float2(-1.0f, 1.0f);
    ndc = ndc * u.scale + u.offset;

    VertexOut out;
    out.position = float4(ndc, 0.0f, 1.0f);
    // Crop the top titlebar strip when `cropTop > 0` (identity when 0).
    out.uv = float2(pos.x, u.cropTop + pos.y * (1.0f - u.cropTop));
    return out;
}

fragment float4 present_fs(
    VertexOut in                          [[stage_in]],
    texture2d<float, access::sample> genTex [[texture(0)]],
    texture2d<float, access::sample> origTex [[texture(1)]],
    sampler samLinear                     [[sampler(0)]],
    constant PresentUniforms& u           [[buffer(0)]])
{
    // genTex may be Lanczos-upscaled to the viewport size while origTex stays
    // at capture resolution, so both must be sampled with normalized UVs.
    const float2 uv = clamp(in.uv, float2(0.0f), float2(1.0f));
    const float4 genColor  = genTex.sample(samLinear, uv, level(0.0f));
    const float4 origColor = origTex.sample(samLinear, uv, level(0.0f));

    const bool split = u.splitX > 0.01f;
    float3 baseColor = (split && uv.x < u.splitX) ? origColor.rgb : genColor.rgb;
    if (split && abs(uv.x - u.splitX) < 0.0015f) {
        baseColor = float3(1.0f);
    }
    return float4(baseColor, 1.0f);
}
