#include <metal_stdlib>
using namespace metal;

struct NeuralWarpCb {
    uint2 dstSize;
    float t;
    float pad;
};

static inline float3 warp_blend(
    texture2d<float, access::sample> prevTex,
    texture2d<float, access::sample> curTex,
    sampler samLinear,
    float2 uv,
    float2 flowF,
    float2 flowB,
    float2 texel,
    float wPrev,
    float3 residual)
{
    const float3 wa = prevTex.sample(samLinear, uv + flowF * texel, level(0.0f)).rgb;
    const float3 wb = curTex.sample(samLinear, uv + flowB * texel, level(0.0f)).rgb;
    return saturate(wa * wPrev + wb * (1.0f - wPrev) + residual);
}

kernel void neural_warp(
    texture2d<float, access::sample> prevTex   [[texture(0)]],
    texture2d<float, access::sample> curTex    [[texture(1)]],
    texture2d<float, access::sample> flowTex   [[texture(2)]],
    texture2d<float, access::sample> maskTex   [[texture(3)]],
    texture2d<float, access::write>  dstOut    [[texture(4)]],
    constant NeuralWarpCb&           cb        [[buffer(0)]],
    sampler                          samLinear [[sampler(0)]],
    uint3 dt                                   [[thread_position_in_grid]])
{
    if (dt.x >= cb.dstSize.x || dt.y >= cb.dstSize.y) return;

    const float2 uv    = (float2(dt.xy) + 0.5f) / float2(cb.dstSize);
    const float2 texel = 1.0f / float2(cb.dstSize);

    const float4 fl = flowTex.sample(samLinear, uv, level(0.0f));
    const float4 mr = maskTex.sample(samLinear, uv, level(0.0f));

    // Static HUD / crosshair protection: if this pixel barely changes between the two real
    // frames while the optical flow reports large motion, it is a static overlay (HUD, text,
    // crosshair, held item) sitting on a moving background. Attenuate the motion vector toward
    // zero so those pixels are sampled in place and stay razor sharp without warping artifacts.
    float2 flowF = fl.xy;
    float2 flowB = fl.zw;
    const float3 prevCenter = prevTex.sample(samLinear, uv, level(0.0f)).rgb;
    const float3 curCenter  = curTex.sample(samLinear, uv, level(0.0f)).rgb;
    const float staticDiff  = length(curCenter - prevCenter);
    if (staticDiff < 0.015f && length(flowF) > 2.5f) {
        const float atten = saturate(staticDiff / 0.015f);
        flowF *= atten;
        flowB *= atten;
    }

    const float3 wa   = prevTex.sample(samLinear, uv + flowF * texel, level(0.0f)).rgb;
    const float3 wb   = curTex.sample(samLinear, uv + flowB * texel, level(0.0f)).rgb;
    const float mask  = saturate(mr.x);
    const float3 res  = mr.yzw;

    // Bidirectional occlusion awareness: when the forward and backward warps disagree strongly
    // (disocclusion / fast motion), bias the blend toward the temporally closer real frame
    // instead of producing blurry 50/50 ghosting. Forward/backward flow consistency provides an
    // additional occlusion cue alongside the neural mask and color consistency check.
    const float colorDiff = length(wa - wb);
    const float flowErr   = length(flowF + flowB);
    const float occlusion = saturate(max(
        smoothstep(0.14f, 0.30f, colorDiff),
        smoothstep(2.0f, 6.0f, flowErr) * 0.75f));
    const float temporalBias = cb.t < 0.5f ? 1.0f : 0.0f;
    const float wPrev = mix(mask, temporalBias, occlusion);

    // Edge-aware occlusion fallback: when the warped forward and backward samples diverge in
    // color, smoothly pull the result toward the temporally closer unwarped frame. This removes
    // tearing around held items, crosshair edges, and tree leaves without softening flat regions.
    const float3 warped = saturate(wa * wPrev + wb * (1.0f - wPrev) + res);
    const float3 fallback = saturate(cb.t < 0.5f ? prevCenter : curCenter);
    const float edgeBlend = smoothstep(0.14f, 0.30f, colorDiff);
    const float3 center = mix(warped, fallback, edgeBlend);

    // Subtle 5-tap contrast-adaptive sharpening on the warped output so bilinear sampling
    // never softens crisp block textures and foliage.
    const float3 north = warp_blend(
        prevTex, curTex, samLinear, uv + float2(0.0f, -texel.y),
        flowF, flowB, texel, wPrev, res);
    const float3 south = warp_blend(
        prevTex, curTex, samLinear, uv + float2(0.0f, texel.y),
        flowF, flowB, texel, wPrev, res);
    const float3 west = warp_blend(
        prevTex, curTex, samLinear, uv + float2(-texel.x, 0.0f),
        flowF, flowB, texel, wPrev, res);
    const float3 east = warp_blend(
        prevTex, curTex, samLinear, uv + float2(texel.x, 0.0f),
        flowF, flowB, texel, wPrev, res);

    const float3 blur = 0.25f * (north + south + west + east);
    const float3 detail = center - blur;
    const float sharpness = 0.22f;
    // Scale the sharpen amount with local detail so flat surfaces stay noise-free.
    const float adapt = saturate(length(detail) * 16.0f);
    const float3 col = saturate(center + detail * (sharpness * adapt));
    dstOut.write(float4(col, 1.0f), dt.xy);
}
