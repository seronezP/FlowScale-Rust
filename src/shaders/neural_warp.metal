#include <metal_stdlib>
using namespace metal;

struct NeuralWarpCb {
    uint2 dstSize;
    uint2 pad;
};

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

    const float3 wa   = prevTex.sample(samLinear, uv + fl.xy * texel, level(0.0f)).rgb;
    const float3 wb   = curTex.sample(samLinear, uv + fl.zw * texel, level(0.0f)).rgb;
    const float mask  = saturate(mr.x);
    const float3 col  = saturate(wa * mask + wb * (1.0f - mask) + mr.yzw);
    dstOut.write(float4(col, 1.0f), dt.xy);
}
