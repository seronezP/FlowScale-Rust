#include "types.metal"

static inline float Luma(float3 c) {
    return dot(c, float3(0.2126f, 0.7152f, 0.0722f));
}

static inline float3 TemporalFallback(
    texture2d<float, access::sample> texPrev,
    texture2d<float, access::sample> texCur,
    uint2 pixel,
    float t)
{
    const float3 a = texPrev.read(pixel).rgb;
    const float3 b = texCur.read(pixel).rgb;
    return mix(a, b, saturate(t));
}

kernel void warp_blend(
    texture2d<float, access::sample> texPrev [[texture(0)]],
    texture2d<float, access::sample> texCur  [[texture(1)]],
    texture2d<float, access::sample> flowTex [[texture(2)]],
    texture2d<float, access::write>  dst     [[texture(3)]],
    sampler samPoint                         [[sampler(0)]],
    sampler samLinear                        [[sampler(1)]],
    constant FgCb& cb                        [[buffer(0)]],
    uint3 dt                                 [[thread_position_in_grid]])
{
    if (dt.x >= cb.dstSize.x || dt.y >= cb.dstSize.y) return;

    const uint2 pixel = dt.xy;
    const float2 uv = (float2(pixel) + 0.5f) / float2(cb.srcSize);
    const float2 texel = 1.0f / float2(cb.srcSize);
    const float t = clamp(cb.tParam, 0.0f, 1.04f);

    const float4 flowData = flowTex.sample(samLinear, uv, level(0.0f));
    const float flowConfidence = saturate(flowData.z);

    if (flowConfidence < 0.12f) {
        dst.write(float4(max(TemporalFallback(texPrev, texCur, pixel, t), 0.0f), 1.0f), pixel);
        return;
    }

    const float2 F = clamp(flowData.xy, -cb.flowClamp, cb.flowClamp);
    const float2 uvCur = uv - F * (1.0f - t) * texel;

    if (t > 1.0f) {
        const float horizon = saturate((t - 1.0f) / 0.04f);
        const float predictionWeight = smoothstep(
            0.35f, 0.80f, flowConfidence * (1.0f - 0.45f * horizon));
        const float3 currentHere = texCur.read(pixel).rgb;
        if (predictionWeight <= 0.001f) {
            dst.write(float4(max(currentHere, 0.0f), 1.0f), pixel);
            return;
        }
        const float3 cCur = texCur.sample(samLinear, uvCur, level(0.0f)).rgb;
        dst.write(float4(max(mix(currentHere, cCur, predictionWeight), 0.0f), 1.0f), pixel);
        return;
    }

    const float2 uvPrev = uv + F * t * texel;
    const float3 cPrev = texPrev.sample(samLinear, uvPrev, level(0.0f)).rgb;
    const float3 cCur  = texCur.sample(samLinear, uvCur, level(0.0f)).rgb;

    const float photoScale = max(cb.tau * 2.0f, 0.045f);
    const float occScale = mix(0.85f, 1.35f, saturate((cb.kOcc - 8.0f) / 12.0f));
    const float photoConfidence = exp(-abs(Luma(cPrev) - Luma(cCur)) / photoScale * occScale);
    const float predictionConfidence = flowConfidence * photoConfidence;

    if (predictionConfidence < 0.20f) {
        dst.write(float4(max(TemporalFallback(texPrev, texCur, pixel, t), 0.0f), 1.0f), pixel);
        return;
    }

    dst.write(float4(max(mix(cPrev, cCur, t), 0.0f), 1.0f), pixel);
}
