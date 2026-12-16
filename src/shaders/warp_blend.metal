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

    // Confidence-weighted 3x3 spatial smoothing of the flow field.
    //
    // The flow grid is coarse (one vector per `gridStep` pixels), so a single wrong block
    // match used to own a whole square of the output and tear foliage, terrain edges and UI
    // borders into hard blocks. Averaging the neighbouring vectors, weighted by their match
    // confidence and by distance, lets the surrounding correct vectors outvote an isolated
    // outlier before it is ever used to warp the frame.
    const float2 flowTexel =
        float2(1.0f / float(flowTex.get_width()), 1.0f / float(flowTex.get_height()));
    float2 flowSum = flowData.xy * (1.0f + 2.0f * flowConfidence);
    float weightSum = 1.0f + 2.0f * flowConfidence;
    for (int oy = -1; oy <= 1; ++oy) {
        for (int ox = -1; ox <= 1; ++ox) {
            if (ox == 0 && oy == 0) continue;
            const float2 nUv = uv + float2(float(ox), float(oy)) * flowTexel;
            const float4 nData = flowTex.sample(samLinear, nUv, level(0.0f));
            const float nConf = saturate(nData.z);
            // Diagonals get half the weight of the 4-neighbours (Gaussian-like falloff).
            const float spatial = (ox != 0 && oy != 0) ? 0.5f : 1.0f;
            const float w = nConf * spatial;
            flowSum += clamp(nData.xy, -cb.flowClamp, cb.flowClamp) * w;
            weightSum += w;
        }
    }
    const float2 smoothedFlow = (weightSum > 1e-4f) ? (flowSum / weightSum) : flowData.xy;

    float2 F = clamp(smoothedFlow, -cb.flowClamp, cb.flowClamp);

    // Static HUD / crosshair protection: pixels that barely change between the two real frames
    // while the flow field reports large motion belong to a static overlay (HUD, text,
    // crosshair, held item) over a moving background. Attenuate the flow toward zero so the
    // blend samples those pixels in place and they stay razor sharp.
    const float3 prevCenter = texPrev.read(pixel).rgb;
    const float3 curCenter  = texCur.read(pixel).rgb;
    const float staticDiff  = length(curCenter - prevCenter);
    if (staticDiff < 0.015f && length(F) > 2.5f) {
        F *= saturate(staticDiff / 0.015f);
    }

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

    // Edge-aware occlusion blending: when the warped forward/backward samples diverge strongly,
    // blend smoothly toward the temporally closer unwarped frame to eliminate tearing around
    // held items, crosshair edges, and foliage.
    const float3 warped = mix(cPrev, cCur, t);
    const float colorDiff = length(cPrev - cCur);
    const float3 fallback = (t < 0.5f) ? prevCenter : curCenter;
    const float edgeBlend = smoothstep(0.14f, 0.30f, colorDiff);
    dst.write(float4(max(mix(warped, fallback, edgeBlend), 0.0f), 1.0f), pixel);
}
