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

// Bidirectional consistency-checked warping.
//
// Conventions (all vectors in full-resolution pixels):
//   flowAb(x): displacement of an A-frame point x to its position in B (A -> B)
//   flowBa(y): displacement of a B-frame point y to its position in A (B -> A)
//
// Both displaced samples are pulled from the same trajectory at time t:
//   uvA = p - t * flowAb(p)
//   uvB = (p + flowAb(p)) - (1 - t) * flowBa(p + flowAb(p))
// and the forward-backward cycle error is evaluated at both endpoints:
//   errA = |flowAb(p) + flowBa(p + flowAb(p))|
//   errB = |flowBa(p) + flowAb(p + flowBa(p))|
// A large errA with a small errB means A is occluded (only B is valid), so the
// blend collapses onto B; the symmetric case collapses onto A.

kernel void warp_blend(
    texture2d<float, access::sample> texA   [[texture(0)]],
    texture2d<float, access::sample> texB   [[texture(1)]],
    texture2d<float, access::sample> flowAb [[texture(2)]],
    texture2d<float, access::sample> flowBa [[texture(3)]],
    texture2d<float, access::write>  dst    [[texture(4)]],
    sampler samPoint                        [[sampler(0)]],
    sampler samLinear                       [[sampler(1)]],
    constant FgCb& cb                       [[buffer(0)]],
    uint3 dt                                [[thread_position_in_grid]])
{
    if (dt.x >= cb.dstSize.x || dt.y >= cb.dstSize.y) return;

    const uint2 pixel = dt.xy;
    const float2 size = float2(cb.srcSize);
    const float2 uv = (float2(pixel) + 0.5f) / size;
    const float t = clamp(cb.tParam, 0.0f, 1.04f);

    const float4 abData = flowAb.sample(samLinear, uv, level(0.0f));
    const float4 baData = flowBa.sample(samLinear, uv, level(0.0f));
    const float confAb = saturate(abData.z);
    const float confBa = saturate(baData.z);
    const float flowConfidence = max(confAb, confBa);

    if (flowConfidence < 0.12f) {
        dst.write(float4(max(TemporalFallback(texA, texB, pixel, t), 0.0f), 1.0f), pixel);
        return;
    }

    float2 vAb = clamp(abData.xy, -cb.flowClamp, cb.flowClamp);
    float2 vBa = clamp(baData.xy, -cb.flowClamp, cb.flowClamp);

    // Static HUD / crosshair protection: pixels that barely change between the two
    // real frames while the flow field reports large motion belong to a static
    // overlay (HUD, text, crosshair, held item) over a moving background. Attenuate
    // both flow fields toward zero so those pixels stay razor sharp.
    const float3 prevCenter = texA.read(pixel).rgb;
    const float3 curCenter  = texB.read(pixel).rgb;
    const float staticDiff  = length(curCenter - prevCenter);
    const float flowMag = max(length(vAb), length(vBa));
    if (staticDiff < 0.012f && flowMag > 2.5f) {
        const float keep = saturate(staticDiff / 0.012f);
        vAb *= keep;
        vBa *= keep;
    }

    // Forward-backward cycle consistency at both endpoints.
    const float2 bEnd = uv + vAb / size; // B endpoint of p's forward trajectory
    const float2 aEnd = uv + vBa / size; // A endpoint of p's backward trajectory
    const float4 baAtB = flowBa.sample(samLinear, bEnd, level(0.0f));
    const float4 abAtA = flowAb.sample(samLinear, aEnd, level(0.0f));
    const float errA = length(vAb + baAtB.xy); // A occluded when large
    const float errB = length(vBa + abAtA.xy); // B occluded when large

    if (t > 1.0f) {
        // Prediction beyond B: extrapolate frame B along the forward flow.
        const float horizon = saturate((t - 1.0f) / 0.04f);
        const float predictionWeight = smoothstep(
            0.35f, 0.80f, flowConfidence * (1.0f - 0.45f * horizon));
        const float3 currentHere = texB.read(pixel).rgb;
        if (predictionWeight <= 0.001f) {
            dst.write(float4(max(currentHere, 0.0f), 1.0f), pixel);
            return;
        }
        const float2 uvExtrap = uv + ((1.0f - t) * vAb) / size;
        const float3 cExtrap = texB.sample(samLinear, uvExtrap, level(0.0f)).rgb;
        dst.write(float4(max(mix(currentHere, cExtrap, predictionWeight), 0.0f), 1.0f), pixel);
        return;
    }

    // Displaced pull positions for A and B: both anchored at the output pixel so a
    // one-sided disocclusion samples the frame where the content is actually visible.
    const float2 uvA = uv - (t * vAb) / size;
    const float2 uvB = uv - ((1.0f - t) * vBa) / size;

    const float3 cA = texA.sample(samLinear, uvA, level(0.0f)).rgb;
    const float3 cB = texB.sample(samLinear, uvB, level(0.0f)).rgb;

    // Photometric residual between the two warped samples.
    const float photoDiff = abs(Luma(cA) - Luma(cB));
    const float photoScale = max(cb.tau * 2.0f, 0.045f);
    const float photoConfidence = exp(-photoDiff / photoScale);

    // Single-sided occlusion resolution.
    const float occScale = mix(0.85f, 1.35f, saturate((cb.kOcc - 8.0f) / 12.0f));
    const float consLo = 0.75f * occScale;
    const float consHi = 2.50f * occScale;
    const float badA = smoothstep(consLo, consHi, errA);
    const float badB = smoothstep(consLo, consHi, errB);
    const float occludedA = badA * (1.0f - badB);
    const float occludedB = badB * (1.0f - badA);
    const float occlusion = max(occludedA, occludedB);

    // If neither side is cycle-consistent, there is no trustworthy motion.
    const float trust = max(1.0f - badA, 1.0f - badB) * flowConfidence;
    if (trust < 0.20f) {
        dst.write(float4(max(TemporalFallback(texA, texB, pixel, t), 0.0f), 1.0f), pixel);
        return;
    }
    if (!occlusion && flowConfidence * photoConfidence < 0.15f) {
        dst.write(float4(max(TemporalFallback(texA, texB, pixel, t), 0.0f), 1.0f), pixel);
        return;
    }

    float wA = 1.0f - saturate(t);
    float wB = saturate(t);
    // A occluded -> trust B; B occluded -> trust A.
    wA = mix(wA, 0.0f, occludedA);
    wB = mix(wB, 1.0f, occludedA);
    wA = mix(wA, 1.0f, occludedB);
    wB = mix(wB, 0.0f, occludedB);

    // Unresolved photometric disagreement (both sides cycle-consistent but the
    // warped colours diverge): lean toward the temporally closer real frame
    // instead of ghost-blending.
    if (photoDiff > photoScale * 2.0f && occlusion < 0.05f) {
        const float lean = smoothstep(photoScale * 2.0f, photoScale * 5.0f, photoDiff);
        const float nearA = (t < 0.5f) ? 1.0f : 0.0f;
        wA = mix(wA, nearA, lean);
        wB = mix(wB, 1.0f - nearA, lean);
    }

    const float wSum = max(wA + wB, 1e-4f);
    wA /= wSum;
    wB /= wSum;

    const float3 warped = cA * wA + cB * wB;

    // Edge-aware blend toward the temporally closer unwarped frame only when the
    // warped samples still diverge and occlusion could not explain it.
    const float colorDiff = length(cA - cB);
    const float3 fallback = (t < 0.5f) ? prevCenter : curCenter;
    const float edgeBlend = smoothstep(0.14f, 0.30f, colorDiff) * (1.0f - occlusion);
    dst.write(float4(max(mix(warped, fallback, edgeBlend), 0.0f), 1.0f), pixel);
}
