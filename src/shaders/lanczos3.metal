#include "types.metal"

static inline float Lanczos2(float x) {
    x = abs(x);
    if (x < 1e-5f) return 1.0f;
    if (x >= 2.0f) return 0.0f;
    const float px = 3.14159265358979f * x;
    return 2.0f * sin(px) * sin(px * 0.5f) / (px * px);
}

// 6x6 separable Lanczos-2 upscaler with local min/max anti-ringing clamp
kernel void lanczos3_upscale(
    texture2d<float, access::sample> src [[texture(0)]],
    texture2d<float, access::write>  dst [[texture(1)]],
    sampler samPoint                     [[sampler(0)]],
    constant FgCb& cb                    [[buffer(0)]],
    uint3 dt                             [[thread_position_in_grid]])
{
    if (dt.x >= cb.dstSize.x || dt.y >= cb.dstSize.y) return;

    const float2 dstPx = float2(dt.x, dt.y) + 0.5f;
    const float2 uv    = dstPx / float2(cb.dstSize);
    const float2 srcPx = uv * float2(cb.srcSize) - 0.5f;
    const float2 base  = floor(srcPx);

    float4 acc = float4(0.0f);
    float4 mn  = float4(1e9f);
    float4 mx  = float4(-1e9f);
    float wsum = 0.0f;

    for (int j = -2; j <= 3; ++j) {
        const float wy = Lanczos2(srcPx.y - (base.y + float(j)));
        for (int i = -2; i <= 3; ++i) {
            const float2 p = clamp(
                base + float2(float(i), float(j)) + 0.5f,
                float2(0.5f),
                float2(cb.srcSize) - 0.5f
            );
            const float w = wy * Lanczos2(srcPx.x - (base.x + float(i)));
            const float4 s = src.sample(samPoint, p / float2(cb.srcSize), level(0.0f));
            acc += s * w;
            wsum += w;
            mn = min(mn, s);
            mx = max(mx, s);
        }
    }

    const float4 outC = acc / max(wsum, 1e-6f);
    dst.write(clamp(outC, mn, mx), dt.xy);
}
