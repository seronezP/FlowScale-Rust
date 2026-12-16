#include "types.metal"

static inline float Lanczos3(float x) {
    x = abs(x);
    if (x < 1e-5f) return 1.0f;
    if (x >= 3.0f) return 0.0f;
    const float px = 3.14159265358979f * x;
    // sinc(x) * sinc(x / 3) = 3 * sin(pi*x) * sin(pi*x/3) / (pi*x)^2
    return 3.0f * sin(px) * sin(px / 3.0f) / (px * px);
}

// 6x6 separable Lanczos-3 upscaler with local min/max anti-ringing clamp.
kernel void lanczos3_upscale(
    texture2d<float, access::sample> src [[texture(0)]],
    texture2d<float, access::write>  dst [[texture(1)]],
    sampler samPoint                     [[sampler(0)]],
    constant FgCb& cb                    [[buffer(0)]],
    uint3 dt                             [[thread_position_in_grid]])
{
    if (dt.x >= cb.dstSize.x || dt.y >= cb.dstSize.y) return;

    const int2 srcSize = int2(cb.srcSize.x, cb.srcSize.y);
    if (srcSize.x <= 0 || srcSize.y <= 0) return;
    const int2 maxTap = max(srcSize - 1, int2(0));
    const float2 srcSizeF = float2(cb.srcSize);

    // Map destination pixel centers to normalized source coordinates across the
    // full source texture, then convert to source texel-center coordinates.
    const float2 dstPx = float2(dt.x, dt.y) + 0.5f;
    const float2 uv    = dstPx / float2(cb.dstSize);
    const float2 srcPx = uv * srcSizeF - 0.5f;
    const float2 base  = floor(srcPx);
    const int2   baseI = int2(base);

    float4 acc = float4(0.0f);
    float4 mn  = float4(1e9f);
    float4 mx  = float4(-1e9f);
    float wsum = 0.0f;

    for (int j = -2; j <= 3; ++j) {
        const int tapY = clamp(baseI.y + j, 0, maxTap.y);
        const float wy = Lanczos3(srcPx.y - (base.y + float(j)));
        for (int i = -2; i <= 3; ++i) {
            const int tapX = clamp(baseI.x + i, 0, maxTap.x);
            const float2 samplePos = (float2(float(tapX), float(tapY)) + 0.5f) / srcSizeF;
            const float w = wy * Lanczos3(srcPx.x - (base.x + float(i)));
            const float4 s = src.sample(samPoint, samplePos, level(0.0f));
            acc += s * w;
            wsum += w;
            mn = min(mn, s);
            mx = max(mx, s);
        }
    }

    const float4 outC = acc / max(wsum, 1e-6f);
    dst.write(clamp(outC, mn, mx), dt.xy);
}
