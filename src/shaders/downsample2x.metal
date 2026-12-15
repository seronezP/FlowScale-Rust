#include "types.metal"

kernel void downsample2x(
    texture2d<float, access::read>  texSrc [[texture(0)]],
    texture2d<float, access::write> dstY   [[texture(1)]],
    constant FgCb& cb                      [[buffer(0)]],
    uint3 dt                               [[thread_position_in_grid]])
{
    if (dt.x >= cb.dstSize.x || dt.y >= cb.dstSize.y) return;
    const uint2 p = dt.xy * 2u;
    const uint2 hi = cb.srcSize - 1u;
    const float s =
        texSrc.read(min(p, hi)).r +
        texSrc.read(min(p + uint2(1u, 0u), hi)).r +
        texSrc.read(min(p + uint2(0u, 1u), hi)).r +
        texSrc.read(min(p + uint2(1u, 1u), hi)).r;
    dstY.write(float4(s * 0.25f, 0.0f, 0.0f, 0.0f), dt.xy);
}
