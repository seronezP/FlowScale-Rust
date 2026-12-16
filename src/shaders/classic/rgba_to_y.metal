#include "types.metal"

static inline float LumaAt(texture2d<float, access::read> texSrc, uint2 p, uint2 maxCoord) {
    const float3 c = texSrc.read(min(p, maxCoord)).rgb;
    return dot(c, float3(0.2126f, 0.7152f, 0.0722f));
}

kernel void rgba_to_y(
    texture2d<float, access::read>  texSrc [[texture(0)]],
    texture2d<float, access::write> dstY   [[texture(1)]],
    constant FgCb& cb                      [[buffer(0)]],
    uint3 dt                               [[thread_position_in_grid]])
{
    if (dt.x >= cb.dstSize.x || dt.y >= cb.dstSize.y) return;
    const uint2 p = dt.xy * 2u;
    const uint2 maxCoord = cb.srcSize - 1u;
    const float y =
        LumaAt(texSrc, p, maxCoord) +
        LumaAt(texSrc, p + uint2(1u, 0u), maxCoord) +
        LumaAt(texSrc, p + uint2(0u, 1u), maxCoord) +
        LumaAt(texSrc, p + uint2(1u, 1u), maxCoord);
    dstY.write(float4(y * 0.25f, 0.0f, 0.0f, 0.0f), dt.xy);
}
