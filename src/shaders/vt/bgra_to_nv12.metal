#include "types.metal"

// BT.709 limited (video) range RGB -> YCbCr used by 420v (NV12) buffers.
// Plane 0 stores video-range luma (R8Unorm, 16..235); plane 1 stores
// interleaved Cb/Cr chroma (RG8Unorm, 16..240) subsampled 2x2.
static inline float3 VtRgbToYcbcrVideo(float3 rgb) {
    const float y = dot(rgb, float3(0.2126f, 0.7152f, 0.0722f));
    const float cb = (rgb.b - y) / 1.8556f;
    const float cr = (rgb.r - y) / 1.5748f;
    const float yv = 16.0f / 255.0f + y * (219.0f / 255.0f);
    const float cbv = 128.0f / 255.0f + cb * (224.0f / 255.0f);
    const float crv = 128.0f / 255.0f + cr * (224.0f / 255.0f);
    return float3(yv, cbv, crv);
}

kernel void bgra_to_nv12(
    texture2d<float, access::read>  src  [[texture(0)]],
    texture2d<float, access::write> dstY [[texture(1)]],
    texture2d<float, access::write> dstUV [[texture(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    const uint w = src.get_width();
    const uint h = src.get_height();
    if (gid.x >= w || gid.y >= h) return;

    const float3 c0 = VtRgbToYcbcrVideo(src.read(gid).rgb);
    dstY.write(float4(c0.x, 0.0f, 0.0f, 1.0f), gid);

    // One chroma sample per 2x2 block, averaged from the four RGB texels.
    if ((gid.x & 1u) == 0u && (gid.y & 1u) == 0u) {
        const uint x1 = min(gid.x + 1u, w - 1u);
        const uint y1 = min(gid.y + 1u, h - 1u);
        const float3 c1 = VtRgbToYcbcrVideo(src.read(uint2(x1, gid.y)).rgb);
        const float3 c2 = VtRgbToYcbcrVideo(src.read(uint2(gid.x, y1)).rgb);
        const float3 c3 = VtRgbToYcbcrVideo(src.read(uint2(x1, y1)).rgb);
        const float2 uv = (c0.yz + c1.yz + c2.yz + c3.yz) * 0.25f;
        dstUV.write(float4(uv.x, uv.y, 0.0f, 1.0f), uint2(gid.x / 2u, gid.y / 2u));
    }
}
