#include "types.metal"

// BT.709 limited (video) range YCbCr (420v NV12: luma R8 + interleaved RG8
// chroma) -> BGRA8Unorm. Expands the 16..235 / 16..240 code values to full
// 0..1 RGB and applies the inverse BT.709 matrix for the presenter.
static inline float3 VtYcbcrToRgbVideo(float y, float2 uv) {
    const float yn = (y - 16.0f / 255.0f) * (255.0f / 219.0f);
    const float cb = (uv.x - 128.0f / 255.0f) * (255.0f / 224.0f);
    const float cr = (uv.y - 128.0f / 255.0f) * (255.0f / 224.0f);
    const float r = yn + 1.5748f * cr;
    const float g = yn - 0.187324f * cb - 0.468124f * cr;
    const float b = yn + 1.8556f * cb;
    return clamp(float3(r, g, b), 0.0f, 1.0f);
}

kernel void nv12_to_bgra(
    texture2d<float, access::read>   srcY  [[texture(0)]],
    texture2d<float, access::sample> srcUV [[texture(1)]],
    texture2d<float, access::write>  dst   [[texture(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    constexpr sampler uv_sampler(coord::normalized, address::clamp_to_edge, filter::linear);

    const uint w = dst.get_width();
    const uint h = dst.get_height();
    if (gid.x >= w || gid.y >= h) return;

    const float y = srcY.read(gid).r;
    const float2 uv_coord = (float2(gid) + 0.5f) / float2(w, h);
    const float2 uv = srcUV.sample(uv_sampler, uv_coord).rg;
    const float3 rgb = VtYcbcrToRgbVideo(y, uv);
    dst.write(float4(rgb, 1.0f), gid);
}
