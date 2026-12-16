#include <metal_stdlib>
using namespace metal;

// Threadgroup footprint of `neural_flow`; must match `dispatch_flow` in src/neural/gpu.rs.
#define NF_TILE_TG   16
// One pixel of halo on every side for the 3x3 convolution.
#define NF_TILE_DIM  (NF_TILE_TG + 2)
#define NF_TILE_N    (NF_TILE_DIM * NF_TILE_DIM)

struct NeuralCb {
    uint2 dstSize;
    uint2 srcSize;
    uint2 fullSize;
    uint2 arrSize;
    uint  mode;       // 0:prep_coarse, 1:conv3x3, 2:dw3x3, 3:prep_prior, 4:add_prior, 5:prep_ref, 6:pack_out, 7:pw1x1
    uint  inCh;
    uint  outCh;
    uint  act;        // 0:none, 1:leaky0.1
    uint  wOff;
    uint  bOff;
    uint  wOff2;
    uint  bOff2;
    float tParam;
    uint  dilation;
    uint2 priorSize;
};

static inline float4 read_ch4(texture2d_array<float, access::read> arr, int2 p, int2 maxP, uint slice) {
    int2 cp = clamp(p, int2(0), maxP);
    return arr.read(uint2(cp), slice);
}

static inline float2 scale_uv(float2 uv, uint2 sz, uint2 arrSize) {
    float2 invArr = 1.0f / float2(arrSize);
    float2 scale  = float2(sz) * invArr;
    float2 minUv  = 0.5f * invArr;
    float2 maxUv  = (float2(sz) - 0.5f) * invArr;
    return clamp(uv * scale, minUv, max(minUv, maxUv));
}

// 2x2 box-filter sample: four bilinear taps at (+/-0.25, +/-0.25) texels around `uv`, averaged.
// A single bilinear tap only reads 2x2 texels around the sample point and aliases badly on
// minified detail (grass, foliage, block edges); the 4-tap box spreads the footprint to
// eliminate that Retina downsampling shimmer.
static inline float3 sample_box2x2(
    texture2d<float, access::sample> tex,
    sampler sam,
    float2 uv,
    float2 texel)
{
    const float2 o = 0.25f * texel;
    const float3 s0 = tex.sample(sam, uv + float2(-o.x, -o.y), level(0.0f)).rgb;
    const float3 s1 = tex.sample(sam, uv + float2( o.x, -o.y), level(0.0f)).rgb;
    const float3 s2 = tex.sample(sam, uv + float2(-o.x,  o.y), level(0.0f)).rgb;
    const float3 s3 = tex.sample(sam, uv + float2( o.x,  o.y), level(0.0f)).rgb;
    return 0.25f * (s0 + s1 + s2 + s3);
}

kernel void neural_flow(
    texture2d<float, access::sample>         prevTex   [[texture(0)]],
    texture2d<float, access::sample>         curTex    [[texture(1)]],
    texture2d_array<float, access::read>   srcRead   [[texture(2)]],
    texture2d_array<float, access::sample> srcSample [[texture(3)]],
    texture2d_array<float, access::sample> auxSample [[texture(4)]],
    texture2d_array<float, access::write>  dstArr    [[texture(5)]],
    texture2d<float, access::write>          dstFlow   [[texture(6)]],
    texture2d<float, access::write>          dstMask   [[texture(7)]],
    device const float4*                     weights   [[buffer(0)]],
    constant NeuralCb&                       cb        [[buffer(1)]],
    sampler                                  samLinear [[sampler(0)]],
    uint3 dt                                           [[thread_position_in_grid]],
    uint3 gt                                           [[thread_position_in_threadgroup]],
    uint3 gid                                          [[threadgroup_position_in_grid]],
    uint  gidx                                         [[thread_index_in_threadgroup]])
{

    threadgroup half4 sTile[NF_TILE_N];
    const int2 p    = int2(dt.xy);
    const int2 maxP = int2(cb.dstSize) - 1;

    // mode 1: 3x3 convolution with half4 dot() + threadgroup halo tile
    if (cb.mode == 1) {
        const uint os        = gid.z;
        const uint outSlices = (cb.outCh + 3) / 4;
        const uint oc0       = os * 4;
        half4 acc = (os < outSlices) ? half4(weights[cb.bOff + os]) : half4(0.0h);

        const uint inSlices   = (cb.inCh + 3) / 4;
        const int2 tileOrigin = int2(gid.xy) * NF_TILE_TG - 1;
        const int2 srcMaxP    = int2(cb.srcSize) - 1;

        for (uint is = 0; is < inSlices; ++is) {
            for (uint i = gidx; i < NF_TILE_N; i += NF_TILE_TG * NF_TILE_TG) {
                const int2 lp = int2(int(i) % NF_TILE_DIM, int(i) / NF_TILE_DIM);
                sTile[i] = half4(read_ch4(srcRead, tileOrigin + lp, srcMaxP, is));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint row0 = cb.wOff + ((oc0 + 0) * inSlices + is) * 9;
            const uint row1 = cb.wOff + ((oc0 + 1) * inSlices + is) * 9;
            const uint row2 = cb.wOff + ((oc0 + 2) * inSlices + is) * 9;
            const uint row3 = cb.wOff + ((oc0 + 3) * inSlices + is) * 9;

            for (uint ky = 0; ky < 3; ++ky) {
                for (uint kx = 0; kx < 3; ++kx) {
                    const uint kIdx = ky * 3 + kx;
                    half4 v = sTile[(gt.y + ky) * NF_TILE_DIM + (gt.x + kx)];
                    if (oc0 + 0 < cb.outCh) acc.x += dot(v, half4(weights[row0 + kIdx]));
                    if (oc0 + 1 < cb.outCh) acc.y += dot(v, half4(weights[row1 + kIdx]));
                    if (oc0 + 2 < cb.outCh) acc.z += dot(v, half4(weights[row2 + kIdx]));
                    if (oc0 + 3 < cb.outCh) acc.w += dot(v, half4(weights[row3 + kIdx]));
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (dt.x < cb.dstSize.x && dt.y < cb.dstSize.y && os < outSlices) {
            if (cb.act == 1) acc = max(acc, acc * half(0.1h));
            dstArr.write(float4(acc), dt.xy, os);
        }
        return;
    }

    if (dt.x >= cb.dstSize.x || dt.y >= cb.dstSize.y) return;

    const float2 uv        = (float2(dt.xy) + 0.5f) / float2(cb.dstSize);
    const float2 dstTexel  = 1.0f / float2(cb.dstSize);
    const float2 fullTexel = 1.0f / float2(cb.fullSize);

    if (cb.mode == 0) {
        // 2x2 anti-aliased downsampling of the full-res capture pair.
        float3 a = sample_box2x2(prevTex, samLinear, uv, fullTexel);
        float3 b = sample_box2x2(curTex, samLinear, uv, fullTexel);
        float3 d = abs(a - b);
        dstArr.write(float4(a, b.r), dt.xy, 0);
        dstArr.write(float4(b.gb, d.rg), dt.xy, 1);
        dstArr.write(float4(d.b, cb.tParam, 0.0f, 0.0f), dt.xy, 2);
        return;
    }

    if (cb.mode == 2) {
        const uint is = dt.z;
        if (is >= (cb.inCh + 3) / 4) return;
        const int dil = max(1, int(cb.dilation));
        half4 acc = half4(weights[cb.bOff + is]);
        const uint base = cb.wOff + is * 9;

        for (int ky = -1; ky <= 1; ++ky) {
            for (int kx = -1; kx <= 1; ++kx) {
                const uint kIdx = uint((ky + 1) * 3 + (kx + 1));
                half4 v = half4(read_ch4(srcRead, p + int2(kx, ky) * dil, maxP, is));
                acc += v * half4(weights[base + kIdx]);
            }
        }
        dstArr.write(float4(acc), dt.xy, is);
        return;
    }

    if (cb.mode == 7) {
        const uint os = dt.z;
        if (os >= (cb.outCh + 3) / 4) return;
        const uint oc0      = os * 4;
        const uint inSlices = (cb.inCh + 3) / 4;
        half4 acc = half4(weights[cb.bOff + os]);

        for (uint is = 0; is < inSlices; ++is) {
            half4 v = half4(srcRead.read(dt.xy, is));
            if (oc0 + 0 < cb.outCh) acc.x += dot(v, half4(weights[cb.wOff + (oc0 + 0) * inSlices + is]));
            if (oc0 + 1 < cb.outCh) acc.y += dot(v, half4(weights[cb.wOff + (oc0 + 1) * inSlices + is]));
            if (oc0 + 2 < cb.outCh) acc.z += dot(v, half4(weights[cb.wOff + (oc0 + 2) * inSlices + is]));
            if (oc0 + 3 < cb.outCh) acc.w += dot(v, half4(weights[cb.wOff + (oc0 + 3) * inSlices + is]));
        }
        if (cb.act == 1) acc = max(acc, acc * half(0.1h));
        dstArr.write(float4(acc), dt.xy, os);
        return;
    }

    if (cb.mode == 3) {
        float2 suv = scale_uv(uv, cb.srcSize, cb.arrSize);
        float3 a   = prevTex.sample(samLinear, uv, level(0.0f)).rgb;
        float3 b   = curTex.sample(samLinear, uv, level(0.0f)).rgb;
        float4 p0  = srcSample.sample(samLinear, suv, 0, level(0.0f));
        float4 p1  = srcSample.sample(samLinear, suv, 1, level(0.0f));
        float2 f01 = p0.xy * 2.0f;
        float2 f10 = p0.zw * 2.0f;
        float mask = p1.x;
        float3 wa  = prevTex.sample(samLinear, uv + f01 * dstTexel, level(0.0f)).rgb;
        float3 wb  = curTex.sample(samLinear, uv + f10 * dstTexel, level(0.0f)).rgb;
        dstArr.write(float4(a, b.r), dt.xy, 0);
        dstArr.write(float4(b.gb, wa.rg), dt.xy, 1);
        dstArr.write(float4(wa.b, wb), dt.xy, 2);
        dstArr.write(float4(f01, f10), dt.xy, 3);
        dstArr.write(float4(mask, cb.tParam, 0.0f, 0.0f), dt.xy, 4);
        return;
    }

    if (cb.mode == 4) {
        float2 suv = scale_uv(uv, cb.srcSize, cb.arrSize);
        float4 p0  = auxSample.sample(samLinear, suv, 0, level(0.0f));
        float4 p1  = auxSample.sample(samLinear, suv, 1, level(0.0f));
        float4 d0  = srcRead.read(dt.xy, 0);
        float4 d1  = srcRead.read(dt.xy, 1);
        dstArr.write(float4(p0.xy * 2.0f + d0.xy, p0.zw * 2.0f + d0.zw), dt.xy, 0);
        dstArr.write(float4(p1.x + d1.x, 0.0f, 0.0f, 0.0f), dt.xy, 1);
        return;
    }

    if (cb.mode == 5) {
        float2 suv       = scale_uv(uv, cb.priorSize, cb.arrSize);
        float4 p0        = srcSample.sample(samLinear, suv, 0, level(0.0f));
        float4 p1        = srcSample.sample(samLinear, suv, 1, level(0.0f));
        float2 flowScale = float2(cb.fullSize) / float2(cb.priorSize);
        float2 f01       = p0.xy * flowScale * (2.0f * cb.tParam);
        float2 f10       = p0.zw * flowScale * (2.0f * (1.0f - cb.tParam));
        float mask       = 1.0f / (1.0f + exp(-p1.x));
        float3 wa        = prevTex.sample(samLinear, uv + f01 * fullTexel, level(0.0f)).rgb;
        float3 wb        = curTex.sample(samLinear, uv + f10 * fullTexel, level(0.0f)).rgb;
        dstArr.write(float4(wa, wb.r), dt.xy, 0);
        dstArr.write(float4(wb.gb, f01), dt.xy, 1);
        dstArr.write(float4(f10, mask, cb.tParam), dt.xy, 2);
        return;
    }

    if (cb.mode == 6) {
        float2 puv       = scale_uv(uv, cb.priorSize, cb.arrSize);
        float2 suv       = scale_uv(uv, cb.srcSize, cb.arrSize);
        float4 p0        = auxSample.sample(samLinear, puv, 0, level(0.0f));
        float4 p1        = auxSample.sample(samLinear, puv, 1, level(0.0f));
        float4 ref       = srcSample.sample(samLinear, suv, 0, level(0.0f));
        float2 flowScale = float2(cb.fullSize) / float2(cb.priorSize);
        float2 f01       = p0.xy * flowScale * (2.0f * cb.tParam);
        float2 f10       = p0.zw * flowScale * (2.0f * (1.0f - cb.tParam));
        float mask       = 1.0f / (1.0f + exp(-(p1.x + ref.x)));
        float3 res       = 0.1f * tanh(ref.yzw);
        dstFlow.write(float4(f01, f10), dt.xy);
        dstMask.write(float4(mask, res), dt.xy);
    }
}
