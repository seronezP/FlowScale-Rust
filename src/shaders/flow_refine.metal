#include "types.metal"

// Dense local flow refinement (dispatched twice per real frame pair: A->B and B->A).
//
// The coarse 1/8 flow is bilinearly upsampled to the refine resolution (1/2 luma
// on Balanced/Quality, 1/4 luma on Performance), searched in a local neighbourhood
// around the upsampled vector using the SAD+Census patch metric, and interpolated
// to sub-pixel precision with a 1D parabola along X and Y.
//
// `dstF` is written at the refine resolution:
//   .xy  motion vector in *full-resolution* pixels (source -> target)
//   .z   confidence (min of coarse and refined)
//   .w   raw match cost
kernel void flow_refine(
    texture2d<float, access::read>   texPrev   [[texture(0)]],
    texture2d<float, access::read>   texCur    [[texture(1)]],
    texture2d<float, access::sample> texCoarse [[texture(2)]],
    texture2d<float, access::write>  dstF      [[texture(3)]],
    sampler samLinear                          [[sampler(0)]],
    constant FgCb& cb                          [[buffer(0)]],
    uint3 dt                                   [[thread_position_in_grid]])
{
    if (dt.x >= cb.dstSize.x || dt.y >= cb.dstSize.y) return;

    const int2 hi = max(int2(texCur.get_width(), texCur.get_height()) - 1, int2(0));
    const int2 center = clamp(int2(dt.xy), int2(0), hi);

    // Bilinear upsample of the 1/8 coarse field to this refine resolution.
    const float2 uv = (float2(dt.xy) + 0.5f) / float2(cb.dstSize);
    const float4 coarse = texCoarse.sample(samLinear, uv, level(0.0f));

    // Full-resolution pixels -> refine-level pixels.
    const float div = max(round(float(cb.srcSize.x) / float(texCur.get_width())), 1.0f);

    if (coarse.z < 0.015f) {
        // No reliable coarse match: keep the upsampled vector; warp_blend falls
        // back to the temporal blend for low-confidence pixels.
        dstF.write(coarse, dt.xy);
        return;
    }

    const int2 priorD = int2(round(coarse.xy / div));

    const float3x3 curPatch = FgReadPatch3x3(texCur, center, hi);
    const uint curCensus = FgCensus3x3(curPatch);

    // Local search around the upsampled coarse vector (5x5 at refine level).
    // The coarse field is quantised to 8 full-res pixels, so +-2 refine pixels
    // (±4 px at 1/2, ±8 px at 1/4) always covers its quantisation error.
    const int radius = clamp(cb.refineR, 1, 2);

    float best = 1e9f;
    float second = 1e9f;
    int2 bestD = priorD;

    for (int dy = -radius; dy <= radius; ++dy) {
        for (int dx = -radius; dx <= radius; ++dx) {
            const int2 d = priorD + int2(dx, dy);
            const float cost = FgCandidateCost(texPrev, center + d, curPatch, curCensus, hi);
            const int relX = d.x - priorD.x;
            const int relY = d.y - priorD.y;
            const int bestRelX = bestD.x - priorD.x;
            const int bestRelY = bestD.y - priorD.y;
            const int mag2 = relX * relX + relY * relY;
            const int bestMag2 = bestRelX * bestRelX + bestRelY * bestRelY;
            if (cost < best - 1e-6f || (abs(cost - best) <= 1e-6f && mag2 < bestMag2)) {
                second = best;
                best = cost;
                bestD = d;
            } else if (cost < second) {
                second = cost;
            }
        }
    }

    // Parabolic sub-pixel interpolation along X and Y.
    const float s1 = FgCandidateCost(texPrev, center + bestD + int2(-1, 0), curPatch, curCensus, hi);
    const float s0 = best;
    const float s2 = FgCandidateCost(texPrev, center + bestD + int2( 1, 0), curPatch, curCensus, hi);
    float subX = 0.0f;
    const float denX = s1 - 2.0f * s0 + s2;
    if (s0 <= s1 && s0 <= s2 && denX > 1e-6f) {
        subX = clamp(0.5f * (s1 - s2) / denX, -0.5f, 0.5f);
    }

    const float t1 = FgCandidateCost(texPrev, center + bestD + int2(0, -1), curPatch, curCensus, hi);
    const float t2 = FgCandidateCost(texPrev, center + bestD + int2(0,  1), curPatch, curCensus, hi);
    float subY = 0.0f;
    const float denY = t1 - 2.0f * s0 + t2;
    if (s0 <= t1 && s0 <= t2 && denY > 1e-6f) {
        subY = clamp(0.5f * (t1 - t2) / denY, -0.5f, 0.5f);
    }

    const float uniqueness = saturate((second - best) * 40.0f);
    const float textureConfidence = saturate(FgPatchContrast(curPatch) * 28.0f);
    const float matchConfidence = saturate(1.0f - best / 0.55f);
    const float refinedConfidence = uniqueness * textureConfidence * matchConfidence;
    const float confidence = min(saturate(coarse.z), refinedConfidence);

    // Refine-level displacement -> full-resolution pixels.
    dstF.write(float4((float2(bestD) + float2(subX, subY)) * div, confidence, best), dt.xy);
}

// Lightweight 3x3 edge-aware cross-bilateral filter over the refined flow field.
//
// Neighbours are weighted by the centre-vs-neighbour luma difference
// (`exp(-|y_c - y_n| * 18.0)`), which smoothes flat-texture jitter (grass, stone,
// sky) while keeping motion boundaries razor sharp. Must run as a separate
// dispatch because Metal forbids reading and writing the same texture in one
// compute pass.
kernel void flow_smooth(
    texture2d<float, access::read>  texY    [[texture(0)]],
    texture2d<float, access::read>  texFlow [[texture(1)]],
    texture2d<float, access::write> dstF    [[texture(2)]],
    constant FgCb& cb                       [[buffer(0)]],
    uint3 dt                                [[thread_position_in_grid]])
{
    if (dt.x >= cb.dstSize.x || dt.y >= cb.dstSize.y) return;

    const int2 hi = max(int2(texY.get_width(), texY.get_height()) - 1, int2(0));
    const int2 c = clamp(int2(dt.xy), int2(0), hi);

    const float4 center = texFlow.read(uint2(c));
    const float yc = texY.read(uint2(c)).r;

    float2 sum = center.xy * 2.0f;
    float wsum = 2.0f;
    for (int oy = -1; oy <= 1; ++oy) {
        for (int ox = -1; ox <= 1; ++ox) {
            if (ox == 0 && oy == 0) continue;
            const int2 p = clamp(c + int2(ox, oy), int2(0), hi);
            const float4 nf = texFlow.read(uint2(p));
            const float yn = texY.read(uint2(p)).r;
            const float lum = exp(-abs(yc - yn) * 18.0f);
            const float spatial = (ox != 0 && oy != 0) ? 0.5f : 1.0f;
            const float w = lum * spatial * (0.25f + saturate(nf.z));
            sum += nf.xy * w;
            wsum += w;
        }
    }

    const float2 flow = (wsum > 1e-4f) ? (sum / wsum) : center.xy;
    dstF.write(float4(flow, center.z, center.w), dt.xy);
}
