#include "types.metal"

static inline float SadBlockHalf(
    texture2d<float, access::read> texPrev,
    texture2d<float, access::read> texCur,
    int2 curC,
    int2 prevC,
    int2 hi)
{
    const int2 c0 = clamp(curC, int2(0, 0), hi);
    const int2 p0 = clamp(prevC, int2(0, 0), hi);
    float sad = abs(texPrev.read(uint2(p0)).r - texCur.read(uint2(c0)).r);
    sad += abs(texPrev.read(uint2(clamp(p0 + int2(-1, 0), int2(0, 0), hi))).r -
               texCur.read(uint2(clamp(c0 + int2(-1, 0), int2(0, 0), hi))).r);
    sad += abs(texPrev.read(uint2(clamp(p0 + int2( 1, 0), int2(0, 0), hi))).r -
               texCur.read(uint2(clamp(c0 + int2( 1, 0), int2(0, 0), hi))).r);
    sad += abs(texPrev.read(uint2(clamp(p0 + int2(0, -1), int2(0, 0), hi))).r -
               texCur.read(uint2(clamp(c0 + int2(0, -1), int2(0, 0), hi))).r);
    sad += abs(texPrev.read(uint2(clamp(p0 + int2(0,  1), int2(0, 0), hi))).r -
               texCur.read(uint2(clamp(c0 + int2(0,  1), int2(0, 0), hi))).r);
    return sad;
}

static inline float PatchEnergyHalf(
    texture2d<float, access::read> texCur,
    int2 c,
    int2 hi)
{
    float sum = 0.0f;
    for (int y = -1; y <= 1; ++y) {
        for (int x = -1; x <= 1; ++x) {
            sum += texCur.read(uint2(clamp(c + int2(x, y), int2(0, 0), hi))).r;
        }
    }
    const float mean = sum / 9.0f;
    float energy = 0.0f;
    for (int yy = -1; yy <= 1; ++yy) {
        for (int xx = -1; xx <= 1; ++xx) {
            energy += abs(texCur.read(uint2(clamp(c + int2(xx, yy), int2(0, 0), hi))).r - mean);
        }
    }
    return energy / 9.0f;
}

kernel void flow_refine(
    texture2d<float, access::read>  texPrev  [[texture(0)]],
    texture2d<float, access::read>  texCur   [[texture(1)]],
    texture2d<float, access::read>  texFlowA [[texture(2)]],
    texture2d<float, access::write> dstF     [[texture(3)]],
    constant FgCb& cb                        [[buffer(0)]],
    uint3 dt                                 [[thread_position_in_grid]])
{
    if (dt.x >= cb.dstSize.x || dt.y >= cb.dstSize.y) return;

    const int2 hi = int2(cb.srcSize) / 2 - 1;
    const int2 center = int2(dt.x, dt.y) * max(cb.gridStep / 2, 1);
    const float4 prior = texFlowA.read(dt.xy);

    if (prior.z < 0.015f) {
        dstF.write(prior, dt.xy);
        return;
    }

    const int2 priorD = int2(round(prior.xy * 0.5f));
    float best = 1e9f;
    float second = 1e9f;
    int2 bestD = priorD;

    for (int dy = -cb.refineR; dy <= cb.refineR; ++dy) {
        for (int dx = -cb.refineR; dx <= cb.refineR; ++dx) {
            const int2 d = priorD + int2(dx, dy);
            const float sad = SadBlockHalf(texPrev, texCur, center, center + d, hi);
            const int2 rel = d - priorD;
            const int2 bestRel = bestD - priorD;
            const int mag2 = rel.x * rel.x + rel.y * rel.y;
            const int bestMag2 = bestRel.x * bestRel.x + bestRel.y * bestRel.y;
            if (sad < best - 1e-6f || (abs(sad - best) <= 1e-6f && mag2 < bestMag2)) {
                second = best;
                best = sad;
                bestD = d;
            } else if (sad < second) {
                second = sad;
            }
        }
    }

    const float s1 = SadBlockHalf(texPrev, texCur, center, center + bestD + int2(-1, 0), hi);
    const float s0 = best;
    const float s2 = SadBlockHalf(texPrev, texCur, center, center + bestD + int2( 1, 0), hi);
    float subX = 0.0f;
    const float denX = s1 - 2.0f * s0 + s2;
    if (s0 <= s1 && s0 <= s2 && denX > 1e-6f) {
        subX = clamp(0.5f * (s1 - s2) / denX, -0.5f, 0.5f);
    }

    const float t1 = SadBlockHalf(texPrev, texCur, center, center + bestD + int2(0, -1), hi);
    const float t2 = SadBlockHalf(texPrev, texCur, center, center + bestD + int2(0,  1), hi);
    float subY = 0.0f;
    const float denY = t1 - 2.0f * s0 + t2;
    if (s0 <= t1 && s0 <= t2 && denY > 1e-6f) {
        subY = clamp(0.5f * (t1 - t2) / denY, -0.5f, 0.5f);
    }

    const float uniqueness = saturate((second - best) * 20.0f);
    const float textureConfidence = saturate(PatchEnergyHalf(texCur, center, hi) * 28.0f);
    const float matchConfidence = saturate(1.0f - best / 2.1f);
    const float refinedConfidence = uniqueness * textureConfidence * matchConfidence;
    const float confidence = min(prior.z, refinedConfidence);

    dstF.write(float4((float2(bestD) + float2(subX, subY)) * 2.0f, confidence, best), dt.xy);
}
