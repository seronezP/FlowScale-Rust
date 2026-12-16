#include "types.metal"

static inline float SadBlock(
    texture2d<float, access::read> texPrev,
    texture2d<float, access::read> texCur,
    int2 curC,
    int2 prevC,
    int2 hi)
{
    const int2 c0 = clamp(curC, int2(0, 0), hi);
    const int2 p0 = clamp(prevC, int2(0, 0), hi);
    const int2 left  = int2(-1, 0);
    const int2 right = int2(1, 0);
    const int2 up    = int2(0, -1);
    const int2 down  = int2(0, 1);

    float sad = abs(texPrev.read(uint2(p0)).r - texCur.read(uint2(c0)).r);
    sad += abs(texPrev.read(uint2(clamp(p0 + left,  int2(0, 0), hi))).r -
               texCur.read(uint2(clamp(c0 + left,  int2(0, 0), hi))).r);
    sad += abs(texPrev.read(uint2(clamp(p0 + right, int2(0, 0), hi))).r -
               texCur.read(uint2(clamp(c0 + right, int2(0, 0), hi))).r);
    sad += abs(texPrev.read(uint2(clamp(p0 + up,    int2(0, 0), hi))).r -
               texCur.read(uint2(clamp(c0 + up,    int2(0, 0), hi))).r);
    sad += abs(texPrev.read(uint2(clamp(p0 + down,  int2(0, 0), hi))).r -
               texCur.read(uint2(clamp(c0 + down,  int2(0, 0), hi))).r);
    return sad;
}

static inline float PatchEnergy(
    texture2d<float, access::read> texCur,
    int2 c,
    int2 hi)
{
    float sum = 0.0f;
    for (int j = -1; j <= 1; ++j) {
        for (int i = -1; i <= 1; ++i) {
            const int2 p = clamp(c + int2(i, j), int2(0, 0), hi);
            sum += texCur.read(uint2(p)).r;
        }
    }
    const float mean = sum / 9.0f;
    float energy = 0.0f;
    for (int y = -1; y <= 1; ++y) {
        for (int x = -1; x <= 1; ++x) {
            const int2 p = clamp(c + int2(x, y), int2(0, 0), hi);
            energy += abs(texCur.read(uint2(p)).r - mean);
        }
    }
    return energy / 9.0f;
}

kernel void flow_coarse(
    texture2d<float, access::read>  texPrev [[texture(0)]],
    texture2d<float, access::read>  texCur  [[texture(1)]],
    texture2d<float, access::write> dstF    [[texture(2)]],
    constant FgCb& cb                       [[buffer(0)]],
    uint3 dt                                [[thread_position_in_grid]])
{
    if (dt.x >= cb.dstSize.x || dt.y >= cb.dstSize.y) return;

    const int2 hi = int2(cb.srcSize) / 4 - 1;
    const int2 center = int2(dt.x, dt.y) * max(cb.gridStep / 4, 1);
    float best = 1e9f;
    float second = 1e9f;
    int2 bestD = int2(0, 0);

    for (int dy = -cb.searchR; dy <= cb.searchR; ++dy) {
        for (int dx = -cb.searchR; dx <= cb.searchR; ++dx) {
            const int2 d = int2(dx, dy);
            const float sad = SadBlock(texPrev, texCur, center, center + d, hi);
            const int mag2 = d.x * d.x + d.y * d.y;
            const int bestMag2 = bestD.x * bestD.x + bestD.y * bestD.y;
            if (sad < best - 1e-6f || (abs(sad - best) <= 1e-6f && mag2 < bestMag2)) {
                second = best;
                best = sad;
                bestD = d;
            } else if (sad < second) {
                second = sad;
            }
        }
    }

    const float uniqueness = saturate((second - best) * 24.0f);
    const float textureConfidence = saturate(PatchEnergy(texCur, center, hi) * 32.0f);
    const float matchConfidence = saturate(1.0f - best / 1.65f);
    const float confidence = uniqueness * textureConfidence * matchConfidence;

    dstF.write(float4(float2(bestD) * 4.0f, confidence, best), dt.xy);
}
