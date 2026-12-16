#include "types.metal"

// Bidirectional coarse flow (dispatched twice per real frame pair: A->B and B->A).
//
// Hierarchical coarse-to-fine search:
//   Stage A: exhaustive search on the tiny 1/16 luma level over +-searchR/2 sixteenth
//            pixels, which extends the search range well beyond the 1/8 window for
//            very fast camera pans.
//   Stage B: exhaustive search on the 1/8 luma level over +-searchR, seeded with the
//            1/16 prediction. Exhaustive (not stride-2) so both even and odd
//            eighth-level offsets are examined and the 1/16 patch cannot starve a
//            small fast-moving object of its true match.
//
// `texPrev*` is the target frame and `texCur*` the source frame: the kernel resolves
// `d` such that `texPrev(center + d) ~ texCur(center)`, so the vector points from
// the source frame into the target frame. The output is one RGBA16Float texel per
// 1/8 grid cell:
//   .xy  motion vector in *full-resolution* pixels
//   .z   match confidence (0..1)
//   .w   raw match cost
kernel void flow_coarse(
    texture2d<float, access::read>  texPrev16 [[texture(0)]],
    texture2d<float, access::read>  texCur16  [[texture(1)]],
    texture2d<float, access::read>  texPrev8  [[texture(2)]],
    texture2d<float, access::read>  texCur8   [[texture(3)]],
    texture2d<float, access::write> dstF      [[texture(4)]],
    constant FgCb& cb                         [[buffer(0)]],
    uint3 dt                                  [[thread_position_in_grid]])
{
    if (dt.x >= cb.dstSize.x || dt.y >= cb.dstSize.y) return;

    // ---- Stage A: 1/16 level exhaustive search (wide-range initialisation) -----
    const int2 hi16 = max(int2(texCur16.get_width(), texCur16.get_height()) - 1, int2(0));
    const int2 center16 = clamp(int2(dt.xy) / 2, int2(0), hi16);
    const float3x3 curPatch16 = FgReadPatch3x3(texCur16, center16, hi16);
    const uint curCensus16 = FgCensus3x3(curPatch16);

    // Mild displacement prior: when the residual is nearly tied (common for sub-cell
    // motion, where even the true 1/8 match carries quantisation error) prefer the
    // shorter vector over a distant accidental alignment.
    const float kPrior16 = 0.007f;
    const int r16 = max((cb.searchR + 1) / 2, 1);
    float best16 = 1e9f;
    int2 bestD16 = int2(0, 0);
    for (int dy = -r16; dy <= r16; ++dy) {
        for (int dx = -r16; dx <= r16; ++dx) {
            const int2 d = int2(dx, dy);
            const float raw =
                FgCandidateCost(texPrev16, center16 + d, curPatch16, curCensus16, hi16);
            const float cost = raw + kPrior16 * float(abs(d.x) + abs(d.y));
            const int mag2 = d.x * d.x + d.y * d.y;
            const int bestMag2 = bestD16.x * bestD16.x + bestD16.y * bestD16.y;
            if (cost < best16 - 1e-6f || (abs(cost - best16) <= 1e-6f && mag2 < bestMag2)) {
                best16 = cost;
                bestD16 = d;
            }
        }
    }

    // ---- Stage B: 1/8 level exhaustive search +-searchR -------------------------
    const int2 hi = max(int2(texCur8.get_width(), texCur8.get_height()) - 1, int2(0));
    const int2 center = clamp(int2(dt.xy) * max(cb.gridStep / 8, 1), int2(0), hi);
    const float3x3 curPatch = FgReadPatch3x3(texCur8, center, hi);
    const uint curCensus = FgCensus3x3(curPatch);

    const float kPrior = 0.0035f;
    float bestScore = 1e9f;
    float secondScore = 1e9f;
    float bestRaw = 1e9f;
    int2 bestD = int2(0, 0);

    // Seed with the 1/16 prediction (1/16 pixel -> 1/8 pixel).
    const int2 pred = int2(round(float2(bestD16) * 0.5f));
    {
        const float raw = FgCandidateCost(texPrev8, center + pred, curPatch, curCensus, hi);
        bestScore = raw + kPrior * float(abs(pred.x) + abs(pred.y));
        bestRaw = raw;
        bestD = pred;
    }

    const int R = max(cb.searchR, 1);
    for (int dy = -R; dy <= R; ++dy) {
        for (int dx = -R; dx <= R; ++dx) {
            if (dx == 0 && dy == 0 && pred.x == 0 && pred.y == 0) continue;
            const int2 d = int2(dx, dy);
            const float raw = FgCandidateCost(texPrev8, center + d, curPatch, curCensus, hi);
            const float score = raw + kPrior * float(abs(dx) + abs(dy));
            const int mag2 = d.x * d.x + d.y * d.y;
            const int bestMag2 = bestD.x * bestD.x + bestD.y * bestD.y;
            if (score < bestScore - 1e-6f
                || (abs(score - bestScore) <= 1e-6f && mag2 < bestMag2)) {
                secondScore = bestScore;
                bestScore = score;
                bestRaw = raw;
                bestD = d;
            } else if (score < secondScore) {
                secondScore = score;
            }
        }
    }

    // Confidence: unique match, textured patch, low residual cost.
    const float uniqueness = saturate((secondScore - bestScore) * 40.0f);
    const float textureConfidence = saturate(FgPatchContrast(curPatch) * 32.0f);
    const float matchConfidence = saturate(1.0f - bestRaw / 0.55f);
    const float confidence = uniqueness * textureConfidence * matchConfidence;

    // Eighth-level displacement -> full-resolution pixels.
    dstF.write(float4(float2(bestD) * 8.0f, confidence, bestRaw), dt.xy);
}
