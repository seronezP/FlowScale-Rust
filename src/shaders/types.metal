#include <metal_stdlib>
using namespace metal;

struct FgCb {
    uint2 srcSize;
    uint2 dstSize;
    float tParam;
    float tau;
    float kOcc;
    float flowClamp;
    int   searchR;
    int   refineR;
    int   gridStep;
    float sharpen;
};

// ---------------------------------------------------------------------------
// Shared 3x3 patch helpers for the classic optical-flow passes.
//
// `FgPatchCost` is the matching metric used by both `flow_coarse` and
// `flow_refine`: 0.7 * normalized SAD + 0.3 * normalized 3x3 Census Hamming
// distance. The Census term makes the match invariant to exposure and lighting
// shifts (torches, shadows, water reflections), while the SAD term keeps the
// cost surface smooth enough for parabolic sub-pixel interpolation.
// ---------------------------------------------------------------------------

/// Reads the 3x3 luma patch centred on `center` (edge clamped).
static inline float3x3 FgReadPatch3x3(
    texture2d<float, access::read> tex,
    int2 center,
    int2 hi)
{
    float3x3 patch;
    for (int j = 0; j < 3; ++j) {
        for (int i = 0; i < 3; ++i) {
            const int2 p = clamp(center + int2(i - 1, j - 1), int2(0, 0), hi);
            patch[j][i] = tex.read(uint2(p)).r;
        }
    }
    return patch;
}

/// 8-bit Census Transform signature of the 8 neighbours of a 3x3 patch.
static inline uint FgCensus3x3(float3x3 patch)
{
    const float ref = patch[1][1];
    uint bits = 0u;
    uint bit = 0u;
    for (int j = 0; j < 3; ++j) {
        for (int i = 0; i < 3; ++i) {
            if (i == 1 && j == 1) continue;
            if (patch[j][i] > ref + 0.004f) bits |= (1u << bit);
            ++bit;
        }
    }
    return bits;
}

/// 0.7 * normalized SAD + 0.3 * normalized Census Hamming distance (0..1).
static inline float FgPatchCost(
    float3x3 prevPatch,
    float3x3 curPatch,
    uint prevCensus,
    uint curCensus)
{
    float sad = 0.0f;
    for (int j = 0; j < 3; ++j) {
        for (int i = 0; i < 3; ++i) {
            sad += abs(prevPatch[j][i] - curPatch[j][i]);
        }
    }
    const float normSad = sad / 9.0f;
    const float normCensus = float(popcount(prevCensus ^ curCensus)) / 8.0f;
    return 0.7f * normSad + 0.3f * normCensus;
}

/// Mean absolute deviation of a patch (texture-confidence proxy).
static inline float FgPatchContrast(float3x3 patch)
{
    float sum = 0.0f;
    for (int j = 0; j < 3; ++j) {
        for (int i = 0; i < 3; ++i) sum += patch[j][i];
    }
    const float mean = sum / 9.0f;
    float energy = 0.0f;
    for (int j = 0; j < 3; ++j) {
        for (int i = 0; i < 3; ++i) energy += abs(patch[j][i] - mean);
    }
    return energy / 9.0f;
}

/// Cost of matching the pre-computed source patch against the target patch at
/// `prevCenter` (one 3x3 read plus one Census signature).
static inline float FgCandidateCost(
    texture2d<float, access::read> texPrev,
    int2 prevCenter,
    float3x3 curPatch,
    uint curCensus,
    int2 hi)
{
    const float3x3 prevPatch = FgReadPatch3x3(texPrev, prevCenter, hi);
    return FgPatchCost(prevPatch, curPatch, FgCensus3x3(prevPatch), curCensus);
}
