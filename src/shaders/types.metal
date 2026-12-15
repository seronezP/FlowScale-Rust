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
