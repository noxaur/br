#pragma once

struct V { float x,y,z,w; };
// spp: samples in this launch, sample_start..sample_start+spp of a sample_total sequence.
// fp64_accum (CUDA only, --fp64-accum): nonzero sums samples in double. Metal (metal.mm,
// trace.metal.inc) keeps the 36-byte layout; gpu.rs adds the field only with feature cuda.
struct Job {
  int width,height,spp,depth,seed,ntri,nlight,sample_start,sample_total;
#ifdef __CUDACC__
  int fp64_accum;
#endif
};

#include <cstddef>
struct Buffers {
    const V *data;
    size_t count;
    V *pixels;
    const V *nodes;
    size_t node_count;
    const V *triangles;
};
#ifdef __CUDACC__
static_assert(sizeof(V) == 16 && alignof(V) == 4 && sizeof(Job) == 40);
#else
static_assert(sizeof(V) == 16 && alignof(V) == 4 && sizeof(Job) == 36);
#endif
extern "C" int br_render(Job job, Buffers buffers) noexcept;
