#pragma once

struct V { float x,y,z,w; };
// spp: samples in this launch, sample_start..sample_start+spp of a sample_total sequence.
// sun_offset is a one-based float4 offset into data; 0 means absent. fp64_accum (CUDA only,
// --fp64-accum): nonzero sums samples in double.
struct Job {
  int width,height,spp,depth,seed,ntri,nlight,sample_start,sample_total,sun_offset;
  unsigned camera_media; int roulette;
  int max_diffuse,max_glossy,max_transmission; float filter_glossy; int jitter_offset,camera_offset;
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
static_assert(sizeof(V) == 16 && alignof(V) == 4 && sizeof(Job) == 76);
#else
static_assert(sizeof(V) == 16 && alignof(V) == 4 && sizeof(Job) == 72);
#endif
extern "C" int br_render(Job job, Buffers buffers) noexcept;
