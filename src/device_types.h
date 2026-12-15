#pragma once

struct V { float x,y,z,w; };
struct Job { int width,height,spp,depth,seed,ntri,nlight; };

#include <cstddef>
struct Buffers {
    const V *data;
    size_t count;
    V *pixels;
    const V *nodes;
    size_t node_count;
    const V *triangles;
};
static_assert(sizeof(V) == 16 && alignof(V) == 4 && sizeof(Job) == 28);
extern "C" int br_render(Job job, Buffers buffers) noexcept;
