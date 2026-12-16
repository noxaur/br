#pragma once
// Linear-scan traversal, shared by the default (cuda.cu) and grouped (cuda_grouped.cu) modules.
// Each module compiles its own device copy (nothing is device-linked); inline keeps the host
// stubs nvcc emits for __device__ functions from clashing when the modules are linked.
#include "cuda_trace.cuh"

struct Linear { const V* tri; int ntri; };

// Nearest hit (any=false) or any hit before tmax (any=true). Returns triangle index or -1.
// shadow: a light visibility query, which passes through noshadow triangles (e2.w = -1).
__device__ inline int trace(Linear scene, P3 o, P3 d, float tmax, bool any, float& tout, float2& uv,
                            bool shadow = false, float tmin = 1e-4f, int skip = -1, P3 anchor = {}, P3 travel = {}) {
  const V* tri = scene.tri;
  int best = -1;
  for (int i = 0; i < scene.ntri; ++i) {
    V e2v = tri[4 * i + 2];
    P3 a = mk(tri[4 * i]), e1 = mk(tri[4 * i + 1]), e2 = mk(e2v);
    float2 hit;
    float t = isect(a, e1, e2, o, d, hit, skip >= 0, anchor, travel);
    if (i != skip && t > tmin && t < tmax && !(shadow && passesShadow(e2v.w))) { tmax = t; best = i; if (any) break; uv = hit; }
  }
  tout = tmax;
  return best;
}

// Local rays (Screen): nearest or any same-object hit before tmax, skipping one triangle.
__device__ inline int traceLocal(Linear scene, const int* objects, int object, int skip, P3 o, P3 d, bool any,
                                 float& tmax, float2& uv) {
  const V* tri = scene.tri;
  int best = -1;
  for (int i = 0; i < scene.ntri; ++i)
    if (localTest(objects, object, skip, i, mk(tri[4 * i]), mk(tri[4 * i + 1]), mk(tri[4 * i + 2]), o, d, any, tmax, best, uv))
      break;
  return best;
}
