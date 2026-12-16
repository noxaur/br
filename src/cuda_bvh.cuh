#pragma once
// BVH traversal, shared by the default (cuda_bvh.cu) and grouped (cuda_bvh_grouped.cu) modules.
// Each module compiles its own device copy (nothing is device-linked); inline keeps the host
// stubs nvcc emits for __device__ functions from clashing when the modules are linked.
#include <cmath>
#include "cuda_trace.cuh"

// BVH: node = 4 float4 {c0.lo,c0 ref}{c0.hi,c1 ref}{c1.lo,-}{c1.hi,-}; ref>=0 inner node,
// ref<0 leaf: ~ref = start<<4 | count. Triangles reordered: {a, orig index bits}{e1}{e2}.
__device__ __forceinline__ P3 mk(float4 v) { return mk(v.x, v.y, v.z); }

__device__ __forceinline__ bool slab(float4 lo, float4 hi, P3 o, P3 inv, float tmax, float& tn) {
  float x0 = (lo.x - o.x) * inv.x, x1 = (hi.x - o.x) * inv.x;
  float y0 = (lo.y - o.y) * inv.y, y1 = (hi.y - o.y) * inv.y;
  float z0 = (lo.z - o.z) * inv.z, z1 = (hi.z - o.z) * inv.z;
  // A parallel ray on a box face produces 0*inf. Keep that axis unconstrained.
  if (isnan(x0) || isnan(x1)) { x0 = -INFINITY; x1 = INFINITY; }
  if (isnan(y0) || isnan(y1)) { y0 = -INFINITY; y1 = INFINITY; }
  if (isnan(z0) || isnan(z1)) { z0 = -INFINITY; z1 = INFINITY; }
  float t0 = fmaxf(fmaxf(fminf(x0, x1), fminf(y0, y1)), fmaxf(fminf(z0, z1), 0.0f));
  float t1 = fminf(fminf(fmaxf(x0, x1), fmaxf(y0, y1)), fminf(fmaxf(z0, z1), tmax));
  tn = t0;
  return t0 <= t1 * 1.0000005f;  // relax for rounding; boxes are also padded on the host
}

__device__ __forceinline__ bool leaf(const TreeView& b, int ref, P3 o, P3 d, bool any, bool shadow, float& tmax,
                                     int& best, float2& uv, float tmin, int skip, P3 anchor, P3 travel) {
  int r = ~ref, s = r >> 4, n = r & 15;
  for (int k = s; k < s + n; ++k) {
    float4 a = __ldg(&b.tri[3 * k]), e2 = __ldg(&b.tri[3 * k + 2]);
    if (shadow && passesShadow(e2.w)) continue;
    float2 hit;
    float t = isect(mk(a), mk(__ldg(&b.tri[3 * k + 1])), mk(e2), o, d, hit, skip >= 0, anchor, travel);
    int i = __float_as_int(a.w);
    // Same result as the ascending linear scan: smallest t, ties to the lowest index.
    if (i != skip && t > tmin && (t < tmax || (t == tmax && i < best))) {
      tmax = t; best = i;
      if (any) return true;
      uv = hit;
    }
  }
  return false;
}

// shadow: a light visibility query, which passes through noshadow triangles (e2.w = -1).
__device__ inline int trace(const TreeView& b, P3 o, P3 d, float tmax, bool any, float& tout, float2& uv,
                            bool shadow = false, float tmin = 1e-4f, int skip = -1, P3 anchor = {}, P3 travel = {}) {
  int best = -1;  // with best=-1 an exact t==tmax tie is rejected, as in the linear scan
  P3 inv = mk(1.0f / d.x, 1.0f / d.y, 1.0f / d.z);
  int stack[64], sp = 0, nd = 0;
  for (;;) {
    float4 n0 = __ldg(&b.node[4 * nd]), n1 = __ldg(&b.node[4 * nd + 1]);
    float4 n2 = __ldg(&b.node[4 * nd + 2]), n3 = __ldg(&b.node[4 * nd + 3]);
    int r0 = __float_as_int(n0.w), r1 = __float_as_int(n1.w);
    float ta, tb;
    bool ha = slab(n0, n1, o, inv, tmax, ta), hb = slab(n2, n3, o, inv, tmax, tb);
    if (ha && r0 < 0) { if (leaf(b, r0, o, d, any, shadow, tmax, best, uv, tmin, skip, anchor, travel)) break; ha = false; }
    if (hb && r1 < 0) { if (leaf(b, r1, o, d, any, shadow, tmax, best, uv, tmin, skip, anchor, travel)) break; hb = false; }
    if (ha && hb) {
      if (tb < ta) { int t = r0; r0 = r1; r1 = t; }
      stack[sp++] = r1; nd = r0;
    } else if (ha) nd = r0;
    else if (hb) nd = r1;
    else if (sp) nd = stack[--sp];
    else break;
  }
  tout = tmax;
  return best;
}

// Local rays (Screen): nearest or any same-object hit before tmax, skipping one triangle.
__device__ inline int traceLocal(const TreeView& b, const int* objects, int object, int skip, P3 o, P3 d, bool any,
                                 float& tmax, float2& uv) {
  int best = -1;
  P3 inv = mk(1.0f / d.x, 1.0f / d.y, 1.0f / d.z);
  int stack[64], sp = 0, nd = 0;
  for (;;) {
    float4 n0 = __ldg(&b.node[4 * nd]), n1 = __ldg(&b.node[4 * nd + 1]);
    float4 n2 = __ldg(&b.node[4 * nd + 2]), n3 = __ldg(&b.node[4 * nd + 3]);
    int r[2] = {__float_as_int(n0.w), __float_as_int(n1.w)};
    float tn[2];
    bool h[2] = {slab(n0, n1, o, inv, tmax, tn[0]), slab(n2, n3, o, inv, tmax, tn[1])};
    for (int c = 0; c < 2; ++c) {
      if (!h[c] || r[c] >= 0) continue;
      h[c] = false;
      int ref = ~r[c], s = ref >> 4, n = ref & 15;
      for (int k = s; k < s + n; ++k) {
        float4 a = __ldg(&b.tri[3 * k]);
        if (localTest(objects, object, skip, __float_as_int(a.w), mk(a), mk(__ldg(&b.tri[3 * k + 1])),
                      mk(__ldg(&b.tri[3 * k + 2])), o, d, any, tmax, best, uv))
          return best;
      }
    }
    if (h[0] && h[1]) {
      int x = r[0], y = r[1];
      if (tn[1] < tn[0]) { x = r[1]; y = r[0]; }
      stack[sp++] = y; nd = x;
    } else if (h[0]) nd = r[0];
    else if (h[1]) nd = r[1];
    else if (sp) nd = stack[--sp];
    else break;
  }
  return best;
}
