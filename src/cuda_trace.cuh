#pragma once
#include "device_types.h"
#include <cuda_runtime.h>
#include <cstring>

struct TreeView { const float4* node; const float4* tri; };
// One module each (build.rs), so lazy loading JITs only the kernels a render launches:
// br_render's in cuda.cu and cuda_bvh.cu, br_render_grouped's in the *_grouped.cu twins.
void launch_bvh(Job job, const V* data, TreeView tree, float* acc, unsigned mask, bool clampHits);
void launch_grouped(Job job, const V* data, float* acc, unsigned mask, bool clampHits);
void launch_bvh_grouped(Job job, const V* data, TreeView tree, float* acc, unsigned mask, bool clampHits);

struct P3 { float x, y, z; };
__device__ __forceinline__ P3 mk(float x, float y, float z) { P3 r = {x, y, z}; return r; }
__device__ __forceinline__ P3 mk(V v) { return mk(v.x, v.y, v.z); }
__device__ __forceinline__ P3 operator+(P3 a, P3 b) { return mk(a.x + b.x, a.y + b.y, a.z + b.z); }
__device__ __forceinline__ P3 operator-(P3 a, P3 b) { return mk(a.x - b.x, a.y - b.y, a.z - b.z); }
__device__ __forceinline__ P3 operator*(P3 a, P3 b) { return mk(a.x * b.x, a.y * b.y, a.z * b.z); }
__device__ __forceinline__ P3 operator*(P3 a, float s) { return mk(a.x * s, a.y * s, a.z * s); }
__device__ __forceinline__ float dot(P3 a, P3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
__device__ __forceinline__ P3 cross(P3 a, P3 b) {
  return mk(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
}
__device__ __forceinline__ P3 norm(P3 a) { return a * rsqrtf(fmaxf(dot(a, a), 1e-30f)); }

__device__ __forceinline__ unsigned hash(unsigned x) {  // lowbias32
  x ^= x >> 16; x *= 0x7feb352dU; x ^= x >> 15; x *= 0x846ca68bU; x ^= x >> 16; return x;
}

// Scrambled Sobol sampler (CPU V3 port, 32-bit hashes for CUDA/Metal parity).
// Dimension pair d (0: pixel jitter, 1 + b: bounce b) of sample i is a point of
// the 2D Sobol (0,2)-sequence. Per pixel and pair, five hashes q0..q4: q2
// shuffles the sample index with a nested (Owen) permutation of its low bits,
// q3/q4 Owen-scramble the coordinates and q0/q1 apply a digital shift. Masking
// the shuffled index keeps the first 2^k samples on an aligned Sobol block, so
// each pair stays stratified across a pixel's samples.
__device__ __forceinline__ unsigned sobol1(unsigned i) {
  unsigned r = 0;
  for (unsigned v = 1u << 31; i; i >>= 1, v ^= v >> 1)
    if (i & 1) r ^= v;
  return r;
}
// Laine-Karras hash: each output bit depends only on that bit and lower bits.
__device__ __forceinline__ unsigned lk(unsigned x, unsigned seed) {
  x += seed;
  x ^= x * 0x6c50b47cu;
  x ^= x * 0xb82f1e52u;
  x ^= x * 0xc7afe638u;
  x ^= x * 0x8d22f6e6u;
  return x;
}
__device__ __forceinline__ unsigned owen(unsigned x, unsigned seed) { return __brev(lk(__brev(x), seed)); }
__device__ __forceinline__ unsigned sobolKey(unsigned seed, unsigned pix) { return hash(seed ^ hash(pix)); }
// Two coordinates in [0,1) (top 24 bits) for dimension pair d of sample i.
__device__ __forceinline__ void sobol2(unsigned key, unsigned mask, unsigned i, unsigned d, float& u, float& v) {
  unsigned q0 = hash(key ^ hash(5u * d + 1u)), q1 = hash(key ^ hash(5u * d + 2u));
  unsigned q2 = hash(key ^ hash(5u * d + 3u)), q3 = hash(key ^ hash(5u * d + 4u));
  unsigned q4 = hash(key ^ hash(5u * d + 5u));
  unsigned j = owen(i, q2) & mask;
  unsigned a = owen(__brev(j), q3) ^ q0, b = owen(sobol1(j), q4) ^ q1;
  u = (a >> 8) * (1.0f / 16777216.0f);
  v = (b >> 8) * (1.0f / 16777216.0f);
}

// Panel shadow queries only. Project along the dominant ray axis. Evaluate
// each edge in canonical order so both triangles use the same rounded
// determinant (up to sign), without expanding either across a real gap.
__device__ __forceinline__ float panelSide(P3 a, P3 b) {
    bool reverse = a.x > b.x || (a.x == b.x && a.y > b.y);
    P3 first = reverse ? b : a, last = reverse ? a : b;
    float value = first.x * last.y - first.y * last.x;
    return reverse ? -value : value;
}
__device__ __forceinline__ P3 panelPermute(P3 p, int axis) {
    if (axis == 0) return mk(p.y, p.z, p.x);
    if (axis == 1) return mk(p.z, p.x, p.y);
    return p;
}
__device__ __forceinline__ bool panelInside(P3 a, P3 b, P3 c, P3 o, P3 d) {
    int axis = fabsf(d.x) > fabsf(d.y) ? 0 : 1;
    if (fabsf(d.z) > fabsf(axis == 0 ? d.x : d.y)) axis = 2;
    d = panelPermute(d, axis);
    P3 shear = mk(d.x / d.z, d.y / d.z, 0.f);
    a = panelPermute(a - o, axis);
    b = panelPermute(b - o, axis);
    c = panelPermute(c - o, axis);
    a = a - shear * a.z;
    b = b - shear * b.z;
    c = c - shear * c.z;
    float u = panelSide(b,c), v = panelSide(c,a), w = panelSide(a,b);
    return ((u >= 0 && v >= 0 && w >= 0) || (u <= 0 && v <= 0 && w <= 0))
        && (u != 0 || v != 0 || w != 0);
}
// Moller-Trumbore, shared by both traversals. Returns t, or -1 when the triangle is missed.
__device__ __forceinline__ float isect(P3 a, P3 e1, P3 e2, P3 o, P3 d, float2& uv, bool panel = false, P3 anchor = {}, P3 travel = {}) {
  P3 p = cross(d, e2);
  float det = dot(e1, p);
  if (fabsf(det) < 1e-12f) return -1.0f;
  if (panel) {
    if (!panelInside(a - anchor, (a + e1) - anchor, (a + e2) - anchor, travel, d)) return -1.f;
    return dot(e2, cross(travel - (a - anchor), e1)) * (1.f / det);
  }
  float inv = 1.0f / det;
  P3 s = o - a;
  float u = dot(s, p) * inv;
  if (u < -1e-6f || u > 1.0f + 1e-6f) return -1.0f;  // tiny slack closes shared-edge cracks
  P3 q = cross(s, e1);
  float v = dot(d, q) * inv;
  if (v < -1e-6f || u + v > 1.0f + 1e-6f) return -1.0f;
  uv = make_float2(u, v);
  return dot(e2, q) * inv;
}

// e2.w of a noshadow special triangle (gpu.rs); ordinary bump indices are nonnegative. Light
// visibility queries (trace's shadow) skip these triangles; path and Screen rays do not.
__device__ __forceinline__ bool passesShadow(float e2w) { return __float_as_int(e2w) == -1; }

// Local-ray triangle test of the Screen base color: only triangles of one object,
// skipping one. Updates tmax/best/uv on a closer hit; returns true when any should stop.
__device__ __forceinline__ bool localTest(const int* objects, int object, int skip, int i, P3 a, P3 e1, P3 e2,
                                          P3 o, P3 d, bool any, float& tmax, int& best, float2& uv) {
  if (i == skip || objects[i] != object) return false;
  float2 hit;
  float t = isect(a, e1, e2, o, d, hit);
  if (t > 1e-4f && (t < tmax || (t == tmax && i < best))) {
    tmax = t; best = i; uv = hit;
    return any;
  }
  return false;
}

__device__ __forceinline__ float decodeSRGB(float c) {
  return c <= .04045f ? c/12.92f : powf((c+.055f)/1.055f, 2.4f);
}

#define BR_SHADER(...) __VA_ARGS__
#define BR_FN __device__ inline
#include "overlay.inc"
#include "screen.inc"
#define BR_VEC P3
#define BR_FRAME const V*
#define BR_GET(v) mk(v)
#define BR_NORM norm
#include "normal.inc"
#include "spot.inc"
#define BR_SHARP
#define BR_SEP
#include "principled.inc"
#undef BR_SEP
#undef BR_SHARP
// Bump gets a private copy of the noise, as in trace.metal.inc, so the overlay
// in sampleImage keeps its single caller and its codegen.
#define noiseStep bumpNoiseStep
#define gradient3 bumpGradient3
#define fade3 bumpFade3
#define noiseCoord bumpNoiseCoord
#define perlin3 bumpPerlin3
#define overlayAmount bumpOverlayAmount
#define overlayChannel bumpOverlayChannel
#include "overlay.inc"
#include "bump.inc"
#undef overlayChannel
#undef overlayAmount
#undef perlin3
#undef noiseCoord
#undef fade3
#undef gradient3
#undef noiseStep
#undef BR_NORM
#undef BR_GET
#undef BR_FRAME
#undef BR_VEC
#undef BR_FN
// Inlined into both kernels, the term contracted into different FMAs, so linear
// and BVH renders differed in the last bit. One out-of-line body keeps them equal.
static __device__ __noinline__ float bumpShadowingOnce(P3 ns, P3 n, P3 i) { return bumpShadowing(ns, n, i); }
static __device__ __noinline__ float spotOnce(const V* light, P3 ray) { return spotAttenuation(light, ray); }
#undef BR_SHADER
__device__ __forceinline__ P3 sampleImage(const V* pixels, const V* m, float2 hit) {
  int w = int(m[0].z), h = int(m[1].z);
  bool closest = m[2].z != 0;
  float u = m[0].x + (m[1].x-m[0].x)*hit.x + (m[2].x-m[0].x)*hit.y;
  float v = m[0].y + (m[1].y-m[0].y)*hit.x + (m[2].y-m[0].y)*hit.y;
  float x = (u-floorf(u))*w - (closest ? 0.f : .5f);
  float y = (v-floorf(v))*h - (closest ? 0.f : .5f);
  int flags = int(m[1].w);
  if (flags & 1) {
    x = fminf(w-1,fmaxf(0,u*w - (closest ? 0.f : .5f)));
    y = fminf(h-1,fmaxf(0,v*h - (closest ? 0.f : .5f)));
  }
  int i = int(floorf(x)), j = int(floorf(y));
  x -= i;
  y -= j;
  i = i < 0 ? w-1 : i == w ? 0 : i;
  j = j < 0 ? h-1 : j == h ? 0 : j;
  pixels += __float_as_int(m[0].w);
  P3 a = mk(pixels[j*w+i]);
  if (!closest) {
    int k = i+1 == w ? 0 : i+1, l = j+1 == h ? 0 : j+1;
    a = (a*(1-x) + mk(pixels[j*w+k])*x)*(1-y) +
        (mk(pixels[l*w+i])*(1-x) + mk(pixels[l*w+k])*x)*y;
  }
  if (m[2].w) a = mk(decodeSRGB(a.x),decodeSRGB(a.y),decodeSRGB(a.z));
  if (flags & 2) {
    P3 q = mk(m[3]) + (mk(m[4])-mk(m[3]))*hit.x + (mk(m[5])-mk(m[3]))*hit.y;
    float amount = overlayAmount(q.x,q.y,q.z,m[3].w,int(m[4].w),m[5].w);
    a = mk(overlayChannel(a.x,amount),overlayChannel(a.y,amount),overlayChannel(a.z,amount));
  }
  return a;
}

// Power heuristic weight of the strategy with density a against b (emitters.rs mis).
__device__ __forceinline__ float misPower(float a, float b) {
  if (!(a > 0.0f)) return 0.0f;
  float r = b / a;
  return 1.0f / (1.0f + r * r);
}
// Emitted radiance of triangle h at barycentrics uv (data[1].w: one float4 per triangle, emitters.rs):
// the radiance, or with a nonzero w (a one-based Map Range, negative when unclamped) Emission Color times
// the Map Range of the mr texel's blue channel. Out of line so BSDF hits and light samples share one body.
static __device__ __noinline__ P3 emittedAt(const V* data, const V* corners, int h, float2 uv) {
  V e = data[__float_as_int(data[1].w) + h];
  P3 le = mk(e);
  if (int k = __float_as_int(e.w)) {
    V m = corners[3 * (abs(k) - 1)];
    int pm = __float_as_int(data[__float_as_int(data[0].w) + h].z);
    float blue = sampleImage(data + __float_as_int(data[4].w), corners + 3 * (pm - 1), uv).z;
    float strength = m.z + (blue - m.x) / (m.y - m.x) * (m.w - m.z);
    if (k > 0) strength = fminf(fmaxf(strength, fminf(m.z, m.w)), fmaxf(m.z, m.w));
    le = le * strength;
  }
  return le;
}
// Area density of light-sampling triangle h, from the emitter table em (ascending triangles); 0 if absent.
__device__ __forceinline__ float emitterDensity(const V* em, int h) {
  int lo = 0, hi = __float_as_int(em[0].x) - 1;
  while (lo < hi) {
    int mid = (lo + hi) >> 1;
    if (__float_as_int(em[1 + mid].y) < h) lo = mid + 1; else hi = mid;
  }
  return __float_as_int(em[1 + lo].y) == h ? em[1 + lo].z : 0.0f;
}

// Homogeneous box media (medium.rs, contract v1). data[5] = {offset, count}, then per medium
// {min, g} {max, alpha} {sigma_s, mean sigma_s} {sigma_t, mean sigma_t} (gpu.rs). With no media
// count is 0 and shade skips every medium branch.
__device__ __forceinline__ bool clipAxis(float o, float d, float lo, float hi, float& t0, float& t1) {
  if (d == 0.0f) return lo <= o && o <= hi;
  float a = (lo - o) / d, b = (hi - o) / d;
  t0 = fmaxf(t0, fminf(a, b));
  t1 = fminf(t1, fmaxf(a, b));
  return true;
}
// The part [t0, t1] of [0, tend] where o + t d lies in the closed box m, if it has positive length.
__device__ __forceinline__ bool clipMedium(const V* m, P3 o, P3 d, float tend, float& t0, float& t1) {
  t0 = 0.0f; t1 = tend;
  return clipAxis(o.x, d.x, m[0].x, m[1].x, t0, t1) && clipAxis(o.y, d.y, m[0].y, m[1].y, t0, t1) &&
         clipAxis(o.z, d.z, m[0].z, m[1].z, t0, t1) && t0 < t1;
}
// Beer-Lambert transmittance along o + t d, t in [0, tend] (tend may be infinite): every medium adds
// its extinction times its clipped length. Out of line, so scenes without media keep the default code.
static __device__ __noinline__ P3 transmittance(const V* media, int nm, P3 o, P3 d, float tend) {
  P3 tau = mk(0, 0, 0);
  for (int i = 0; i < nm; ++i) {
    const V* m = media + 4 * i;
    float a, b;
    if (clipMedium(m, o, d, tend, a, b)) tau = tau + mk(m[3]) * (b - a);
  }
  return mk(expf(-tau.x), expf(-tau.y), expf(-tau.z));
}
// f attenuated by tr, a channel with tr exactly 0 giving 0: a light sealed off by an opaque medium adds
// nothing even when its term is infinite (inf * 0 would be NaN).
__device__ __forceinline__ P3 attenuate(P3 f, P3 tr) {
  return mk(tr.x > 0.0f ? f.x * tr.x : 0.0f, tr.y > 0.0f ? f.y * tr.y : 0.0f, tr.z > 0.0f ? f.z * tr.z : 0.0f);
}
// A light term at or above 2^115 (or inf or NaN) takes its own shadow ray: no finite pdf represents an
// infinite term, and a picked term must leave room for the 1/p <= 2^9 of the grouped estimate. Its
// contribution is then an exact product, so a term too large for float only before attenuation still
// comes out finite, and a channel with T = 0 gives 0.
__device__ __forceinline__ bool hugeTerm(P3 f) {
  float w = fmaxf(fabsf(f.x), fmaxf(fabsf(f.y), fabsf(f.z)));
  return !(isfinite(f.x) && isfinite(f.y) && isfinite(f.z)) || w >= 0x1p115f;
}
// a b c d of nonnegative factors with a single rounding: mantissas and exponents are multiplied and
// summed separately, so no partial product overflows or underflows. A factor 0 (or NaN) gives 0.
// scale: a further factor 2^scale.
__device__ __forceinline__ float exactProduct(float a, float b, float c, float d, int scale = 0) {
  if (!(a > 0.0f && b > 0.0f && c > 0.0f && d > 0.0f)) return 0.0f;
  float xs[4] = {a, b, c, d}, m = 1.0f;
  int e = scale;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    unsigned u = __float_as_uint(xs[k]);
    if (!(u >> 23)) {  // subnormal: scale into the normal range first
      u = __float_as_uint(xs[k] * 16777216.0f);
      e -= 24;
    }
    e += (int)(u >> 23) - 126;  // xs[k] = mantissa in [0.5, 1) times 2^((u >> 23) - 126)
    m *= __uint_as_float((u & 0x007fffffu) | 0x3f000000u);
  }
  unsigned u = __float_as_uint(m);
  int x = (int)(u >> 23) + e;
  if (x >= 255) return __uint_as_float(0x7f800000u);
  return x <= 0 ? 0.0f : __uint_as_float((u & 0x807fffffu) | ((unsigned)x << 23));
}
__device__ __forceinline__ P3 exactProduct(P3 a, P3 b, float c, P3 d) {
  return mk(exactProduct(a.x, b.x, c, d.x), exactProduct(a.y, b.y, c, d.y), exactProduct(a.z, b.z, c, d.z));
}
// The pixel belongs to this thread. Divert huge Principled terms before
// narrowing them to the per-path float sum. Each input must be finite.
// A zero throughput or transmittance contributes zero.
// Each healthy lane keeps its ordinary float expression, including its
// original accumulator (panel term or L). A diverted lane keeps its old
// accumulator here because its contribution has already gone to dst.
static __device__ __noinline__ P3 addWidePrincipled(float* acc, int pix, P3 a, P3 power, float g, P3 tr,
                                                   P3 test, P3 prior, P3 next) {
  double* dst = reinterpret_cast<double*>(acc) + 3 * pix;
  if (!(fabsf(test.x) < 0x1p115f)) {
    dst[0] += double(a.x) * power.x * g * tr.x;
    next.x = prior.x;
  }
  if (!(fabsf(test.y) < 0x1p115f)) {
    dst[1] += double(a.y) * power.y * g * tr.y;
    next.y = prior.y;
  }
  if (!(fabsf(test.z) < 0x1p115f)) {
    dst[2] += double(a.z) * power.z * g * tr.z;
    next.z = prior.z;
  }
  return next;
}
// a b d / pdf as one exact product: 1/pdf enters as the reciprocal of pdf's mantissa and a power of two, so
// neither it nor a partial product such as sigma_s * sum / pdf overflows before d (the camera transmittance)
// brings the in-scatter estimate back into range.
__device__ __forceinline__ P3 exactQuotient(P3 a, P3 b, P3 d, float pdf) {
  if (!(pdf > 0.0f)) return mk(0, 0, 0);
  unsigned u = __float_as_uint(pdf);
  int e = 0;
  if (!(u >> 23)) {  // subnormal
    u = __float_as_uint(pdf * 16777216.0f);
    e = 24;
  }
  float inv = 1.0f / __uint_as_float((u & 0x007fffffu) | 0x3f800000u);  // 1 / mantissa, in (0.5, 1]
  int scale = 127 - (int)(u >> 23) + e;
  return mk(exactProduct(a.x, b.x, inv, d.x, scale), exactProduct(a.y, b.y, inv, d.y, scale),
            exactProduct(a.z, b.z, inv, d.z, scale));
}
// Draine(g, alpha) phase of medium m, normalised over the sphere; Henyey-Greenstein for alpha = 0.
// mu = dot(direction of travel, direction to the light).
__device__ __forceinline__ float phaseDraine(const V* m, float mu) {
  float g = m[0].w, alpha = m[1].w, den = 1.0f + g * g - 2.0f * g * mu;
  float hg = (1.0f - g * g) / (12.5663706144f * den * sqrtf(den));
  return hg * (1.0f + alpha * mu * mu) / (1.0f + alpha * (1.0f + 2.0f * g * g) / 3.0f);
}
// Selection weight W_i of medium m on [0, tend] (medium.rs sample) and its clipped interval.
__device__ __forceinline__ float scatterWeight(const V* m, P3 o, P3 d, float tend, float& a, float& b) {
  float s = m[2].w;
  if (!(s > 0.0f) || !clipMedium(m, o, d, tend, a, b)) return 0.0f;
  float l = b - a, k = m[3].w;
  return k * l < 1e-6f ? s * l : s / k * -expm1f(-k * l);
}

// Any-hit shadow test from a scatter point. Out of line, so inScatter holds no traversal of its own.
template<class Scene>
static __device__ __noinline__ bool occluded(Scene scene, P3 o, P3 d, float tmax) {
  float ts;
  float2 uv;
  return trace(scene, o, d, tmax, true, ts, uv, true) >= 0;
}

// Direct single scattering of the analytic lights along o + t d, t in [0, tend], without the path
// throughput (render.rs in_scatter): one distance with Sobol pair 0x10000000 + b, then every light
// without novolume (light[4].w = 1), shadow-tested from the scatter point and attenuated over its
// full distance. Area points use pair 0x08000000 + dim, dim stepping as in the surface loop and
// advancing for novolume lights too. Grouped: each group of four shadow-traces one light picked as
// in shade, by its unattenuated, unshadowed term, with its own hash so no pick is shared.
template<class Scene, bool Grouped>
static __device__ __noinline__ P3 inScatter(Scene scene, Job job, const V* lit, const V* media, int nm, P3 o, P3 d,
                                            float tend, unsigned key, unsigned mask, int s, int b, int pix) {
  float total = 0, a, c;
  for (int i = 0; i < nm; ++i) total += scatterWeight(media + 4 * i, o, d, tend, a, c);
  if (!(total > 0.0f && isfinite(total))) return mk(0, 0, 0);
  float u, v;
  sobol2(key, mask, (unsigned)s, 0x10000000u + (unsigned)b, u, v);
  // First medium whose running weight exceeds u * total, else the last positive one.
  int pick = 0;
  float run = 0, wp = 0, ap = 0, bp = 0;
  for (int i = 0; i < nm; ++i) {
    float w = scatterWeight(media + 4 * i, o, d, tend, a, c);
    if (w > 0.0f) {
      pick = i; wp = w; ap = a; bp = c;
      run += w;
      if (u * total < run) break;
    }
  }
  const V* m = media + 4 * pick;
  float l = bp - ap, k = m[3].w, t, q;
  if (k * l < 1e-6f) {
    t = ap + v * l;
    q = 1.0f / l;
  } else {
    float e = expm1f(-k * l);
    t = fminf(fmaxf(ap - log1pf(v * e) / k, ap), bp);
    q = k * expf(-k * (t - ap)) / -e;
  }
  float pdf = wp / total * q;
  P3 x = o + d * t, sum = mk(0, 0, 0);
  unsigned dim = 129u + (unsigned)b;
  // Unshadowed, unattenuated term f = power * q of `light` at x (render.rs in_scatter), its area point
  // drawn with pair 0x08000000 + dm. False when it cannot contribute: novolume (light[4].w = 1) or no
  // geometry.
  auto term = [&](const V* light, unsigned dm, P3& wl, float& dist, P3& f, float& q) {
    P3 tl = mk(light[0]) - x;
    bool spot = light[0].w == 3, area = light[0].w && !spot;
    if (area) {
      float lu, lv;
      sobol2(key, mask, (unsigned)s, 0x08000000u + dm, lu, lv);
      float ox = lu - .5f, oy = lv - .5f;
      if (light[0].w == 2) {
        float radius = .5f * sqrtf(lu), angle = 6.28318530718f * lv;
        ox = radius * __cosf(angle);
        oy = radius * __sinf(angle);
      }
      tl = tl + mk(light[2]) * ox + mk(light[3]) * oy;
    }
    if (light[4].w != 0.0f) return false;
    float d2 = dot(tl, tl);
    dist = sqrtf(d2);
    wl = tl * (1.0f / dist);
    float g = area ? fmaxf(0.0f, dot(mk(light[4]), wl)) : spot ? spotOnce(light, wl * -1.0f) : 1.0f;
    if (!(d2 > 0.0f && isfinite(d2) && g > 0.0f)) return false;
    q = g * phaseDraine(m, dot(d, wl)) / d2;
    f = mk(light[1]) * q;
    return true;
  };
  // Area and ellipse lights advance the pair by 128 whether or not they contribute.
  auto step = [](const V* light) { return light[0].w != 0.0f && light[0].w != 3.0f ? 128u : 0u; };
  if constexpr (!Grouped) {
    for (int j = 0; j < job.nlight; ++j) {
      const V* light = lit + 5 * j;
      P3 wl, f;
      float dist, q;
      bool ok = term(light, dim, wl, dist, f, q);
      dim += step(light);
      if (!ok || occluded(scene, x, wl, dist * (1.0f - 1e-4f))) continue;
      P3 tr = transmittance(media, nm, x, wl, dist);
      sum = sum + (hugeTerm(f) ? exactProduct(mk(light[1]), tr, q, mk(1, 1, 1)) : attenuate(f, tr));
    }
  } else {
    // Two passes per group keep only the four weights live: the picked member's term is evaluated
    // again from its own pair, which reproduces it exactly.
    unsigned ikey = hash(hash(hash((unsigned)job.seed ^ 0x9e3779b9u) ^ (unsigned)pix) ^ hash((unsigned)s ^ 0x85ebca6bu));
    ikey = hash(ikey ^ hash(0x27d4eb2fu + (unsigned)b));
    for (int g = 0; 4 * g < job.nlight; ++g) {
      unsigned dim0 = dim;
      float w[4], wmax = 0;
      bool pos[4];
      int npos = 0;
#pragma unroll 1
      for (int j = 0; j < 4; ++j) {
        pos[j] = false;
        int li = 4 * g + j;
        if (li >= job.nlight) continue;
        const V* light = lit + 5 * li;
        P3 wl, f;
        float dist, q;
        bool ok = term(light, dim, wl, dist, f, q);
        dim += step(light);
        if (!ok) continue;
        if (hugeTerm(f)) {
          if (!occluded(scene, x, wl, dist * (1.0f - 1e-4f)))
            sum = sum + exactProduct(mk(light[1]), transmittance(media, nm, x, wl, dist), q, mk(1, 1, 1));
          continue;
        }
        w[j] = fmaxf(fabsf(f.x), fmaxf(fabsf(f.y), fabsf(f.z)));
        if (w[j] > 0.0f) { pos[j] = true; ++npos; wmax = fmaxf(wmax, w[j]); }
      }
      if (!npos) continue;
      float wsum = 0;
#pragma unroll 1
      for (int j = 0; j < 4; ++j)
        if (pos[j]) { w[j] /= wmax; wsum += w[j]; }
      const float e = 1.0f / 32.0f;
      float share = e * wsum / npos, tot = 0;
#pragma unroll 1
      for (int j = 0; j < 4; ++j)
        if (pos[j]) { w[j] = (1.0f - e) * w[j] + share; tot += w[j]; }
      float r = (hash(ikey ^ hash(0xc2b2ae35u ^ (unsigned)g)) >> 8) * (1.0f / 16777216.0f) * tot;
      int k = 0;
      unsigned dk = dim0, dj = dim0;
      float qk = 1, runw = 0;
      bool picked = false;
#pragma unroll 1
      for (int j = 0; j < 4; ++j) {
        if (picked || 4 * g + j >= job.nlight) continue;
        if (pos[j]) {
          runw += w[j];
          k = j; dk = dj; qk = w[j];
          picked = r < runw;
        }
        dj += step(lit + 5 * (4 * g + j));
      }
      P3 wk, fk;
      float distk, q;
      term(lit + 5 * (4 * g + k), dk, wk, distk, fk, q);
      if (occluded(scene, x, wk, distk * (1.0f - 1e-4f))) continue;
      // Attenuate before dividing by the pick probability.
      sum = sum + attenuate(fk, transmittance(media, nm, x, wk, distk)) * (tot / qk);
    }
  }
  if (sum.x == 0.0f && sum.y == 0.0f && sum.z == 0.0f) return sum;
  return exactQuotient(mk(m[2]), sum, transmittance(media, nm, o, d, t), pdf);
}

static __device__ __forceinline__ P3 capHit(P3 rgb, float cap) {
  if (!(cap > 0.f)) return rgb;
  // The largest limit is 1e12. A power-of-two rescale still leaves the
  // clamp active and keeps the channel sum and its reciprocal in range.
  if (fmaxf(rgb.x, fmaxf(rgb.y, rgb.z)) > 1e35f) rgb = rgb * 0x1p-64f;
  float mean = (rgb.x + rgb.y + rgb.z) / 3.f;
  return mean > cap ? rgb * (cap / mean) : rgb;
}

// Lights hit directly by the segment o + t d, t in (0, tend), that follows a glass event (shade).
// event is the light visibility bit (light[3].w, gpu.rs) that disables the event: 1 noglossy for a
// reflection, 2 notransmission for a transmission. Each hit adds its radiance times the media
// transmittance from o to the light. The lights neither block nor end the path; spots are never hit.
// Rectangle and ellipse: power / (pi area) (power already holds the 1/pi) seen from the front
// (dot(d, back) > 0). Full-width axes u, v may be skewed, so the local coordinates are solved with
// cross products. Point with radius R = power.w > 0: a disk of radius R at the center facing o
// (normal toward center - o), intensity / (pi R^2).
// Apply throughput before each active clamp. With the clamp off, the caller weights the sum.
template<bool ClampHits>
static __device__ __noinline__ P3 glassLightHits(const V* lit, int nlight, const V* media, int nm, P3 o, P3 d,
                                                 float tend, int event, P3 T, float cap) {
  P3 sum = mk(0, 0, 0);
  for (int j = 0; j < nlight; ++j) {
    const V* light = lit + 5 * j;
    float kind = light[0].w;
    if (kind == 3.0f || (int(light[3].w) & event)) continue;
    if (kind == 0.0f) {
      float r = light[1].w;
      if (!(r > 0.0f)) continue;
      P3 c = mk(light[0]) - o;
      float c2 = dot(c, c);
      if (!(c2 > 0.0f)) continue;  // origin at the center: no disk orientation
      float dist = sqrtf(c2), facing = dot(d, c) / dist;
      if (!(facing > 0.0f)) continue;
      float t = dist / facing;
      if (!(t > 0.0f && t < tend)) continue;
      P3 w = d * t - c;
      if (!(dot(w, w) <= r * r)) continue;
      P3 le = mk(light[1]) * (1.0f / (3.14159265359f * r * r));
      if (nm) le = attenuate(le, transmittance(media, nm, o, d, t));
      sum = sum + (ClampHits && cap > 0.f ? capHit(T * le, cap) : le);
      continue;
    }
    P3 back = mk(light[4]), u = mk(light[2]), v = mk(light[3]), nn = cross(u, v);
    float cd = dot(d, back), nn2 = dot(nn, nn);
    if (!(cd > 0.0f) || !(nn2 > 0.0f)) continue;
    float t = dot(mk(light[0]) - o, back) / cd;
    if (!(t > 0.0f && t < tend)) continue;
    P3 q = o + d * t - mk(light[0]);
    float x = dot(cross(q, v), nn) / nn2, y = dot(cross(u, q), nn) / nn2;
    bool inside = kind == 2.0f ? x * x + y * y <= .25f : fabsf(x) <= .5f && fabsf(y) <= .5f;
    if (!inside) continue;
    float area = sqrtf(nn2) * (kind == 2.0f ? .785398163397f : 1.0f);
    P3 le = mk(light[1]) * (1.0f / area);
    if (nm) le = attenuate(le, transmittance(media, nm, o, d, t));
    sum = sum + (ClampHits && cap > 0.f ? capHit(T * le, cap) : le);
  }
  return sum;
}

// Solid-angle sampling of rectangle lights at Lambert vertices (render.rs rect_solid_angle): float32 only,
// no lambdas or fast intrinsics, so it ports to Metal line for line. Geometry is relative to the vertex.
__device__ __forceinline__ float rectLen(P3 a) { return sqrtf(dot(a, a)); }
// Interior angle between the planes with unit normals a and b, atan2 form (stable near 0 and pi).
__device__ __forceinline__ float rectAngle(P3 a, P3 b) { return atan2f(rectLen(cross(a, b)), -dot(a, b)); }
// Solid angle of the triangle a b c seen from the origin (Van Oosterom and Strackee 1983): no cancellation
// for small triangles, unlike a sum of spherical angles minus 2 pi.
__device__ __forceinline__ float rectTriangle(P3 a, P3 b, P3 c) {
  float la = rectLen(a), lb = rectLen(b), lc = rectLen(c);
  float den = la * lb * lc + dot(a, b) * lc + dot(a, c) * lb + dot(b, c) * la;
  return 2.0f * atan2f(fabsf(dot(a, cross(b, c))), den);
}
// Uniform solid-angle sample (Urena, Fajardo and King 2013) for the Sobol pair (u, v) area sampling would use.
// tl gets the offset from p to the sampled point and ratio = omega / |U x V|. False, from p and the light alone
// (never from u, v), keeps the area path: edges not at a right angle (|cos| > 1e-5, float32 export rounding is
// about 1e-7), zero or non-finite edges, p within 1e-5 of the light's size of its plane, or omega below 1e-2 sr
// (the float32 sample map's absolute error, about 5e-6, then stays under 5e-4 of the light's extent).
static __device__ __noinline__ bool rectSolidAngle(const V* light, P3 p, float u, float v, P3& tl, float& ratio) {
  P3 eu = mk(light[2]), ev = mk(light[3]);
  float exl = rectLen(eu), vl = rectLen(ev);
  if (!(exl > 0.0f && vl > 0.0f) || !isfinite(exl * vl)) return false;
  P3 x = eu * (1.0f / exl);
  float along = dot(x, ev);
  if (!(fabsf(along) <= 1e-5f * vl)) return false;
  P3 vp = ev - x * along;
  float eyl = rectLen(vp);
  P3 y = vp * (1.0f / eyl), z = cross(x, y);
  P3 d = (mk(light[0]) - p) - eu * 0.5f - ev * 0.5f;
  float z0 = dot(d, z);
  if (z0 > 0.0f) { z = z * -1.0f; z0 = -z0; }
  if (!(z0 < -1e-5f * (exl + eyl))) return false;
  float x0 = dot(d, x), y0 = dot(d, y), x1 = x0 + exl, y1 = y0 + eyl;
  P3 v00 = mk(x0, y0, z0), v10 = mk(x1, y0, z0), v11 = mk(x1, y1, z0), v01 = mk(x0, y1, z0);
  float omega = rectTriangle(v00, v10, v11) + rectTriangle(v00, v11, v01);
  if (!(omega > 1e-2f) || !isfinite(omega)) return false;
  P3 n0 = norm(cross(v00, v10)), n2 = norm(cross(v11, v01)), n3 = norm(cross(v01, v00));
  float k = 6.28318530718f - rectAngle(n2, n3) - rectAngle(n3, n0);
  float b0 = n0.z, b1 = n2.z, au = u * omega + k, sa = sinf(au), ca = cosf(au);
  // cos of the sampled azimuth: the paper's sign(f)/sqrt(f^2 + b0^2), f = (cos b0 - b1)/sin, without the division.
  float num = ca * b0 - b1, den = sqrtf(num * num + b0 * b0 * sa * sa);
  float cu = den > 0.0f ? fminf(1.0f, fmaxf(-1.0f, copysignf(1.0f, num) * sa / den)) : 0.0f;
  float sc = sqrtf(fmaxf(0.0f, (1.0f - cu) * (1.0f + cu)));
  float xu = sc > 0.0f ? -(cu * z0) / sc : cu > 0.0f ? x1 : x0;
  xu = isnan(xu) ? x0 : fminf(x1, fmaxf(x0, xu));
  float dd = sqrtf(xu * xu + z0 * z0);
  float h0 = y0 / sqrtf(dd * dd + y0 * y0), h1 = y1 / sqrtf(dd * dd + y1 * y1), hv = h0 + v * (h1 - h0);
  float q = (1.0f - hv) * (1.0f + hv);
  float yv = q > 1e-12f ? hv * dd / sqrtf(q) : hv < 0.0f ? y0 : y1;
  yv = isnan(yv) ? y0 : fminf(y1, fmaxf(y0, yv));
  tl = x * xu + y * yv + z * z0;
  ratio = omega / (exl * eyl);
  return true;
}

// Light tree selection probabilities p0, p1 of at most two point lights at p with normal n
// (hit_clamp tree, scene.rs PointClamp): mean RGB power * max(0, n.l) / d^2 before any shadow
// test, so blocked lights keep their mass. One light is always picked; zero or non-finite total
// importance picks none. Double precision keeps tiny and huge weights from under- or overflowing.
static __device__ __noinline__ void treePmf(const V* lit, int nlight, P3 p, P3 n, float& p0, float& p1) {
  p0 = p1 = 0.0f;
  if (nlight == 1) { p0 = 1.0f; return; }
  double w[2] = {0.0, 0.0};
  for (int j = 0; j < 2 && j < nlight; ++j) {
    const V* light = lit + 5 * j;
    double vx = (double)light[0].x - p.x, vy = (double)light[0].y - p.y, vz = (double)light[0].z - p.z;
    double r2 = vx * vx + vy * vy + vz * vz;
    if (!(r2 > 0.0)) continue;
    double power = ((double)light[1].x + light[1].y + light[1].z) / 3.0;
    double cosine = (n.x * vx + n.y * vy + n.z * vz) / sqrt(r2);
    w[j] = power * fmax(cosine, 0.0) / r2;
  }
  double total = w[0] + w[1];
  if (total > 0.0 && isfinite(total)) { p0 = (float)(w[0] / total); p1 = (float)(w[1] / total); }
}

// Point light, spot or area light `light` seen from p for the grouped loop, the exhaustive
// loop's body in shade up to its shadow ray; keep the two in step. The exhaustive loop keeps
// its own copy because routing it through this helper changes NVVM's inlining and control flow
// in the default kernels. An area light takes Sobol pair dim and advances it
// by 128, even when it is then masked. Returns false when the light cannot contribute;
// otherwise the unit direction wl, distance, squared distance and every geometric factor in c
// (n.wl, emitter facing, spot cone, bump shadowing).
__device__ __forceinline__ bool lightGeometry(const V* light, P3 p, P3 n, P3 ng, P3 ns, int index, bool mapped,
                                              unsigned key, unsigned mask, int s, unsigned& dim, P3& wl,
                                              float& dist, float& d2, float& c) {
  P3 tl = mk(light[0]) - p;
  bool spot = light[0].w == 3, area = light[0].w && !spot;
  if (area) {
    float u, v;
    sobol2(key, mask, s, dim, u, v);
    dim += 128u;
    float x = u - .5f, y = v - .5f;
    if (light[0].w == 2) {
      float radius = .5f * sqrtf(u), angle = 6.28318530718f * v;
      x = radius * __cosf(angle);
      y = radius * __sinf(angle);
    }
    tl = tl + mk(light[2]) * x + mk(light[3]) * y;
  }
  d2 = dot(tl, tl), dist = sqrtf(d2);
  wl = tl * (1.0f / dist);
  c = dot(n, wl);
  if (area) c *= fmaxf(0.0f, dot(mk(light[4]), wl));
  if (spot && c > 0.0f) c *= spotOnce(light, wl * -1.0f);
  if (c <= 0.0f || d2 <= 0.0f || ((index || mapped) && dot(ng, wl) <= 0)) return false;
  if (mapped && (c *= bumpShadowingOnce(ns, n, wl)) <= 0.0f) return false;
  return true;
}

// Grouped = false: every light that passes its masks gets a shadow ray (br_render).
// Grouped = true (br_render_grouped): lights are taken in fixed groups of four in scene order,
// the last possibly partial. Every member is drawn and masked exactly as above and its
// unoccluded contribution f_j is evaluated. Among the members with finite, nonzero f_j, one is
// shadow-traced, picked with p_j = q_j / sum(q), q_j = (1 - e) w_j + e mean(w),
// w_j = max(|f_j.r|, |f_j.g|, |f_j.b|) / max_i w_i, e = 1/32, and L += V_k f_k / p_k. Every
// such contributor, signed ones included, keeps p_j >= e / 4, so the estimate is unbiased for
// the exhaustive sum. A member with an inf or NaN f_j gets its own shadow ray, as in br_render.
// The pick uses a hash keyed by seed, pixel, sample, bounce and group, so no Sobol dimension
// moves: camera, area, Screen, emitter and BSDF draws match br_render.
template<class Scene, bool Grouped, bool ClampHits>
__device__ __forceinline__ void shade(Scene scene, Job job, const V* data, float* acc, int s, unsigned mask) {
  int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= job.width || y >= job.height) return;
  int pix = y * job.width + x;
  unsigned key = sobolKey((unsigned)job.seed, (unsigned)pix);
  float jx, jy;
  sobol2(key, mask, (unsigned)s, 0u, jx, jy);
  const V* tri = data + 6;
  const V* lit = data + 6 + 4 * job.ntri;
  const V* media = data + __float_as_int(data[5].x);
  int nm = __float_as_int(data[5].y);  // 0: no media, every medium branch is skipped
  const V* corners = lit + 5 * job.nlight;
  P3 eye = mk(data[0]), fw = mk(data[1]), rt = mk(data[2]), up = mk(data[3]), world = mk(data[4]);
  float sx = 2.0f * (x + jx) / job.width - 1.0f, sy = 2.0f * (y + jy) / job.height - 1.0f;
  P3 o = eye, d = norm(fw + rt * sx + up * sy), T = mk(1, 1, 1), L = mk(0, 0, 0);
  // Cycles compact differentials: dP starts at 0 and dD averages the
  // normalized direction changes over one pixel step in x and y.
  P3 c = fw + rt * sx + up * sy, ex = norm(c + rt * (2.0f / job.width)) - d, ey = norm(c + up * (2.0f / job.height)) - d;
  float rayDP = 0, rayDD = .5f * (sqrtf(dot(ex, ex)) + sqrtf(dot(ey, ey)));
  const float invPi = 0.31830988618f;
  // Light-sampled emitters (data[2].w, emitters.rs): {count} then {cdf, triangle, area density}
  // each, cdf on the 2^-24 grid of sobol2, so each step is the exact selection probability.
  const V* em = __float_as_int(data[2].w) ? data + __float_as_int(data[2].w) : nullptr;
  float bsdfPdf = 0;  // solid-angle pdf of the BSDF sample that produced d (b > 0)
  bool noMis = false;  // d left a portal: the next emitter hit keeps full weight, as a camera ray
  int limits = ClampHits ? __float_as_int(data[5].w) : 0;
  // data[limits].z (gpu.rs): 0 hit clamp only, 1 uniform, 2 tree point clamp (br_render only).
  int pointMode = limits && !Grouped ? int(data[limits].z) : 0;
  int portals = 0;
  int glassRay = 0;  // d left a glass reflection (1) or transmission (2): this segment alone hits lights
  int diffuseDepth = 0;  // sampled diffuse lobes so far (image emission strength)
  for (int b = 0;; ++b) {
    float cap = limits ? (b - portals > 1 ? data[limits].y : data[limits].x) : 0.f;
    float t;
    float2 uv;
    int h = trace(scene, o, d, 3.0e38f, false, t, uv);
    if (glassRay) {
      P3 hits = glassLightHits<ClampHits>(lit, job.nlight, media, nm, o, d, h < 0 ? INFINITY : t, glassRay, T, cap);
      L = L + (cap > 0.f ? hits : T * hits);
      glassRay = 0;
    }
    if (nm) {
      // The segment to the hit, or to infinity on escape: single scattering while surface NEE
      // would still run, with the throughput before the segment, then its extinction.
      float tend = h < 0 ? INFINITY : t;
      if (b < job.depth) L = L + T * inScatter<Scene, Grouped>(scene, job, lit, media, nm, o, d, tend, key, mask, s, b, pix);
      T = T * transmittance(media, nm, o, d, tend);
      if (!(fmaxf(T.x, fmaxf(T.y, T.z)) > 0.0f)) break;  // opaque: nothing further can add light
    }
    if (h < 0) { L = L + capHit(T * world, cap); break; }  // escape, incl. the ray after the last bounce
    // Special materials (gpu.rs): color.w is the negated one-based triplet index of their record,
    // read before any smooth-normal lookup. Image emission ends the path with rgb^2 times
    // max(floor, bias + scale * diffuse depth). A portal moves the hit by a constant offset with
    // the same direction, tints T and takes one bounce of depth, without scattering.
    // Glass (sp.w = 3) reflects or refracts as a smooth dielectric, below.
    if (int sk = __float_as_int(tri[4 * h + 3].w); sk < 0) {
      V sp = corners[3 * (-sk - 1)];
      if (sp.w == 2.0f) {
        int im = __float_as_int(tri[4 * h].w);
        P3 rgb = sampleImage(data + __float_as_int(data[4].w), corners + 3 * (im - 1), uv);
        L = L + capHit(T * (rgb * rgb) * fmaxf(sp.z, sp.y + sp.x * (float)diffuseDepth), cap);
        break;
      }
      if (b >= job.depth) break;
      rayDP += t * rayDD;
      if (sp.w == 3.0f) {
        // Smooth glass (sp = {ior, principled, 0, 3}): one depth step, no NEE, no diffuse depth.
        // Winding decides entering (eta = 1/ior) or exiting (eta = ior). The unit smooth normal
        // (e1.w) is aligned with the geometric normal facing d; if d or the outgoing direction
        // lies in the wrong hemisphere, the same sample is redone with the geometric normal.
        P3 gn = norm(cross(mk(tri[4 * h + 1]), mk(tri[4 * h + 2])));
        bool enter = dot(d, gn) < 0.0f;
        P3 ng = enter ? gn : gn * -1.0f;  // faces the incoming ray
        float ior = sp.x, eta = enter ? 1.0f / ior : ior, r1, r2;
        sobol2(key, mask, (unsigned)s, 1u + (unsigned)b, r1, r2);
        P3 n = ng;
        if (int gi = __float_as_int(tri[4 * h + 1].w); gi > 0) {
          const V* gs = corners + 3 * (gi - 1);
          P3 q = mk(gs[0]) * (1 - uv.x - uv.y) + mk(gs[1]) * uv.x + mk(gs[2]) * uv.y;
          if (dot(q, q) > 1e-12f) {
            n = norm(q);
            if (dot(n, ng) < 0.0f) n = n * -1.0f;
            if (!(dot(d, n) < 0.0f)) n = ng;
          }
        }
        P3 wi = d;
        bool reflect = false;
        for (int pass = 0; pass < 2; ++pass) {
          float ci = -dot(d, n);
          if (ior == 1.0f) {  // index matched: exactly straight, grazing included
            wi = d;
            reflect = false;
          } else {
            float s2 = eta * eta * fmaxf(0.0f, 1.0f - ci * ci), F = 1.0f, ct = 0.0f;
            if (s2 < 1.0f) {  // otherwise total internal reflection
              ct = sqrtf(1.0f - s2);
              float rs = (eta * ci - ct) / (eta * ci + ct), rp = (ci - eta * ct) / (ci + eta * ct);
              F = .5f * (rs * rs + rp * rp);
            }
            reflect = !(r1 >= F);
            wi = norm(reflect ? d + n * (2.0f * ci) : d * eta + n * (eta * ci - ct));
          }
          float side = dot(wi, ng);
          if ((reflect ? side > 0.0f : side < 0.0f) || (n.x == ng.x && n.y == ng.y && n.z == ng.z)) break;
          n = ng;
        }
        // Glass BSDF tints both lobes; Principled glass (sp.y = 1, sqrt(base) packed) reflects white.
        if (!(reflect && sp.y != 0.0f)) T = T * mk(tri[4 * h + 3]);
        if (!(fmaxf(T.x, fmaxf(T.y, T.z)) > 0.0f)) break;
        o = o + d * t + ng * (reflect ? 1e-4f : -1e-4f);
        d = wi;
        noMis = true;
        glassRay = reflect ? 1 : 2;
        continue;
      }
      T = T * mk(tri[4 * h + 3]);
      if (!(fmaxf(T.x, fmaxf(T.y, T.z)) > 0.0f)) break;
      ++portals;
      o = o + d * t + mk(sp);
      noMis = true;
      continue;
    }
    // Emission, found by camera and BSDF rays; emitters in the light table are also light-sampled.
    if (__float_as_int(data[1].w)) {
      P3 le = emittedAt(data, corners, h, uv);
      if (b > 0 && !noMis && em && fmaxf(le.x, fmaxf(le.y, le.z)) > 0.0f) {
        // BSDF hit on a light-sampled emitter: weight against its light density in solid angle.
        // Triangles missing from the table (zero probability) keep full weight.
        float density = emitterDensity(em, h);
        if (density > 0.0f) {
          float facing = fabsf(dot(norm(cross(mk(tri[4 * h + 1]), mk(tri[4 * h + 2]))), d));
          le = le * misPower(bsdfPdf, density * t * t / facing);
        }
      }
      L = L + capHit(T * le, cap);
    }
    if (b >= job.depth) break;
    rayDP += t * rayDD;
    P3 n = norm(cross(mk(tri[4 * h + 1]), mk(tri[4 * h + 2])));
    if (dot(n, d) > 0.0f) n = n * -1.0f;  // two-sided: face the incoming ray
    int mapping = __float_as_int(tri[4 * h].w);
    const V* mp = mapping ? corners + 3 * (mapping - 1) : corners;
    P3 alb = mapping ? sampleImage(data + __float_as_int(data[4].w), mp, uv)
                     : mk(tri[4 * h + 3]);
    bool screen = mapping && (int(mp[1].w) & 4);
    // Round the panel displacement separately. Preserve contraction on the legacy hit.
    P3 panelAnchor = o, panelTravel = mk(__fmul_rn(d.x, t), __fmul_rn(d.y, t), __fmul_rn(d.z, t));
    // A coordinate constant over a triangle is known exactly at every hit.
    const V *face = tri + 4 * h;
    if (face[1].x == 0 && face[2].x == 0) { panelAnchor.x = face[0].x; panelTravel.x = 0.f; }
    if (face[1].y == 0 && face[2].y == 0) { panelAnchor.y = face[0].y; panelTravel.y = 0.f; }
    if (face[1].z == 0 && face[2].z == 0) { panelAnchor.z = face[0].z; panelTravel.z = 0.f; }
    const P3 surface = panelAnchor + panelTravel;
    // Recenter on the rounded hit, retaining the low part of the sum.
    const P3 part = surface - panelAnchor;
    panelTravel = (panelAnchor - (surface - part)) + (panelTravel - part);
    panelAnchor = surface;
    P3 p = o + d * t + n * 1e-4f;
    P3 ng = n;
    int index = __float_as_int(tri[4 * h + 3].w);
    if (index) {
      const V* ns = corners + 3 * (index - 1);
      P3 q = mk(ns[0]) * (1 - uv.x - uv.y) + mk(ns[1]) * uv.x + mk(ns[2]) * uv.y;
      if (dot(q, q) > 1e-12f) n = norm(dot(q, ng) < 0 ? q * -1.0f : q);
    }
    int normalMap = __float_as_int(tri[4 * h + 1].w);
    P3 ns = n;
    if (screen) {
      // Screen base color (scene.rs Screen). p is the surface point lifted 1e-4 along ng.
      const V* c = mp + ((int(mp[1].w) & 2) ? 6 : 3);
      const int* objects = (const int*)(data + __float_as_int(data[3].w));
      int object = objects[h];
      float value = 0, reach = c[0].w;
      float2 huv;
      int k = object >= 0 ? traceLocal(scene, objects, object, -1, p + ng * (c[0].y - 1e-4f), ng * c[0].z, false, reach, huv) : -1;
      if (k >= 0) {
        P3 hn = norm(cross(mk(tri[4 * k + 1]), mk(tri[4 * k + 2])));
        int hi = __float_as_int(tri[4 * k + 3].w);
        if (hi > 0) {  // special triangles (hi < 0) have no smooth normals
          const V* hs = corners + 3 * (hi - 1);
          P3 q = mk(hs[0]) * (1 - huv.x - huv.y) + mk(hs[1]) * huv.x + mk(hs[2]) * huv.y;
          if (dot(q, q) > 1e-12f) hn = norm(q);
        }
        value = screenMapRange(reach, c[1].x, c[1].y, c[1].z, c[1].w, c[4].z) * fabsf(dot(hn, ng));
        int samples = int(c[4].y);
        if (value != 0 && samples > 0 && c[4].x > 0) {
          P3 aux = fabsf(ns.x) > 0.5f ? mk(0, 1, 0) : mk(1, 0, 0);
          P3 au = norm(cross(aux, ns)), av = cross(ns, au);
          int open = 0;
          for (int a = 0; a < samples; ++a) {
            float r2, ph;
            sobol2(key, mask, (unsigned)s, 0x40000000u + 64u * (unsigned)b + (unsigned)a, r2, ph);
            float r = sqrtf(r2);
            ph *= 6.28318530718f;
            P3 w = norm(au * (r * __cosf(ph)) + av * (r * __sinf(ph)) + ns * sqrtf(fmaxf(0.0f, 1.0f - r2)));
            float limit = c[4].x;
            float2 auv;
            if (traceLocal(scene, objects, object, h, p, w, true, limit, auv) < 0) ++open;
          }
          value *= float(open) / samples;
        }
      }
      float f = c[0].x;
      alb = mk(screenChannel(alb.x, screenRamp(value, c[2].x, c[2].y, c[3].x, c[3].y), f),
               screenChannel(alb.y, screenRamp(value, c[2].x, c[2].z, c[3].x, c[3].z), f),
               screenChannel(alb.z, screenRamp(value, c[2].x, c[2].w, c[3].x, c[3].w), f));
    }
    if (normalMap) {
      const V* m = corners + 3 * (abs(normalMap) - 1);
      P3 rgb = sampleImage(data + __float_as_int(data[4].w), m, uv);
      n = normalMap > 0 ? tangentNormal(m + 3, rgb, uv.x, uv.y, n, ng) : objectNormal(m + 3, rgb, uv.x, uv.y, n, ng);
    }
    int bump = __float_as_int(tri[4 * h + 2].w);
    if (bump) n = bumpNormal(corners + 3 * (bump - 1), uv.x, uv.y, n, ng, rayDP);
    bool mapped = normalMap || bump;
    // Principled metallic-roughness (data[0].w: one float4 per triangle). metallic < 0 is
    // the legacy diffuse path. Read before the light loop, whose shadow rays clobber uv.
    float metallic = -1, a2 = 0;
    PrincipledMs ms;
    ms.conductor = mk(0, 0, 0); ms.dielectric = 0; ms.diffuse = 0;
    if (int po = __float_as_int(data[0].w)) {
      V pr = data[po + h];
      metallic = pr.x;
      if (metallic >= 0) {
        float rough = pr.y;
        if (int pm = __float_as_int(pr.z)) {
          P3 mr = sampleImage(data + __float_as_int(data[4].w), corners + 3 * (pm - 1), uv);
          metallic = mr.y;
          rough = mr.x;
        }
        metallic = fminf(fmaxf(metallic, 0.0f), 1.0f);
        rough = fminf(fmaxf(rough, 0.0f), 1.0f);
        // SCRATCH: a2 = roughness^4 floored at FLT_EPSILON, as render.rs/principled.rs.
        a2 = fmaxf(rough * rough * (rough * rough), 1.4210855e-14f);  // alpha >= FLT_EPSILON
        // The energy LUT sits just before the frames. pr.w = 1: multiscatter compensation.
        ms = principledEnergy(data + po - 289, alb, rough, dot(n, d * -1.0f), pr.w != 0);
      }
    }
    bool principled = metallic >= 0;
    P3 wo = d * -1.0f;
    unsigned dim = 129u + b;
    // Test an open segment on the actual sampled line. The source triangle
    // cannot intersect that line again. Leave a small rounding interval at
    // both ends, relative to this segment, independent of world translation.
    auto panelVisible = [&](P3 wi, float r) {
      constexpr float guard = 4.0f * 0x1p-23f;
      float start = 0.f;
      float end = r - guard * r, ts;
      if (!(end > start)) return false;
      return trace(scene, surface, wi, end, true, ts, uv, true, start, h, panelAnchor, panelTravel) < 0;
    };
    if constexpr (!Grouped) {
      // Point clamp: each light's weighted contribution, throughput included, is clamped at
      // p * limit, p its selection probability: the direct limit at the first scatter vertex,
      // else the indirect one. A zero limit leaves that class unclamped; p = 0 adds nothing.
      float pointCap = 0.0f, pmf0 = 0.0f, pmf1 = 0.0f;
      if (pointMode) {
        pointCap = b - portals == 0 ? data[limits].x : data[limits].y;
        if (pointCap > 0.0f && pointMode == 2) treePmf(lit, job.nlight, p, n, pmf0, pmf1);
      }
      for (int l = 0; l < job.nlight; ++l) {
        const V* light = lit + 5 * l;
        bool panel = principled && a2 < .0001f && (light[0].w == 1 || light[0].w == 2) &&
            principledRectMis(a2, dot(n, wo), (mk(light[0]) - panelAnchor) - panelTravel, mk(light[2]), mk(light[3]), mk(light[4]), light[0].w);
        P3 tl = panel ? (mk(light[0]) - panelAnchor) - panelTravel : mk(light[0]) - p;
        bool spot = light[0].w == 3, area = light[0].w && !spot;
        // Non-Principled (Lambert) vertices sample rectangles by solid angle: ratio = omega / area, else 0.
        float ratio = 0.0f;
        if (area) {
          float u, v;
          sobol2(key, mask, s, dim, u, v);
          dim += 128u;
          if (principled || light[0].w != 1 || !rectSolidAngle(light, p, u, v, tl, ratio)) {
            ratio = 0.0f;
            float x = u - .5f, y = v - .5f;
            if (light[0].w == 2) {
              float radius = .5f * sqrtf(u), angle = 6.28318530718f * v;
              x = radius * __cosf(angle);
              y = radius * __sinf(angle);
            }
            tl = tl + mk(light[2]) * x + mk(light[3]) * y;
          }
        }
        // Rectangles on Principled hits (render.rs rect_mis): the area sample and one VNDF sample of the
        // bounce pair (read, not advanced), power-heuristic weighted, added as one term. Both or neither:
        if (panel) {
          P3 c = (mk(light[0]) - panelAnchor) - panelTravel, ax = mk(light[2]), ay = mk(light[3]), back = mk(light[4]), term = mk(0, 0, 0);
          P3 nrm = cross(ax, ay);
          float area = sqrtf(dot(nrm, nrm)) * (light[0].w == 2 ? .785398163f : 1.0f), d2 = dot(tl, tl), dist = sqrtf(d2);
          if (d2 > 0.0f) {
            P3 wl = tl * (1.0f / dist);
            float cl = dot(back, wl), cs = dot(n, wl) * fmaxf(0.0f, cl);
            if (mapped && cs > 0.0f) cs *= bumpShadowingOnce(ns, n, wl);
            if (cs > 0.0f && (!(index || mapped) || dot(ng, wl) > 0) &&
                panelVisible(wl, dist)) {
              P3 tr = nm ? transmittance(media, nm, surface, wl, dist) : mk(1, 1, 1), power = mk(light[1]);
              if (nm) power = attenuate(power, tr);
              float w = misPower(d2 / (area * cl), principledVndfPdf(a2, n, wo, wl));
              P3 fa = principledEval(alb, metallic, a2, n, wo, wl, ms).f, x = fa * power * (cs / d2 * w);
              // SCRATCH: a narrow lobe times a huge light can overflow f * power before the small weight;
              // such a term (inf, NaN or >= 2^115) is the exact product of its factors instead.
              P3 next = term + x;
              if (!hugeTerm(x)) term = next;
              else if (job.fp64_accum) term = addWidePrincipled(acc, pix, T * fa, mk(light[1]), cs / d2 * w, tr, x, term, next);
              else L = L + exactProduct(T * fa, mk(light[1]), cs / d2 * w, tr);
            }
          }
          float bu, bv;
          sobol2(key, mask, (unsigned)s, 1u + (unsigned)b, bu, bv);
          P3 aux = fabsf(n.x) > 0.5f ? mk(0, 1, 0) : mk(1, 0, 0);
          P3 tu = norm(cross(aux, n)), wb = principledSampleVndf(a2, n, tu, cross(n, tu), wo, bu, bv);
          float nb = dot(n, wb), pb = principledVndfPdf(a2, n, wo, wb), t = principledRectHit(c, ax, ay, back, wb, light[0].w);
          if (nb > 0.0f && pb > 0.0f && t > 0.0f && (!(index || mapped) || dot(ng, wb) > 0)) {
            // Radiance light[1]/area over the VNDF density, weighted against the area density.
            float g = nb / pb * misPower(pb, t * t / (area * dot(wb, back))) / area;
            if (mapped) g *= bumpShadowingOnce(ns, n, wb);
            if (g > 0.0f && panelVisible(wb, t)) {
              P3 tr = nm ? transmittance(media, nm, surface, wb, t) : mk(1, 1, 1), power = mk(light[1]);
              if (nm) power = attenuate(power, tr);
              P3 fb = principledEval(alb, metallic, a2, n, wo, wb, ms).f, x = fb * power * g;
              P3 next = term + x;
              if (!hugeTerm(x)) term = next;
              else if (job.fp64_accum) term = addWidePrincipled(acc, pix, T * fb, mk(light[1]), g, tr, x, term, next);
              else L = L + exactProduct(T * fb, mk(light[1]), g, tr);
            }
          }
          L = L + T * term;
          continue;
        }
        float d2 = dot(tl, tl), dist = sqrtf(d2);
        P3 wl = tl * (1.0f / dist);
        float c = dot(n, wl), ts;
        if (ratio > 0.0f) {
          // The estimate is f L cos_n omega: only the emitter's facing test, no 1/d2 or emitter cosine.
          if (!(dot(mk(light[4]), wl) > 0.0f)) continue;
        } else if (area) c *= fmaxf(0.0f, dot(mk(light[4]), wl));
        if (spot && c > 0.0f) c *= spotOnce(light, wl * -1.0f);
        if (c <= 0.0f || d2 <= 0.0f || ((index || mapped) && dot(ng, wl) <= 0)) continue;
        if (mapped && (c *= bumpShadowingOnce(ns, n, wl)) <= 0.0f) continue;
        float lightCap = 0.0f;
        if (pointCap > 0.0f) {
          float sel = pointMode == 1 ? 1.0f / job.nlight : l == 0 ? pmf0 : l == 1 ? pmf1 : 0.0f;
          lightCap = sel * pointCap;
          if (!(lightCap > 0.0f)) continue;  // never selected (or p * limit underflows): zero
        }
        if (trace(scene, p, wl, dist * (1.0f - 1e-4f), true, ts, uv, true) >= 0) continue;
        // c holds every geometric factor (n.wl, emitter facing, spot cone, bump shadowing); the
        // surface supplies f(wo, wl) without the cosine. Media attenuate the light over the full
        // distance. They scale an input, not the sum, so scenes without media keep their FMAs.
        P3 tr = nm ? transmittance(media, nm, p, wl, dist) : mk(1, 1, 1), power = mk(light[1]);
        if (nm) power = attenuate(power, tr);
        if (lightCap > 0.0f) L = L + capHit(T * alb * power * (c * invPi / d2), lightCap);
        else if (principled) {
          // SCRATCH: same product as before; one that reaches 2^115 or overflows is the exact product.
          P3 fa = principledEval(alb, metallic, a2, n, wo, wl, ms).f, a = T * fa * power;
          float gc = c / d2;
          P3 next = L + a * gc;
          if ((job.fp64_accum || a2 < .0001f) && hugeTerm(a * gc)) {
            if (job.fp64_accum) L = addWidePrincipled(acc, pix, T * fa, mk(light[1]), gc, tr, a * gc, L, next);
            else L = L + exactProduct(T * fa, mk(light[1]), gc, tr);
          } else L = next;
        }
        else if (ratio > 0.0f) L = L + T * alb * power * (c * ratio * invPi);
        else L = L + T * alb * power * (c * invPi / d2);
      }
    } else {
      // SCRATCH grouped: an eligible principled rectangle or ellipse (the same per-hit test as the exhaustive
      // path) leaves the group's candidate set and gets the exhaustive area+VNDF term exactly once, from the
      // same area pair (dim, then +128) and the bounce pair; the rest of the group is picked as before.
      auto rectMisTerm = [&](const V* light, P3 tl) {
      P3 c = (mk(light[0]) - panelAnchor) - panelTravel, ax = mk(light[2]), ay = mk(light[3]), back = mk(light[4]), term = mk(0, 0, 0);
      P3 nrm = cross(ax, ay);
      float area = sqrtf(dot(nrm, nrm)) * (light[0].w == 2 ? .785398163f : 1.0f), d2 = dot(tl, tl), dist = sqrtf(d2);
      if (d2 > 0.0f) {
        P3 wl = tl * (1.0f / dist);
        float cl = dot(back, wl), cs = dot(n, wl) * fmaxf(0.0f, cl);
        if (mapped && cs > 0.0f) cs *= bumpShadowingOnce(ns, n, wl);
        if (cs > 0.0f && (!(index || mapped) || dot(ng, wl) > 0) &&
            panelVisible(wl, dist)) {
          P3 tr = nm ? transmittance(media, nm, surface, wl, dist) : mk(1, 1, 1), power = mk(light[1]);
          if (nm) power = attenuate(power, tr);
          float w = misPower(d2 / (area * cl), principledVndfPdf(a2, n, wo, wl));
          P3 fa = principledEval(alb, metallic, a2, n, wo, wl, ms).f, x = fa * power * (cs / d2 * w);
          // SCRATCH: a narrow lobe times a huge light can overflow f * power before the small weight;
          // such a term (inf, NaN or >= 2^115) is the exact product of its factors instead.
          P3 next = term + x;
          if (!hugeTerm(x)) term = next;
          else if (job.fp64_accum) term = addWidePrincipled(acc, pix, T * fa, mk(light[1]), cs / d2 * w, tr, x, term, next);
          else L = L + exactProduct(T * fa, mk(light[1]), cs / d2 * w, tr);
        }
      }
      float bu, bv;
      sobol2(key, mask, (unsigned)s, 1u + (unsigned)b, bu, bv);
      P3 aux = fabsf(n.x) > 0.5f ? mk(0, 1, 0) : mk(1, 0, 0);
      P3 tu = norm(cross(aux, n)), wb = principledSampleVndf(a2, n, tu, cross(n, tu), wo, bu, bv);
      float nb = dot(n, wb), pb = principledVndfPdf(a2, n, wo, wb), t = principledRectHit(c, ax, ay, back, wb, light[0].w);
      if (nb > 0.0f && pb > 0.0f && t > 0.0f && (!(index || mapped) || dot(ng, wb) > 0)) {
        // Radiance light[1]/area over the VNDF density, weighted against the area density.
        float g = nb / pb * misPower(pb, t * t / (area * dot(wb, back))) / area;
        if (mapped) g *= bumpShadowingOnce(ns, n, wb);
        if (g > 0.0f && panelVisible(wb, t)) {
          P3 tr = nm ? transmittance(media, nm, surface, wb, t) : mk(1, 1, 1), power = mk(light[1]);
          if (nm) power = attenuate(power, tr);
          P3 fb = principledEval(alb, metallic, a2, n, wo, wb, ms).f, x = fb * power * g;
          P3 next = term + x;
          if (!hugeTerm(x)) term = next;
          else if (job.fp64_accum) term = addWidePrincipled(acc, pix, T * fb, mk(light[1]), g, tr, x, term, next);
          else L = L + exactProduct(T * fb, mk(light[1]), g, tr);
        }
      }
        return term;
      };
      // Unoccluded contribution of a light that passed lightGeometry, as accumulated above.
      auto unoccluded = [&](const V* light, P3 wl, float c, float d2) {
        return principled ? T * principledEval(alb, metallic, a2, n, wo, wl, ms).f * mk(light[1]) * (c / d2)
                          : T * alb * mk(light[1]) * (c * invPi / d2);
      };
      unsigned bkey = hash(hash(hash((unsigned)job.seed ^ 0x9e3779b9u) ^ (unsigned)pix) ^ hash((unsigned)s ^ 0x85ebca6bu));
      bkey = hash(bkey ^ hash(0x632be5abu + (unsigned)b));
      for (int g = 0; 4 * g < job.nlight; ++g) {
        P3 f[4], wl[4];
        float dist[4], w[4], wmax = 0;
        bool pos[4];  // a finite, nonzero contribution: a candidate for the pick
        int npos = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          pos[j] = false;
          int l = 4 * g + j;
          if (l >= job.nlight) continue;
          const V* light = lit + 5 * l;
          float d2, c, ts;
          if (principled && a2 < .0001f && (light[0].w == 1 || light[0].w == 2) &&
              principledRectMis(a2, dot(n, wo), (mk(light[0]) - panelAnchor) - panelTravel, mk(light[2]), mk(light[3]), mk(light[4]), light[0].w)) {
            float u, v;
            sobol2(key, mask, s, dim, u, v);  // the pair lightGeometry would draw, advanced alike
            dim += 128u;
            float x = u - .5f, y = v - .5f;
            if (light[0].w == 2) {
              float radius = .5f * sqrtf(u), angle = 6.28318530718f * v;
              x = radius * __cosf(angle);
              y = radius * __sinf(angle);
            }
            P3 tl = (mk(light[0]) - panelAnchor) - panelTravel;
            tl = tl + mk(light[2]) * x + mk(light[3]) * y;
            P3 rt = rectMisTerm(light, tl);  // may add exact huge parts to L itself: call first
            L = L + T * rt;
            continue;  // pos[j] stays false: never a candidate, never picked, never traced again
          }
          if (!lightGeometry(light, p, n, ng, ns, index, mapped, key, mask, s, dim, wl[j], dist[j], d2, c)) continue;
          f[j] = unoccluded(light, wl[j], c, d2);
          if (hugeTerm(f[j])) {
            // No finite pdf represents an inf or NaN term: shadow-test it on its own, as br_render
            // does, and keep it out of the pick. Its contribution is the exact product of its factors
            // (and T with media), so it is finite whenever the light it adds is.
            if (trace(scene, p, wl[j], dist[j] * (1.0f - 1e-4f), true, ts, uv, true) < 0) {
              P3 a = principled ? T * principledEval(alb, metallic, a2, n, wo, wl[j], ms).f : T * alb;
              P3 tr = nm ? transmittance(media, nm, p, wl[j], dist[j]) : mk(1, 1, 1);
              if (principled && job.fp64_accum) {
                P3 next = L + (nm ? attenuate(f[j], tr) : f[j]);
                L = addWidePrincipled(acc, pix, a, mk(light[1]), c / d2, tr, f[j], L, next);
              } else if (principled) L = L + exactProduct(a, mk(light[1]), c / d2, tr);
              else L = L + exactProduct(a, mk(light[1]), c * invPi / d2, tr);
            }
            continue;
          }
          w[j] = fmaxf(fabsf(f[j].x), fmaxf(fabsf(f[j].y), fabsf(f[j].z)));
          if (w[j] > 0.0f) { pos[j] = true; ++npos; wmax = fmaxf(wmax, w[j]); }
        }
        if (!npos) continue;  // every member is masked, zero or already traced
        // Normalized by the largest member, w lies in [0, 1] with sum in [1, 4], so the mixture
        // neither overflows nor underflows. A contributor whose w/wmax underflows to 0 keeps
        // q >= share through pos, so every candidate has p_j = q_j / sum(q) >= e / npos >= e / 4.
        float sum = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j)
          if (pos[j]) { w[j] /= wmax; sum += w[j]; }
        const float e = 1.0f / 32.0f;
        float share = e * sum / npos, tot = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j)
          if (pos[j]) { w[j] = (1.0f - e) * w[j] + share; tot += w[j]; }
        float r = (hash(bkey ^ hash(0xc2b2ae35u ^ (unsigned)g)) >> 8) * (1.0f / 16777216.0f) * tot;
        // Pick and pdf use the same float q. A pick that rounds past the end of the running sum
        // falls back to the last candidate. Scalars rather than an index keep the arrays in registers.
        P3 fk = mk(0, 0, 0), wk = fk;
        float dk = 0, qk = 1, run = 0;
        bool picked = false;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          if (picked || !pos[j]) continue;
          run += w[j];
          fk = f[j]; wk = wl[j]; dk = dist[j]; qk = w[j];
          picked = r < run;
        }
        float ts;
        if (trace(scene, p, wk, dk * (1.0f - 1e-4f), true, ts, uv, true) >= 0) continue;
        // The pick used unattenuated terms; only the traced one is attenuated.
        if (nm) fk = attenuate(fk, transmittance(media, nm, p, wk, dk));
        L = L + fk * (tot / qk);
      }
    }
    if (em) {
      // One emitter sample: pick a triangle by power with u (remapped), a uniform point with (u, v).
      float u, v;
      sobol2(key, mask, (unsigned)s, 0x20000000u + (unsigned)b, u, v);
      int lo = 0, hi = __float_as_int(em[0].x) - 1;
      while (lo < hi) {
        int mid = (lo + hi) >> 1;
        if (em[1 + mid].x > u) hi = mid; else lo = mid + 1;
      }
      float c0 = lo ? em[lo].x : 0.0f, span = em[1 + lo].x - c0;
      u = span > 0.0f ? fminf((u - c0) / span, 0.99999994f) : 0.0f;
      int li = __float_as_int(em[1 + lo].y);
      float su = sqrtf(u);
      float2 lb = make_float2(su * (1 - v), su * v);
      // A Map Range emitter is evaluated where it is sampled; a dark point needs no shadow ray.
      P3 e = li != h ? emittedAt(data, corners, li, lb) : mk(0, 0, 0);
      if (fmaxf(e.x, fmaxf(e.y, e.z)) > 0.0f) {
        P3 le1 = mk(tri[4 * li + 1]), le2 = mk(tri[4 * li + 2]);
        P3 tl = mk(tri[4 * li]) + le1 * lb.x + le2 * lb.y - p;
        float d2 = dot(tl, tl), dist = sqrtf(d2);
        P3 wl = tl * (1.0f / dist);
        float facing = fabsf(dot(norm(cross(le1, le2)), wl)), c = dot(n, wl);
        float shadow = mapped && c > 0.0f ? bumpShadowingOnce(ns, n, wl) : 1.0f, ts;
        float2 suv;
        // Visible when the closest hit up to just past the sample is the sampled triangle itself, or
        // lies at or beyond the sample (the sample missed by rounding at an edge). A blocker any
        // distance in front of the emitter is the closest hit, so it shadows without a margin.
        // A closest shadow query: noshadow triangles are passed through.
        int k;
        if (d2 > 0.0f && facing > 0.0f && c > 0.0f && shadow > 0.0f && !((index || mapped) && dot(ng, wl) <= 0) &&
            ((k = trace(scene, p, wl, dist * 1.001f, false, ts, suv, true)) < 0 || k == li || ts >= dist)) {
          float lp = em[1 + lo].z * d2 / facing;
          P3 f;
          float bp;
          if (principled) {
            Principled pe = principledEval(alb, metallic, a2, n, wo, wl, ms);
            f = pe.f;
            bp = pe.pdf;
          } else {
            f = alb * invPi;
            bp = c * invPi;
          }
          if (nm) e = attenuate(e, transmittance(media, nm, p, wl, dist));
          L = L + T * f * e * (c * shadow * misPower(lp, bp) / lp);
        }
      }
    }
    if (!principled) {
      T = T * alb;  // cosine-weighted sampling: (albedo/pi)*cos/pdf == albedo
      if (fmaxf(T.x, fmaxf(T.y, T.z)) <= 0.0f) break;
    }
    float r1, r2;  // r1: azimuth (principled: lobe, then azimuth), r2: radius squared or GGX polar
    sobol2(key, mask, (unsigned)s, 1u + (unsigned)b, r1, r2);
    P3 aux = fabsf(n.x) > 0.5f ? mk(0, 1, 0) : mk(1, 0, 0);
    P3 tu = norm(cross(aux, n)), tv = cross(n, tu);
    // Diffuse lobe: always for legacy, u >= p(spec) for principled (principledSample's pick).
    bool diffuse = !principled || !(r1 < .5f + .5f * metallic);
    if (principled) {
      d = principledSample(metallic, a2, n, tu, tv, wo, r1, r2);
      Principled e = principledEval(alb, metallic, a2, n, wo, d, ms);
      if (!(e.pdf > 0.0f)) break;
      if ((index || mapped) && dot(ng, d) <= 0) break;
      T = T * e.f * (dot(n, d) / e.pdf);
      bsdfPdf = e.pdf;
      if (!(fmaxf(T.x, fmaxf(T.y, T.z)) > 0.0f)) break;
    } else {
      float r = sqrtf(r2), ph = 6.28318530718f * r1;
      d = norm(tu * (r * __cosf(ph)) + tv * (r * __sinf(ph)) + n * sqrtf(fmaxf(0.0f, 1.0f - r2)));
      if ((index || mapped) && dot(ng, d) <= 0) break;
      bsdfPdf = dot(n, d) * invPi;
    }
    if (mapped) {
      T = T * bumpShadowingOnce(ns, n, d);
      if (fmaxf(T.x, fmaxf(T.y, T.z)) <= 0.0f) break;
    }
    rayDD = fmaxf(rayDD, bumpWiden());
    o = p;
    noMis = false;
    diffuseDepth += diffuse;
  }
  if (job.fp64_accum) {  // --fp64-accum: acc holds double sums of the float L
    double* a = reinterpret_cast<double*>(acc);
    a[3 * pix] += L.x; a[3 * pix + 1] += L.y; a[3 * pix + 2] += L.z;
  } else {
    acc[3 * pix] += L.x; acc[3 * pix + 1] += L.y; acc[3 * pix + 2] += L.z;
  }
}

static void ck(cudaError_t e, const char* what) {
  if (e != cudaSuccess) { fprintf(stderr, "cuda: %s: %s\n", what, cudaGetErrorString(e)); exit(1); }
}

// Smaller BVH blocks improved full-process time on the desktop RTX 5060
// for large, high-sample depth-4 renders. Keep the old shape elsewhere.
static inline bool useSmallBvhBlocks(Job job) {
  if (job.spp < 128 || job.depth != 4 || job.ntri < 2048 ||
      size_t(job.width) * job.height < 512 * 384) return false;
  int device;
  cudaDeviceProp props;
  if (cudaGetDevice(&device) != cudaSuccess || cudaGetDeviceProperties(&props, device) != cudaSuccess) {
    cudaGetLastError();  // Don't attribute a failed optional query to the next launch.
    return false;
  }
  return std::strcmp(props.name, "NVIDIA GeForce RTX 5060") == 0;
}

// One launch per sample keeps kernels short. kernel takes (job, args..., sample, mask).
template<bool Bvh = false, class Kernel, class... Args>
static void launchSamples(Job job, unsigned mask, const char* what, Kernel kernel, Args... args) {
  const int side = Bvh && useSmallBvhBlocks(job) ? 8 : 16;
  dim3 bs(side, side), gs((job.width + side - 1) / side, (job.height + side - 1) / side);
  // Global sample indices sample_start.. of the sample_total sequence; job.spp stays the local count.
  for (int s = job.sample_start; s < job.sample_start + job.spp; ++s) {
    kernel<<<gs, bs>>>(job, args..., s, mask);
    ck(cudaGetLastError(), what);
  }
}
