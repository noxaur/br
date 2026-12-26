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
__device__ __forceinline__ P3 directionAbout(P3 axis, float z, float v) {
  P3 a = fabsf(axis.x) > 0.8f ? mk(0, 1, 0) : mk(1, 0, 0);
  P3 tangent = norm(cross(axis, a)), bitangent = cross(axis, tangent);
  float p = 6.28318530718f * v, r = sqrtf(fmaxf(0.0f, 1.0f - z * z));
  return norm(axis * z + tangent * (r * cosf(p)) + bitangent * (r * sinf(p)));
}

__device__ __forceinline__ P3 sunDirection(P3 axis, float angle, float u, float v) {
  return directionAbout(axis, 1.0f - u * (1.0f - cosf(0.5f * angle)), v);
}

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

#define BR_SHADER(...) __VA_ARGS__
#define BR_FN __device__ inline
#define BR_NOINLINE BR_FN
#define BR_VEC P3
#define BR_BITS(x) __float_as_int(x)
#include "triangle.inc"

__device__ inline P3 triNormal(const V* t) {
  return norm(cross(mk(t[1])-mk(t[0]), mk(t[2])-mk(t[0])));
}

__device__ inline P3 hitNormal(const V* t, P3 d) {
  return t[1].w >= 2.f ? d * -1.f : triNormal(t);
}

// Shared by both traversals. Returns t, or -1 when the triangle is missed.
__device__ __forceinline__ float isect(P3 a, P3 b, P3 c, P3 o, P3 d, float2& uv, float strand) {
  if (strand>=2.f) {
    P3 hit = ribbonHit(a, b, c, o, d, strand);
    uv = make_float2(hit.x, hit.y);
    return hit.z;
  }
  P3 e1 = b-a, e2 = c-a, p = cross(d, e2);
  float det = dot(e1, p);
  if (fabsf(det) < 1e-12f || !coversRay(a-o, b-o, c-o, d)) return -1.0f;
  float inv = 1.0f / det;
  P3 s = o - a, q = cross(s, e1);
  float u = fminf(1.f, fmaxf(0.f, dot(s, p) * inv));
  uv = make_float2(u, fminf(1.f-u, fmaxf(0.f, dot(d, q) * inv)));
  return dot(e2, q) * inv;
}

// c.w of a noshadow triangle (gpu.rs): -1, or -(bump + 2) <= -3 on an ordinary bumped one; -2 on shadow
// glass. Bump indices are otherwise nonnegative. Light visibility queries (trace's shadow) skip these
// triangles; path and Screen rays do not. lightPass then walks the shadow glass crossings for their tint.
__device__ __forceinline__ bool passesShadow(float e2w) {
  return __float_as_int(e2w) < 0;
}

// Local-ray triangle test of the Screen base color: only triangles of one object,
// skipping one. Updates tmax/best/uv on a closer hit; returns true when any should stop.
__device__ __forceinline__ bool localTest(const int* objects, int object, int skip, int i, P3 a, P3 b, P3 c,
                                          P3 o, P3 d, bool any, float& tmax, int& best, float2& uv, float strand) {
  // Encoded skips <= -2 identify free flights with subpixel distances.
  bool flight = skip <= -2;
  if (i == (flight ? -3-skip : skip) || objects[i] != object) return false;
  float2 hit;
  float t = isect(a, b, c, o, d, hit, strand);
  if (t > (flight ? 1e-7f : 1e-4f) && (t < tmax || (t == tmax && i < best))) {
    tmax = t; best = i; uv = hit;
    return any;
  }
  return false;
}

__device__ __forceinline__ float decodeSRGB(float c) {
  return c <= .04045f ? c/12.92f : powf((c+.055f)/1.055f, 2.4f);
}

#include "overlay.inc"
#include "screen.inc"
#define BR_FRAME const V*
#define BR_GET(v) mk(v)
#define BR_NORM norm
#include "normal.inc"
#include "spot.inc"
#include "hair.inc"
#define BR_MS_PARAM const PrincipledMs&
#include "principled.inc"
#undef BR_MS_PARAM
#define BR_INT_BITS(x) __int_as_float(x)
__device__ __forceinline__ P3 sampleImage(const V* pixels, const V* m, float2 hit);
static __device__ __noinline__ bool rectSolidAngle(const V* light, P3 p, float u, float v, P3& tl, float& ratio);
#include "cycles_directions.inc"
#include "filter_glossy.inc"
#include "lamp.inc"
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
#include "shader.inc"
#include "domains.inc"
#include "transport.inc"
#include "cycles_sampling.inc"
// Separate traversal kernels can fuse opposite terms of x*x + y*y.
// Fix the camera ray length's rounding order before the first intersection.
__device__ __forceinline__ P3 cameraNorm(P3 a) {
  float xy = __fmaf_rn(a.x, a.x, __fmul_rn(a.y, a.y));
  return a * rsqrtf(fmaxf(__fmaf_rn(a.z, a.z, xy), 1e-30f));
}
#undef BR_NORM
#define BR_NORM cameraNorm
#include "camera.inc"
#undef BR_NORM
#define BR_NORM norm
__device__ __forceinline__ bool clipMedium(const V*,P3,P3,float,float&,float&, int kind);
__device__ __forceinline__ float emissionLength(float,float);
#define BR_EXP expf
#define BR_LOG logf
#include "density.inc"
#undef BR_LOG
#undef BR_EXP
#undef BR_INT_BITS
#undef BR_BITS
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
#undef BR_NOINLINE
// Inlined into both kernels, the term contracted into different FMAs, so linear
// and BVH renders differed in the last bit. One out-of-line body keeps them equal.
static __device__ __noinline__ float bumpShadowingOnce(P3 ns, P3 n, P3 i) { return bumpShadowing(ns, n, i); }
static __device__ __noinline__ float spotOnce(const V* light, P3 p, P3 ray) { return spotAt(light, p, ray); }
#undef BR_SHADER
__device__ __forceinline__ P3 sampleImage(const V* pixels, const V* m, float2 hit) {
  if (int(m[1].w) & 8) return noiseRamp(m,hit.x,hit.y);
  int w = int(m[0].z), h = int(m[1].z);
  bool closest = m[2].z != 0;
  float2 uv = mappedUV(m, hit);
  float u = uv.x, v = uv.y;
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
  P3 a = (flags & 112) ? filteredImage(pixels,w,h,u,v,flags,closest) : mk(pixels[j*w+i]);
  if (!closest && !(flags & 112)) {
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

__device__ __forceinline__ P3 worldRadiance(const V* data, P3 d) {
  if (!(int(data[5].z) & 8)) return mk(data[4]);
  const V* pixels = data + __float_as_int(data[4].w);
  if (int(data[5].z) & 16) {
    const V* m = pixels - 6;
    d = mk(dot(mk(m[0]),d) + m[0].w, dot(mk(m[1]),d) + m[1].w, dot(mk(m[2]),d) + m[2].w);
    if (!(int(data[5].z) & 16384) && d.x == 0 && d.y == 0) {
      float v = d.z > 0 ? 1.f : (d.z < 0 ? 0.f : .5f);
      return mk(data[4]) * sampleImage(pixels, pixels - 3, make_float2(.5f, v));
    }
  }
  if (int(data[5].z) & 16384) {
    float inv = fabsf(d.z)>1e-20f ? 1.f/d.z : 0.f;
    return mk(data[4])*sampleImage(pixels,pixels-3,make_float2(d.x*inv,d.y*inv));
  }
  float u = .5f - atan2f(d.y, d.x) / 6.28318530718f;
  float v = .5f + atan2f(d.z, sqrtf(d.x*d.x + d.y*d.y)) / 3.14159265359f;
  if (int(data[5].z) & 8192) { float rows = pixels[-2].z; v = fminf(1.f - .5f/rows, fmaxf(.5f/rows, v)); }
  return mk(data[4]) * sampleImage(pixels, pixels - 3, make_float2(u, v));
}

// Power heuristic weight of the strategy with density a against b (emitters.rs mis).
__device__ __forceinline__ float misPower(float a, float b) {
  if (!(a > 0.0f)) return 0.0f;
  float r = b / a;
  return 1.0f / (1.0f + r * r);
}
// Power-weighted triangle selection and uniform area sampling for surfaces and volumes.
__device__ __forceinline__ int sampleEmitter(const V* em, float u, float v, float2& lb, float& density) {
  int lo = 0, hi = __float_as_int(em[0].x) - 1;
  while (lo < hi) {
    int mid = (lo + hi) >> 1;
    if (em[1 + mid].x > u) hi = mid; else lo = mid + 1;
  }
  float c0 = lo ? em[lo].x : 0.0f, span = em[1 + lo].x - c0;
  u = span > 0.0f ? fminf((u - c0) / span, 0.99999994f) : 0.0f;
  int li = __float_as_int(em[1 + lo].y);
  lb = make_float2(u,v);
  density = em[1 + lo].z;
  return li;
}

// Emitted radiance of triangle h at barycentrics uv (data[1].w: one float4 per triangle, emitters.rs):
// the radiance, or with a nonzero w (a one-based Map Range, negative when unclamped) Emission Color times
// the Map Range of the mr texel's blue channel. Out of line so BSDF hits and light samples share one body.
static __device__ __noinline__ P3 emittedAt(const V* data, const V* corners, int ntri, int h, float2 uv,
                                             P3 position, P3 d, ShaderPath path, float dp = 0) {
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
  return (int(data[5].z) & 1024) ? shaderEmission(data, corners, ntri, h, uv, le, position, d, path, dp) : le;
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

// Box media (medium.rs, contract v1). data[5] = {offset, count}, then per medium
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
__device__ __forceinline__ bool clipMedium(const V* m, P3 o, P3 d, float tend, float& t0, float& t1, int kind) {
  t0 = 0.0f; t1 = tend;
  if (int(m[5].x)&64) return tend>0 && tend<3.e38f;
  if (m[4].w < 0 && m[4].y < 0) {
    P3 interval = pointInterval(m, o, d, tend, kind);
    t0 = interval.x; t1 = interval.y;
    return t0 < t1;
  }
  if (m[4].w != 0) {
    if (m[4].w < 0 && m[4].y > 0) {
      P3 interval = hullInterval(m, o, d, tend);
      t0 = interval.x; t1 = interval.y;
    } else { o = boxLocal(m, o, 1); d = boxLocal(m, d, 0); }
  }
  return clipAxis(o.x, d.x, m[0].x, m[1].x, t0, t1) && clipAxis(o.y, d.y, m[0].y, m[1].y, t0, t1) &&
         clipAxis(o.z, d.z, m[0].z, m[1].z, t0, t1) && t0 < t1;
}
// Beer-Lambert transmittance along o + t d, t in [0, tend] (tend may be infinite): every medium adds
// its extinction times its clipped length. Out of line, so scenes without media keep the default code.
static __device__ __noinline__ P3 transmittance(const V* media, int nm, P3 o, P3 d, float tend, unsigned inside=0, int kind=32) {
    return fieldTransmittance(media,nm,o,d,tend,inside,kind);
}
// Integral of exp(-k*t) over a chord, including the transparent limit.
__device__ __forceinline__ float emissionLength(float k, float len) {
  return k * len < 1e-6f ? len : -expm1f(-k * len) / k;
}
// Sweep box endpoints front to back. Sum all overlapping sources and extinction
// on each interval independently, as in medium.rs. Used on path rays and rays sampling incident volume emission.
static __device__ __noinline__ FieldSegment volumeSegment(const V* media, int nm, int offset, P3 o, P3 d, float tend, unsigned inside, int kind) {
    return fieldTransport(media,nm,offset,o,d,tend,inside,kind);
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
// Selection weight W_i of medium m on [0, tend] (medium.rs sample) and its clipped interval.
__device__ __forceinline__ float scatterWeight(const V* m, P3 o, P3 d, float tend, float& a, float& b, unsigned inside, int kind) {
  if (tend>=3.e38f && (int(m[5].x)&64)) return 0;
  float s = m[2].w;
  if (!(s > 0.0f) || !mediumActive(m, inside,kind) || !clipMedium(m, o, d, tend, a, b,kind)) return 0.0f;
  float l = b - a, k = m[3].w;
  return k * l < 1e-6f ? s * l : s / k * -expm1f(-k * l);
}

// One truncated distance draw, shared by the first scatter and later orders.
__device__ __forceinline__ int scatterDistance(const V* media, int nm, P3 o, P3 d, float tend,
                                                unsigned key, unsigned mask, unsigned s, unsigned dim,
                                                float& t, float& pdf, unsigned inside, int kind) {
  float total = 0, a, c;
  for (int i = 0; i < nm; ++i) total += scatterWeight(media + 6 * i, o, d, tend, a, c, inside,kind);
  if (!(total > 0.0f && isfinite(total))) return -1;
  float u, v;
  sobol2(key, mask, s, dim, u, v);
  // First medium whose running weight exceeds u * total, else the last positive one.
  int pick = 0;
  float run = 0, wp = 0, ap = 0, bp = 0;
  for (int i = 0; i < nm; ++i) {
    float w = scatterWeight(media + 6 * i, o, d, tend, a, c, inside,kind);
    if (w > 0.0f) {
      pick = i; wp = w; ap = a; bp = c;
      run += w;
      if (u * total < run) break;
    }
  }
  const V* m = media + 6 * pick;
  float l = bp - ap, k = m[3].w, q;
  if (fieldProposal(m)) {
    P3 proposal=fieldDistance(m,o,d,ap,bp,v,0);
    t=proposal.x; q=proposal.y;
  } else if (k * l < 1e-6f) {
    t = ap + v * l;
    q = 1.0f / l;
  } else {
    float e = expm1f(-k * l);
    t = fminf(fmaxf(ap - log1pf(v * e) / k, ap), bp);
    q = k * expf(-k * (t - ap)) / -e;
  }
  pdf = wp / total * q;
  return pick;
}

// A shadow ray may cross several transparent surfaces. Keep a uniform sample
// of the intervals with scattering support and compensate by their count.
struct VolumeNext {
  unsigned key, mask, s, dim;
  int count, pick, crossings;
  P3 x, weight;
  unsigned inside;
};

// Any-hit shadow test from a scatter point. Out of line, so inScatter holds no traversal of its own.
template<class Scene>
static __device__ __noinline__ bool occluded(Scene scene, P3 o, P3 d, float tmax) {
  float ts;
  float2 uv;
  return trace(scene, o, d, tmax, true, ts, uv, true) >= 0;
}

// Shadow glass and interior media on a light-sampling shadow ray o + t d, t in (0, limit), that the any-hit
// query found unblocked (render.rs shadow, trace.metal.inc lightPass). Walks the closest hits: noshadow faces
// pass, shadow glass multiplies by its tint (the frame after its record) and, with `medium` (sp.z), moves the
// ray in or out; any other face blocks (0). Interior media, media[nmOut, nmAll), attenuate the parts inside.
// Glass allows 12 crossings. Graph crossings use their own limit. With an emission offset, world lighting or a next scatter,
// return incident volume radiance instead, including the segment up to an opaque blocker.
template<class Scene>
static __device__ __noinline__ int linkedHit(Scene scene, const V* data, int ntri, P3 o, P3 d, float limit,
                                            int group, float& t, float2& uv) {
  float start = 0;
  for (int k=0; k<=ntri; ++k) {
    float delta;
    int h = trace(scene, o+d*start, d, limit-start, false, delta, uv);
    if (h<0) return -1;
    if (group<=0 ? !rayHidden(data,h,group ? -group : 1) : !(unblocked(data,h)&group)) {
      t = start+delta;
      return h;
    }
    start += delta+1e-5f;
  }
  return -1;
}

template<class Scene>
static __device__ __noinline__ P3 lightPass(Scene scene, int ntri, int crossings, const V* tri, const V* corners, const V* media, int nmAll,
                                            int nmOut, P3 o, P3 d, float limit, unsigned inside, int offset = 0,
                                            VolumeNext* next = nullptr, int target = -1, bool world = false, ShaderPath path = {}, int group = 0) {
  P3 incoming = mk(0, 0, 0);
  P3 tint = mk(1, 1, 1);
  int glass = 0;
  const V* data = tri - 6;
  float tmin = 1e-4f;
  for (int k = 0; k <= ntri; ++k) {
    float t;
    float2 uv;
    int h = group ? linkedHit(scene,data,ntri,o,d,limit,group,t,uv) : trace(scene, o, d, limit, false, t, uv, false, tmin);
    if (offset || next || world) {
      int nm = inside ? nmAll : nmOut;
      float end = h < 0 ? limit : t;
      FieldSegment segment = volumeSegment(media, nm, offset, o, d, end, inside,16);
      if (offset) incoming = incoming + tint * segment.emission;
      if (next) {
        unsigned dim = next->dim + 0x1000u * (unsigned)k;
        float dist, pdf;
        int pick = scatterDistance(media, nm, o, d, end, next->key, next->mask, next->s, dim, dist, pdf, inside,16);
        if (pick >= 0) {
          float u = 0, v;
          if (++next->count > 1) sobol2(next->key, next->mask, next->s, dim + 0x08000000u, u, v);
          if (u * next->count < 1) {
            next->x = o + d * dist;
            next->pick = pick;
            next->inside = inside;
            next->crossings = crossings;
            next->weight = exactQuotient(scatteringAt(media + 6 * pick, next->x,d), tint, transmittance(media, nm, o, d, dist, inside,16), pdf);
          }
        }
      }
      tint = tint * segment.tr;
      // tri = data + 6. Only a phase ray that escapes sees the world.
      if (h < 0) return world ? incoming + tint * worldRadiance(tri - 6, d)*skyFactor(tri - 6,d,path) : incoming;
    } else if (inside && nmAll > nmOut)
      tint = tint * transmittance(media + 6 * nmOut, nmAll - nmOut, o, d, h < 0 ? limit : t, inside);
    // Offsetting the origin at glass can put the sampled emitter inside
    // the remaining segment. Reaching that triangle completes the ray.
    if (h < 0 || h == target) return tint;
    const V* tr = tri + 4 * h;
    int flag = __float_as_int(tr[2].w);
    P3 g = hitNormal(tr, d);
    if (flag == -2) {
      const V* sp = corners + 3 * (-__float_as_int(tr[3].w) - 1);
      if (++glass + crossings >= int(sp[1].w)) return incoming;
      tint = tint * mk(sp[1]);
      if (sp[0].z != 0.0f) inside = crossBoundary(inside, sp[0].z, dot(d, g) < 0.0f);
    } else if (flag >= 0) {
      return incoming;
    } else if (int(data[5].z) & 1024) {
      V entry = data[__float_as_int(data[0].w) + ntri + h];
      if (entry.z < 0) inside = crossBoundary(inside,-entry.z,dot(d,g)<0);
      else if (entry.w > 0) {
        if (++crossings + glass >= int(entry.w)) return incoming;
        auto surface = shaderSurface(data + __float_as_int(entry.x), data + __float_as_int(data[4].w), corners,
                                   __float_as_int(entry.y), uv, o + d * t,
                                   shaderContext(tr, corners, __float_as_int(entry.y), uv, d, 0,
                                                 filterPath(path,crossings+glass-1,t,offset || next || world)),
                                   mk(0,0,0), 0, 0, mk(0,0,0));
        tint = tint * surface.transparent;
        inside = crossBoundary(inside, surface.passBoundary, dot(d,g)<0);
      }
    }
    if (!(fmaxf(tint.x, fmaxf(tint.y, tint.z)) > 0.0f)) return incoming;
    tmin = volumeSheet(data,ntri,h)>0 ? 1e-6f : 1e-4f;
    o = o + d * t + (dot(d, g) > 0.0f ? g : g * -1.0f) * tmin;
    limit -= t;
  }
  return incoming;
}

// Direct lighting at one scattering event. The order rotates area, sun and grouped
// light draws while preserving the original dimensions at the first scatter.
template<class Scene, bool Grouped>
static __device__ __noinline__ P3 scatterLights(Scene scene, Job job, const V* lit, const V* media, const V* m, P3 x, P3 d,
                                            unsigned order, unsigned key, unsigned mask, int s, int b, int pix,
                                            int nmAll, int nmOut, unsigned inside, bool sglass, int crossings, ShaderPath path, P3 pathWeight, float cap, int receiver = -1,
                                            P3 segO = mk(0, 0, 0), P3 segD = mk(0, 0, 0), float segA = 0, float segB = 0,
                                            float segT = 0, float distancePdf = 0) {
  if (receiver>=0) { ++path.depth; path.volume=false; }
  const V* data = lit - 6 - 4 * job.ntri;
  // Shadow rays see the global media (nmOut) here and the shadow glass and interior media in lightPass.
  const V* corners = lit + 5 * job.nlight;
  bool passOn = sglass || (inside && nmAll > nmOut);
  auto pass = [&](P3 x, P3 w, float limit, int group=0) {
    return lightPass(scene, job.ntri, crossings, data + 6, corners, media, nmAll, nmOut, x, w, limit, inside,0,nullptr,-1,false,path,group);
  };
  int excluded = receiver < 0 ? 8 : (4 | excludedLights(data,receiver));
  auto angular = [&](float mu) { return receiver < 0 ? phaseEval(m,x,mu) : fmaxf(mu,0.f)*0.31830988618f; };
  P3 sum = mk(0, 0, 0);
  unsigned shift = order * 0x9e3779b9u;
  unsigned dim = 129u + (unsigned)b + shift;
  // Unshadowed, unattenuated term f = power * q of `light` at x (render.rs in_scatter), its area point
  // drawn with pair 0x08000000 + dm. False when it cannot contribute: novolume (bit 3) or no
  // geometry.
  auto term = [&](const V* light, unsigned dm, P3& wl, float& dist, P3& f, float& q) {
    bool spot = light[0].w == 3, area = light[0].w && !spot;
    float lu = 0, lv = 0;
    if (finiteLight(light)) sobol2(key, mask, (unsigned)s, 0x08000000u + dm, lu, lv);
    LampTarget target = lampTarget(light, x, lu, lv, true);
    P3 tl = target.w;
    if ((lampFlags(light)&excluded) || beyondLightLimit(data,int((light-lit)/5),path.depth)) return false;
    float d2 = dot(tl, tl);
    dist = sqrtf(d2);
    wl = tl * (1.0f / dist);
    float g = area ? target.projection*fmaxf(0.0f, dot(mk(light[4]), wl))*areaFalloff(light,d2) : spot ? target.projection*spotOnce(light, x, wl * -1.0f) : target.projection;
    if (target.ratio>0 && g>0) g=target.ratio*d2*areaFalloff(light,d2);
    if (!(d2 > 0.0f && isfinite(d2) && g > 0.0f)) return false;
    q = g * angular(dot(d, wl)) / d2;
    f = (mk(light[1])*lampFactor(data,light,int((light-lit)/5),x,wl,dist,path)) * q;
    return true;
  };
  auto balance = [&](const V* light) {
    if (!(distancePdf > 0) || !volumeLocalLight(light)) return 1.f;
    return distancePdf / (distancePdf + equiangular(light, segO, segD, segA, segB, segT, 0, false).pdf);
  };
  // Area and ellipse lights advance the pair by 128 whether or not they contribute.
  auto step = [](const V* light) { return finiteLight(light) ? 128u : 0u; };
  if constexpr (!Grouped) {
    for (int j = 0; j < job.nlight; ++j) {
      const V* light = lit + 5 * j;
      P3 wl, f;
      float dist, q;
      bool ok = term(light, dim, wl, dist, f, q);
      dim += step(light);
      if (!ok || (castsShadow(light) && !shadowGroup(light) && occluded(scene, x, wl, dist * (1.0f - 1e-4f)))) continue;
      P3 tr = transmittance(media, nmOut, x, wl, dist);
      if (passOn && castsShadow(light)) tr = tr * pass(x, wl, dist * (1.0f - 1e-4f), shadowGroup(light));
      // Balance the distance draw against the light-centered proposal of inScatter.
      float share = balance(light);
      sum = sum + volumeClamp((hugeTerm(f) ? exactProduct((mk(light[1])*lampFactor(data,light,int((light-lit)/5),x,wl,dist,path)), tr, q, mk(1, 1, 1)) : attenuate(f, tr)) * share,pathWeight,cap);
    }
  } else {
    // Two passes per group keep only the four weights live: the picked member's term is evaluated
    // again from its own pair, which reproduces it exactly.
    unsigned ikey = hash(hash(hash((unsigned)job.seed ^ 0x9e3779b9u) ^ (unsigned)pix) ^ hash((unsigned)s ^ 0x85ebca6bu));
    ikey = hash(ikey ^ hash(0x27d4eb2fu + (unsigned)b + shift));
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
          if (!occluded(scene, x, wl, dist * (1.0f - 1e-4f))) {
            P3 tr = transmittance(media, nmOut, x, wl, dist);
            if (passOn) tr = tr * pass(x, wl, dist * (1.0f - 1e-4f));
            sum = sum + volumeClamp(exactProduct((mk(light[1])*lampFactor(data,light,int((light-lit)/5),x,wl,dist,path)), tr, q, mk(1, 1, 1)) * balance(light),pathWeight,cap);
          }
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
      P3 tk = transmittance(media, nmOut, x, wk, distk);
      if (passOn) tk = tk * pass(x, wk, distk * (1.0f - 1e-4f));
      sum = sum + volumeClamp(attenuate(fk, tk) * (balance(lit + 5*(4*g+k)) * tot / qk),pathWeight,cap);
    }
  }
  for (int k = 0, nsun = job.sun_offset ? int(data[job.sun_offset].x) : 0; k < nsun; ++k) {
    const V* sun = data + job.sun_offset + 1 + 3 * k;
    if (receiver < 0 ? sun[2].x != 0.f : !(int(sun[1].w)&excluded)) {
      float su, sv;
      sobol2(key, mask, (unsigned)s, 0x59000000u + ((unsigned)k << 16) + 2u * (unsigned)b + shift, su, sv);
      P3 l = sunDirection(mk(sun[0]), sun[0].w, su, sv);
      if (sun[2].z || !occluded(scene, x, l, INFINITY)) {
        P3 tr = transmittance(media, nmOut, x, l, INFINITY);
        if (passOn && sun[2].z>=0) tr = tr * pass(x, l, INFINITY, int(sun[2].z));
        sum = sum + volumeClamp(mk(sun[1]) * sunTint(data + job.sun_offset, k, l)*skyFactor(data,l,path,1+job.nlight+k) * tr * (2.0f / (1.0f + cosf(0.5f * sun[0].w)) * angular(dot(d, l))),pathWeight,cap);
      }
    }
  }
  // Only the point sample estimates surface emission. Phase rays collect
  // volume emission, so the mesh light gets its full solid-angle weight.
  int surface = __float_as_int(data[2].w);
  int table = receiver >= 0 ? surface : __float_as_int(media[-2].x);
  if (table) {
    float u, v, density;
    float2 lb;
    sobol2(key, mask, (unsigned)s, 0x28000000u + (unsigned)b + shift, u, v);
    int li = sampleEmitter(data + table, u, v, lb, density);
    const V* lt = data + 6 + 4 * li;
    ScatterEmitter proposal=scatterEmitter(mk(lt[0]),mk(lt[1]),mk(lt[2]),lt[1].w,x,lb.x,lb.y,density,m,d,receiver);
    EmitterPoint sample=proposal.point;
    lb=make_float2(sample.u,sample.v);
    P3 l=sample.offset;
    float r2 = dot(l, l);
    if (r2 > 0.0f) {
      float r = sqrtf(r2), t;
      l = l * (1.0f / r);
      float2 uv;
      int k = trace(scene, x, l, r * 1.001f, false, t, uv, true);
      if (sample.pdf>0 && !rayHidden(data,li,receiver>=0 ? 2 : 64) && (emitterGroup(data,li) || k < 0 || k == li || t >= r)) {
        int special = __float_as_int(lt[3].w);
        P3 e;
        if (special < 0 && corners[3*(-special-1)].w == 2) {
          const V* gate = corners + 3*(-special-1);
          P3 c = sampleImage(data + __float_as_int(data[4].w), corners + 3*(__float_as_int(lt[0].w)-1), lb);
          float strength = fmaxf(gate[0].z, gate[0].y + gate[0].x * float(path.diffuse));
          for (int n=1; n<=2; ++n) strength *= float(path.portals)>gate[n].x ? gate[n].z : gate[n].y;
          e = c*c*strength;
        } else e = emittedAt(data, corners, job.ntri, li, lb, x+sample.offset, l, lightPath(path,crossings,r,false));
        P3 tr = transmittance(media, nmOut, x, l, r);
        if (passOn)
          tr = tr * lightPass(scene, job.ntri, crossings, data + 6, corners, media, nmAll, nmOut, x, l, r, inside, 0, nullptr, li,false,path,emitterGroup(data,li));
        sum = sum + volumeClamp(attenuate(e, tr) * ((proposal.phaseWeight>=0 ? proposal.phaseWeight : angular(dot(d, l))) / sample.pdf),pathWeight,cap);
      }
    }
  }
  if (receiver >= 0 && !(int(data[5].z)&32)) {
    float u,v;
    sobol2(key,mask,(unsigned)s,0x5e000000u+unsigned(b)+shift,u,v);
    P3 wi=directionAbout(d,sqrtf(u),v);
    if (!occluded(scene,x,wi,INFINITY)) {
      P3 tr=transmittance(media,nmOut,x,wi,INFINITY);
      if (passOn) tr=tr*pass(x,wi,INFINITY);
      sum=sum+volumeClamp(tr*worldRadiance(data,wi)*skyFactor(data,wi,path),pathWeight,cap);
    }
  }
  return sum;
}

template<class Scene, bool Grouped>
static __device__ __noinline__ P3 inScatter(Scene scene, Job job, const V* lit, const V* media, int nm, P3 o, P3 d,
                                            float tend, unsigned key, unsigned mask, int s, int b, int pix,
                                            int nmAll, int nmOut, unsigned inside, bool sglass, int crossings, ShaderPath path, P3 throughput, float sampleCap, float indirectCap) {
  const V* data = lit - 6 - 4 * job.ntri;
  const V* corners = lit + 5 * job.nlight;
  float t, pdf;
  unsigned initial = inside;
  int kind=mediumRay(path);
    int pick = scatterDistance(media, nm, o, d, tend, key, mask, (unsigned)s, 0x10000000u + (unsigned)b, t, pdf, inside,kind);
  if (pick < 0) return mk(0, 0, 0);
  const V* m = media + 6 * pick;
  P3 x = o + d * t, sum = mk(0, 0, 0);
  int offset = __float_as_int(media[-1].z);
  bool world = !(int(data[5].z) & 4) && (data[4].x > 0 || data[4].y > 0 || data[4].z > 0);
  int extra = __float_as_int(media[-1].w);
  if (extra > job.depth - b - 1) extra = job.depth - b - 1;
  P3 weight = mk(1, 1, 1), axis = d;
  P3 initialWeight=mk(0,0,0);
  if(sampleCap>0 || indirectCap>0)
    initialWeight=exactQuotient(scatteringAt(m,x,d),throughput,transmittance(media,nm,o,d,t,initial,kind),pdf);
  const V* current = m;
  P3 centered = mk(0, 0, 0);
  float segA = 0, segB = 0, distancePdf = 0;
  {
    // One light-centered distance per point or spot light over the interval spanned by the
    // scattering media (render.rs in_scatter). Sum the media at the drawn point, each balanced
    // against its own distance density.
    float total = 0, a, c;
    segA = 3.4e38f;
    for (int i = 0; i < nm; ++i) {
      float w = scatterWeight(media + 6 * i, o, d, tend, a, c, inside,kind);
      if (w > 0) { total += w; segA = fminf(segA, a); segB = fmaxf(segB, c); }
    }
    distancePdf = segB > segA ? pdf : 0.f;
    ShaderPath shadowPath = path;
    shadowPath.volume = true;
    shadowPath.transparent = crossings;
    bool passOn = sglass || (inside && nmAll > nmOut);
    for (int n = 0; n < job.nlight && segB > segA; ++n) {
      const V* light = lit + 5 * n;
      if (!volumeLocalLight(light) || beyondLightLimit(data,n,path.depth)) continue;
      unsigned dm = (unsigned)b + 128u * (unsigned)n;
      float u, v;
      sobol2(key, mask, (unsigned)s, 0x6a000000u + dm, u, v);
      Equiangular e = equiangular(light, o, d, segA, segB, 0, u, true);
      if (!(e.pdf > 0)) continue;
      P3 xb = o + d * e.t;
      float lu = 0, lv = 0;
      if (finiteLight(light)) sobol2(key, mask, (unsigned)s, 0x6b000000u + dm, lu, lv);
      LampTarget target = lampTarget(light, xb, lu, lv, false);
      float d2 = dot(target.w, target.w);
      if (!(d2 > 0.0f && isfinite(d2))) continue;
      float dist = sqrtf(d2);
      P3 wl = target.w * (1.0f / dist);
      float g = light[0].w == 3 ? target.projection * spotOnce(light, xb, wl * -1.0f) : target.projection;
      if (!(g > 0.0f)) continue;
      float q = g / d2;
      P3 power=mk(light[1])*lampFactor(data,light,n,xb,wl,dist,shadowPath);
      P3 f = power * q;
      if (castsShadow(light) && !shadowGroup(light) && occluded(scene, xb, wl, dist * (1.0f - 1e-4f))) continue;
      P3 tr = transmittance(media, nmOut, xb, wl, dist);
      if (passOn && castsShadow(light))
        tr = tr * lightPass(scene, job.ntri, crossings, data + 6, corners, media, nmAll, nmOut, xb, wl,
                            dist * (1.0f - 1e-4f), inside, 0, nullptr, -1, false, shadowPath, shadowGroup(light));
      P3 local = mk(0, 0, 0);
      for (int i = 0; i < nm; ++i) {
        const V* mi = media + 6 * i;
        float w = scatterWeight(mi, o, d, tend, a, c, inside,kind);
        if (!(w > 0) || e.t < a || e.t > c) continue;
        float len = c - a, k = mi[3].w;
        float pa = w / total * (k * len < 1e-6f ? 1 / len : k * expf(-k * (e.t - a)) / -expm1f(-k * len));
        if (fieldProposal(mi)) pa=w/total*fieldDistance(mi,o,d,a,c,-1,e.t).y;
        local = local + scatteringAt(mi, xb,d) * (phaseEval(mi,xb, dot(d, wl)) / (e.pdf + pa));
      }
      P3 value = hugeTerm(f) ? exactProduct(power, tr, q, mk(1, 1, 1)) : attenuate(f, tr);
      centered = centered + volumeClamp(value * local * transmittance(media, nm, o, d, e.t, initial,kind),throughput,sampleCap);
    }
  }
  for (int order = 0; order <= extra; ++order) {
    if (order) ++path.depth;
    path.volume=true;
    path.transparent=crossings;
    sum = sum + weight * scatterLights<Scene, Grouped>(scene, job, lit, media, current, x, axis, (unsigned)order,
                                                       key, mask, s, b, pix, nmAll, nmOut, inside, sglass, crossings,path,
                                                       initialWeight*weight, order ? indirectCap : sampleCap,-1, o, d, segA, segB, t, order ? 0.f : distancePdf);
    if (!offset && !world && order == extra) break;
    // Henyey-Greenstein proposal and Draine phase / pdf (render.rs in_scatter).
    unsigned dim = 0x10000u * (unsigned)order + (unsigned)b;
    float su, sv;
    sobol2(key, mask, (unsigned)s, 0x18000000u + dim, su, sv);
    P3 phase=phaseAt(current,x);
    float g=phase.x,alpha=phase.y,z=phaseCosine(phase,su);
    P3 dir=directionAbout(axis,z,sv);
    float correction=phase.z<0 ? 1.f : (1+alpha*z*z)/(1+alpha*(1+2*g*g)/3);
    VolumeNext next = {key, mask, (unsigned)s, 0x30000000u + dim, 0};
    P3 incoming = lightPass(scene, job.ntri, crossings, data + 6, corners, media, nmAll, nmOut, x, dir, INFINITY, inside, offset,
                            order < extra ? &next : nullptr, -1, world,path,-64);
    incoming=volumeClamp(incoming,initialWeight*weight*correction,order ? indirectCap : sampleCap);
    if (order < extra && (path.diffuse < job.max_diffuse || path.glossy < job.max_glossy)) {
      float distance;
      float2 uv;
      int h=linkedHit(scene,data,job.ntri,x,dir,INFINITY,-64,distance,uv);
      if (h>=0) {
        const V* face=data+6+4*h;
        int po=__float_as_int(data[0].w);
        float diffuse=po ? 1.f-fmaxf(data[po+h].x,0.f) : 1.f;
        if (__float_as_int(face[3].w)>=0) {
          int mapping=__float_as_int(face[0].w);
          P3 base=mapping ? sampleImage(data+__float_as_int(data[4].w),corners+3*(mapping-1),uv) : mk(face[3]);
          if (int(data[5].z)&1024) {
            V entry=data[po+job.ntri+h];
            int code=__float_as_int(entry.x);
            if (code && data[code+3].w==0) {
              ShaderPath arrival=path;
              ++arrival.depth;
              arrival.distance=distance;
              base=shaderSurface(data+code,data+__float_as_int(data[4].w),corners,
                  __float_as_int(entry.y),uv,x+dir*distance,
                  shaderContext(face,corners,__float_as_int(entry.y),uv,dir,0,arrival),
                  base,data[po+h].x,data[po+h].y,mk(0,0,0)).base;
            }
          }
          P3 ng=hitNormal(face,dir);
          if (dot(ng,dir)>0) ng=ng*-1.f;
          P3 p=x+dir*distance+ng*1e-4f;
          P3 tr=transmittance(media,inside ? nmAll : nmOut,x,dir,distance,inside,16);
          if(diffuse>0 && path.diffuse<job.max_diffuse) {
              P3 reflected=scatterLights<Scene,Grouped>(scene,job,lit,media,current,p,ng,unsigned(order)+0x10000u,
                  key,mask,s,b,pix,nmAll,nmOut,inside,sglass,crossings,path,
                  initialWeight*weight*correction*tr*base*diffuse,indirectCap,h);
              incoming=incoming+tr*base*reflected*diffuse;
          }
          if(diffuse<1 && path.glossy<job.max_glossy && path.depth+2<=job.depth) {
              float a,beta;
              sobol2(key,mask,unsigned(s),0x71000000u+dim,a,beta);
              VolumeReflection sample=phaseReflection(data+po-289,base,ng,dir*(-1.f),data[po+h].y,data[po+h].w!=0,a,beta);
              if(dot(ng,sample.wi)>0) {
                  P3 wi=sample.wi, throughput=tr*sample.weight*(1.f-diffuse);
                  float end=3.4e38f;
                  int target=linkedHit(scene,data,job.ntri,p,wi,INFINITY,-4,end,uv);
                  if(target<0) end=3.4e38f;
                  ShaderPath arrival=path;
                  arrival.depth+=2;
                  ++arrival.glossy;
                  arrival.volume=false;
                  arrival.fromDiffuse=false;
                  arrival.distance=end;
                  P3 le=mk(0,0,0);
                  if(target<0) {
                      if(!(int(data[5].z)&64)) le=worldRadiance(data,wi)*skyFactor(data,wi,arrival);
                  } else if(__float_as_int(data[1].w)!=0) le=emittedAt(data,corners,job.ntri,target,uv,p+wi*end,wi,arrival);
                  int count=inside ? nmAll : nmOut;
                  FieldSegment segment=volumeSegment(media,count,offset,p,wi,end,inside,4);
                  P3 light=segment.tr*le;
                  if(offset) light=light+segment.emission;
                  incoming=incoming+throughput*volumeClamp(light,initialWeight*weight*correction*throughput,indirectCap);
                  float dist,pdf2;
                  int pick2=arrival.depth<job.depth ? scatterDistance(media,count,p,wi,end,key,mask,unsigned(s),0x72000000u+dim,dist,pdf2,inside,4) : -1;
                  if(pick2>=0) {
                      sobol2(key,mask,unsigned(s),0x73000000u+dim,a,beta);
                      if(a*float(++next.count)<1) {
                          next.pick=pick2;
                          next.x=p+wi*dist;
                          next.inside=inside;
                          next.crossings=crossings;
                          next.weight=exactQuotient(scatteringAt(media+6*pick2,next.x,wi),throughput,transmittance(media,count,p,wi,dist,inside,4),pdf2);
                          dir=wi;
                          ++path.depth;
                          ++path.glossy;
                          extra=min(extra,order+job.depth-path.depth-1);
                      }
                  }
              }
          }
        }
      }
    }
    sum = sum + weight * correction * incoming;
    if (!next.count) break;
    weight = weight * (correction * next.count) * next.weight;
    if (weight.x == 0 && weight.y == 0 && weight.z == 0) break;
    x = next.x;
    axis = dir;
    inside = next.inside;
    crossings = next.crossings;
    current = media + 6 * next.pick;
  }
  if (sum.x == 0.0f && sum.y == 0.0f && sum.z == 0.0f) return centered;
  return centered + exactQuotient(scatteringAt(m, o + d * t,d), sum, transmittance(media, nm, o, d, t, initial,kind), pdf);
}

static __device__ __forceinline__ P3 capHit(P3 rgb, float cap) {
  if (!(cap > 0.f)) return rgb;
  // The largest limit is 1e12. A power-of-two rescale still leaves the
  // clamp active and keeps the channel sum and its reciprocal in range.
  if (fmaxf(fabsf(rgb.x), fmaxf(fabsf(rgb.y), fabsf(rgb.z))) > 1e35f) rgb = rgb * 0x1p-64f;
  float mean = (fabsf(rgb.x) + fabsf(rgb.y) + fabsf(rgb.z)) / 3.f;
  return mean > cap ? (rgb * (1.f / mean)) * cap : rgb;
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
template<bool ClampHits, class Scene>
static __device__ __noinline__ P3 glassLightHits(Scene scene, const V* data, int ntri, const V* lit, int nlight, const V* media, int nm, unsigned inside, P3 o, P3 d,
                                                 float tend, int event, float pdf, P3 T, float cap, int excluded, ShaderPath path, int rayKind) {
  P3 sum = mk(0, 0, 0);
  for (int j = 0; j < nlight; ++j) {
    const V* light = lit + 5 * j;
    float kind = light[0].w;
    if ((lampFlags(light) & (8388608 | excluded | (event == 8 ? 5 : event)))) continue;
    float stop=tend;
    if (shadowGroup(light) && isfinite(tend)) {
      float2 uv;
      stop=INFINITY;
      linkedHit(scene,data,ntri,o,d,INFINITY,shadowGroup(light),stop,uv);
    }
    if (kind == 0.0f || kind == 3.0f) {
      float r = diskRadius(light);
      if (!(r > 0.0f)) continue;
      if (sphereLight(light)) {
        SphereHit ball = sphereLightHit(light, o, d);
        float t = ball.t, solid = ball.solid;
        if (!(t > 0.0f && t < stop)) continue;
        P3 le = mk(light[1]) * lampFactor(data,light,j,o,d,t,path) * (1.0f / (3.14159265359f * r * r));
        if (kind == 3.0f) le=le*spotOnce(light,o,d*(-1.f));
        if (pdf > 0) le = le * misPower(pdf * solid, 1.f);
        if (nm) le = attenuate(le, transmittance(media, nm, o, d, t, inside,rayKind));
        sum = sum + (ClampHits && cap > 0.f ? capHit(T * le, cap) : le);
        continue;
      }
      P3 c = mk(light[0]) - o;
      float c2 = dot(c, c);
      if (!(c2 > 0.0f)) continue;  // origin at the center: no disk orientation
      float dist = sqrtf(c2), facing = dot(d, c) / dist;
      if (!(facing > 0.0f)) continue;
      float t = dist / facing;
      if (!(t > 0.0f && t < stop)) continue;
      P3 w = d * t - c;
      if (!(dot(w, w) <= r * r)) continue;
      P3 le = mk(light[1]) * lampFactor(data,light,j,o,d,t,path) * (1.0f / (3.14159265359f * r * r));
      if (kind == 3.0f) le=le*spotOnce(light,o,d*(-1.f));
      if (pdf > 0) le = le * misPower(pdf * (3.14159265359f*r*r*facing/(t*t)), 1.f);
      if (nm) le = attenuate(le, transmittance(media, nm, o, d, t, inside,rayKind));
      sum = sum + (ClampHits && cap > 0.f ? capHit(T * le, cap) : le);
      continue;
    }
    P3 back = mk(light[4]), u = mk(light[2]), v = mk(light[3]), nn = cross(u, v);
    float cd = dot(d, back), nn2 = dot(nn, nn);
    if (!(cd > 0.0f) || !(nn2 > 0.0f)) continue;
    float t = dot(mk(light[0]) - o, back) / cd;
    if (!(t > 0.0f && t < stop)) continue;
    P3 q = o + d * t - mk(light[0]);
    float x = dot(cross(q, v), nn) / nn2, y = dot(cross(u, q), nn) / nn2;
    bool onLight = kind == 2.0f ? x * x + y * y <= .25f : fabsf(x) <= .5f && fabsf(y) <= .5f;
    if (!onLight) continue;
    float area = sqrtf(nn2) * (kind == 2.0f ? .785398163397f : 1.0f);
    P3 le = mk(light[1]) * lampFactor(data,light,j,o,d,t,path) * (areaFalloff(light,t*t) / area);
    if (pdf > 0) le = le * misPower(pdf * (event == 8 ? spreadRatio(light,t*cd,area)*area*cd/(t*t) : glassAreaInvPdf(light, o, area, cd, t)), 1.f);
    if (nm) le = attenuate(le, transmittance(media, nm, o, d, t, inside,rayKind));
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
                                              bool sphere, unsigned key, unsigned mask, int s, unsigned& dim, P3& wl,
                                              float& dist, float& d2, float& c, float& projection) {
  bool spot = light[0].w == 3, area = light[0].w && !spot;
  float u = 0, v = 0;
  if (finiteLight(light)) {
    sobol2(key, mask, s, dim, u, v);
    dim += 128u;
  }
  LampTarget target = lampTarget(light, p, u, v, false);
  P3 tl = target.w;
  d2 = dot(tl, tl), dist = sqrtf(d2);
  wl = tl * (1.0f / dist);
  projection = target.projection;  // MIS needs the same measure, including sphere cones.
  c = (sphere ? 1.0f : dot(n, wl)) * projection;
  if (area) c *= fmaxf(0.0f, dot(mk(light[4]), wl));
  if (area) c *= areaFalloff(light,d2);
  if (spot && c > 0.0f) c *= spotOnce(light, p, wl * -1.0f);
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
  int stopped = __float_as_int(data[job.camera_offset+4].x);
  if (stopped && reinterpret_cast<const float*>(data+stopped)[pix]) return;
  int localSample = s - job.sample_start;
  int indices = __float_as_int(data[job.camera_offset + 5].w);
  if (indices) s = int(data[indices + localSample].x);
  unsigned key = sobolKey((unsigned)job.seed, (unsigned)pix);
  float jx, jy;
  bool cyclesBoxMode = job.jitter_offset == -1;
  unsigned sequence = 0;
  // kernel/camera/camera.h camera_sample: a pixel filter table maps each draw to a raster offset.
  int filterAt = __float_as_int(data[job.camera_offset + 5].z);
  if (cyclesBoxMode) {
    sequence = cyclesIndex(x, y, job.seed, job.sample_total, s);
    P3 jitter = s==0 ? mk(.5f,.5f,.5f) : cyclesDraw(sequence,0);
    jx = filterAt ? filterLookup(data + filterAt, jitter.x) : cyclesBox(jitter.x);
    jy = filterAt ? filterLookup(data + filterAt, jitter.y) : cyclesBox(jitter.y);
  } else if(job.jitter_offset < -1) {
      unsigned at=tabulatedIndex(x,y,job.seed,job.sample_total,s,0);
      V pairXY=data[-job.jitter_offset+int(at>>1)];
      float u=s==0 ? .5f : ((at&1u) ? pairXY.z : pairXY.x);
      float v=s==0 ? .5f : ((at&1u) ? pairXY.w : pairXY.y);
      jx=filterAt ? filterLookup(data+filterAt,u) : cyclesBox(u);
      jy=filterAt ? filterLookup(data+filterAt,v) : cyclesBox(v);
  } else if (job.jitter_offset) {
    V offset = data[job.jitter_offset + localSample];
    jx = offset.x;
    jy = offset.y;
  } else {
    sobol2(key, mask, (unsigned)s, 0u, jx, jy);
    if (filterAt) { jx = filterLookup(data + filterAt, jx); jy = filterLookup(data + filterAt, jy); }
  }
  const V* tri = data + 6;
  const V* lit = data + 6 + 4 * job.ntri;
  const V* media = data + __float_as_int(data[5].x);
  int nm = __float_as_int(data[5].y);  // 0: no media, every medium branch is skipped
  const V* corners = lit + 5 * job.nlight;
  // Interior media follow the global ones; the frame before them holds {global count, shadow glass}
  // (gpu.rs). nm is the count the current segment sees: nmOut outside every `medium` glass, nmAll inside.
  int mediaAt = __float_as_int(data[5].x);
  int nmAll = nm, nmOut = mediaAt ? __float_as_int(data[mediaAt - 1].x) : nm;
  bool sglass = mediaAt && data[mediaAt - 1].y != 0.0f;
  int sheetHits=0;
  int crossings = 0;
  float passedDistance = 0;
  ShaderPath path = {};
  unsigned inside = job.camera_media;
  nm = inside ? nmAll : nmOut;
  auto pass = [&](P3 x, P3 w, float limit, int group=0) {
    return lightPass(scene, job.ntri, crossings, tri, corners, media, nmAll, nmOut, x, w, limit, inside,0,nullptr,-1,false,path,group);
  };
  float sx = 2.0f * (x + jx) / job.width - 1.0f, sy = 2.0f * (y + jy) / job.height - 1.0f;
  V camera=data[job.camera_offset], axis=data[job.camera_offset+2];
  P3 guide = {};
  int filmPass=int(data[job.camera_offset+4].z);
  float glassLimit=data[job.camera_offset+4].y;
  float survival=1;
  bool catcherHit=false;
  int glassDepth=0;
  float coverage=1, lensU=0, lensV=0;
  if (camera.y>0 && cyclesBoxMode) {
    P3 lens = cyclesDraw(sequence,1);
    lensU = lens.y; lensV = lens.z;
  } else if (camera.y>0) sobol2(key,mask,(unsigned)s,0x53000000u,lensU,lensV);
  CameraRay primary=primaryRay(data,data+job.camera_offset,sx,sy,job.width,job.height,lensU,lensV,cyclesBoxMode);
  if(primary.dd<0) return;
  path.window=make_float2(.5f*(1+sx),.5f*(1+sy));
  P3 o=primary.origin, d=primary.direction, T=primary.response, L=mk(0,0,0);
  inside=cameraInteriors(media,nmOut,nmAll,o,inside);
  nm=inside ? nmAll : nmOut;
  // Clip Start moves the origin only. Ray length and the footprint still count from the lens.
  float rayDP=primary.dp+primary.clip*primary.dd, rayDD=primary.dd;
  passedDistance=primary.clip;
  const float invPi = 0.31830988618f;
  // Light-sampled emitters (data[2].w, emitters.rs): {count} then {cdf, triangle, area density}
  // each, cdf on the 2^-24 grid of sobol2, so each step is the exact selection probability.
  const V* em = __float_as_int(data[2].w) ? data + __float_as_int(data[2].w) : nullptr;
  float minPdf = INFINITY;
  float bsdfPdf = 0;  // solid-angle pdf of the BSDF sample that produced d (b > 0)
  float wavelength = 0;
  bool noMis = false;  // no mesh light sample matches this direction
  int limits = ClampHits ? __float_as_int(data[5].w) : 0;
  // data[limits].z (gpu.rs): 0 per contribution, 1 uniform, 2 tree point clamp (br_render only).
  int pointMode = limits && !Grouped ? int(data[limits].z) : 0;
  int worldFlags = int(data[5].z);
  float worldMask = worldVisibility(worldFlags, 2);
  int portals = 0;
  int previousExcluded=0;
  int lightRay = 0;  // analytic light hits: 1 glossy, 2 transmission, 4 diffuse
  float lightPdf = 0;  // positive when competing with a filtered glass light sample
  int lastTrial = 0;
  for (int b = 0;; ++b) {
    // The first over-limit ray can still hit lights and escape to the world.
    bool canScatter = b < job.depth && scatterAllowed(path, job.max_diffuse, job.max_glossy, job.max_transmission);
    if (!cyclesBoxMode && job.roulette>=0 && path.depth > job.roulette && path.depth > lastTrial) {
      lastTrial = path.depth;
      float u, v, probability = continuation(T);
      sobol2(key, mask, (unsigned)s, 0x61000000u + (unsigned)path.depth, u, v);
      if (u >= probability) break;
      T = T * (1.f / probability);
    }
    float sampleCap = limits ? (b > 0 ? data[limits].y : data[limits].x) : 0.f;
    float cap = limits ? (b > 1 ? data[limits].y : data[limits].x) : 0.f;
    float t;
    float2 uv;
    // Clip End limits the camera ray through transparent crossings, not past a portal.
    float reach = b == 0 && portals == 0 && primary.far < 3.0e38f ? fmaxf(primary.far - passedDistance, 0.f) : 3.0e38f;
    int h = trace(scene, o, d, reach, false, t, uv, false, sheetHits ? 1e-6f : 1e-4f);
    int rayKind = path.depth==0 ? 1 : (path.fromDiffuse ? 2 : 4)|(path.transmitted ? 8 : 0);
    bool cameraPath=b==glassDepth;
    if(!cameraPath && (camera.w==1 || (!catcherHit && (filmPass==FILM_REFERENCE || filmPass==FILM_BACKGROUND)))) break;
    int visibilityKind=rayKind | ((catcherHit && filmPass==FILM_REFERENCE) ? 16 : 0);
    if (rayHidden(data,h,visibilityKind)) h=linkedHit(scene,data,job.ntri,o,d,reach,-visibilityKind,t,uv);
    for(int k=0;b==0 && h>=0 && k<nm && boxExit(media,nm,tri+4*h,o+d*t,d);++k) {
        float start=t+1e-5f;
        h=linkedHit(scene,data,job.ntri,o+d*start,d,reach-start,-visibilityKind,t,uv);
        if(h>=0) t+=start;
    }
    float sheet=volumeSheet(data,job.ntri,h);
    if(sheet==0) sheetHits=0;
    else if(++sheetHits>job.ntri) break;
    if(sheet>0 && (camera.w==2 || camera.w>=4 || filmPass==FILM_NORMAL)) {
        o=o+d*t+d*1e-6f;
        passedDistance+=t;
        --b;
        continue;
    }
    int role=filmRole(data,h);
    bool holdout=cameraPath && (role&32);
    if((camera.w==2 || filmPass==FILM_NORMAL) && h>=0) {
        path.distance=passedDistance+t;
        path.transparent=crossings;
        if(crossings>data[job.camera_offset+5].x) {
            float trial, unused, survival=continuation(T);
            if(cyclesBoxMode) trial=cyclesDraw(sequence,16+16*crossings).x;
            else sobol2(key, mask, (unsigned)s, 0x61000000u + (unsigned)crossings, trial, unused);
            if(trial>=survival) break;
            T=T*(1.f/survival);
        }
        float pick, unused;
        if (cyclesBoxMode) pick = cyclesDraw(sequence, 19 + 16 * crossings).z;
        else sobol2(key, mask, (unsigned)s, 0x5d000000u + (unsigned)crossings, pick, unused);
        FilmDataHit event=filmDataHit(data,corners,job.ntri,h,uv,o+d*t,d,rayDP+t*rayDD,path,
                               data[job.camera_offset+4].w,crossings,pick);
        if(event.action<0 || (event.action==2 && filmPass==FILM_NORMAL)) break;
        if(event.action==1) {
            T=T*event.weight;
            o=o+d*(t+1e-4f);
            passedDistance=path.distance;
            ++crossings;
            --b;
            continue;
        }
        if(holdout) break;
    }
    if(camera.w==2) {
        if(h>=0 && !holdout) {
            P3 delta=o+d*t-mk(data[0]);
            float z=camera.x>=2 ? sqrt(dot(delta,delta)) : dot(delta,mk(axis));
            L=mk(0,0,0)+mk(1,1,1)*z;
        }
        break;
    }
    if (camera.w>=4 && h<0) break;

    if (b == 0 && camera.w == 0) {
      for (int k = 0; k < job.nlight; ++k) {
        const V* lamp = lit + 5*k;
        float distance = cameraLampDistance(lamp, o, d);
        if (!(distance > 0 && (h < 0 || distance < t))) continue;
        P3 le = cameraLampPower(lamp,distance)*lampFactor(data,lamp,k,o,d,distance,path);
        if (lamp[0].w == 3.0f) le = le * spotAt(lamp, o, d * -1.0f);
        if (nm) le = attenuate(le, transmittance(media, nm, o, d, distance, inside,rayKind));
        float area = cameraLampArea(lamp);
        L = L + (ClampHits && cap > 0.f ? capHit(T * le, cap * area) : T * le) * (1.f / area);
      }
    }
    int lightEvent = lightRay;
    float hitPdf = lightPdf;
    float pathDistance = h < 0 ? 0 : passedDistance + t;
    passedDistance = 0;
    if (lightRay) {
      P3 hits = glassLightHits<ClampHits>(scene, data, job.ntri, lit, job.nlight, media, nm, inside, o, d, h < 0 ? INFINITY : t, lightRay, lightPdf, T, cap, previousExcluded,path,rayKind);
      // Finite Sun disks an escaping segment points into, as Cycles shows them to glossy and
      // transmission rays: radiance E / (pi sin^2(angle / 2)).
      for (int k = 0, nsun = lightRay != 8 && job.sun_offset ? int(data[job.sun_offset].x) : 0; k < nsun; ++k) {
        const V* sun = data + job.sun_offset + 1 + 3 * k;
        float ha = 0.5f * sun[0].w;
        if ((int(sun[1].w) & (lightRay|previousExcluded)) || !(ha > 0.0f) || dot(d, mk(sun[0])) < cosf(ha)) continue;
        if (h >= 0) {
          int group = max(0, int(sun[2].z));
          float stop;
          float2 unused;
          if (!(unblocked(data,h)&group) || linkedHit(scene,data,job.ntri,o,d,INFINITY,group,stop,unused)>=0) continue;
        }
        P3 le = mk(sun[1]) * sunTint(data + job.sun_offset, k, d)*skyFactor(data,d,path,1+job.nlight+k) * (1.0f / (3.14159265359f * sinf(ha) * sinf(ha)));
        if (lightPdf > 0) le = le * misPower(lightPdf * (6.28318530718f*(1-cosf(ha))), 1.f);
        if (nm) le = attenuate(le, transmittance(media, nm, o, d, INFINITY, inside,rayKind));
        hits = hits + (ClampHits && cap > 0.f ? capHit(T * le, cap) : le);
      }
      L = L + (cap > 0.f ? hits : T * hits);
      lightRay = 0;
      lightPdf = 0;
    }
    if (nm) {
      // The segment to the hit, or to infinity on escape: in-scattering while surface NEE
      // would still run, with the throughput before the segment, then its extinction.
      float tend = h < 0 ? INFINITY : t;
      if (canScatter && (filmPass!=FILM_REFERENCE || catcherHit)) L = L + T * inScatter<Scene, Grouped>(scene, job, lit, media, nm, o, d, tend, key, mask, s, b, pix,
                                                                      nmAll, nmOut, inside, sglass, crossings,path,T,sampleCap,limits ? data[limits].y : 0.f);
      int offset = __float_as_int(media[-1].z);
      FieldSegment segment = volumeSegment(media, nm, offset, o, d, tend, inside,rayKind);
      if (offset) L = L + capHit(T * segment.emission,cap);
      T = T * segment.tr;
      if (!(fmaxf(fabsf(T.x), fmaxf(fabsf(T.y), fabsf(T.z))) > 0.0f)) break;  // opaque: nothing further can add light
    }
    if(sheet>0) {
        inside=crossBoundary(inside,sheet,dot(d,hitNormal(tri+4*h,d))<0);
        nm=inside ? nmAll : nmOut;
        o=o+d*t+d*1e-6f;
        rayDP+=t*rayDD;
        lightRay=lightEvent;
        lightPdf=hitPdf;
        passedDistance=pathDistance;
        --b;
        continue;
    }
    // Integrate the last uncompensated transparent roulette trial.
    float matteProbability=1;
    if(filmPass==FILM_MATTE_ALPHA && crossings>data[job.camera_offset+5].x && survival>0) {
        matteProbability=fminf(1.f,sqrtf(fmaxf(fabsf(T.x), fmaxf(fabsf(T.y), fabsf(T.z)))/survival));
        survival*=matteProbability;
        if(h>=0 && __float_as_int(data[1].w)) {
            auto emission=data[__float_as_int(data[1].w)+h];
            if(emission.x>0 || emission.y>0 || emission.z>0) matteProbability=1;
        }
    }
    if(cameraPath && !catcherHit && role==16) {
        catcherHit=true;
        if(filmPass==FILM_MATTE) break;
        if(filmPass==FILM_MATTE_ALPHA) {coverage-=matteProbability*filmMeanRGB(T); break;}
        if(filmPass==FILM_BACKGROUND) {L=mk(0,0,0)+T*worldRadiance(data,d)*skyFactor(data,d,path)*worldMask; break;}
        if(filmPass==FILM_REFERENCE) {
            L=mk(0,0,0);
            nm=nmOut=0;
        }
    }
    if(h<0) {
        if(cameraPath && filmPass==FILM_BACKGROUND) {
            catcherHit=true;
            L=mk(0,0,0)+T*worldRadiance(data,d)*skyFactor(data,d,path)*worldMask;
            break;
        }
        if(camera.w==1) {
            if(cameraPath && (axis.w || filmPass==FILM_ALPHA)) coverage-=filmMeanRGB(T);
            break;
        }
        if(axis.w && cameraPath) break;
      P3 sky = worldRadiance(data,d)*skyFactor(data,d,path) * worldMask;
      // Camera rays see each camera-visible finite Sun disk: radiance E / (pi sin^2(angle / 2)).
      for (int k = 0, nsun = b == 0 && job.sun_offset ? int(data[job.sun_offset].x) : 0; k < nsun; ++k) {
        const V* sun = data + job.sun_offset + 1 + 3 * k;
        float ha = 0.5f * sun[0].w;
        if (sun[2].y != 0.0f && ha > 0.0f && dot(d, mk(sun[0])) >= cosf(ha)) {
          P3 disk = mk(sun[1]) * sunTint(data + job.sun_offset, k, d)*skyFactor(data,d,path,1+job.nlight+k) * (1.0f / (3.14159265359f * sinf(ha) * sinf(ha)));
          if (cap > 0) L = L + capHit(T * disk, cap);
          else sky = sky + disk;
        }
      }
      L = L + capHit(T * sky, cap); break;
    }  // escape, incl. the ray after the last bounce
    // Special materials (gpu.rs): color.w is the negated one-based triplet index of their record,
    // read before any smooth-normal lookup. Image emission ends the path with rgb^2 times
    // max(floor, bias + scale * diffuse depth). A portal mirrors the hit and direction per axis
    // (signs in the next frame), moves the hit by a constant offset, tints T and takes one bounce of depth, without scattering.
    // Glass (sp.w = 3) reflects or refracts as a smooth or GGX dielectric, below.
    int sk = __float_as_int(tri[4 * h + 3].w);
    path.distance = pathDistance;
    path.transparent = crossings;
    int excluded=excludedLights(data,h);
    ShaderPath shaderPath = path;
    for (int groups=b>0 ? unblocked(data,h) : 0; groups; groups&=groups-1) {
      int bit=groups&-groups;
      float distance;
      float2 bary;
      int lamp=linkedHit(scene,data,job.ntri,o,d,INFINITY,bit,distance,bary);
      if (emitterGroup(data,lamp)!=bit || !__float_as_int(data[1].w)) continue;
      ShaderPath q=path;
      q.distance=pathDistance-t+distance;
      P3 le=emittedAt(data,corners,job.ntri,lamp,bary,o+d*distance,d,q,rayDP+distance*rayDD);
      if (em && !noMis) {
        const V* lt=tri+4*lamp;
        float pdf=emitterPdf(mk(lt[0]),mk(lt[1]),mk(lt[2]),lt[1].w,o-d*(pathDistance-t),d,q.distance,emitterDensity(em,lamp));
        le=le*misPower(bsdfPdf,pdf);
      }
      L=L+capHit(T*le,cap);
    }
    // Emission, found by camera and BSDF rays; emitters in the light table are also light-sampled.
    bool hasTint=(worldFlags&1024) && data[__float_as_int(data[0].w)+job.ntri+h].w!=0;
    P3 beforeEmission=L;
    if(holdout && !hasTint) { coverage-=filmMeanRGB(T); break; }
    if (!holdout && sk >= 0 && __float_as_int(data[1].w)) {
      P3 le = emittedAt(data, corners, job.ntri, h, uv, o+d*t, d, shaderPath, rayDP + t*rayDD);
      if (b > 0 && !noMis && em && fmaxf(le.x, fmaxf(le.y, le.z)) > 0.0f) {
        // BSDF hit on a light-sampled emitter: weight against its light density in solid angle.
        // Triangles missing from the table (zero probability) keep full weight.
        float density = emitterDensity(em, h);
        if (density > 0.0f) {
          const V* lt=tri+4*h;
          float pdf=emitterPdf(mk(lt[0]),mk(lt[1]),mk(lt[2]),lt[1].w,o-d*(pathDistance-t),d,pathDistance,density);
          le = le * misPower(bsdfPdf,pdf);
        }
      }
      L = L + capHit(T * le, cap);
    }
    // Emission along this segment has already been accumulated. Roulette
    // decides only whether to shade and continue from the new surface.
    if (!cyclesBoxMode && job.roulette<0 && path.depth > ~job.roulette && path.depth > lastTrial) {
      lastTrial = path.depth;
      float u, v, probability = continuation(T);
      sobol2(key, mask, (unsigned)s, 0x61000000u + (unsigned)path.depth, u, v);
      if (u >= probability) break;
      T = T * (1.f / probability);
    }
    if (cyclesBoxMode && path.depth > (job.roulette<0 ? ~job.roulette : job.roulette) && path.depth > lastTrial) {
      lastTrial = path.depth;
      float probability = continuation(T);
      if (cyclesDraw(sequence,16*(1+b+crossings)).x >= probability) break;
      T = T * (1.f / probability);
    }
    if(filmPass==FILM_DIRECT && b>0 && !hasTint) break;
    float baseIor=0;
    ShaderSurface lobe={};
    bool composed = false;
    if (worldFlags & 1024) {
      V entry = data[__float_as_int(data[0].w) + job.ntri + h];
      int code = __float_as_int(entry.x);
      composed = code && data[code+3].w > 0;
      if (composed) {
        float pick, unused;
        sobol2(key, mask, (unsigned)s, 0x52000000u + (unsigned)(b + crossings), pick, unused);
        lobe = shaderSurface(data+code, data+__float_as_int(data[4].w), corners, __float_as_int(entry.y),
                             uv, o+d*t, shaderContext(tri+4*h, corners, __float_as_int(entry.y), uv, d, rayDP+t*rayDD, shaderPath),
                             mk(0,0,0), -1, 0, mk(0,0,0), pick, canScatter,
                             crossings+1 < int(fabsf(entry.w)), !path.fromDiffuse || !(worldFlags & 512));
        if(filmPass==FILM_NORMAL) {
            guide=dot(lobe.holdout,mk(1,1,1))==3 ? mk(0,0,0) : lobe.averageNormal;
            break;
        }
        if(holdout) {
            coverage-=dot(T,mk(1,1,1)-lobe.transparent)/3.f;
            if(crossings+1>=int(fabsf(entry.w)) || dot(lobe.transparent,mk(1,1,1))<=0) break;
            lobe.weight=1;
            lobe.base=lobe.transparent;
            lobe.attenuation=mk(1,1,1);
            lobe.crossing=true;
        } else if(cameraPath) {
            coverage-=dot(T,lobe.holdout)/3.f;
            if(dot(lobe.holdout,mk(1,1,1))==3) { L=beforeEmission; break; }
        }
        if(lobe.weight==0) break;
        if (lobe.invAbbe>0 && lobe.ior!=1) {
          if(lobe.glassFlags&4) baseIor=lobe.ior;
          if (wavelength==0) {
            float band, unusedBand;
            if (cyclesBoxMode) band=cyclesDraw(sequence,28).x; else sobol2(key, mask, (unsigned)s, 0x5a000000u, band, unusedBand);
            SpectralDraw draw=spectralDraw(data,job.ntri,band,(lobe.glassFlags&4)!=0);
            wavelength=draw.wave;
            T=T*draw.rgb;
          }
          lobe.ior = dispersedIndex(lobe.ior,lobe.invAbbe,wavelength);
        }
        T = T * lobe.weight * lobe.attenuation;
        if(lobe.portal && !lobe.crossing) {
            T=T*lobe.base;
            o=lobe.portalPosition;
            if(dot(lobe.portalDirection,lobe.portalDirection)>0) d=lobe.portalDirection;
            rayDP+=t*rayDD;
            path.portals=++portals;
            ++crossings;
            --b;
            noMis=true;
            continue;
        }
        if (lobe.crossing) {
          P3 gn = hitNormal(tri+4*h,d);
          inside = crossBoundary(inside, lobe.passBoundary, dot(d,gn)<0);
          nm = inside ? nmAll : nmOut;
          T = T * lobe.base;
          o = o + d*t + gn*(dot(gn,d)<0 ? -1e-4f : 1e-4f);
          lightRay = lightEvent;
          lightPdf = hitPdf;
          passedDistance = pathDistance;
          ++crossings;
          --b;
          continue;
        }
      }
    }
    if(filmPass==FILM_DIRECT && b>0 && composed) break;
    float alphaFloor = minPdf < job.filter_glossy ? .5f*sqrtf(1-minPdf/job.filter_glossy) : 0.f;
    GlassFilter gf = {};
    P3 glassNormal = {};
    if (camera.w>=4 && (sk < 0 || lobe.ior > 0) &&
        !(filmPass==FILM_NORMAL && sk<0 && corners[3*(-sk-1)].w==3)) {
      P3 gn=tri[4*h+1].w>=2.f ? ribbonNormal(curveAxis(mk(tri[4*h+1])-mk(tri[4*h]),tri[4*h+1].w,tri[4*h+2].z,uv.x),d,uv.x,uv.y) : triNormal(tri+4*h);
      guide=camera.w==4 ? (composed ? lobe.base : mk(tri[4*h+3])) :
          (dot(lobe.normal,lobe.normal)>0 ? lobe.normal : gn*(dot(gn,d)<0 ? 1.f : -1.f));
      break;
    }
    if (sk < 0 || lobe.ior > 0) {
      V sp = {lobe.ior, (lobe.glassFlags&4) ? 1.f : -1.f, lobe.boundary, 3};
      if (sk < 0) sp = corners[3 * (-sk - 1)];
      if (sp.w == 2.0f) {
        int im = __float_as_int(tri[4 * h].w);
        P3 rgb = sampleImage(data + __float_as_int(data[4].w), corners + 3 * (im - 1), uv);
        float strength = fmaxf(sp.z, sp.y + sp.x * (float)path.diffuse);
        for (int k = 1; k <= 2; ++k) {
          V gain = corners[3 * (-sk - 1) + k];
          strength *= (float)portals > gain.x ? gain.z : gain.y;
        }
        L = L + capHit(T * (rgb * rgb) * strength, cap);
        break;
      }
      if (filmPass!=FILM_NORMAL && ((sp.w != 1.0f && b >= job.depth) || (sp.w == 3.0f && !canScatter))) break;
      rayDP += t * rayDD;
      if (sp.w == 3.0f) {
        // Glass: sp = {ior, Principled transmission or -1, medium, 3}.
        // Align the smooth normal (b.w) with the geometric normal facing d. If d or the
        // outgoing direction lies in the wrong hemisphere, retry with the geometric normal.
        P3 gn = hitNormal(tri + 4 * h, d);
        bool enter = dot(d, gn) < 0.0f;
        P3 ng = enter ? gn : gn * -1.0f;  // faces the incoming ray
        float ior = sp.x, r1, r2;
        sobol2(key, mask, (unsigned)s, 1u + (unsigned)b, r1, r2);
        P3 glassDraw = cyclesBoxMode ? cyclesDraw(sequence,19+16*(b+crossings)) : P3{};
        if (cyclesBoxMode) r1 = glassDraw.z;
        // Only the glass fraction reverses the IOR on exit.
        bool opaque = sp.y >= 0.0f && sp.y < 1.0f && r2 >= sp.y;
        if (!opaque && sp.z>0) ior/=exteriorIor(media,nmOut,nmAll,inside,sp.z);
        float eta = (enter || opaque) ? 1.0f / ior : ior;
        P3 film = lobe.film;
        film.z = 1/eta;
        if (!enter) film.y *= film.z;
        P3 n = ng;
        if (tri[4*h+1].w >= 2.f) n = ribbonNormal(curveAxis(mk(tri[4*h+1])-mk(tri[4*h]),tri[4*h+1].w,tri[4*h+2].z,uv.x),d,uv.x,uv.y);
        else if (int gi = composed ? sk : __float_as_int(tri[4 * h + 1].w); gi > 0) {
          const V* gs = corners + 3 * (gi - 1);
          P3 q = mk(gs[0]) * (1 - uv.x - uv.y) + mk(gs[1]) * uv.x + mk(gs[2]) * uv.y;
          if (dot(q, q) > 1e-12f) {
            n = norm(q);
            if (dot(n, ng) < 0.0f) n = n * -1.0f;
          }
        }
        if (composed && dot(lobe.normal, lobe.normal) > 0) n = lobe.normal;
        if (!composed) n = glassBumps(corners + 3 * (-sk - 1), o + d * t, n, ng, rayDP);
        if(filmPass==FILM_NORMAL) { guide=n; break; }
        if (!(dot(d, n) < 0.0f)) n = ng;
        P3 wi = d;
        bool reflect = false;
        float alpha = composed ? lobe.roughness*lobe.roughness : corners[3 * (-sk - 1) + 2].y;
        if (alpha*alpha <= 2e-10f) alpha = 0;
        bool sheet=(lobe.glassFlags&8)!=0;
        SheetEvent se={};
        if(sheet) {
          if(dot(d-n*(2*dot(d,n)),ng)<=0) n=ng;
          se=sampleSheet(data+__float_as_int(data[0].w)-289,-dot(d,n),lobe.base,
                         lobe.sheetTint,lobe.film,alpha,r1,path.depth>0);
          reflect=se.mirror;
          wi=reflect ? d-n*(2*dot(d,n)) : d;
          alpha=se.alpha;
          film={};
        }
        for (int pass = 0; !sheet && alpha == 0 && pass < 2; ++pass) {
          float ci = -dot(d, n);
          if (ior == 1.0f && film.x<=0) {  // index matched: exactly straight, grazing included
            wi = d;
            reflect = false;
          } else {
            float s2 = eta * eta * fmaxf(0.0f, 1.0f - ci * ci), F = 1.0f, ct = 0.0f;
            if (s2 < 1.0f) {  // otherwise total internal reflection
              ct = sqrtf(1.0f - s2);
              float rs = (eta * ci - ct) / (eta * ci + ct), rp = (ci - eta * ct) / (ci + eta * ct);
              F = dispersiveFresnel(.5f * (rs * rs + rp * rp),eta,baseIor);
            }
            if (film.x>0) F = filmMean(filmFresnel(ci,film));
            reflect = !(r1 >= F);
            wi = norm(reflect ? d + n * (2.0f * ci) : d * eta + n * (eta * ci - ct));
          }
          float side = dot(wi, ng);
          if ((reflect ? side > 0.0f : side < 0.0f) || (n.x == ng.x && n.y == ng.y && n.z == ng.z)) break;
          n = ng;
        }
        gf = {n, d*(-1.f), composed ? lobe.base : mk(tri[4*h+3]), ior == 1 ? 0.f : fmaxf(alpha, alphaFloor), ior, enter ? ior : 1/ior,
              sp.y < 0 ? 1.f : sp.y, sp.y >= 0,
              !path.fromDiffuse || !(worldFlags & 256), !path.fromDiffuse || !(worldFlags & 512),
              lobe.tangent, film, lobe.aspect, lobe.refraction>0, (lobe.glassFlags&16)!=0 || (lobe.refraction>0 && !lobe.ggxRefraction),baseIor, sheet ? (reflect ? 1 : -1) : 0};
        if(sheet) { gf.tint=se.tint; gf.alpha=fmaxf(alpha,alphaFloor); }
        if (!composed) gf.tint = glassCompensate(gf, corners + 3 * (-sk - 1), enter);
        if (gf.alpha > 0) {
          int nsun = job.sun_offset ? int(data[job.sun_offset].x) : 0;
          for (int k = 0; k < job.nlight + nsun; k++) {
            bool sun = k >= job.nlight;
            int idx = sun ? k - job.nlight : k;
            const V* lamp = sun ? data + job.sun_offset + 1 + 3*idx : lit + 5*k;
            float u, v, ts;
            sobol2(key, mask, s, (sun ? 0x70000000u + (unsigned(idx)<<16) : 129u + 128u*k) + b, u, v);
            int hidden = (sun ? int(lamp[1].w) : lampFlags(lamp));
            if ((hidden&excluded) || (!sun && beyondLightLimit(data,idx,path.depth))) continue;
            if ((hidden & 3) == 3 && gf.transmission == 1) continue;
            if (cyclesBoxMode && !sun) {
              P3 lightDraw = cyclesDraw(sequence,17+16*(b+crossings));
              u = lightDraw.x; v = lightDraw.y;
            }
            GlassLight src = glassLight(lamp, sun, o + d*t, u, v, cyclesBoxMode);
            if (sun) src.power = src.power * sunTint(data + job.sun_offset, idx, src.l)*skyFactor(data,src.l,path,1+job.nlight+idx);
            if (!(src.dist > 0)) continue;
            if (!sun) src.power=src.power*lampFactor(data,lamp,k,o+d*t,src.l,src.dist,path);
            P3 origin = o + d*t + ng*(dot(ng,src.l)<0 ? -1e-4f : 1e-4f);
            float limit = src.dist*(1-1e-4f);
            int group=sun ? int(lamp[2].z) : shadowGroup(lamp);
            if ((!sun && !castsShadow(lamp)) || group || trace(scene, origin, src.l, limit, true, ts, uv, true) < 0) {
              Principled e = glassEvalVisible(gf, src.l, hidden);
              P3 value = T * src.power * e.f * misPower(1.f, e.pdf * src.invPdf);
              if (nmOut) value = value * transmittance(media, nmOut, origin, src.l, src.dist);
              unsigned shadowMedia = dot(ng, src.l) < 0 ? crossBoundary(inside, sp.z, enter) : inside;
              if ((sun ? group>=0 : castsShadow(lamp)) && (sglass || (shadowMedia && nmAll > nmOut)))
                value = value * lightPass(scene, job.ntri, crossings, tri, corners, media, nmAll, nmOut, origin, src.l, limit, shadowMedia,0,nullptr,-1,false,path,group);
              L = L + capHit(value,sampleCap);
            }
          }
          float u, v;
          sobol2(key, mask, s, 0x49000000u+b, u, v);
          if (cyclesBoxMode) { u=glassDraw.x; v=glassDraw.y; }
          GlassSample gs = glassSample(gf, r2, u, v, r1, cyclesBoxMode);
          if (!gs.valid || ((dot(ng, gs.l)>0)!=gs.reflect)) break;
          if (!gs.diffuse && !(gs.reflect ? gf.allowReflect : gf.allowRefract)) break;
          Principled e = glassSampleEval(gf, gs);
          if (!(e.pdf > 0)) break;
          T = T * e.f * (1/e.pdf);
          if (!(fmaxf(fabsf(T.x), fmaxf(fabsf(T.y), fabsf(T.z))) > 0)) break;
          minPdf = fminf(minPdf, e.pdf);
          if (sp.z != 0 && !gs.reflect) {
            inside = crossBoundary(inside, sp.z, enter);
            nm = inside ? nmAll : nmOut;
          }
          o = o + d*t + ng*(gs.reflect ? 1e-4f : -1e-4f);
          d = gs.l;
          previousExcluded=excluded;
          lightRay = gs.diffuse ? 4 : gs.reflect ? 1 : 2;
          lightPdf = e.pdf;
          rayDD = fmaxf(rayDD, fminf(1.f, job.filter_glossy) * (gs.diffuse ? 1.f : glassWidth(gf,alpha,alphaFloor)));
          noMis = true;
          worldMask = worldVisibility(worldFlags, gs.diffuse ? 32 : gs.reflect ? 64 : 128);
          if(cameraPath && !gs.diffuse && !gs.reflect && alpha<=glassLimit) ++glassDepth;
          path = advancePath(path, gs.diffuse, gs.reflect);
          continue;
        }
        if (opaque && (!reflect || !gf.allowReflect)) {
          glassNormal = n;
        } else {
          if (!(reflect ? gf.allowReflect : gf.allowRefract)) break;
          if (film.x>0) T = T*filmWeight(-dot(n,d),film,reflect);
          if (!(reflect && sp.y >= 0.0f)) T = T * gf.tint;
          if (!(fmaxf(fabsf(T.x), fmaxf(fabsf(T.y), fabsf(T.z))) > 0.0f)) break;
          // Transmission through `medium` glass (sp.z) moves the path in or out of its interior media.
          if (sp.z != 0.0f && !reflect) {
            inside = crossBoundary(inside, sp.z, enter);
            nm = inside ? nmAll : nmOut;
          }
          o = o + d * t + ng * (reflect ? 1e-4f : -1e-4f);
          d = wi;
          noMis = true;
          worldMask = worldVisibility(worldFlags, reflect ? 64 : 128);
          if(cameraPath && !reflect && alpha<=glassLimit) ++glassDepth;
          path = advancePath(path, false, reflect);
          path.singular=true;
          previousExcluded=excluded;
          lightRay = reflect ? 1 : 2;
          continue;
        }
      } else {
        // A crossing counts as a transparent bounce and leaves the bounce budget alone
        // (kernel/integrator/path_state.h). gate[1].w is the budget + 1, negative with a radial mix.
        const V* gate = corners + 3 * (-sk - 1);
        if (crossings + 1 >= int(fabsf(gate[1].w))) break;
        P3 x = o + d * t, mirror = mk(gate[1]), offset = mk(sp), tint = mk(tri[4 * h + 3]);
        if (gate[1].w < 0.0f) {
          // Portal Depth counts prior crossings. Only odd sectors beyond the scaled radius switch.
          if (portals > 0) tint = mk(gate[2]);
          P3 p = x - mk(gate[3]), scaled = p * mk(gate[4]);
          if ((float)portals < gate[2].w && sqrtf(dot(scaled, scaled)) > gate[3].w) {
            float y = p.y * gate[6].w - p.z * gate[5].w;
            float turn = atan2f(y, p.x) / 6.28318530718f + (y < 0.0f ? 1.0f : 0.0f);
            if ((int)floorf(gate[4].w * turn) & 1) {
              tint = mk(gate[5]);
              offset = mk(gate[6]);
              mirror = mk(gate[7]);
            }
          }
        }
        T = T * tint;
        if (!(fmaxf(fabsf(T.x), fmaxf(fabsf(T.y), fabsf(T.z))) > 0.0f)) break;
        path.portals=++portals;
        ++crossings;
        --b;
        o = x * mirror + offset;
        d = d * mirror;
        noMis = true;
        continue;
      }
    }
    if (camera.w<4 && !canScatter && !(worldFlags & 1024)) break;
    if (sk >= 0) rayDP += t * rayDD;
    P3 n = hitNormal(tri + 4 * h, d);
    if (dot(n, d) > 0.0f) n = n * -1.0f;  // two-sided: face the incoming ray
    int mapping = __float_as_int(tri[4 * h].w);
    const V* mp = mapping ? corners + 3 * (mapping - 1) : corners;
    P3 alb = mapping ? sampleImage(data + __float_as_int(data[4].w), mp, uv)
                     : mk(tri[4 * h + 3]);
    bool screen = mapping && (int(mp[1].w) & 4);
    P3 p = o + d * t + n * 1e-4f;
    P3 ng = n;
    // Only diffuse glass falls through with a negative index. Its packed color
    // is sqrt(base), and the normal has already been interpolated and bumped.
    int index = sk;
    if (sk < 0) {
      alb = alb * alb;
      n = glassNormal;
    } else if (index) {
      const V* ns = corners + 3 * (index - 1);
      P3 q = mk(ns[0]) * (1 - uv.x - uv.y) + mk(ns[1]) * uv.x + mk(ns[2]) * uv.y;
      if (dot(q, q) > 1e-12f) n = norm(dot(q, ng) < 0 ? q * -1.0f : q);
    }
    bool strand = tri[4 * h + 1].w >= 2.f;
    if (strand && index >= 0) n = ribbonNormal(curveAxis(mk(tri[4*h+1])-mk(tri[4*h]),tri[4*h+1].w,tri[4*h+2].z,uv.x), d, uv.x,uv.y);
    int normalMap = sk < 0 || strand ? 0 : __float_as_int(tri[4 * h + 1].w);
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
        P3 hn = tri[4*k+1].w>=2.f ? ribbonNormal(curveAxis(mk(tri[4*k+1])-mk(tri[4*k]),tri[4*k+1].w,tri[4*k+2].z,huv.x),ng*c[0].z,huv.x,huv.y) : triNormal(tri + 4 * k);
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
    // c.w (gpu.rs): bump >= 0, or noshadow -1 / -(bump + 2) on ordinary triangles.
    int bump = __float_as_int(tri[4 * h + 2].w);
    bump = bump >= 0 ? bump : (bump <= -3 ? -bump - 2 : 0);
    if (bump) n = bumpNormal(corners + 3 * (bump - 1), uv.x, uv.y, n, ng, rayDP);
    bool mapped = normalMap || bump;
    if (composed && dot(lobe.normal, lobe.normal) > 0) { n = lobe.normal; mapped = true; }
    // Principled metallic-roughness (data[0].w: one float4 per triangle). metallic < 0 is
    // the legacy diffuse path. Read before the light loop, whose shadow rays clobber uv.
    float metallic = -1, a2 = 0;
    bool mirror = false;  // Cycles-singular roughness: Suns see a perfect mirror (principledSingular)
    PrincipledMs ms = {};
    bool glossyOnly = false;  // every lobe glossy: bump shadowing keeps only its side test (B18)
#define BR_SURFACE_EVAL(dir) principledEval(alb,metallic,a2,n,wo,dir,ms)
    if (int po = __float_as_int(data[0].w)) {
      V pr = data[po + h];
      if (composed) {
        alb = lobe.base;
        pr = {lobe.metallic, lobe.roughness, 0, lobe.multi};
      } else if (worldFlags & 1024) {
        V entry = data[po + job.ntri + h];
        int code = __float_as_int(entry.x);
        if (code) {
          ShaderSurface surface = shaderSurface(data + code, data + __float_as_int(data[4].w), corners,
                                                __float_as_int(entry.y), uv, o + d * t,
                                                shaderContext(tri+4*h, corners, __float_as_int(entry.y), uv, d, rayDP, shaderPath),
                                                alb, pr.x, pr.y, mk(0, 0, 0));
          if (dot(surface.normal, surface.normal) > 0) { n = surface.normal; mapped = true; }
          alb = surface.base;
          P3 tint = surface.transparent;
          if(filmPass==FILM_NORMAL) { guide=n; break; }
            if(holdout) {
              coverage-=dot(T,mk(1,1,1)-tint)/3.f;
              if(crossings+1>=int(fabsf(entry.w)) || dot(tint,mk(1,1,1))<=0) break;
          }
          float passWeight = fmaxf(tint.x, fmaxf(tint.y, tint.z));
          if (passWeight > 0 && crossings + 1 < int(fabsf(entry.w))) {
            float reflectWeight=canScatter && !holdout ? fmaxf(0.f, fmaxf(alb.x, fmaxf(alb.y, alb.z))) : 0.f;
            float chance = passWeight / (passWeight + reflectWeight);
            float pick, unused;
            sobol2(key, mask, (unsigned)s, 0x52000000u + (unsigned)(b + crossings), pick, unused);
            if (reflectWeight == 0 || pick < chance) {
              T = T * tint * (1.f / chance);
              o = o + d * t - ng * 1e-4f;
              lightRay = lightEvent;
              lightPdf = hitPdf;
              passedDistance = pathDistance;
              ++crossings;
              --b;
              continue;
            }
            T = T * ((passWeight + reflectWeight) / reflectWeight);
          }
          pr.x = surface.metallic;
          pr.y = surface.roughness;
        }
      }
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
        mirror = principledSingular(rough);
        float alpha = rough * rough;
        int ci = __float_as_int(pr.w);
        const V* coat = ci < 0 ? corners + 3 * (-ci - 1) : nullptr;
        bool multi = coat ? coat[1].w != 0 : pr.w != 0;
        ms = principledEnergy(data + po - 289, alb, rough, dot(n, d * -1.0f), multi,lobe.glossy,lobe.edgeLoss);
        if(composed) {
            ms.film=lobe.film;
            ms.graphIor=lobe.coatIor;
            ms.sheen=lobe.sheen;
            ms.physicalMetal=lobe.physicalMetal; ms.beckmann=lobe.beckmann;
            ms.glossy=lobe.glossy; ms.ashikhmin=lobe.ashikhmin; ms.edgeLoss=lobe.edgeLoss;
            ms.etaMetal=lobe.etaMetal; ms.kMetal=lobe.kMetal;
            ms.tangent=lobe.tangent;
            ms.aspect=lobe.aspect;
            if(ms.graphIor>0) {
                ms.dielectric=1;
                ms.diffuse=0;
                alpha=rough*rough;
            }
            if(ms.sheen>0) { mirror=false; alpha=1; }
            if(lobe.hairKind) {
                float tube=index>0 ? corners[3*(index-1)].w : 0.f;
                P3 axis=tube>0 ? decodeAxis(int(tube)-1) : curveAxis(mk(tri[4*h+1])-mk(tri[4*h]),tri[4*h+1].w,tri[4*h+2].z,uv.x);
                float across=tube>0 ? dot(n,norm(cross(d,axis))) : uv.y;
                float radius=tri[4*h+2].x*(1-uv.x)+tri[4*h+2].y*uv.x;
                float coverage=strand && path.depth==0 && radius>0 ? .5f*rayDP/radius : 1.f;
                ms.hair=surfaceHair(lobe,alb,n,ng,d*-1.0f,axis,mk(tri[4*h+2])-mk(tri[4*h]),
                                    strand || tube>0,across,alphaFloor,coverage);
                if(!ms.hair.kind) break;
                // Lights hidden from one ray type treat hair as glossy.
                ms.graphIor=1;
            }
        }
        // Reflective Caustics off after a diffuse scatter (kernel/svm/closure.h): drop the metallic lobe,
        // which still attenuates the layers below, and the specular lobe, which then does not.
        if (path.fromDiffuse && (worldFlags & 256) && !(ms.graphIor > 0) && !(ms.sheen > 0) && !ms.hair.kind) {
          ms.conductor = mk(0, 0, 0);
          ms.dielectric = 0;
          ms.diffuse = 1;
          ms.film.x = 0;
        }
        if (coat) {
          const V* pixels = data + __float_as_int(data[4].w);
          const V* table = corners + 3 * (__float_as_int(coat[2].z) - 1);
          float wc = coat[2].x, rc = coat[2].y;
          float w = wc ? coatChannel(sampleImage(pixels, coat + 3, uv), wc) : coat[0].x;
          float r = rc ? coatChannel(sampleImage(pixels, coat + (wc ? 6 : 3), uv), rc) : coat[0].y;
          ms = principledCoat(ms, coat, table, dot(n, d * -1.0f), w, r);
        }
        if (alphaFloor*alphaFloor > 2e-10f) {
          mirror = false;
          alpha = fmaxf(alpha, alphaFloor);
          ms.coatA2 = fmaxf(ms.coatA2, alphaFloor*alphaFloor);
        }
        a2 = mirror && (composed || ms.film.x>0 || ms.graphIor>0 || ms.coatScale > 0 || (job.sun_offset && data[job.sun_offset].y)) ? 0.f : alpha * alpha;
        // A fully metallic lobe is all glossy: raise a shading normal that reflects below the surface.
        if (metallic >= 1 && !ms.hair.kind && !(ms.sheen > 0)) {
          P3 up = dot(ng, d) > 0 ? ng * -1.0f : ng;
          P3 gap = n - up;
          if (dot(gap, gap) > 1e-12f) n = validSpecularNormal(up, d * -1.0f, n);
        }
        glossyOnly = !ms.hair.kind && !(ms.sheen > 0) && (metallic >= 1 || ms.graphIor > 0);
      }
    }
    if (camera.w>=4) { guide=camera.w==4 ? alb : n; break; }
    if(!canScatter || (filmPass==FILM_DIRECT && b>0)) break;
    if(lobe.translucent) {
        ng=ng*(-1.f); n=n*(-1.f); ns=ns*(-1.f);
        p=p+ng*2e-4f;
    }
    if(lobe.refraction>0) {
        float u,v;
        sobol2(key,mask,s,1u+unsigned(b),u,v);
        float eta=dot(hitNormal(tri+4*h,d),d)<0 ? 1/lobe.refraction : lobe.refraction;
        float alpha=lobe.roughness*lobe.roughness;
        float z=1/sqrt(1-alpha*alpha*log(higher(1-u,1e-12f)));
        P3 micro=directionAbout(n,z,v);
        float ci=-dot(d,micro), k=1-eta*eta*(1-ci*ci);
        if(k<0 || ci<=0) break;
        P3 outDir=d*eta+micro*(eta*ci-sqrt(k));
        if(dot(outDir,ng)>=0 || dot(outDir,n)>=0) break;
        float nv=higher(-dot(d,n),1e-8f);
        T=T*alb*(ci*beckmannMask(nv,alpha)*beckmannMask(-dot(outDir,n),alpha)/(nv*z));
        d=outDir;
        o=p-ng*2e-4f;
        noMis=true;
        worldMask=worldVisibility(worldFlags,128);
        path=advancePath(path,false,false);
        path.singular=alpha==0;
        previousExcluded=excluded;
        lightRay=2;
        continue;
    }
    int exitIndex = h;
    if (composed && lobe.walk && dot(lobe.radius,lobe.radius)>0) {
      const int* objects = (const int*)(data + __float_as_int(data[3].w));
      int object = objects[h];
      unsigned flightDim = 0x58000000u + unsigned(b+crossings)*1024u;
      float u,v;
      sobol2(key,mask,s,++flightDim,u,v);
      Walk walk = walkStart(ng,alb,lobe.radius,lobe.walkG,u,v,lobe.walkMode);
      bool escaped = walk.radius==0;
      if (!escaped && lobe.walkIor>0) {
        walk.dir = walkEntry(lobe,n,d,u,v);
        if (dot(walk.dir,ng)>=0) break;
      }
      P3 pos = o+d*t;
      for (int step=0;step<256 && !escaped;step++) {
        sobol2(key,mask,s,++flightDim,u,v);
        float distance = walkDistance(walk,lobe.radius,u);
        float2 bary;
        int k = traceLocal(scene,objects,object,step==0 ? -3-h : -2,pos,walk.dir,false,distance,bary);
        if (walk.balance) walk.weight = walkBalance(walk.weight,lobe.radius,distance,k>=0);
        pos = pos + walk.dir*distance;
        if (k>=0) {
          exitIndex = k;
          ng = hitNormal(tri+4*k,walk.dir);
          if (dot(ng,walk.dir)<0) ng = ng*(-1.f);
          n = ng;
          index = __float_as_int(tri[4*k+3].w);
          if (index>0) {
            const V* normals = corners+3*(index-1);
            P3 q = mk(normals[0])*(1-bary.x-bary.y)+mk(normals[1])*bary.x+mk(normals[2])*bary.y;
            if (dot(q,q)>1e-12f) n = norm(dot(ng,q)<0 ? q*(-1.f) : q);
          }
          ns = n;
          mapped = false;
          p = pos+ng*1e-4f;
          escaped = true;
          break;
        }
        walk.weight = walk.weight*walk.alpha;
        if (step>=3) {
          float survive = fminf(.99f,fmaxf(walk.weight.x,fmaxf(walk.weight.y,walk.weight.z)));
          if (v>=survive) break;
          walk.weight = walk.weight*(1/survive);
        }
        sobol2(key,mask,s,++flightDim,u,v);
        walk.dir = directionAbout(walk.dir,walkCosine(lobe.walkG,u),v);
      }
      if (!escaped) break;
      alb = walk.weight;
    } else if (composed && dot(lobe.radius,lobe.radius)>0) {
      float u,v;
      sobol2(key,mask,s,0x57000000u+unsigned(b+crossings),u,v);
      int ch = int(3*u);
      float radius = ch==0 ? lobe.radius.x : ch==1 ? lobe.radius.y : lobe.radius.z;
      float r = -radius*logf(fmaxf(1-v,1e-7f));
      float reach = r+1e-3f, limit = 2*reach, tExit;
      P3 start = p+ng*(reach-1e-4f)+directionAbout(ng,0.f,3*u-floorf(3*u))*r;
      float2 bary;
      int k = trace(scene,start,ng*(-1.f),limit,false,tExit,bary,false);
      auto dir = data+__float_as_int(data[0].w)+job.ntri;
      if (k>=0 && __float_as_int(dir[k].x)==__float_as_int(dir[h].x)) p=start-ng*(tExit-1e-4f);
      T=T*diffusionWeight(lobe.radius,r,radius);
    }
    bool principled = metallic >= 0;
    P3 wo = d * -1.0f;
    unsigned dim = 129u + b;
    bool sphereMis = !Grouped && cyclesBoxMode && (worldFlags & 2048) && job.nlight==1 && sphereLight(lit);
    if constexpr (!Grouped) {
      // Point clamp: each light's weighted contribution, throughput included, is clamped at
      // p * limit, p its selection probability: the direct limit at the first scatter vertex,
      // else the indirect one. A zero limit leaves that class unclamped; p = 0 adds nothing.
      float pointCap = 0.0f, pmf0 = 0.0f, pmf1 = 0.0f;
      if (pointMode) {
        pointCap = b == 0 ? data[limits].x : data[limits].y;
        if (pointCap > 0.0f && pointMode == 2) treePmf(lit, job.nlight, p, n, pmf0, pmf1);
      }
      bool pair = cyclesBoxMode && pointCap==0 && job.nlight==2 && lit[0].w==0 && lit[5].w==0
                  && !finiteLight(lit) && !finiteLight(lit+5);
      P3 lightDraw = cyclesBoxMode ? cyclesDraw(sequence,17+16*(b+crossings)) : P3{};
      if (pair) treePmf(lit,job.nlight,p,n,pmf0,pmf1);
      for (int l = 0; l < job.nlight; ++l) {
        const V* light = lit + 5 * l;
        if (pair && (l!=int(2*lightDraw.z-floorf(2*lightDraw.z)<pmf1) || (l ? pmf1 : pmf0)<=0)) continue;
        bool spot = light[0].w == 3, area = light[0].w && !spot;
        float u = 0, v = 0;
        if (cyclesBoxMode) { u=lightDraw.x; v=lightDraw.y; }
        else if (finiteLight(light)) {
          if(job.jitter_offset < -1 && job.nlight==1 && area) {
              unsigned at=tabulatedIndex(x,y,job.seed,job.sample_total,s,17+16*(b+crossings));
              V xy=data[-job.jitter_offset+int(at>>1)];
              u=(at&1u) ? xy.z : xy.x;
              v=(at&1u) ? xy.w : xy.y;
          } else sobol2(key, mask, s, dim, u, v);
          dim += 128u;
        }
        LampTarget target = lampTarget(light, p, u, v, !principled, cyclesBoxMode);
        P3 tl = target.w;
        float ratio = target.ratio;
        float d2 = dot(tl, tl), dist = sqrtf(d2);
        P3 wl = tl * (dist>0 ? 1.0f / dist : 0.f);
        float c = (ms.hair.kind ? 1.0f : dot(n, wl)) * target.projection, ts;
        if (pair) c /= l ? pmf1 : pmf0;
        if (ratio > 0.0f) {
          // The estimate is f L cos_n omega: only the emitter's facing test, no 1/d2 or emitter cosine.
          if (!(dot(mk(light[4]), wl) > 0.0f)) continue;
        } else if (area) c *= fmaxf(0.0f, dot(mk(light[4]), wl));
        if (area) c *= areaFalloff(light,d2);
        if (spot && c > 0.0f) c *= spotOnce(light, p, wl * -1.0f);
        if (c <= 0.0f || d2 <= 0.0f || ((index || mapped) && dot(ng, wl) <= 0)) continue;
        if (mapped && (c *= glossyOnly ? bumpHemisphere(ns, n, wl) : bumpShadowingOnce(ns, n, wl)) <= 0.0f) continue;
        if ((lampFlags(light)&excluded) || beyondLightLimit(data,l,path.depth)) continue;
        c *= toonWeight(lobe,n,wo,wl) * lampVisibility(lampFlags(light), principled, alb, metallic, a2, n, wo, wl, ms);
        if (principled && (worldFlags & 2048))
          c *= localLightWeight(light, target.projection, wl, dist, BR_SURFACE_EVAL(wl).pdf);
        if (!principled && sphereMis)
          c *= localLightWeight(light, target.projection, wl, dist, dot(n,wl)*invPi);
        float lightCap = 0.0f;
        if (pointCap > 0.0f) {
          float sel = pointMode == 1 ? 1.0f / job.nlight : l == 0 ? pmf0 : l == 1 ? pmf1 : 0.0f;
          lightCap = sel * pointCap;
          if (!(lightCap > 0.0f)) continue;  // never selected (or p * limit underflows): zero
        }
        if (castsShadow(light) && !shadowGroup(light) && trace(scene, p, wl, dist * (1.0f - 1e-4f), true, ts, uv, true) >= 0) continue;
        // c holds every geometric factor (n.wl, emitter facing, spot cone, bump shadowing); the
        // surface supplies f(wo, wl) without the cosine. Media attenuate the light over the full
        // distance. They scale an input, not the sum, so scenes without media keep their FMAs.
        P3 power = mk(light[1])*lampFactor(data,light,l,p,wl,dist,path);
        if (nmOut) power = attenuate(power, transmittance(media, nmOut, p, wl, dist));
        if (castsShadow(light) && (sglass || (inside && nmAll > nmOut))) power = power * lightPass(scene, job.ntri, crossings, tri, corners, media, nmAll, nmOut, p, wl, dist * (1.0f - 1e-4f), inside,0,nullptr,-1,false,path,shadowGroup(light));
        // Point clamp scenes are Lambert only (scene.rs), so the clamped term is the legacy one.
        if (lightCap > 0.0f) L = L + capHit(T * alb * orenWeight(lobe, n, wo, wl) * power * (c * invPi / d2), lightCap);
        else if (principled) L = L + capHit(T * BR_SURFACE_EVAL(wl).f * power * (c / d2),sampleCap);
        else if (ratio > 0.0f) L = L + capHit(T * alb * orenWeight(lobe, n, wo, wl) * power * (c * ratio * invPi),sampleCap);
        else L = L + capHit(T * alb * orenWeight(lobe, n, wo, wl) * power * (c * invPi / d2),sampleCap);
      }
    } else {
      // Unoccluded contribution of a light that passed lightGeometry, as accumulated above.
      auto unoccluded = [&](const V* light, P3 wl, float c, float d2) {
        return principled ? T * BR_SURFACE_EVAL(wl).f * mk(light[1]) * (c / d2)
                          : T * alb * orenWeight(lobe, n, wo, wl) * mk(light[1]) * (c * invPi / d2);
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
          float d2, c, ts, projection;
          if (!lightGeometry(light, p, n, ng, ns, index, mapped, ms.hair.kind != 0, key, mask, s, dim, wl[j], dist[j], d2, c, projection)) continue;
          if ((lampFlags(light)&excluded) || beyondLightLimit(data,l,path.depth)) continue;
          c *= toonWeight(lobe,n,wo,wl[j]) * lampVisibility(lampFlags(light), principled, alb, metallic, a2, n, wo, wl[j], ms);
          if (principled && (worldFlags & 2048)) {
            c *= localLightWeight(light, projection, wl[j], dist[j], BR_SURFACE_EVAL(wl[j]).pdf);
          }
          P3 factor=lampFactor(data,light,l,p,wl[j],dist[j],path);
          f[j] = unoccluded(light, wl[j], c, d2)*factor;
          if (hugeTerm(f[j])) {
            // No finite pdf represents an inf or NaN term: shadow-test it on its own, as br_render
            // does, and keep it out of the pick. Its contribution is the exact product of its factors
            // (and T with media), so it is finite whenever the light it adds is.
            if (trace(scene, p, wl[j], dist[j] * (1.0f - 1e-4f), true, ts, uv, true) < 0) {
              P3 a = principled ? T * BR_SURFACE_EVAL(wl[j]).f : T * alb * orenWeight(lobe, n, wo, wl[j]);
              P3 tr = nmOut ? transmittance(media, nmOut, p, wl[j], dist[j]) : mk(1, 1, 1);
              if (sglass || (inside && nmAll > nmOut)) tr = tr * pass(p, wl[j], dist[j] * (1.0f - 1e-4f));
              L = L + exactProduct(a, mk(light[1])*factor, principled ? c / d2 : c * invPi / d2, tr);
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
        if (nmOut) fk = attenuate(fk, transmittance(media, nmOut, p, wk, dk));
        if (sglass || (inside && nmAll > nmOut)) fk = fk * pass(p, wk, dk * (1.0f - 1e-4f));
        L = L + fk * (tot / qk);
      }
    }
    // Blender Suns: one uniform solid-angle sample each, infinitely distant shadow ray.
    for (int k = 0, nsun = job.sun_offset ? int(data[job.sun_offset].x) : 0; k < nsun; ++k) {
      const V* sun = data + job.sun_offset + 1 + 3 * k;
      float su, sv;
      sobol2(key, mask, (unsigned)s, 0x70000000u + ((unsigned)k << 16) + (unsigned)b, su, sv);
      P3 wl = sunDirection(mk(sun[0]), sun[0].w, su, sv);
      if (int(sun[1].w)&excluded) continue;
      float cosine = (ms.hair.kind ? 1.0f : fmaxf(0.0f, dot(n, wl))) * toonWeight(lobe,n,wo,wl) * lampVisibility(int(sun[1].w), principled, alb, metallic, a2, n, wo, wl, ms);
      if (cosine > 0.0f && (!(index || mapped) || dot(ng, wl) > 0.0f)) {
        float ts;
        // From the offset hit point p: o is still the previous vertex until the bounce ends.
        if (sun[2].z || trace(scene, p, wl, INFINITY, true, ts, uv, true) < 0) {
          float c = cosf(0.5f * sun[0].w);
          P3 f = !principled ? alb * orenWeight(lobe, n, wo, wl) * invPi
                 : mirror && ms.coatScale == 0 ? alb * ((1 - metallic) * ms.diffuse * invPi)
                             : BR_SURFACE_EVAL(wl).f;
          P3 direct = T * f * mk(sun[1]) * sunTint(data + job.sun_offset, k, wl)*skyFactor(data,wl,path,1+job.nlight+k) * (2.0f / (1.0f + c) * cosine);
          if (mapped) direct = direct * (glossyOnly ? bumpHemisphere(ns, n, wl) : bumpShadowingOnce(ns, n, wl));
          if (nmOut) direct = direct * transmittance(media, nmOut, p, wl, INFINITY);
          if (sun[2].z>=0 && (sglass || (inside && nmAll > nmOut))) direct = direct * pass(p, wl, INFINITY, int(sun[2].z));
          L = L + capHit(direct,sampleCap);
        }
      }
    }
    if (em) {
      // One emitter sample: pick a triangle by power with u (remapped), a uniform point with (u, v).
      float u, v;
      sobol2(key, mask, (unsigned)s, 0x20000000u + (unsigned)b, u, v);
      float2 lb;
      float density;
      int li = sampleEmitter(em, u, v, lb, density);
      // A Map Range emitter is evaluated where it is sampled; a dark point needs no shadow ray.
      const V* lt=tri+4*li;
      EmitterPoint sample=emitterPoint(mk(lt[0]),mk(lt[1]),mk(lt[2]),lt[1].w,p,lb.x,lb.y,density);
      lb=make_float2(sample.u,sample.v);
      P3 tl=sample.offset;
      float d2 = dot(tl, tl), dist = sqrtf(d2);
      P3 wl = tl * (dist>0 ? 1.0f / dist : 0.f);
      P3 e = sample.pdf>0 && li != exitIndex ? emittedAt(data, corners, job.ntri, li, lb, p+tl, wl, lightPath(path,crossings,dist,false)) : mk(0, 0, 0);
      if (fmaxf(e.x, fmaxf(e.y, e.z)) > 0.0f) {
        float c = ms.hair.kind ? 1.0f : dot(n, wl);
        float shadow = mapped && c > 0.0f ? (glossyOnly ? bumpHemisphere(ns, n, wl) : bumpShadowingOnce(ns, n, wl)) : 1.0f, ts;
        float2 suv;
        // Visible when the closest hit up to just past the sample is the sampled triangle itself, or
        // lies at or beyond the sample (the sample missed by rounding at an edge). A blocker any
        // distance in front of the emitter is the closest hit, so it shadows without a margin.
        // A closest shadow query: noshadow triangles are passed through.
        int k;
        if (d2 > 0.0f && c > 0.0f && shadow > 0.0f && !((index || mapped) && dot(ng, wl) <= 0) &&
            (emitterGroup(data,li) || (k = trace(scene, p, wl, dist * 1.001f, false, ts, suv, true)) < 0 || k == li || ts >= dist)) {
          float lp = sample.pdf;
          P3 f;
          float bp;
          if (principled) {
            Principled pe = BR_SURFACE_EVAL(wl);
            f = pe.f;
            bp = pe.pdf;
          } else {
            f = alb * orenWeight(lobe, n, wo, wl) * (invPi*toonWeight(lobe,n,wo,wl));
            bp = c * invPi;
          }
          if (nmOut) e = attenuate(e, transmittance(media, nmOut, p, wl, dist));
          if (sglass || (inside && nmAll > nmOut))
            e = e * lightPass(scene, job.ntri, crossings, tri, corners, media, nmAll, nmOut,
                              p, wl, dist * (1.0f - 1e-4f), inside, 0, nullptr, li,false,path,emitterGroup(data,li));
          int hidden=(rayHidden(data,li,2) ? 4 : 0) | (rayHidden(data,li,4) ? 1 : 0);
          f=f*lampVisibility(hidden,principled,alb,metallic,a2,n,wo,wl,ms);
          L = L + capHit(T * f * e * (c * shadow * misPower(lp, bp) / lp),sampleCap);
        }
      }
    }
    if (!principled) {
      T = T * alb;  // cosine-weighted sampling: (albedo/pi)*cos/pdf == albedo
      if (fmaxf(fabsf(T.x), fmaxf(fabsf(T.y), fabsf(T.z))) <= 0.0f) break;
    }
    float r1, r2;  // r1: azimuth (principled: lobe, then azimuth), r2: radius squared or GGX polar
    sobol2(key, mask, (unsigned)s, (sk < 0 ? 0x48000000u : 1u) + (unsigned)b, r1, r2);
    P3 aux = fabsf(n.x) > 0.5f ? mk(0, 1, 0) : mk(1, 0, 0);
    P3 tu = norm(cross(aux, n)), tv = cross(n, tu);
    PrincipledPick pick = principledPick(metallic, a2, ms, r1);
    bool diffuse = !principled || pick.diffuse;
    bool hairReflect = true;
    if (ms.hair.kind) {
      // Hair draws its lobe from a third number and may leave through the strand.
      float third, unusedHair;
      sobol2(key, mask, (unsigned)s, 0x5b000000u + (unsigned)(b + crossings), third, unusedHair);
      HairSample hs = hairSample(ms.hair, wo, r1, r2, third);
      if (!(hs.pdf > 0.0f)) break;
      d = hs.wo;
      T = T * hs.weight;
      if (!(fmaxf(fabsf(T.x), fmaxf(fabsf(T.y), fabsf(T.z))) > 0.0f)) break;
      if (dot(ng, d) < 0) p = p - ng * 2e-4f;
      hairReflect = hs.reflected;
      diffuse = false;
      worldMask = worldVisibility(worldFlags, hairReflect ? 64 : 128);
      bsdfPdf = hs.pdf;
    } else
    // Continue the exact reflection to the next surface or escaping disk, just
    // like a glass reflection. Divide by the probability of choosing this lobe.
    if (!diffuse && pick.a2 == 0.f) {
      float co = dot(n, wo);
      if (!(co > 0.f)) break;
      d = norm(n * (2.f * co) - wo);
      if ((index || mapped) && dot(ng, d) <= 0) break;
      T = T * principledDelta(alb, metallic, co, ms, pick);
      if (!(fmaxf(fabsf(T.x), fmaxf(fabsf(T.y), fabsf(T.z))) > 0.f)) break;
      worldMask = worldVisibility(worldFlags, 64);
      previousExcluded=excluded;
      lightRay = 1;
    } else if (principled) {
      d = principledSample(pick, n, tu, tv, wo, r2, ms);
      Principled e = principledEval(alb, metallic, a2, n, wo, d, ms);
      if (!(e.pdf > 0.0f)) break;
      if ((index || mapped) && dot(ng, d) <= 0) break;
      worldMask = principledWorldVisibility(worldFlags, alb, metallic, a2, n, wo, d, ms);
      T = T * e.f * (dot(n, d) / e.pdf);
      bsdfPdf = e.pdf;
      if (!(fmaxf(fabsf(T.x), fmaxf(fabsf(T.y), fabsf(T.z))) > 0.0f)) break;
    } else {
      float r = sqrtf(r2), ph = 6.28318530718f * r1;
      if ((worldFlags & 65536) && sk>=0 && !lobe.translucent) {
        SkySample sky=sampleSky(data,n,tu,r1,r2);
        if (!(sky.weight>0)) break;
        d=sky.direction;
        T=T*sky.weight;
      } else if (cyclesBoxMode && sk>=0) d = cyclesDiffuse(n,cyclesDraw(sequence,19+16*(b+crossings)));
      else d = norm(tu * (r * __cosf(ph)) + tv * (r * __sinf(ph)) + n * sqrtf(fmaxf(0.0f, 1.0f - r2)));
      if ((index || mapped) && dot(ng, d) <= 0) break;
      // Translucent rays are diffuse and transmitted: a world hidden from either is hidden.
      worldMask = worldVisibility(worldFlags, lobe.translucent ? 32 | 128 : 32);
      bsdfPdf = dot(n, d) * invPi;
      T = T * orenWeight(lobe, n, wo, d) * toonWeight(lobe,n,wo,d);
    }
    // A sampled glossy lobe takes no bump shadowing term (B18).
    if (mapped && diffuse) {
      T = T * bumpShadowingOnce(ns, n, d);
      if (fmaxf(fabsf(T.x), fmaxf(fabsf(T.y), fabsf(T.z))) <= 0.0f) break;
    }
    rayDD = fmaxf(rayDD, bumpWiden());
    o = p;
    if (!lightRay) minPdf = fminf(minPdf, sk < 0 ? glassEval(gf, d).pdf : bsdfPdf);
    noMis = lightRay != 0;
    if (!lightRay && (principled || sphereMis) && (worldFlags & 2048)) {
      previousExcluded=excluded;
      lightRay = 8;
      lightPdf = bsdfPdf;
    }
    path = advancePath(path, diffuse, hairReflect);
    // Translucent scatter is LABEL_TRANSMIT | LABEL_DIFFUSE: a transmission bounce (B17).
    if (lobe.translucent && diffuse) { --path.diffuse; ++path.transmission; }
    path.transmitted=lobe.translucent || !hairReflect;
    path.singular=lightRay==1;
  }
  if(!catcherHit && (filmPass==FILM_REFERENCE || filmPass==FILM_BACKGROUND)) L=mk(0,0,0);
  if (camera.w>=4) L=guide;
  if (camera.w==1) L=mk(coverage,coverage,coverage);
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
