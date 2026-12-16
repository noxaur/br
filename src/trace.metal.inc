@R"MSL(
#include <metal_stdlib>
using namespace metal;
struct Job { int width,height,spp,depth,seed,ntri,nlight,sample_start,sample_total; };
// Sample-space split: thread t handles pixel t%npix, samples [k*spp/slices,(k+1)*spp/slices) with k=t/npix.
struct Split { uint slices,npix; };

// BEGIN STRATA (host tests extract this block verbatim: keep it plain C++ apart from `thread`)
// Scrambled Sobol V3, the CPU sampler (sampling.rs Sampler) on 32-bit hashes shared with the CUDA port.
// Dimension pair d (0: pixel jitter, 1+b: bounce b) of global sample s: s is shuffled by a nested
// permutation of its low bits and masked to the per-job power-of-two range, so the first 2^k samples
// stay on an aligned block; both Sobol coordinates are then Owen-scrambled and digitally shifted.
uint strataHash(uint x) {
    x^=x>>16; x*=0x7feb352du; x^=x>>15; x*=0x846ca68bu; x^=x>>16;
    return x;
}
uint strataRev(uint x) {
    x=(x<<16)|(x>>16);
    x=((x&0x00ff00ffu)<<8)|((x&0xff00ff00u)>>8);
    x=((x&0x0f0f0f0fu)<<4)|((x&0xf0f0f0f0u)>>4);
    x=((x&0x33333333u)<<2)|((x&0xccccccccu)>>2);
    return ((x&0x55555555u)<<1)|((x&0xaaaaaaaau)>>1);
}
uint strataSobol1(uint i) {
    uint r=0;
    for(uint v=1u<<31;i;i>>=1,v^=v>>1)
        if(i&1u) r^=v;
    return r;
}
uint strataLk(uint x,uint seed) {
    x+=seed;
    x^=x*0x6c50b47cu;
    x^=x*0xb82f1e52u;
    x^=x*0xc7afe638u;
    x^=x*0x8d22f6e6u;
    return x;
}
uint strataOwen(uint x,uint seed) { return strataRev(strataLk(strataRev(x),seed)); }
// Smallest 2^k-1 >= spp-1, starting at 1 (as sampling.rs): fixed by the total spp, never by the slice.
uint strataMask(uint spp) {
    uint mask=1;
    while(mask<spp-1) mask=mask<<1|1;
    return mask;
}
uint strataKey(uint seed,uint pix) { return strataHash(seed^strataHash(pix)); }
// u, v in [0,1): u drives camera x and bounce azimuth, v camera y and bounce radius squared.
void strata(uint key,uint mask,uint s,uint d,thread float &u,thread float &v) {
    uint q0=strataHash(key^strataHash(5*d+1)),q1=strataHash(key^strataHash(5*d+2)),
         q2=strataHash(key^strataHash(5*d+3)),q3=strataHash(key^strataHash(5*d+4)),
         q4=strataHash(key^strataHash(5*d+5));
    uint i=strataOwen(s,q2)&mask;
    uint a=strataOwen(strataRev(i),q3)^q0,b=strataOwen(strataSobol1(i),q4)^q1;
    u=float(a>>8)*0x1p-24f;
    v=float(b>>8)*0x1p-24f;
}
// END STRATA
)MSL"
#ifdef BR_SHARP
R"MSL(// Panel shadow queries only. Project along the dominant ray axis. Evaluate
// each edge in canonical order so both triangles use the same rounded
// determinant (up to sign), without expanding either across a real gap.
inline float panelSide(float3 a, float3 b) {
    bool reverse = a.x > b.x || (a.x == b.x && a.y > b.y);
    float3 first = reverse ? b : a, last = reverse ? a : b;
    float value = first.x * last.y - first.y * last.x;
    return reverse ? -value : value;
}
inline float3 panelPermute(float3 p, int axis) {
    if (axis == 0) return float3(p.y, p.z, p.x);
    if (axis == 1) return float3(p.z, p.x, p.y);
    return p;
}
inline bool panelInside(float3 a, float3 b, float3 c, float3 o, float3 d) {
    int axis = abs(d.x) > abs(d.y) ? 0 : 1;
    if (abs(d.z) > abs(axis == 0 ? d.x : d.y)) axis = 2;
    d = panelPermute(d, axis);
    float3 shear = float3(d.x / d.z, d.y / d.z, 0.f);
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
)MSL"
#endif /* BR_SHARP */
R"MSL(
// light: a light-visibility query, which passes through noshadow triangles (e2.w = -1, scene.rs Special).
// shadow: any hit ends the query. Regular path rays pass light=false.
)MSL"
#ifndef BR_SHARP
R"MSL(int hit(device const float4 *tris,int count,float3 o,float3 d,thread float &limit,bool shadow,bool light,thread float2 &uv) {
)MSL"
#else /* BR_SHARP */
R"MSL(int hit(device const float4 *tris,int count,float3 o,float3 d,thread float &limit,bool shadow,bool light,thread float2 &uv,float tmin,int skip,float3 anchor,float3 travel) {
)MSL"
#endif /* BR_SHARP */
R"MSL(    int best=-1;
    for(int i=0;i<count;i++,tris+=4) {
        float3 e=tris[1].xyz,f=tris[2].xyz,p=cross(d,f);
        float det=dot(e,p);
        if(abs(det)<1e-9f) continue;
)MSL"
#ifdef BR_SHARP
R"MSL(        if(skip>=0) {
            float3 a=tris[0].xyz;
            if(i!=skip && as_type<int>(tris[2].w)>=0 && panelInside(a-anchor,(a+e)-anchor,(a+f)-anchor,travel,d)) {
                float r=dot(f,cross(travel-(a-anchor),e))/det;
                if(r>tmin && r<limit) return i;
            }
            continue;
        }
)MSL"
#endif /* BR_SHARP */
R"MSL(        float3 t=o-tris[0].xyz;
        float u=dot(t,p)/det;
        if(u<0 || u>1) continue;
        float3 q=cross(t,e);
        float v=dot(d,q)/det;
        if(v<0 || u+v>1) continue;
        float dist=dot(f,q)/det;
)MSL"
#ifndef BR_SHARP
R"MSL(        if(dist>1e-5f && dist<limit) {
)MSL"
#else /* BR_SHARP */
R"MSL(        if(i!=skip && dist>tmin && dist<limit) {
)MSL"
#endif /* BR_SHARP */
R"MSL(            if(light && as_type<int>(tris[2].w)<0) continue;
            if(shadow) return i;
            best=i;
            limit=dist;
            uv=float2(u,v);
        }
    }
    return best;
}

)MSL"
#define BR_SHADER(...) BR_STRING(__VA_ARGS__)
#define BR_STRING(...) #__VA_ARGS__
#define BR_FN inline
#include "overlay.inc"
#include "screen.inc"
#define BR_VEC float3
#define BR_FRAME device const float4*
#define BR_GET(v) (v).xyz
#define BR_NORM normalize
#include "normal.inc"
#include "spot.inc"
#define BR_SEP " "
#include "principled.inc"
#undef BR_SEP
// Bump gets a private copy of the noise. A second caller of the shared one
// changes how sampleImage's overlay compiles and moves textured renders by an ulp.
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
#undef BR_SHADER
#undef BR_STRING
R"MSL(
float3 sampleImage(device const float4 *pixels,device const float4 *m,float2 hit) {
    float2 uv=m[0].xy+(m[1].xy-m[0].xy)*hit.x+(m[2].xy-m[0].xy)*hit.y;
    int2 size=int2(m[0].z,m[1].z);
    bool closest=m[2].z!=0;
    int flags=int(m[1].w);
    float2 p=((flags&1)?saturate(uv):fract(uv))*float2(size)-(closest?0.f:.5f);
    if(flags&1) p=clamp(p,float2(0),float2(size-1));
    int2 a=int2(floor(p));
    a=select(a,size-1,a<0);
    a=select(a,int2(0),a>=size);
    pixels+=as_type<int>(m[0].w);
    float3 c=pixels[a.y*size.x+a.x].xyz;
    if(!closest) {
        int2 b=select(a+1,int2(0),a+1>=size);
        float2 f=fract(p);
        c=mix(mix(c,pixels[a.y*size.x+b.x].xyz,f.x),
               mix(pixels[b.y*size.x+a.x].xyz,pixels[b.y*size.x+b.x].xyz,f.x),f.y);
    }
    if(m[2].w!=0) c=select(pow((c+.055f)/1.055f,float3(2.4f)),c/12.92f,c<=.04045f);
    if(flags&2) {
        float3 q=m[3].xyz+(m[4].xyz-m[3].xyz)*hit.x+(m[5].xyz-m[3].xyz)*hit.y;
        float amount=overlayAmount(q.x,q.y,q.z,m[3].w,int(m[4].w),m[5].w);
        c=float3(overlayChannel(c.x,amount),overlayChannel(c.y,amount),overlayChannel(c.z,amount));
    }
    return c;
}

#ifdef BR_BVH
// Host-built BVH2 (BR_BVH builds only). Node = 4 float4: {lo0,ref0}{hi0,ref1}{lo1,-}{hi1,-}; ref>=0 inner
// node index, ref<0 leaf with ~ref = first<<4|count. Leaf triangles are copies {a,original index}{e}{f}.
// The triangle test repeats hit() exactly and keeps the (distance, lowest index) winner, so results match
// the linear scan; host-padded boxes and a relaxed slab test only skip triangles that cannot be hit.
bool slab(float4 lo,float4 hi,float3 o,float3 inv,float limit,thread float &tn) {
    float3 a=(lo.xyz-o)*inv,b=(hi.xyz-o)*inv,mn=fmin(a,b),mx=fmax(a,b);
    tn=fmax(fmax(mn.x,mn.y),fmax(mn.z,0.f));
    return tn<=fmin(fmin(mx.x,mx.y),mx.z) && tn<=limit*1.00001f;
}

)MSL"
#ifndef BR_SHARP
R"MSL(bool leaf(device const float4 *tris,int ref,float3 o,float3 d,thread float &limit,thread int &best,bool shadow,bool light,thread float2 &uv) {
)MSL"
#else /* BR_SHARP */
R"MSL(bool leaf(device const float4 *tris,int ref,float3 o,float3 d,thread float &limit,thread int &best,bool shadow,bool light,thread float2 &uv,float tmin,int skip,float3 anchor,float3 travel) {
)MSL"
#endif /* BR_SHARP */
R"MSL(    int r=~ref;
    for(int k=r>>4,end=k+(r&15);k<end;k++) {
        device const float4 *tri=tris+3*k;
        float3 e=tri[1].xyz,f=tri[2].xyz,p=cross(d,f);
        float det=dot(e,p);
        if(abs(det)<1e-9f) continue;
)MSL"
#ifdef BR_SHARP
R"MSL(        if(skip>=0) {
            float3 a=tri[0].xyz;
            int id=as_type<int>(tri[0].w);
            if(id!=skip && as_type<int>(tri[2].w)>=0 && panelInside(a-anchor,(a+e)-anchor,(a+f)-anchor,travel,d)) {
                float r=dot(f,cross(travel-(a-anchor),e))/det;
                if(r>tmin && r<limit) { best=id; return true; }
            }
            continue;
        }
)MSL"
#endif /* BR_SHARP */
R"MSL(        float3 t=o-tri[0].xyz;
        float u=dot(t,p)/det;
        if(u<0 || u>1) continue;
        float3 q=cross(t,e);
        float v=dot(d,q)/det;
        if(v<0 || u+v>1) continue;
        float dist=dot(f,q)/det;
        int i=as_type<int>(tri[0].w);
)MSL"
#ifndef BR_SHARP
R"MSL(        if(dist>1e-5f && (dist<limit || (dist==limit && i<best))) {
)MSL"
#else /* BR_SHARP */
R"MSL(        if(i!=skip && dist>tmin && (dist<limit || (dist==limit && i<best))) {
)MSL"
#endif /* BR_SHARP */
R"MSL(            if(light && as_type<int>(tri[2].w)<0) continue;
            if(shadow) { best=i; return true; }
            best=i;
            limit=dist;
            uv=float2(u,v);
        }
    }
    return false;
}

float invDir(float x) { return 1/(abs(x)<1e-30f ? copysign(1e-30f,x) : x); }

)MSL"
#ifndef BR_SHARP
R"MSL(int hitBvh(device const float4 *nodes,device const float4 *tris,float3 o,float3 d,thread float &limit,bool shadow,bool light,thread float2 &uv) {
)MSL"
#else /* BR_SHARP */
R"MSL(int hitBvh(device const float4 *nodes,device const float4 *tris,float3 o,float3 d,thread float &limit,bool shadow,bool light,thread float2 &uv,float tmin,int skip,float3 anchor,float3 travel) {
)MSL"
#endif /* BR_SHARP */
R"MSL(    int best=-1,stack[64],sp=0,node=0;
    float3 inv=float3(invDir(d.x),invDir(d.y),invDir(d.z));
    for(;;) {
        device const float4 *n=nodes+4*node;
        float4 n0=n[0],n1=n[1];
        int r0=as_type<int>(n0.w),r1=as_type<int>(n1.w);
        float t0,t1;
        bool h0=slab(n0,n1,o,inv,limit,t0),h1=slab(n[2],n[3],o,inv,limit,t1);
#ifdef BR_MANY
        // Lanes reaching opposite leaves can run their first triangle tests
        // together. When both are leaves, visit the left one first as usual.
        bool l0=h0 && r0<0,l1=h1 && r1<0;
        if(l0 || l1) {
)MSL"
#ifndef BR_SHARP
R"MSL(            if(leaf(tris,l0 ? r0 : r1,o,d,limit,best,shadow,light,uv)) break;
            if(l0 && l1 && leaf(tris,r1,o,d,limit,best,shadow,light,uv)) break;
)MSL"
#else /* BR_SHARP */
R"MSL(            if(leaf(tris,l0 ? r0 : r1,o,d,limit,best,shadow,light,uv,tmin,skip,anchor,travel)) break;
            if(l0 && l1 && leaf(tris,r1,o,d,limit,best,shadow,light,uv,tmin,skip,anchor,travel)) break;
)MSL"
#endif /* BR_SHARP */
R"MSL(            h0=h0 && !l0;
            h1=h1 && !l1;
        }
#else
)MSL"
#ifndef BR_SHARP
R"MSL(        if(h0 && r0<0) { if(leaf(tris,r0,o,d,limit,best,shadow,light,uv)) break; h0=false; }
        if(h1 && r1<0) { if(leaf(tris,r1,o,d,limit,best,shadow,light,uv)) break; h1=false; }
)MSL"
#else /* BR_SHARP */
R"MSL(        if(h0 && r0<0) { if(leaf(tris,r0,o,d,limit,best,shadow,light,uv,tmin,skip,anchor,travel)) break; h0=false; }
        if(h1 && r1<0) { if(leaf(tris,r1,o,d,limit,best,shadow,light,uv,tmin,skip,anchor,travel)) break; h1=false; }
)MSL"
#endif /* BR_SHARP */
R"MSL(#endif
        if(h0 && h1) {
            if(t1<t0) { int x=r0; r0=r1; r1=x; }
            stack[sp++]=r1;
            node=r0;
        } else if(h0) node=r0;
        else if(h1) node=r1;
        else if(sp) node=stack[--sp];
        else break;
    }
    return best;
}
// HIT: regular closest hit (shadow=false) or any-hit light visibility (shadow=true). LIGHT_HIT: closest
// hit of a light-visibility query (mesh light samples). Both visibility queries skip noshadow triangles.
)MSL"
#ifndef BR_SHARP
R"MSL(#define HIT(o,d,limit,shadow) hitBvh(nodes,bvhTris,o,d,limit,shadow,shadow,uv)
#define LIGHT_HIT(o,d,limit) hitBvh(nodes,bvhTris,o,d,limit,false,true,uv)
)MSL"
#else /* BR_SHARP */
R"MSL(#define HIT(o,d,limit,shadow) hitBvh(nodes,bvhTris,o,d,limit,shadow,shadow,uv,1e-5f,-1,float3(0),float3(0))
#define LIGHT_HIT(o,d,limit) hitBvh(nodes,bvhTris,o,d,limit,false,true,uv,1e-5f,-1,float3(0),float3(0))
#define PANEL_HIT(w,limit) hitBvh(nodes,bvhTris,surface,w,limit,true,true,uv,panelMin,i,panelAnchor,panelTravel)
)MSL"
#endif /* BR_SHARP */
R"MSL(#else
)MSL"
#ifndef BR_SHARP
R"MSL(#define HIT(o,d,limit,shadow) hit(tris,j.ntri,o,d,limit,shadow,shadow,uv)
#define LIGHT_HIT(o,d,limit) hit(tris,j.ntri,o,d,limit,false,true,uv)
)MSL"
#else /* BR_SHARP */
R"MSL(#define HIT(o,d,limit,shadow) hit(tris,j.ntri,o,d,limit,shadow,shadow,uv,1e-5f,-1,float3(0),float3(0))
#define LIGHT_HIT(o,d,limit) hit(tris,j.ntri,o,d,limit,false,true,uv,1e-5f,-1,float3(0),float3(0))
#define PANEL_HIT(w,limit) hit(tris,j.ntri,surface,w,limit,true,true,uv,panelMin,i,panelAnchor,panelTravel)
)MSL"
#endif /* BR_SHARP */
R"MSL(#endif

// Local rays of the Screen base color: only triangles of one object, skipping one triangle.
// Separate from hit()/hitBvh() so scenes without Screen keep their codegen.
bool localTest(device const float4 *tri,int i,device const int *objects,int object,int skip,
               float3 o,float3 d,thread float &limit,thread int &best,bool any,thread float2 &uv) {
    if(i==skip || objects[i]!=object) return false;
    float3 e=tri[1].xyz,f=tri[2].xyz,p=cross(d,f);
    float det=dot(e,p);
    if(abs(det)<1e-9f) return false;
    float3 t=o-tri[0].xyz;
    float u=dot(t,p)/det;
    if(u<0 || u>1) return false;
    float3 q=cross(t,e);
    float v=dot(d,q)/det;
    if(v<0 || u+v>1) return false;
    float dist=dot(f,q)/det;
    if(dist>1e-5f && (dist<limit || (dist==limit && i<best))) {
        best=i;
        limit=dist;
        uv=float2(u,v);
        return any;
    }
    return false;
}

#ifdef BR_BVH
int hitLocal(device const float4 *nodes,device const float4 *tris,device const int *objects,int object,int skip,
             float3 o,float3 d,thread float &limit,bool any,thread float2 &uv) {
    int best=-1,stack[64],sp=0,node=0;
    float3 inv=float3(invDir(d.x),invDir(d.y),invDir(d.z));
    for(;;) {
        device const float4 *n=nodes+4*node;
        float4 n0=n[0],n1=n[1];
        int r[2]={as_type<int>(n0.w),as_type<int>(n1.w)};
        float t[2];
        bool h[2]={slab(n0,n1,o,inv,limit,t[0]),slab(n[2],n[3],o,inv,limit,t[1])};
        for(int c=0;c<2;c++) {
            if(!h[c] || r[c]>=0) continue;
            h[c]=false;
            int ref=~r[c];
            for(int k=ref>>4,end=k+(ref&15);k<end;k++) {
                device const float4 *tri=tris+3*k;
                if(localTest(tri,as_type<int>(tri[0].w),objects,object,skip,o,d,limit,best,any,uv)) return best;
            }
        }
        if(h[0] && h[1]) {
            int a=r[0],b=r[1];
            if(t[1]<t[0]) { a=r[1]; b=r[0]; }
            stack[sp++]=b;
            node=a;
        } else if(h[0]) node=r[0];
        else if(h[1]) node=r[1];
        else if(sp) node=stack[--sp];
        else break;
    }
    return best;
}
#define LOCAL(o,d,limit,any,skip,uv) hitLocal(nodes,bvhTris,objects,object,skip,o,d,limit,any,uv)
#else
int hitLocal(device const float4 *tris,int count,device const int *objects,int object,int skip,
             float3 o,float3 d,thread float &limit,bool any,thread float2 &uv) {
    int best=-1;
    for(int i=0;i<count;i++)
        if(localTest(tris+4*i,i,objects,object,skip,o,d,limit,best,any,uv)) break;
    return best;
}
#define LOCAL(o,d,limit,any,skip,uv) hitLocal(tris,j.ntri,objects,object,skip,o,d,limit,any,uv)
#endif

// Power heuristic weight of the strategy with density a against b (emitters.rs mis).
float misPower(float a,float b) {
    if(!(a>0)) return 0;
    float r=b/a;
    return 1/(1+r*r);
}
// Area density of light-sampling triangle h, from the emitter table em (ascending triangles); 0 if absent.
float emitterDensity(device const float4 *em,int h) {
    int lo=0,hi=as_type<int>(em[0].x)-1;
    while(lo<hi) {
        int mid=(lo+hi)>>1;
        if(as_type<int>(em[1+mid].y)<h) lo=mid+1; else hi=mid;
    }
    return as_type<int>(em[1+lo].y)==h ? em[1+lo].z : 0.f;
}

// Emitted radiance of triangle h at barycentrics uv (data[1].w: one float4 per triangle, emitters.rs):
// the radiance, or with a nonzero w (a one-based Map Range, negative when unclamped) Emission Color times
// the Map Range of the mr texel's blue channel. BSDF hits and light samples share it.
float3 emittedAt(device const float4 *data,device const float4 *corners,int h,float2 uv) {
    float4 e=data[as_type<int>(data[1].w)+h];
    float3 le=e.xyz;
    if(int k=as_type<int>(e.w)) {
        float4 m=corners[3*(abs(k)-1)];
        int pm=as_type<int>(data[as_type<int>(data[0].w)+h].z);
        float blue=sampleImage(data+as_type<int>(data[4].w),corners+3*(pm-1),uv).z;
        float strength=m.z+(blue-m.x)/(m.y-m.x)*(m.w-m.z);
        if(k>0) strength=clamp(strength,min(m.z,m.w),max(m.z,m.w));
        le*=strength;
    }
    return le;
}

// Homogeneous box media (medium.rs, contract v1; cuda_trace.cuh has the same code). data[5] =
// {offset, count}, then per medium {min, g} {max, alpha} {sigma_s, mean sigma_s} {sigma_t, mean
// sigma_t} (gpu.rs). Without media count is 0 and the kernel skips every medium branch.
// Fast math lets the compiler assume every value is finite, reassociate products and fold tests of a
// product that overflowed: an infinite light term would enter the grouped pick (inf/inf = NaN) and a
// sealed one would become inf*0. So media code decides from the finite factors of a light term, on
// their exponent bits (hugeFactors), and a term that may reach 2^115 takes its own shadow ray: no finite
// pdf represents an infinite term, and a picked term must leave room for the 1/p <= 2^9 of the grouped
// estimate. Its contribution is the exact product of its factors and T (exactProduct), so a term too
// large for float only before attenuation still comes out finite, and a channel with T = 0 gives 0.
bool finiteBits(float x) { return (as_type<uint>(x)&0x7f800000u)!=0x7f800000u; }
int exponentAbove1(float x) { return max(int((as_type<uint>(x)>>23)&0xffu)-127,0); }
// True when a*b*c, a and b as their largest channel, or any partial product of it, may reach 2^115.
bool hugeFactors(float3 a,float3 b,float c) {
    return exponentAbove1(max3(abs(a.x),abs(a.y),abs(a.z)))+exponentAbove1(max3(abs(b.x),abs(b.y),abs(b.z)))+
           exponentAbove1(abs(c))>=112;
}
// a*b*c*d of nonnegative factors with a single rounding: mantissas and exponents are combined on bits,
// so no partial product overflows and no reassociation can make one. A factor 0 (or NaN) gives 0.
// scale: a further factor 2^scale.
float exactProduct(float a,float b,float c,float d,int scale=0) {
    if(!(a>0 && b>0 && c>0 && d>0)) return 0;
    float xs[4]={a,b,c,d}, m=1;
    int e=scale;
    for(int k=0;k<4;k++) {
        uint u=as_type<uint>(xs[k]);
        e+=int(u>>23)-126;  // xs[k] = mantissa in [0.5,1) times 2^((u>>23)-126); fast math has no subnormals
        m*=as_type<float>((u&0x007fffffu)|0x3f000000u);
    }
    uint u=as_type<uint>(m);
    int x=int(u>>23)+e;
    if(x>=255) return as_type<float>(0x7f800000u);
    return x<=0 ? 0.f : as_type<float>((u&0x807fffffu)|(uint(x)<<23));
}
float3 exactProduct(float3 a,float3 b,float c,float3 d) {
    return float3(exactProduct(a.x,b.x,c,d.x),exactProduct(a.y,b.y,c,d.y),exactProduct(a.z,b.z,c,d.z));
}
// a*b*d/pdf as one exact product: 1/pdf enters as the reciprocal of pdf's mantissa and a power of two, so
// neither it nor a partial product such as sigma_s*sum/pdf overflows before d (the camera transmittance)
// brings the in-scatter estimate back into range.
float3 exactQuotient(float3 a,float3 b,float3 d,float pdf) {
    if(!(pdf>0)) return 0;
    uint u=as_type<uint>(pdf);
    float inv=1/as_type<float>((u&0x007fffffu)|0x3f800000u);  // 1/mantissa, in (0.5,1]
    int scale=127-int(u>>23);
    return float3(exactProduct(a.x,b.x,inv,d.x,scale),exactProduct(a.y,b.y,inv,d.y,scale),
                  exactProduct(a.z,b.z,inv,d.z,scale));
}
bool sealed(float3 tr) { return all(as_type<uint3>(tr)==0u); }
// T exactly 1 in every channel: the segment meets no box (on bits, so fast math keeps the test).
bool untouched(float3 tr) { return all(as_type<uint3>(tr)==0x3f800000u); }
bool clipAxis(float o,float d,float lo,float hi,thread float &t0,thread float &t1) {
    if(d==0) return lo<=o && o<=hi;
    float a=(lo-o)/d, b=(hi-o)/d;
    t0=max(t0,min(a,b));
    t1=min(t1,max(a,b));
    return true;
}
// The part [t0,t1] of [0,tend] where o+t*d lies in the closed box m, if it has positive length.
bool clipMedium(device const float4 *m,float3 o,float3 d,float tend,thread float &t0,thread float &t1) {
    t0=0; t1=tend;
    return clipAxis(o.x,d.x,m[0].x,m[1].x,t0,t1) && clipAxis(o.y,d.y,m[0].y,m[1].y,t0,t1) &&
           clipAxis(o.z,d.z,m[0].z,m[1].z,t0,t1) && t0<t1;
}
// Beer-Lambert transmittance along o+t*d, t in [0,tend]: each medium adds extinction times clipped length.
float3 transmittance(device const float4 *media,int nm,float3 o,float3 d,float tend) {
    float3 tau=0;
    for(int i=0;i<nm;i++) {
        float a,b;
        if(clipMedium(media+4*i,o,d,tend,a,b)) tau+=media[4*i+3].xyz*(b-a);
    }
    return exp(-tau);
}
// f attenuated by tr; a channel with tr exactly 0 gives 0. Only for terms below 2^115 (hugeFactors).
float3 attenuate(float3 f,float3 tr) {
    uint3 keep=select(uint3(0xffffffffu),uint3(0),as_type<uint3>(tr)==0u);
    return as_type<float3>(as_type<uint3>(f)&keep)*tr;
}
)MSL"
#ifdef BR_SHARP
R"MSL(// f*b*c for a light term along w, attenuated by media over [0,dist] as in the exhaustive light loop: the
// plain product with T exactly 1, else T scaling the factors exactly; 0 for a sealed path.
float3 lightTerm(device const float4 *media,int nm,float3 o,float3 w,float dist,float3 f,float3 b,float c) {
#ifdef BR_MEDIA
    if(nm) {
        float3 tr=transmittance(media,nm,o,w,dist);
        if(sealed(tr)) return 0;
        if(!untouched(tr)) return exactProduct(f,b,c,tr);
    }
#endif
    return f*b*c;
}
// SCRATCH: term += lightTerm(f,b,c) as before; when the factors may reach 2^115 the exact product of
// weight*f, b, c and T goes straight to sum instead (weight folded in, so a term too large only before the
// path weight stays finite), and a sealed light adds nothing.
void lightTermInto(thread float3 &term,thread float3 &sum,float3 weight,device const float4 *media,int nm,
                   float3 o,float3 w,float dist,float3 f,float3 b,float c) {
    if(!hugeFactors(f,b,c)) { term+=lightTerm(media,nm,o,w,dist,f,b,c); return; }
    float3 tr=1;
#ifdef BR_MEDIA
    if(nm) tr=transmittance(media,nm,o,w,dist);
#endif
    if(!sealed(tr)) sum+=exactProduct(weight*f,b,c,tr);
}
// SCRATCH: principled rectangle or ellipse (light[0].w 1 or 2) direct light as in render.rs rect_mis and
// cuda_trace.cuh: area sample (l, already relative to surface) plus one VNDF sample of the bounce pair, power-heuristic
// weighted, accumulated into term. Shared by the exhaustive loop and the grouped loop, where an eligible light
// leaves the pick. Terms whose factors may reach 2^115 (hugeFactors) go to sum as exact products (lightTermInto).
#define BR_RECT_ELIGIBLE (principled && a2 < .0001f && (light[0].w==1 || light[0].w==2) && \
    principledRectMis(a2,dot(n,wo),(light[0].xyz-panelAnchor)-panelTravel,light[2].xyz,light[3].xyz,light[4].xyz,light[0].w))
#define BR_RECT_TERM(term) { \
    float guard=4.f*0x1p-23f; \
    float3 c=(light[0].xyz-panelAnchor)-panelTravel,ax=light[2].xyz,ay=light[3].xyz,back=light[4].xyz; \
    float area=length(cross(ax,ay))*(light[0].w==2 ? .785398163f : 1.f),r=length(l); \
    if(r>1e-5f) { \
        float3 wl=l/r; \
        float cl=dot(back,wl),cosine=dot(n,wl)*max(0.f,cl); \
        if(mapped && cosine>0) cosine*=bumpShadowing(ns,n,wl); \
        float panelMin=0.f, limit=r-guard*r; \
        if(cosine>0 && (!(index || mapped) || dot(ng,wl)>0) && limit>panelMin && PANEL_HIT(wl,limit)<0) { \
            float w=misPower(r*r/(area*cl),principledVndfPdf(a2,n,wo,wl)); \
            lightTermInto(term,sum,weight,media,nm,surface,wl,r,principledEval(albedo,metallic,a2,n,wo,wl,ms).f, \
                          light[1].xyz,cosine/(r*r)*w); \
        } \
    } \
    float bu,bv; \
    strata(key,mask,uint(s),uint(1+bounce),bu,bv); \
    float3 tu=normalize(cross(n,abs(n.x)>.8f?float3(0,1,0):float3(1,0,0))); \
    float3 wb=principledSampleVndf(a2,n,tu,cross(n,tu),wo,bu,bv); \
    float nb=dot(n,wb),pb=principledVndfPdf(a2,n,wo,wb),t=principledRectHit(c,ax,ay,back,wb,light[0].w); \
    if(nb>0 && pb>0 && t>0 && (!(index || mapped) || dot(ng,wb)>0)) { \
        float g=nb/pb*misPower(pb,t*t/(area*dot(wb,back)))/area; \
        if(mapped) g*=bumpShadowing(ns,n,wb); \
        float panelMin=0.f, limit=t-guard*t; \
        if(g>0 && limit>panelMin && PANEL_HIT(wb,limit)<0) \
            lightTermInto(term,sum,weight,media,nm,surface,wb,t,principledEval(albedo,metallic,a2,n,wo,wb,ms).f,light[1].xyz,g); \
    } \
}
)MSL"
#endif /* BR_SHARP */
R"MSL(// expm1 and log1p, which Metal lacks: short series near 0, where exp(x)-1 and log(1+x) lose digits.
float expm1Small(float x) {
    return abs(x)<.1f ? x*(1+x*(.5f+x*(1.f/6+x*(1.f/24+x*(1.f/120+x*(1.f/720)))))) : exp(x)-1;
}
float log1pSmall(float x) {
    return abs(x)<.1f ? x*(1-x*(.5f-x*(1.f/3-x*(.25f-x*(.2f-x*(1.f/6-x*(1.f/7-x*.125f))))))) : log(1+x);
}
// Draine(g,alpha) phase of medium m, normalised over the sphere; Henyey-Greenstein for alpha=0.
// mu=dot(direction of travel, direction to the light).
float phaseDraine(device const float4 *m,float mu) {
    float g=m[0].w, alpha=m[1].w, den=1+g*g-2*g*mu;
    float hg=(1-g*g)/(4*M_PI_F*den*sqrt(den));
    return hg*(1+alpha*mu*mu)/(1+alpha*(1+2*g*g)/3);
}
// Selection weight W_i of medium m on [0,tend] (medium.rs sample) and its clipped interval.
float scatterWeight(device const float4 *m,float3 o,float3 d,float tend,thread float &a,thread float &b) {
    float s=m[2].w;
    if(!(s>0) || !clipMedium(m,o,d,tend,a,b)) return 0;
    float l=b-a, k=m[3].w;
    return k*l<1e-6f ? s*l : s/k*-expm1Small(-k*l);
}
// Unshadowed, unattenuated in-scattering term of `light` at x for direction of travel d in medium m
// (render.rs in_scatter), f=power*q; the area point uses pair 0x08000000+dm. huge: see hugeFactors. False
// when it cannot contribute: novolume (light[4].w=1), no distance or no geometric factor.
bool scatterTerm(device const float4 *light,device const float4 *m,float3 x,float3 d,uint key,uint mask,int s,
                 uint dm,thread float3 &l,thread float &r,thread float3 &f,thread float &q,thread bool &huge) {
    l=light[0].xyz-x;
    bool spot=light[0].w==3, area=light[0].w && !spot;
    if(area) {
        float u,v;
        strata(key,mask,uint(s),0x08000000u+dm,u,v);
        float2 offset=float2(u,v)-.5f;
        if(light[0].w==2) {
            float radius=.5f*sqrt(u), angle=2*M_PI_F*v;
            offset=radius*float2(cos(angle),sin(angle));
        }
        l+=light[2].xyz*offset.x+light[3].xyz*offset.y;
    }
    if(light[4].w!=0) return false;
    float r2=dot(l,l);
    r=sqrt(r2);
    l/=r;
    float g=area ? max(0.f,dot(light[4].xyz,l)) : spot ? spotAttenuation(light,-l) : 1.f;
    if(!(r2>0 && finiteBits(r2) && g>0)) return false;
    q=g*phaseDraine(m,dot(d,l))/r2;
    huge=r2<0x1p-100f || hugeFactors(light[1].xyz,1,q);
    f=light[1].xyz*q;
    return true;
}
// Area and ellipse lights advance the pair by 128 whether or not they contribute.
uint areaStep(device const float4 *light) { return light[0].w!=0 && light[0].w!=3 ? 128u : 0u; }

// Direct single scattering of the analytic lights along o+t*d, t in [0,tend], without the path
// throughput (render.rs in_scatter, cuda_trace.cuh inScatter): one distance with pair 0x10000000+bounce,
// then every light without novolume, shadow-tested from the scatter point and attenuated over its full
// distance. BR_GROUPED shadow-traces one light per group of four, picked on unattenuated terms with the
// same hash as CUDA; two passes keep only the weights live and re-evaluate the picked term.
float3 inScatter(constant Job &j,device const float4 *tris,device const float4 *lights,
#ifdef BR_BVH
                 device const float4 *nodes,device const float4 *bvhTris,
#endif
                 device const float4 *media,int nm,float3 o,float3 d,float tend,uint key,uint mask,int s,
                 int bounce,uint id) {
    float total=0,a,c;
    for(int i=0;i<nm;i++) total+=scatterWeight(media+4*i,o,d,tend,a,c);
    if(!(total>0 && finiteBits(total))) return 0;
    float u,v;
    strata(key,mask,uint(s),0x10000000u+uint(bounce),u,v);
    // First medium whose running weight exceeds u*total, else the last positive one.
    int pick=0;
    float run=0,wp=0,ap=0,bp=0;
    for(int i=0;i<nm;i++) {
        float w=scatterWeight(media+4*i,o,d,tend,a,c);
        if(w>0) {
            pick=i; wp=w; ap=a; bp=c;
            run+=w;
            if(u*total<run) break;
        }
    }
    device const float4 *m=media+4*pick;
    float l=bp-ap, k=m[3].w, t, q;
    if(k*l<1e-6f) {
        t=ap+v*l;
        q=1/l;
    } else {
        float e=expm1Small(-k*l);
        t=clamp(ap-log1pSmall(v*e)/k,ap,bp);
        q=k*exp(-k*(t-ap))/-e;
    }
    float pdf=wp/total*q;
    float3 x=o+d*t, sum=0;
    uint dim=129u+uint(bounce);
    float2 uv;
#if defined(BR_GROUPED)
    uint ikey=strataHash(strataHash(strataHash(uint(j.seed)^0x9e3779b9u)^id)^strataHash(uint(s)^0x85ebca6bu));
    ikey=strataHash(ikey^strataHash(0x27d4eb2fu+uint(bounce)));
    for(int g=0;4*g<j.nlight;g++) {
        uint dim0=dim;
        float gw[4],wmax=0;
        bool pos[4];
        int npos=0;
        for(int n=0;n<4;n++) {
            pos[n]=false;
            int li=4*g+n;
            if(li>=j.nlight) continue;
            device const float4 *light=lights+5*li;
            float3 wl,f;
            float r,q;
            bool huge;
            bool ok=scatterTerm(light,m,x,d,key,mask,s,dim,wl,r,f,q,huge);
            dim+=areaStep(light);
            if(!ok) continue;
            if(huge) {
                // Its own shadow ray, out of the pick.
                float3 tr=transmittance(media,nm,x,wl,r);
                float limit=r*(1-1e-4f);
                if(!sealed(tr) && HIT(x,wl,limit,true)<0) sum+=exactProduct(light[1].xyz,tr,q,1);
                continue;
            }
            gw[n]=max3(abs(f.x),abs(f.y),abs(f.z));
            if(gw[n]>0) { pos[n]=true; npos++; wmax=max(wmax,gw[n]); }
        }
        if(!npos) continue;
        float wsum=0;
        for(int n=0;n<4;n++)
            if(pos[n]) { gw[n]/=wmax; wsum+=gw[n]; }
        const float e=1.f/32.f;
        float share=e*wsum/float(npos), tot=0;
        for(int n=0;n<4;n++)
            if(pos[n]) { gw[n]=(1.f-e)*gw[n]+share; tot+=gw[n]; }
        float r=float(strataHash(ikey^strataHash(0xc2b2ae35u^uint(g)))>>8)*0x1p-24f*tot;
        int kk=0;
        uint dk=dim0,dn=dim0;
        float qk=1,runw=0;
        bool picked=false;
        for(int n=0;n<4;n++) {
            if(picked || 4*g+n>=j.nlight) continue;
            if(pos[n]) {
                runw+=gw[n];
                kk=n; dk=dn; qk=gw[n];
                picked=r<runw;
            }
            dn+=areaStep(lights+5*(4*g+n));
        }
        float3 wk,fk;
        float rk,qk2;
        bool hk;
        scatterTerm(lights+5*(4*g+kk),m,x,d,key,mask,s,dk,wk,rk,fk,qk2,hk);
        // Attenuate before dividing by the pick probability, so a sealed pick never forms inf*0.
        float3 tk=transmittance(media,nm,x,wk,rk);
        float limit=rk*(1-1e-4f);
        if(sealed(tk) || HIT(x,wk,limit,true)>=0) continue;
        sum+=attenuate(fk,tk)*(tot/qk);
    }
#else
    for(int n=0;n<j.nlight;n++) {
        device const float4 *light=lights+5*n;
        float3 wl,f;
        float r,q;
        bool huge;
        bool ok=scatterTerm(light,m,x,d,key,mask,s,dim,wl,r,f,q,huge);
        dim+=areaStep(light);
        if(!ok) continue;
        float3 tr=transmittance(media,nm,x,wl,r);
        float limit=r*(1-1e-4f);
        if(sealed(tr) || HIT(x,wl,limit,true)>=0) continue;
        sum+=huge ? exactProduct(light[1].xyz,tr,q,1) : attenuate(f,tr);
    }
#endif
    if(all(sum==0)) return 0;
    return exactQuotient(m[2].xyz,sum,transmittance(media,nm,o,d,t),pdf);
}

// Opt-in hit clamp (scene.rs hit_clamp): scale a hit contribution, after its throughput, down to a mean of cap.
// cap <= 0 (unconfigured) returns rgb untouched.
float3 capHit(float3 rgb,float cap) {
    if(!(cap>0)) return rgb;
    // As in CUDA, rescale extreme values before adding. The limit is at most 1e12.
    if(max3(rgb.x,rgb.y,rgb.z)>1e35f) rgb*=0x1p-64f;
    float mean=(rgb.x+rgb.y+rgb.z)/3;
    return mean>cap ? rgb*(cap/mean) : rgb;
}

// Solid-angle sampling of rectangle lights at Lambert vertices (render.rs rect_solid_angle, cuda_trace.cuh
// rectSolidAngle): float32, line for line with CUDA. The kernel builds with fast math, so these use the
// precise:: transcendentals and bit tests for NaN and infinity, which fast math may otherwise fold away.
// Geometry is relative to the vertex.
float rectLen(float3 a) { return precise::sqrt(dot(a,a)); }
bool rectNan(float x) { return (as_type<uint>(x)&0x7fffffffu)>0x7f800000u; }
// Interior angle between the planes with unit normals a and b, atan2 form (stable near 0 and pi).
float rectAngle(float3 a,float3 b) { return precise::atan2(rectLen(cross(a,b)),-dot(a,b)); }
// Solid angle of the triangle a b c seen from the origin (Van Oosterom and Strackee 1983): no cancellation
// for small triangles, unlike a sum of spherical angles minus 2 pi.
float rectTriangle(float3 a,float3 b,float3 c) {
    float la=rectLen(a), lb=rectLen(b), lc=rectLen(c);
    float den=la*lb*lc+dot(a,b)*lc+dot(a,c)*lb+dot(b,c)*la;
    return 2.f*precise::atan2(abs(dot(a,cross(b,c))),den);
}
float3 rectNorm(float3 a) { return a*(1.f/rectLen(a)); }
// Uniform solid-angle sample (Urena, Fajardo and King 2013) for the Sobol pair (u, v) area sampling would use.
// tl gets the offset from p to the sampled point and ratio = omega / |U x V|. False, from p and the light alone
// (never from u, v), keeps the area path: edges not at a right angle (|cos| > 1e-5), zero or non-finite edges,
// p within 1e-5 of the light's size of its plane, or omega below 1e-2 sr. Same gates as CUDA.
bool rectSolidAngle(device const float4 *light,float3 p,float u,float v,thread float3 &tl,thread float &ratio) {
    float3 eu=light[2].xyz, ev=light[3].xyz;
    float exl=rectLen(eu), vl=rectLen(ev);
    if(!(exl>0 && vl>0) || !finiteBits(exl*vl)) return false;
    float3 x=eu*(1.f/exl);
    float along=dot(x,ev);
    if(!(abs(along)<=1e-5f*vl)) return false;
    float3 vp=ev-x*along;
    float eyl=rectLen(vp);
    float3 y=vp*(1.f/eyl), z=cross(x,y);
    float3 d=(light[0].xyz-p)-eu*.5f-ev*.5f;
    float z0=dot(d,z);
    if(z0>0) { z=-z; z0=-z0; }
    if(!(z0<-1e-5f*(exl+eyl))) return false;
    float x0=dot(d,x), y0=dot(d,y), x1=x0+exl, y1=y0+eyl;
    float3 v00=float3(x0,y0,z0), v10=float3(x1,y0,z0), v11=float3(x1,y1,z0), v01=float3(x0,y1,z0);
    float omega=rectTriangle(v00,v10,v11)+rectTriangle(v00,v11,v01);
    if(!(omega>1e-2f) || !finiteBits(omega)) return false;
    float3 n0=rectNorm(cross(v00,v10)), n2=rectNorm(cross(v11,v01)), n3=rectNorm(cross(v01,v00));
    float k=6.28318530718f-rectAngle(n2,n3)-rectAngle(n3,n0);
    float b0=n0.z, b1=n2.z, au=u*omega+k, sa=precise::sin(au), ca=precise::cos(au);
    // cos of the sampled azimuth: the paper's sign(f)/sqrt(f^2 + b0^2), f = (cos b0 - b1)/sin, without the division.
    float num=ca*b0-b1, den=precise::sqrt(num*num+b0*b0*sa*sa);
    float cu=den>0 ? min(1.f,max(-1.f,copysign(1.f,num)*sa/den)) : 0.f;
    float sc=precise::sqrt(max(0.f,(1.f-cu)*(1.f+cu)));
    float xu=sc>0 ? -(cu*z0)/sc : cu>0 ? x1 : x0;
    xu=rectNan(xu) ? x0 : min(x1,max(x0,xu));
    float dd=precise::sqrt(xu*xu+z0*z0);
    float h0=y0/precise::sqrt(dd*dd+y0*y0), h1=y1/precise::sqrt(dd*dd+y1*y1), hv=h0+v*(h1-h0);
    float q=(1.f-hv)*(1.f+hv);
    float yv=q>1e-12f ? hv*dd/precise::sqrt(q) : hv<0 ? y0 : y1;
    yv=rectNan(yv) ? y0 : min(y1,max(y0,yv));
    tl=x*xu+y*yv+z*z0;
    ratio=omega/(exl*eyl);
    return true;
}

// Keep the same mesh-light product and rounding with or without BR_MEDIA.
__attribute__((noinline)) float3 meshContribution(float3 weight,float3 f,float3 e,float cosine,float shadow,float lp,float bp) {
    return weight*f*e*(cosine*shadow*misPower(lp,bp)/lp);
}

kernel void trace(constant Job &j [[buffer(0)]],device const float4 *data [[buffer(1)]],
                  device float4 *pixels [[buffer(2)]],constant int &skipBlack [[buffer(3)]],
                  constant Split &split [[buffer(4)]],
#ifdef BR_BVH
                  device const float4 *nodes [[buffer(5)]],device const float4 *bvhTris [[buffer(6)]],
#endif
                  uint tid [[thread_position_in_grid]]) {
    uint id=tid%split.npix, slice=tid/split.npix;
#ifdef BR_BVH
    // Issue each SIMD group as an 8x4 tile. The pixel index still determines
    // the sampler and output location. Keep raster order if tiles would be incomplete.
    if (j.width%8==0 && j.height%4==0) {
        uint tilesAcross=uint(j.width)/8;
        uint tile=id/32;
        uint x=tile%tilesAcross*8+id%8;
        uint y=tile/tilesAcross*4+id%32/8;
        id=y*uint(j.width)+x;
        tid=slice*split.npix+id;
    }
#endif
    device const float4 *tris=data+6, *lights=tris+4*j.ntri;
#ifdef BR_MEDIA
    device const float4 *media=data+as_type<int>(data[5].x);
    int nm=as_type<int>(data[5].y);
#else
    // No media (metal.mm): the medium statements below are left out, so fast math schedules the kernel
    // exactly as before media existed and frames stay byte-identical; a constant nm alone does not.
    device const float4 *media=data;
    const int nm=0;
#endif
    device const float4 *corners=lights+5*j.nlight;
    // Emissive scenes keep the ray after the last bounce, which can hit an emitter.
    // Image emitters (data[5].z=1) are only found by hits, so they keep it too.
    int last=j.depth-int(skipBlack && all(data[4].xyz==0) && !as_type<int>(data[1].w) && data[5].z==0);
    float3 sum=0;
    // Hit clamp (gpu.rs): data[5].w the offset of {direct, indirect}, 0 when unconfigured.
#ifdef BR_HIT_CLAMP
    int limits=as_type<int>(data[5].w);
#else
    const int limits=0;
#endif
    // Light-sampled emitters (data[2].w, emitters.rs): {count} then {cdf, triangle, area density}
    // each, cdf on the 2^-24 grid of strata, so each step is the exact selection probability.
    device const float4 *em=as_type<int>(data[2].w) ? data+as_type<int>(data[2].w) : nullptr;
    // Every slice samples its own range of the pixel's global sample indices with the total-spp mask,
    // so the sample set is the unsplit one for any slice count. Global index = sample_start + local.
    // slices <= 64 and spp <= 1e6, so the slice products fit uint (no ulong division on some targets).
    uint key=strataKey(uint(j.seed),id), mask=strataMask(uint(j.sample_total));
    int begin=j.sample_start+int(slice*uint(j.spp)/split.slices);
    int end=j.sample_start+int((slice+1)*uint(j.spp)/split.slices);
    for(int s=begin;s<end;s++) {
        float jx,jy;
        strata(key,mask,uint(s),0,jx,jy);
        float x=(id%j.width+jx)*2.f/j.width-1.f;
        float y=(id/j.width+jy)*2.f/j.height-1.f;
        float3 o=data[0].xyz,d=normalize(data[1].xyz+x*data[2].xyz+y*data[3].xyz);
        // Cycles compact differentials: dP starts at 0 and dD averages the
        // normalized direction changes over one pixel step in x and y.
        float3 c=data[1].xyz+x*data[2].xyz+y*data[3].xyz;
        float rayDD=.5f*(length(normalize(c+data[2].xyz*(2.f/j.width))-d)+length(normalize(c+data[3].xyz*(2.f/j.height))-d));
        float rayDP=0;
        float3 weight=1;
        float bsdfPdf=0;  // solid-angle pdf of the BSDF sample that produced d (bounce > 0)
        bool portaled=false;  // d left a portal or glass: no light sample matches it, so the next hit takes no MIS
        int diffuseDepth=0;  // sampled diffuse lobes so far (not portals, not specular lobes)
        // Glass event that produced d: 0 none, 1 reflection (glossy), 2 transmission. The next segment
        // sees point and area lights directly, unless the light is hidden from that event.
        int glassed=0;
        int portals=0;  // translations do not count as scatters
        // A segment after glass is traced up to the full depth even where the black skip ends the loop at
        // last: it can reach a light.
        for(int bounce=0;bounce<=last || (glassed && bounce<=j.depth);bounce++) {
            int afterGlass=glassed;
            glassed=0;
            // Non-portal scatters 0 and 1 clamp as direct, 2 and more as indirect.
            float cap=limits ? (bounce-portals>1 ? data[limits].y : data[limits].x) : 0.f;
            float dist=INFINITY;
            float2 uv;
            int i=HIT(o,d,dist,false);
            if(afterGlass) {
                // Lights seen after glass: added where the ray meets them before the closest triangle,
                // attenuated from the origin. They neither block nor end the path. light[3].w: 1 noglossy,
                // 2 notransmission.
                for(int k=0;k<j.nlight;k++) {
                    device const float4 *light=lights+5*k;
                    if(int(light[3].w)&afterGlass) continue;
                    if(light[0].w==0) {
                        // Finite point (radius light[1].w, intensity light[1].xyz): a disk at the center facing
                        // the segment origin, radiance intensity/(pi R^2).
                        float radius=light[1].w;
                        if(!(radius>0)) continue;
                        float3 c=light[0].xyz-o;
                        float r=length(c);
                        if(!(r>0)) continue;
                        float3 nrm=c/r;
                        float facing=dot(d,nrm);
                        if(!(facing>0)) continue;
                        float t=r/facing;
                        if(!(t>0 && (i<0 || t<dist))) continue;
                        float3 off=d*t-c;
                        if(!(dot(off,off)<=radius*radius)) continue;
                        float3 le=light[1].xyz/(M_PI_F*radius*radius);
#ifdef BR_MEDIA
                        if(nm) le=attenuate(le,transmittance(media,nm,o,d,t));
#endif
                        sum+=capHit(weight*le,cap);
                        continue;
                    }
                    // Rectangle and ellipse: light[1] is power/pi, so radiance is light[1]/area.
                    bool ellipse=light[0].w==2;
                    if(light[0].w!=1 && !ellipse) continue;
                    float3 back=light[4].xyz;
                    float dn=dot(d,back);
                    if(!(dn>0)) continue;
                    float t=dot(light[0].xyz-o,back)/dn;
                    if(!(t>0 && (i<0 || t<dist))) continue;
                    // Full-width axes, possibly skewed: local coordinates from cross products.
                    float3 p=o+t*d-light[0].xyz,ax=light[2].xyz,ay=light[3].xyz,nrm=cross(ax,ay);
                    float nn=dot(nrm,nrm);
                    if(!(nn>0)) continue;
                    float x=dot(cross(p,ay),nrm)/nn,y=dot(cross(ax,p),nrm)/nn;
                    if(ellipse ? x*x+y*y>.25f : (abs(x)>.5f || abs(y)>.5f)) continue;
                    float3 le=light[1].xyz/(sqrt(nn)*(ellipse ? M_PI_F/4 : 1.f));
#ifdef BR_MEDIA
                    if(nm) le=attenuate(le,transmittance(media,nm,o,d,t));
#endif
                    sum+=capHit(weight*le,cap);
                }
            }
#ifdef BR_MEDIA
            if(nm) {
                // The segment to the hit, or past every box on escape: single scattering while surface NEE
                // would still run, with the throughput before the segment, then its extinction. A segment
                // no box touches (T exactly 1, no in-scattering) leaves sum and weight untouched, so an
                // unreached medium renders the frame of no medium.
                float tend=i<0 ? 3.4e38f : dist;
                if(bounce<j.depth) {
#ifdef BR_BVH
                    float3 scattered=inScatter(j,tris,lights,nodes,bvhTris,media,nm,o,d,tend,key,mask,s,bounce,id);
#else
                    float3 scattered=inScatter(j,tris,lights,media,nm,o,d,tend,key,mask,s,bounce,id);
#endif
                    if(any(as_type<uint3>(scattered)!=0u)) sum+=weight*scattered;
                }
                float3 tr=transmittance(media,nm,o,d,tend);
                if(!untouched(tr)) {
                    weight*=tr;
                    if(!(max3(weight.x,weight.y,weight.z)>0)) break;  // opaque: nothing further can add light
                }
            }
#endif
            if(i<0) { sum+=capHit(weight*data[4].xyz,cap); break; }
            // Emission, found by camera and BSDF rays; emitters in the light table are also light-sampled.
            if(as_type<int>(data[1].w)) {
                float3 le=emittedAt(data,corners,i,uv);
                if(bounce>0 && em && !portaled && max3(le.x,le.y,le.z)>0) {
                    // BSDF hit on a light-sampled emitter: weight against its light density in solid angle.
                    // Triangles missing from the table (zero probability) keep full weight.
                    float density=emitterDensity(em,i);
                    if(density>0) {
                        float facing=abs(dot(normalize(cross(tris[4*i+1].xyz,tris[4*i+2].xyz)),d));
                        le*=misPower(bsdfPdf,density*dist*dist/facing);
                    }
                }
                sum+=capHit(weight*le,cap);
            }
            // Specials (scene.rs Special): color.w a negative one-based triplet into corners, {params, kind}.
            int special=as_type<int>(tris[4*i+3].w);
            if(special<0) {
                float4 sp=corners[3*(-special-1)];
                if(sp.w==3) {
                    // Smooth glass (scene.rs Special::Glass): sp=(ior, principled, 0, 3). The winding decides
                    // entering (dot(d,g)<0, eta=1/ior) or exiting (eta=ior). One delta event: a depth step, no NEE,
                    // no diffuse depth, no scattering; the next emitter hit takes no MIS (portaled).
                    if(bounce==j.depth) break;
                    rayDP+=dist*rayDD;
                    device const float4 *tri=tris+4*i;
                    float3 g=normalize(cross(tri[1].xyz,tri[2].xyz));
                    bool enter=dot(d,g)<0;
                    float3 ng=enter ? g : -g;  // geometric normal on the incident side
                    float ior=sp.x, eta=enter ? 1/ior : ior;
                    float3 x=o+dist*d, w=d, tint=tri[3].xyz;
                    bool mirror=false;
                    if(ior!=1) {
                        // e1.w: one-based smooth corner triplet, aligned with the oriented geometric facing.
                        float3 n=ng;
                        if(int sm=as_type<int>(tri[1].w)) {
                            device const float4 *sn=corners+3*(sm-1);
                            float3 q=sn[0].xyz*(1-uv.x-uv.y)+sn[1].xyz*uv.x+sn[2].xyz*uv.y;
                            if(dot(q,q)>1e-12f) { q=normalize(q); n=dot(q,ng)<0 ? -q : q; }
                        }
                        float az,u;
                        strata(key,mask,uint(s),uint(1+bounce),az,u);
                        // Shading normal first; if the incident or outgoing direction lands on the wrong side of
                        // the geometric facing, the same sample again with the geometric normal.
                        bool ok=false;
                        for(int attempt=0;attempt<2 && !ok;attempt++) {
                            float3 m=attempt ? ng : n;
                            float ci=-dot(d,m);
                            if(!(ci>0)) continue;
                            ci=min(ci,1.f);
                            float st2=eta*eta*(1-ci*ci);
                            float fr=1, ct=0;
                            if(st2<1) {
                                // Exact unpolarized Fresnel: mean of squared s and p amplitudes.
                                ct=sqrt(1-st2);
                                float rs=(eta*ci-ct)/(eta*ci+ct), rp=(ci-eta*ct)/(ci+eta*ct);
                                fr=.5f*(rs*rs+rp*rp);
                            }
                            mirror=st2>=1 || az<fr;  // total internal reflection takes no random decision
                            w=normalize(mirror ? d+2*ci*m : eta*d+(eta*ci-ct)*m);
                            ok=mirror ? dot(w,ng)>0 : dot(w,ng)<0;
                        }
                        // Neither normal scatters (only by rounding): continue straight, as the CPU does.
                        if(!ok) { w=d; mirror=false; }
                        // Principled reflects white; Glass BSDF tints reflection by its color too.
                        if(mirror && sp.y!=0) tint=1;
                    }
                    // Leave from the side the ray continues on, so the next ray does not rehit this triangle.
                    o=x+(dot(w,g)>0 ? g : -g)*1e-4f;
                    d=w;
                    weight*=tint;
                    if(!(max3(weight.x,weight.y,weight.z)>0)) break;
                    portaled=true;
                    glassed=mirror ? 1 : 2;
                    continue;
                }
                if(sp.w==2) {
                    // Image emission, hit only: squared filtered linear texel times the diffuse-depth strength.
                    float3 c=sampleImage(data+as_type<int>(data[4].w),corners+3*(as_type<int>(tris[4*i].w)-1),uv);
                    sum+=capHit(weight*(c*c)*max(sp.z,sp.y+sp.x*float(diffuseDepth)),cap);
                    break;
                }
                // Portal: same direction from the hit point translated by sp.xyz, throughput times the tint.
                // It takes a depth step but no diffuse depth, no light sample and no scattering.
                if(bounce==j.depth) break;
                rayDP+=dist*rayDD;
                o=o+dist*d;
                o+=sp.xyz;
                weight*=tris[4*i+3].xyz;
                if(!(max3(weight.x,weight.y,weight.z)>0)) break;
                portaled=true;
                portals++;
                continue;
            }
            if(bounce==j.depth) break;
            rayDP+=dist*rayDD;
            device const float4 *tri=tris+4*i;
            float3 n=normalize(cross(tri[1].xyz,tri[2].xyz));
            if(dot(d,n)>0) n=-n;
)MSL"
#ifdef BR_SHARP
R"MSL(            bool3 fixedAxis=(tri[1].xyz==0.f) & (tri[2].xyz==0.f);
            float3 panelAnchor=select(o,tri[0].xyz,fixedAxis), panelTravel=select(dist*d,float3(0),fixedAxis);
            // A coordinate constant over a triangle is known exactly at every hit.
            float3 surface=panelAnchor+panelTravel;
)MSL"
#endif /* BR_SHARP */
R"MSL(            o+=dist*d+n*1e-4f;
            float3 ng=n;
            int index=as_type<int>(tri[3].w);
            if(index) {
                device const float4 *ns=corners+3*(index-1);
                float3 q=ns[0].xyz*(1-uv.x-uv.y)+ns[1].xyz*uv.x+ns[2].xyz*uv.y;
                if(dot(q,q)>1e-12f) n=normalize(dot(q,ng)<0 ? -q : q);
            }
            int normalMap=as_type<int>(tri[1].w);
            float3 ns=n;
            if(normalMap) {
                device const float4 *m=corners+3*(abs(normalMap)-1);
                float3 rgb=sampleImage(data+as_type<int>(data[4].w),m,uv);
                n=normalMap>0 ? tangentNormal(m+3,rgb,uv.x,uv.y,n,ng) : objectNormal(m+3,rgb,uv.x,uv.y,n,ng);
            }
            int bump=as_type<int>(tri[2].w);
            if(bump) n=bumpNormal(corners+3*(bump-1),uv.x,uv.y,n,ng,rayDP);
            bool mapped=normalMap || bump;
            int mapping=as_type<int>(tri[0].w);
            device const float4 *mp=mapping ? corners+3*(mapping-1) : corners;
            float3 albedo=mapping ? sampleImage(data+as_type<int>(data[4].w),mp,uv) : tri[3].xyz;
            if(mapping && (int(mp[1].w)&4)) {
                // Screen base color (scene.rs Screen). o is the surface point lifted 1e-4 along ng.
                device const float4 *c=mp+((int(mp[1].w)&2) ? 6 : 3);
                device const int *objects=(device const int *)(data+as_type<int>(data[3].w));
                int object=objects[i];
                float value=0, reach=c[0].w;
                float2 huv;
                int k=object>=0 ? LOCAL(o+ng*(c[0].y-1e-4f),ng*c[0].z,reach,false,-1,huv) : -1;
                if(k>=0) {
                    device const float4 *ht=tris+4*k;
                    float3 hn=normalize(cross(ht[1].xyz,ht[2].xyz));
                    int hi=as_type<int>(ht[3].w);
                    if(hi>0) {  // Negative indices identify special materials without smooth normals.
                        device const float4 *hs=corners+3*(hi-1);
                        float3 q=hs[0].xyz*(1-huv.x-huv.y)+hs[1].xyz*huv.x+hs[2].xyz*huv.y;
                        if(dot(q,q)>1e-12f) hn=normalize(q);
                    }
                    value=screenMapRange(reach,c[1].x,c[1].y,c[1].z,c[1].w,c[4].z)*abs(dot(hn,ng));
                    int samples=int(c[4].y);
                    if(value!=0 && samples>0 && c[4].x>0) {
                        float3 at=normalize(cross(ns,abs(ns.x)>.8f?float3(0,1,0):float3(1,0,0))),bt=cross(ns,at);
                        int open=0;
                        for(int a=0;a<samples;a++) {
                            float r2,phi;
                            strata(key,mask,uint(s),0x40000000u+64u*uint(bounce)+uint(a),r2,phi);
                            phi*=2*M_PI_F;
                            float r=sqrt(r2);
                            float3 w=normalize(r*(cos(phi)*at+sin(phi)*bt)+sqrt(max(0.f,1-r2))*ns);
                            float limit=c[4].x;
                            float2 auv;
                            if(LOCAL(o,w,limit,true,i,auv)<0) open++;
                        }
                        value*=float(open)/samples;
                    }
                }
                float3 ramp=float3(screenRamp(value,c[2].x,c[2].y,c[3].x,c[3].y),
                                   screenRamp(value,c[2].x,c[2].z,c[3].x,c[3].z),
                                   screenRamp(value,c[2].x,c[2].w,c[3].x,c[3].w));
                albedo=float3(screenChannel(albedo.x,ramp.x,c[0].x),screenChannel(albedo.y,ramp.y,c[0].x),
                              screenChannel(albedo.z,ramp.z,c[0].x));
            }
            // Principled metallic-roughness (data[0].w: one float4 per triangle). metallic<0 is the
            // legacy diffuse path. Read before the light loop, whose shadow rays clobber uv.
            float metallic=-1,a2=0;
            PrincipledMs ms;
            ms.conductor=float3(0); ms.dielectric=0; ms.diffuse=0;
            if(int po=as_type<int>(data[0].w)) {
                float4 pr=data[po+i];
                metallic=pr.x;
                if(metallic>=0) {
                    float rough=pr.y;
                    if(int pm=as_type<int>(pr.z)) {
                        float3 mr=sampleImage(data+as_type<int>(data[4].w),corners+3*(pm-1),uv);
                        metallic=mr.y;
                        rough=mr.x;
                    }
                    metallic=clamp(metallic,0.f,1.f);
                    rough=clamp(rough,0.f,1.f);
)MSL"
#ifndef BR_SHARP
R"MSL(                    float alpha=max(.01f,rough*rough);
                    a2=alpha*alpha;
)MSL"
#else /* BR_SHARP */
R"MSL(                    a2=max(rough*rough*(rough*rough),1.4210855e-14f); // SCRATCH: as principled.rs (Metal untested)
)MSL"
#endif /* BR_SHARP */
R"MSL(                    // The energy LUT sits just before the frames. pr.w=1: multiscatter compensation.
                    ms=principledEnergy(data+po-289,albedo,rough,dot(n,-d),pr.w!=0);
                }
            }
            bool principled=metallic>=0;
            float3 wo=-d;
            if(!principled) weight*=albedo;
            uint dim=129u+uint(bounce);
#if defined(BR_GROUPED)
            // Grouped lights (cuda_trace.cuh shade<Grouped=true>): fixed groups of four in scene order, the
            // last possibly partial. Each member is drawn and masked as in the exhaustive loop below, Sobol
            // dims included, and its unoccluded contribution f evaluated. Among members with finite, nonzero
            // f one is shadow-traced, picked with p=q/sum(q), q=(1-e)w+e*mean(w), w=max|f|/max_m w_m,
            // e=1/32, and sum+=V*f/p. A member with inf or NaN f gets its own shadow ray. The pick hashes
            // seed, pixel, global sample, bounce and group, so no Sobol dimension moves.
            uint bkey=strataHash(strataHash(strataHash(uint(j.seed)^0x9e3779b9u)^id)^strataHash(uint(s)^0x85ebca6bu));
            bkey=strataHash(bkey^strataHash(0x632be5abu+uint(bounce)));
            for(int g=0;4*g<j.nlight;g++) {
                float3 gf[4],gl[4];
                float gr[4],gw[4],wmax=0;
                bool pos[4];  // a finite, nonzero contribution: a candidate for the pick
                int npos=0;
#pragma unroll
                for(int m=0;m<4;m++) {
                    pos[m]=false;
                    int k=4*g+m;
                    if(k>=j.nlight) continue;
                    device const float4 *light=lights+5*k;
)MSL"
#ifndef BR_SHARP
R"MSL(                    float3 l=light[0].xyz-o;
)MSL"
#else /* BR_SHARP */
R"MSL(                    bool panel=BR_RECT_ELIGIBLE; float3 l=panel ? (light[0].xyz-panelAnchor)-panelTravel : light[0].xyz-o;
)MSL"
#endif /* BR_SHARP */
R"MSL(                    bool spot=light[0].w==3, area=light[0].w && !spot;
                    if(area) {
                        float u,v;
                        strata(key,mask,uint(s),dim,u,v);
                        dim+=128u;
                        float2 offset=float2(u,v)-.5f;
                        if(light[0].w==2) {
                            float radius=.5f*sqrt(u), angle=2*M_PI_F*v;
                            offset=radius*float2(cos(angle),sin(angle));
                        }
                        l+=light[2].xyz*offset.x+light[3].xyz*offset.y;
                    }
)MSL"
#ifdef BR_SHARP
R"MSL(                    if(panel) {  // SCRATCH: exhaustive term once; never a pick candidate
                        float3 term=0;
                        BR_RECT_TERM(term)
                        sum+=weight*term;
                        continue;
                    }
)MSL"
#endif /* BR_SHARP */
R"MSL(                    float r=length(l);
                    if(r<=1e-5f) continue;
                    l/=r;
                    float cosine=dot(n,l);
                    if(area) cosine*=max(0.f,dot(light[4].xyz,l));
                    if(spot && cosine>0) cosine*=spotAttenuation(light,-l);
                    if(mapped && cosine>0) cosine*=bumpShadowing(ns,n,l);
                    if(!(cosine>0 && (!(index || mapped) || dot(ng,l)>0))) continue;
                    // f=a*power*geo, the same products as the exhaustive loop.
                    float3 a=principled ? weight*principledEval(albedo,metallic,a2,n,wo,l,ms).f : weight;
                    float geo=principled ? cosine/(r*r) : cosine/(M_PI_F*r*r);
                    float3 f=a*light[1].xyz*geo;
                    gf[m]=f; gl[m]=l; gr[m]=r;
                    // Fast math may fold any finiteness test of f, so decide from its finite factors.
                    if(hugeFactors(a,light[1].xyz,geo)) {
                        // No finite pdf represents an inf or NaN term: shadow-test it on its own and keep it
                        // out of the pick. Its contribution is the exact product of its factors (and T with
                        // media), finite whenever the light it adds is, and a sealed light adds nothing.
                        float3 tr=1;
                        if(nm) tr=transmittance(media,nm,o,l,r);
                        float limit=r;
                        if(!sealed(tr) && HIT(o,l,limit,true)<0) sum+=exactProduct(a,light[1].xyz,geo,tr);
                        continue;
                    }
                    gw[m]=max3(abs(f.x),abs(f.y),abs(f.z));
                    if(gw[m]>0) { pos[m]=true; npos++; wmax=max(wmax,gw[m]); }
                }
                if(!npos) continue;  // every member is masked, zero or already traced
                // Normalized by the largest member, w lies in [0,1] with sum in [1,4]. A contributor whose
                // w/wmax underflows to 0 keeps q>=share through pos, so every candidate has p>=e/4.
                float wsum=0;
#pragma unroll
                for(int m=0;m<4;m++)
                    if(pos[m]) { gw[m]/=wmax; wsum+=gw[m]; }
                const float e=1.f/32.f;
                float share=e*wsum/float(npos), tot=0;
#pragma unroll
                for(int m=0;m<4;m++)
                    if(pos[m]) { gw[m]=(1.f-e)*gw[m]+share; tot+=gw[m]; }
                float pick=float(strataHash(bkey^strataHash(0xc2b2ae35u^uint(g)))>>8)*0x1p-24f*tot;
                // Pick and pdf use the same float q. A pick that rounds past the end of the running sum
                // falls back to the last candidate. Scalars rather than an index keep the arrays in registers.
                float3 fk=0,lk=0;
                float rk=0,qk=1,run=0;
                bool picked=false;
#pragma unroll
                for(int m=0;m<4;m++) {
                    if(picked || !pos[m]) continue;
                    run+=gw[m];
                    fk=gf[m]; lk=gl[m]; rk=gr[m]; qk=gw[m];
                    picked=pick<run;
                }
                float limit=rk;
                if(HIT(o,lk,limit,true)>=0) continue;
#ifdef BR_MEDIA
                // The pick used unattenuated terms; only the traced light is attenuated.
                float3 tk=transmittance(media,nm,o,lk,rk);
                if(!untouched(tk)) fk=attenuate(fk,tk);
#endif
                sum+=fk*(tot/qk);
            }
#else
            // Opt-in point light clamp (scene.rs PointClamp, render.rs): data[limits].z holds the mode as a
            // number, 0 none, 1 uniform, 2 tree. Each light's weighted contribution is capped at p*cap, p its
            // probability of being the one light Cycles would select: 1/N, or with the tree (at most two point
            // lights) mean RGB power * max(0, cos) / d^2 normalized, before shadows. The first non-portal
            // scatter takes the direct cap, later ones the indirect cap. Mode 0 leaves sum's arithmetic as is.
            float pointCap=0, pointP[2]={0,0};
            int pointMode=limits ? int(data[limits].z) : 0;
            if(pointMode==1 || pointMode==2) pointCap=bounce-portals>0 ? data[limits].y : data[limits].x;
            if(pointCap>0 && pointMode==2) {
                if(j.nlight==1) pointP[0]=1;
                else if(j.nlight==2) {
                    // Weights a/r^2 compared without overflow: v scaled by its largest component (u=v/m,
                    // |u|^2 in [1,3]), power and distance each normalized by the pair's larger one.
                    float a[2],m[2],u2[2];
                    for(int k=0;k<2;k++) {
                        device const float4 *light=lights+5*k;
                        float3 v=light[0].xyz-o;
                        m[k]=max3(abs(v.x),abs(v.y),abs(v.z));
                        a[k]=0; u2[k]=1;
                        if(m[k]>0) {
                            float3 u=v/m[k];
                            u2[k]=dot(u,u);
                            float3 pw=light[1].xyz;
                            a[k]=(pw.x/3+pw.y/3+pw.z/3)*max(0.f,dot(n,u)/sqrt(u2[k]));
                        }
                    }
                    float amax=max(a[0],a[1]), mmax=max(m[0],m[1]);
                    if(amax>0 && mmax>0) {
                        float m0=m[0]/mmax, m1=m[1]/mmax;
                        // w0/w1 = (a0/(m0^2 u0)) / (a1/(m1^2 u1)), both sides multiplied by m0^2 m1^2 u0 u1.
                        // A light exactly at o (m 0) weighs 0 and the other is normalized alone, as in CUDA.
                        float w0=m[0]>0 ? a[0]/amax*(m[1]>0 ? (m1*m1)*u2[1] : 1.f) : 0.f;
                        float w1=m[1]>0 ? a[1]/amax*(m[0]>0 ? (m0*m0)*u2[0] : 1.f) : 0.f;
                        float tot=w0+w1;
                        if(tot>0) { pointP[0]=w0/tot; pointP[1]=w1/tot; }
                    }
                }
            }
            for(int k=0;k<j.nlight;k++) {
                device const float4 *light=lights+5*k;
                // Light k's selection probability, read only with pointCap > 0. A light with p 0 still draws its
                // Sobol dimensions below and adds nothing.
                float pointK=pointCap>0 ? (pointMode==1 ? 1.f/float(j.nlight) : (k<2 ? pointP[k] : 0.f)) : 0.f;
)MSL"
#ifndef BR_SHARP
R"MSL(                float3 l=light[0].xyz-o;
)MSL"
#else /* BR_SHARP */
R"MSL(                bool panel=BR_RECT_ELIGIBLE; float3 l=panel ? (light[0].xyz-panelAnchor)-panelTravel : light[0].xyz-o;
)MSL"
#endif /* BR_SHARP */
R"MSL(                bool spot=light[0].w==3, area=light[0].w && !spot;
                // Non-Principled (Lambert) vertices sample rectangles by solid angle: ratio = omega / area, else 0.
                float ratio=0;
                if(area) {
                    float u,v;
                    strata(key,mask,uint(s),dim,u,v);
                    dim+=128u;
                    if(principled || light[0].w!=1 || !rectSolidAngle(light,o,u,v,l,ratio)) {
                        ratio=0;
)MSL"
#ifndef BR_SHARP
R"MSL(                        l=light[0].xyz-o;
)MSL"
#else /* BR_SHARP */
R"MSL(                        l=panel ? (light[0].xyz-panelAnchor)-panelTravel : light[0].xyz-o;
)MSL"
#endif /* BR_SHARP */
R"MSL(                        float2 offset=float2(u,v)-.5f;
                        if(light[0].w==2) {
                            float radius=.5f*sqrt(u), angle=2*M_PI_F*v;
                            offset=radius*float2(cos(angle),sin(angle));
                        }
                        l+=light[2].xyz*offset.x+light[3].xyz*offset.y;
                    }
                }
)MSL"
#ifdef BR_SHARP
R"MSL(                // Rectangles and ellipses on Principled hits (render.rs rect_mis): BR_RECT_TERM. Both or neither:
                // principledRectMis decides per hit and light.
                if(panel) {
                    float3 term=0;
                    BR_RECT_TERM(term)
                    sum+=weight*term;
                    continue;
                }
)MSL"
#endif /* BR_SHARP */
R"MSL(                float r=length(l);
                if(r<=1e-5f) continue;
                l/=r;
                float cosine=dot(n,l);
                if(ratio>0) {
                    // The estimate is f L cos_n omega: only the emitter's facing test, no 1/r^2 or emitter cosine.
                    if(!(dot(light[4].xyz,l)>0)) continue;
                } else if(area) cosine*=max(0.f,dot(light[4].xyz,l));
                if(spot && cosine>0) cosine*=spotAttenuation(light,-l);
                if(mapped && cosine>0) cosine*=bumpShadowing(ns,n,l);
                // cosine holds every geometric factor (n.l, emitter facing, spot cone, bump shadowing);
                // the surface supplies f(wo,l) without the cosine.
                if(pointCap>0) {
                    if(!(cosine>0 && (!(index || mapped) || dot(ng,l)>0) && HIT(o,l,r,true)<0)) continue;
                    // Point clamp: the Lambert contribution, capped at p*cap after the weight. The parser admits
                    // it only for diffuse, media-free scenes. A p*cap that underflows binds to zero rather than
                    // leaving the term unclamped.
                    float3 c=weight*light[1].xyz*(cosine/(M_PI_F*r*r));
                    float pc=pointK*pointCap;
                    if(pc>0) sum+=capHit(c,pc);  // p 0, or p*cap underflowed: nothing
                } else if(cosine>0 && (!(index || mapped) || dot(ng,l)>0) && HIT(o,l,r,true)<0) {
#ifdef BR_MEDIA
                    // Media attenuate the light over its full distance. With T exactly 1 the expressions are
                    // those without media; otherwise T scales the factors exactly (no inf*0, no overflow
                    // of a term only before attenuation).
                    float3 tr=transmittance(media,nm,o,l,r);
                    if(untouched(tr)) {
)MSL"
#ifndef BR_SHARP
R"MSL(                        if(principled) sum+=weight*principledEval(albedo,metallic,a2,n,wo,l,ms).f*light[1].xyz*(cosine/(r*r));
)MSL"
#else /* BR_SHARP */
R"MSL(                        if(principled) {  // SCRATCH: exact product when the factors may reach 2^115
                            float3 a=weight*principledEval(albedo,metallic,a2,n,wo,l,ms).f;
                            float geo=cosine/(r*r);
                            sum+=a2 < .0001f && hugeFactors(a,light[1].xyz,geo) ? exactProduct(a,light[1].xyz,geo,1) : a*light[1].xyz*geo;
                        }
)MSL"
#endif /* BR_SHARP */
R"MSL(                        else if(ratio>0) sum+=weight*light[1].xyz*(cosine*ratio/M_PI_F);
                        else sum+=weight*light[1].xyz*(cosine/(M_PI_F*r*r));
                    } else if(!sealed(tr)) {
                        float3 a=principled ? weight*principledEval(albedo,metallic,a2,n,wo,l,ms).f : weight;
                        sum+=exactProduct(a,light[1].xyz,principled ? cosine/(r*r) : ratio>0 ? cosine*ratio/M_PI_F :
                                          cosine/(M_PI_F*r*r),tr);
                    }
#else
)MSL"
#ifndef BR_SHARP
R"MSL(                    if(principled) sum+=weight*principledEval(albedo,metallic,a2,n,wo,l,ms).f*light[1].xyz*(cosine/(r*r));
)MSL"
#else /* BR_SHARP */
R"MSL(                    if(principled) {  // SCRATCH: exact product when the factors may reach 2^115
                        float3 a=weight*principledEval(albedo,metallic,a2,n,wo,l,ms).f;
                        float geo=cosine/(r*r);
                        sum+=a2 < .0001f && hugeFactors(a,light[1].xyz,geo) ? exactProduct(a,light[1].xyz,geo,1) : a*light[1].xyz*geo;
                    }
)MSL"
#endif /* BR_SHARP */
R"MSL(                    else if(ratio>0) sum+=weight*light[1].xyz*(cosine*ratio/M_PI_F);
                    else sum+=weight*light[1].xyz*(cosine/(M_PI_F*r*r));
#endif
                }
            }
#endif
            if(em) {
                // One emitter sample: pick a triangle by power with u (remapped), a uniform point with (u, v).
                float u,v;
                strata(key,mask,uint(s),0x20000000u+uint(bounce),u,v);
                int lo=0,hi=as_type<int>(em[0].x)-1;
                while(lo<hi) {
                    int mid=(lo+hi)>>1;
                    if(em[1+mid].x>u) hi=mid; else lo=mid+1;
                }
                float c0=lo ? em[lo].x : 0.f, span=em[1+lo].x-c0;
                u=span>0 ? min((u-c0)/span,0.99999994f) : 0.f;
                int li=as_type<int>(em[1+lo].y);
                float su=sqrt(u);
                float2 lb=float2(su*(1-v),su*v);
                // A Map Range emitter is evaluated where it is sampled; a dark point needs no shadow ray.
                float3 e=li!=i ? emittedAt(data,corners,li,lb) : float3(0);
                if(max3(e.x,e.y,e.z)>0) {
                    device const float4 *lt=tris+4*li;
                    float3 l=lt[0].xyz+lt[1].xyz*lb.x+lt[2].xyz*lb.y-o;
                    float r2=dot(l,l),r=sqrt(r2);
                    l/=r;
                    float facing=abs(dot(normalize(cross(lt[1].xyz,lt[2].xyz)),l)),cosine=dot(n,l);
                    float shadow=mapped && cosine>0 ? bumpShadowing(ns,n,l) : 1.f;
                    // Visible when the closest hit up to just past the sample is the sampled triangle itself,
                    // or lies at or beyond the sample (the sample missed by rounding at an edge). A blocker any
                    // distance in front of the emitter is the closest hit, so it shadows without a margin.
                    // HIT writes uv: this one shadows the hit's, which is no longer read.
                    float limit=r*1.001f;
                    float2 uv;
                    int k=-1;
                    if(r2>0 && facing>0 && cosine>0 && shadow>0 && (!(index || mapped) || dot(ng,l)>0) &&
                       ((k=LIGHT_HIT(o,l,limit))<0 || k==li || limit>=r)) {
                        float lp=em[1+lo].z*r2/facing;
                        float3 f;
                        float bp;
                        if(principled) {
                            Principled pe=principledEval(albedo,metallic,a2,n,wo,l,ms);
                            f=pe.f;
                            bp=pe.pdf;
                        } else {
                            f=M_1_PI_F;
                            bp=cosine*M_1_PI_F;
                        }
#ifdef BR_MEDIA
                        float3 tr=transmittance(media,nm,o,l,r);
                        if(!untouched(tr)) e=attenuate(e,tr);
#endif
                        sum+=meshContribution(weight,f,e,cosine,shadow,lp,bp);
                    }
                }
            }
            float3 tangent=normalize(cross(n,abs(n.x)>.8f?float3(0,1,0):float3(1,0,0)));
            float az,u;
            strata(key,mask,uint(s),uint(1+bounce),az,u);
            // The lobe principledSample picks with az: diffuse unless az < .5+.5*metallic.
            bool diffuseLobe=!principled || !(az<.5f+.5f*metallic);
            if(principled) {
                // az picks the lobe and is remapped to the azimuth; u drives the polar angle.
                d=principledSample(metallic,a2,n,tangent,cross(n,tangent),wo,az,u);
                Principled e=principledEval(albedo,metallic,a2,n,wo,d,ms);
                if(!(e.pdf>0)) break;
                if((index || mapped) && dot(ng,d)<=0) break;
                weight*=e.f*(dot(n,d)/e.pdf);
                if(!(max(weight.x,max(weight.y,weight.z))>0)) break;
                bsdfPdf=e.pdf;
            } else {
                float a=2*M_PI_F*az;
                d=sqrt(1-u)*n+sqrt(u)*(cos(a)*tangent+sin(a)*cross(n,tangent));
                if((index || mapped) && dot(ng,d)<=0) break;
                bsdfPdf=dot(n,d)*M_1_PI_F;
            }
            if(mapped) {
                weight*=bumpShadowing(ns,n,d);
                if(all(weight<=0)) break;
            }
            rayDD=max(rayDD,bumpWiden());
            portaled=false;
            diffuseDepth+=int(diffuseLobe);
        }
    }
    // One slice: final pixel. Otherwise a raw partial sum for resolve.
    pixels[tid]=split.slices==1 ? float4(sum/j.spp,1) : float4(sum,0);
}

// Fixed-order reduction keeps output independent of threadgroup size and scheduling.
kernel void resolve(constant Job &j [[buffer(0)]],device const float4 *partial [[buffer(1)]],
                    device float4 *pixels [[buffer(2)]],constant Split &split [[buffer(4)]],
                    uint id [[thread_position_in_grid]]) {
    float3 sum=partial[id].xyz;
    for(uint k=1;k<split.slices;k++) sum+=partial[k*split.npix+id].xyz;
    pixels[id]=float4(sum/j.spp,1);
}
)MSL"
