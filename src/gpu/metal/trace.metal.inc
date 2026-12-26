@R"MSL(
#include <metal_stdlib>
using namespace metal;
struct Job { int width,height,spp,depth,seed,ntri,nlight,sample_start,sample_total,sun_offset;
             unsigned camera_media; int roulette;
             int max_diffuse,max_glossy,max_transmission; float filter_glossy; int jitter_offset,camera_offset; };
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
float3 directionAbout(float3 axis,float z,float v) {
    float3 a=abs(axis.x)>.8f ? float3(0,1,0) : float3(1,0,0);
    float3 tangent=normalize(cross(axis,a)), bitangent=cross(axis,tangent);
    float p=2*M_PI_F*v, r=sqrt(max(0.f,1.f-z*z));
    return normalize(axis*z+tangent*(r*cos(p))+bitangent*(r*sin(p)));
}
float3 sunDirection(float3 axis,float angle,float u,float v) {
    return directionAbout(axis,1.f-u*(1.f-cos(.5f*angle)),v);
}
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
#define BR_SHADER(...) BR_STRING(__VA_ARGS__)
#define BR_STRING(...) #__VA_ARGS__
#define BR_FN inline
// Inlining the shader interpreter and field walks at every scattering and
// shadow call site stalls Metal pipeline compilation on medium_fields.py shell0.
#define BR_NOINLINE __attribute__((noinline))
#define BR_VEC float3
#define BR_BITS(x) as_type<int>(x)
#include "triangle.inc"
R"MSL(
float3 triNormal(device const float4 *t) {
    return normalize(cross(t[1].xyz-t[0].xyz,t[2].xyz-t[0].xyz));
}

float3 hitNormal(device const float4 *t,float3 d) {
    return t[1].w>=2.f ? -d : triNormal(t);
}

float intersectTri(device const float4 *tri,float3 o,float3 d,thread float2 &uv) {
    float3 a=tri[0].xyz,b=tri[1].xyz,c=tri[2].xyz;
    if(tri[1].w>=2.f) {
        float3 hit=ribbonHit(a,b,c,o,d,tri[1].w);
        uv=hit.xy;
        return hit.z;
    }
    float3 e=b-a,f=c-a,p=cross(d,f);
    float det=dot(e,p);
    if(abs(det)<1e-9f || !coversRay(a-o,b-o,c-o,d)) return -1;
    float3 t=o-a,q=cross(t,e);
    float u=saturate(dot(t,p)/det);
    uv=float2(u,clamp(dot(d,q)/det,0.f,1.f-u));
    return dot(f,q)/det;
}

// light: a light-visibility query, which passes through noshadow triangles (c.w = -1, scene.rs Special).
// shadow: any hit ends the query. Regular path rays pass light=false.
int hit(device const float4 *tris,int count,float3 o,float3 d,thread float &limit,bool shadow,bool light,thread float2 &uv) {
    int best=-1;
    for(int i=0;i<count;i++,tris+=4) {
        float2 bary;
        float dist=intersectTri(tris,o,d,bary);
        if(dist>1e-5f && dist<limit) {
            if(light && as_type<int>(tris[2].w)<0) continue;
            if(shadow) return i;
            best=i;
            limit=dist;
            uv=bary;
        }
    }
    return best;
}

)MSL"
#include "overlay.inc"
#include "screen.inc"
#define BR_FRAME device const float4*
#define BR_GET(v) (v).xyz
#define BR_NORM normalize
#include "normal.inc"
#include "spot.inc"
#include "hair.inc"
// On Apple M4, copying PrincipledMs into principledEval loses the appended
// Hair lobe. tests/hair.py seed 5309 renders a black reflection with a copy.
#define BR_MS_PARAM thread const PrincipledMs&
#include "principled.inc"
#undef BR_MS_PARAM
#define BR_INT_BITS(x) as_type<float>(x)
BR_SHADER(float3 sampleImage(BR_FRAME pixels, BR_FRAME m, float2 hit);)
BR_SHADER(bool rectSolidAngle(device const float4 *light,float3 p,float u,float v,thread float3 &tl,thread float &ratio);)
#include "cycles_directions.inc"
#include "filter_glossy.inc"
#include "lamp.inc"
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
#include "shader.inc"
#include "domains.inc"
#include "transport.inc"
#include "cycles_sampling.inc"
#include "camera.inc"
#define fminf min
#define fmaxf max
BR_SHADER(bool clipMedium(BR_FRAME m,BR_VEC o,BR_VEC d,float tend,thread float &a,thread float &b, int kind);)
BR_SHADER(float emissionLength(float k,float len);)
#define BR_EXP exp
#define BR_LOG log
#include "density.inc"
#undef BR_LOG
#undef BR_EXP
#undef BR_INT_BITS
#undef BR_BITS
#undef fminf
#undef fmaxf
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
#undef BR_SHADER
#undef BR_STRING
R"MSL(
float3 sampleImage(device const float4 *pixels,device const float4 *m,float2 hit) {
    if(int(m[1].w)&8) return noiseRamp(m,hit.x,hit.y);
    float2 uv=mappedUV(m,hit);
    int2 size=int2(m[0].z,m[1].z);
    bool closest=m[2].z!=0;
    int flags=int(m[1].w);
    float2 p=((flags&1)?saturate(uv):fract(uv))*float2(size)-(closest?0.f:.5f);
    if(flags&1) p=clamp(p,float2(0),float2(size-1));
    int2 a=int2(floor(p));
    a=select(a,size-1,a<0);
    a=select(a,int2(0),a>=size);
    pixels+=as_type<int>(m[0].w);
    float3 c = (flags & 112) ? filteredImage(pixels,size.x,size.y,uv.x,uv.y,flags,closest) : pixels[a.y*size.x+a.x].xyz;
    if (!closest && !(flags & 112)) {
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

float3 worldRadiance(device const float4 *data,float3 d) {
    if(!(int(data[5].z)&8)) return data[4].xyz;
    device const float4 *pixels=data+as_type<int>(data[4].w);
    if(int(data[5].z)&16) {
        float4 p=float4(d,1);
        d=float3(dot(pixels[-6],p),dot(pixels[-5],p),dot(pixels[-4],p));
        if(!(int(data[5].z)&16384) && d.x==0 && d.y==0) {
            float v=d.z>0 ? 1.f : (d.z<0 ? 0.f : .5f);
            return data[4].xyz*sampleImage(pixels,pixels-3,float2(.5f,v));
        }
    }
    if(int(data[5].z)&16384) {
        float inv=abs(d.z)>1e-20f ? 1.f/d.z : 0.f;
        return data[4].xyz*sampleImage(pixels,pixels-3,d.xy*inv);
    }
    float u=.5f-precise::atan2(d.y,d.x)/(2*M_PI_F);
    float v=.5f+precise::atan2(d.z,length(d.xy))/M_PI_F;
    if(int(data[5].z)&8192) { float rows=pixels[-2].z; v=clamp(v,.5f/rows,1-.5f/rows); }
    return data[4].xyz*sampleImage(pixels,pixels-3,float2(u,v));
}

#ifdef BR_BVH
// Host-built BVH2 (BR_BVH builds only). Node = 4 float4: {lo0,ref0}{hi0,ref1}{lo1,-}{hi1,-}; ref>=0 inner
// node index, ref<0 leaf with ~ref = first<<4|count. Leaf triangles are copies {a,original index}{b}{c}.
// The triangle test repeats hit() exactly and keeps the (distance, lowest index) winner, so results match
// the linear scan; host-padded boxes and a relaxed slab test only skip triangles that cannot be hit.
bool slab(float4 lo,float4 hi,float3 o,float3 inv,float limit,thread float &tn) {
    float3 a=(lo.xyz-o)*inv,b=(hi.xyz-o)*inv,mn=fmin(a,b),mx=fmax(a,b);
    tn=fmax(fmax(mn.x,mn.y),fmax(mn.z,0.f));
    return tn<=fmin(fmin(mx.x,mx.y),mx.z) && tn<=limit*1.00001f;
}

bool leaf(device const float4 *tris,int ref,float3 o,float3 d,thread float &limit,thread int &best,bool shadow,bool light,thread float2 &uv) {
    int r=~ref;
    for(int k=r>>4,end=k+(r&15);k<end;k++) {
        device const float4 *tri=tris+3*k;
        float2 bary;
        float dist=intersectTri(tri,o,d,bary);
        int i=as_type<int>(tri[0].w);
        if(dist>1e-5f && (dist<limit || (dist==limit && i<best))) {
            if(light && as_type<int>(tri[2].w)<0) continue;
            if(shadow) { best=i; return true; }
            best=i;
            limit=dist;
            uv=bary;
        }
    }
    return false;
}

float invDir(float x) { return 1/(abs(x)<1e-30f ? copysign(1e-30f,x) : x); }

int hitBvh(device const float4 *nodes,device const float4 *tris,float3 o,float3 d,thread float &limit,bool shadow,bool light,thread float2 &uv) {
    int best=-1,stack[64],sp=0,node=0;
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
            if(leaf(tris,l0 ? r0 : r1,o,d,limit,best,shadow,light,uv)) break;
            if(l0 && l1 && leaf(tris,r1,o,d,limit,best,shadow,light,uv)) break;
            h0=h0 && !l0;
            h1=h1 && !l1;
        }
#else
        if(h0 && r0<0) { if(leaf(tris,r0,o,d,limit,best,shadow,light,uv)) break; h0=false; }
        if(h1 && r1<0) { if(leaf(tris,r1,o,d,limit,best,shadow,light,uv)) break; h1=false; }
#endif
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
#define HIT(o,d,limit,shadow) hitBvh(nodes,bvhTris,o,d,limit,shadow,shadow,uv)
#define LIGHT_HIT(o,d,limit) hitBvh(nodes,bvhTris,o,d,limit,false,true,uv)
#else
#define HIT(o,d,limit,shadow) hit(tris,j.ntri,o,d,limit,shadow,shadow,uv)
#define LIGHT_HIT(o,d,limit) hit(tris,j.ntri,o,d,limit,false,true,uv)
#endif

// Continue through excluded blockers without advancing the scattering path.
#ifdef BR_BVH
#define LINK_RAY(o,d,t,g,bary) linkedHit(j,tris,nodes,bvhTris,o,d,t,g,bary)
#else
#define LINK_RAY(o,d,t,g,bary) linkedHit(j,tris,o,d,t,g,bary)
#endif
int linkedHit(constant Job &j,device const float4 *tris,
#ifdef BR_BVH
              device const float4 *nodes,device const float4 *bvhTris,
#endif
              float3 o,float3 d,thread float &limit,int group,thread float2 &uv) {
    float start=0;
    for(int k=0;k<=j.ntri;k++) {
        float t=limit-start;
        float3 origin=o+d*start;
        int i=HIT(origin,d,t,false);
        if(i<0) return -1;
        if(group<=0 ? !rayHidden(tris-6,i,group ? -group : 1) : !(unblocked(tris-6,i)&group)) {
            limit=t+start;
            return i;
        }
        start+=t+1e-5f;
    }
    return -1;
}

// Local rays of the Screen base color: only triangles of one object, skipping one triangle.
// Separate from hit()/hitBvh() so scenes without Screen keep their codegen.
bool localTest(device const float4 *tri,int i,device const int *objects,int object,int skip,
               float3 o,float3 d,thread float &limit,thread int &best,bool any,thread float2 &uv) {
    // Encoded skips <= -2 identify free flights with subpixel distances.
    bool flight=skip<=-2;
    if((flight ? -3-skip : skip)==i || objects[i]!=object) return false;
    float2 bary;
    float dist=intersectTri(tri,o,d,bary);
    if(dist>(flight ? 1e-7f : 1e-5f) && (dist<limit || (dist==limit && i<best))) {
        best=i;
        limit=dist;
        uv=bary;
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

// Power-weighted triangle selection and uniform area sampling for surfaces and volumes.
int sampleEmitter(device const float4 *em,float u,float v,thread float2 &lb,thread float &density) {
    int lo=0,hi=as_type<int>(em[0].x)-1;
    while(lo<hi) {
        int mid=(lo+hi)>>1;
        if(em[1+mid].x>u) hi=mid; else lo=mid+1;
    }
    float c0=lo ? em[lo].x : 0.f, span=em[1+lo].x-c0;
    u=span>0 ? min((u-c0)/span,0.99999994f) : 0.f;
    int li=as_type<int>(em[1+lo].y);
    lb=float2(u,v);
    density=em[1+lo].z;
    return li;
}

// Emitted radiance of triangle h at barycentrics uv (data[1].w: one float4 per triangle, emitters.rs):
// the radiance, or with a nonzero w (a one-based Map Range, negative when unclamped) Emission Color times
// the Map Range of the mr texel's blue channel. BSDF hits and light samples share it.
float3 emittedAt(device const float4 *data,device const float4 *corners,int ntri,int h,float2 uv,
                 float3 position,float3 d,ShaderPath path,float dp=0) {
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
    return (int(data[5].z)&1024) ? shaderEmission(data,corners,ntri,h,uv,le,position,d,path,dp) : le;
}

// Box media (medium.rs, contract v1; cuda_trace.cuh has the same code). data[5] =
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
bool clipMedium(device const float4 *m,float3 o,float3 d,float tend,thread float &t0,thread float &t1, int kind) {
    t0=0; t1=tend;
    if(int(m[5].x)&64) return tend>0 && tend<3.e38f;
    if (m[4].w < 0 && m[4].y < 0) {
        float3 interval = pointInterval(m, o, d, tend, kind);
        t0 = interval.x; t1 = interval.y;
        return t0 < t1;
    }
    if(m[4].w!=0) {
        if(m[4].w<0 && m[4].y>0) {
            float3 interval=hullInterval(m,o,d,tend);
            t0=interval.x; t1=interval.y;
        } else { o=boxLocal(m,o,1); d=boxLocal(m,d,0); }
    }
    return clipAxis(o.x,d.x,m[0].x,m[1].x,t0,t1) && clipAxis(o.y,d.y,m[0].y,m[1].y,t0,t1) &&
           clipAxis(o.z,d.z,m[0].z,m[1].z,t0,t1) && t0<t1;
}
// Beer-Lambert transmittance along o+t*d, t in [0,tend]: each medium adds extinction times clipped length.
float3 transmittance(device const float4 *media,int nm,float3 o,float3 d,float tend, unsigned inside=0, int kind=32) {
    return fieldTransmittance(media,nm,o,d,tend,inside,kind);
}
// f attenuated by tr; a channel with tr exactly 0 gives 0. Only for terms below 2^115 (hugeFactors).
float3 attenuate(float3 f,float3 tr) {
    uint3 keep=select(uint3(0xffffffffu),uint3(0),as_type<uint3>(tr)==0u);
    return as_type<float3>(as_type<uint3>(f)&keep)*tr;
}
// expm1 and log1p, which Metal lacks: short series near 0, where exp(x)-1 and log(1+x) lose digits.
float expm1Small(float x) {
    return abs(x)<.1f ? x*(1+x*(.5f+x*(1.f/6+x*(1.f/24+x*(1.f/120+x*(1.f/720)))))) : exp(x)-1;
}
float log1pSmall(float x) {
    return abs(x)<.1f ? x*(1-x*(.5f-x*(1.f/3-x*(.25f-x*(.2f-x*(1.f/6-x*(1.f/7-x*.125f))))))) : log(1+x);
}
// Integral of exp(-k*t) over a chord, including the transparent limit.
float emissionLength(float k,float len) {
    return k*len<1e-6f ? len : -expm1Small(-k*len)/k;
}
// Sweep box endpoints front to back. Sum all overlapping sources and extinction
// on each interval independently, as in medium.rs. Used on path rays and rays sampling incident volume emission.
FieldSegment volumeSegment(device const float4 *media,int nm,int offset,float3 o,float3 d,float tend, unsigned inside, int kind) {
    return fieldTransport(media,nm,offset,o,d,tend,inside,kind);
}
// Selection weight W_i of medium m on [0,tend] (medium.rs sample) and its clipped interval.
float scatterWeight(device const float4 *m,float3 o,float3 d,float tend,thread float &a,thread float &b, unsigned inside, int kind) {
    if(tend>=3.e38f && (int(m[5].x)&64)) return 0;
    float s=m[2].w;
    if(!(s>0) || !mediumActive(m,inside,kind) || !clipMedium(m,o,d,tend,a,b,kind)) return 0;
    float l=b-a, k=m[3].w;
    return k*l<1e-6f ? s*l : s/k*-expm1Small(-k*l);
}
// One truncated distance draw, shared by the first scatter and later orders.
int scatterDistance(device const float4 *media,int nm,float3 o,float3 d,float tend,
                    uint key,uint mask,uint s,uint dim,thread float &t,thread float &pdf, unsigned inside, int kind) {
    float total=0,a,c;
    for(int i=0;i<nm;i++) total+=scatterWeight(media+6*i,o,d,tend,a,c, inside,kind);
    if(!(total>0 && finiteBits(total))) return -1;
    float u,v;
    strata(key,mask,s,dim,u,v);
    // First medium whose running weight exceeds u*total, else the last positive one.
    int pick=0;
    float run=0,wp=0,ap=0,bp=0;
    for(int i=0;i<nm;i++) {
        float w=scatterWeight(media+6*i,o,d,tend,a,c, inside,kind);
        if(w>0) {
            pick=i; wp=w; ap=a; bp=c;
            run+=w;
            if(u*total<run) break;
        }
    }
    device const float4 *m=media+6*pick;
    float l=bp-ap, k=m[3].w, q;
    if (fieldProposal(m)) {
        float3 proposal=fieldDistance(m,o,d,ap,bp,v,0);
        t=proposal.x; q=proposal.y;
    } else if(k*l<1e-6f) {
        t=ap+v*l;
        q=1/l;
    } else {
        float e=expm1Small(-k*l);
        t=clamp(ap-log1pSmall(v*e)/k,ap,bp);
        q=k*exp(-k*(t-ap))/-e;
    }
    pdf=wp/total*q;
    return pick;
}

// A shadow ray may cross several transparent surfaces. Keep a uniform sample
// of the intervals with scattering support and compensate by their count.
struct VolumeNext {
    uint key,mask,s,dim;
    int count,pick,crossings;
    float3 x,weight;
    unsigned inside;
};

// Unshadowed, unattenuated in-scattering term of `light` at x for direction of travel d in medium m
// (render.rs in_scatter), f=power*q; the area point uses pair 0x08000000+dm. huge: see hugeFactors. False
// when it cannot contribute: novolume (bit 3), no distance or no geometric factor.
bool scatterTerm(device const float4 *light,device const float4 *m,float3 x,float3 d,uint key,uint mask,int s,
                 uint dm,thread float3 &l,thread float &r,thread float3 &f,thread float &q,thread bool &huge,int excluded,int angular) {
    bool spot=light[0].w==3, area=light[0].w && !spot;
    float u=0,v=0;
    if(finiteLight(light)) strata(key,mask,uint(s),0x08000000u+dm,u,v);
    LampTarget target=lampTarget(light,x,u,v,true);
    l=target.w;
    if(lampFlags(light)&excluded) return false;
    float r2=dot(l,l);
    r=sqrt(r2);
    l/=r;
    float g=area ? target.projection*max(0.f,dot(light[4].xyz,l))*areaFalloff(light,r2) : spot ? target.projection*spotAt(light,x,-l) : target.projection;
    if (target.ratio>0 && g>0) g=target.ratio*r2*areaFalloff(light,r2);
    if(!(r2>0 && finiteBits(r2) && g>0)) return false;
    // Angular factor: 0 the phase of m, 1 a diffuse receiver, 2 none (the caller sums its media).
    q=g*(angular==2 ? 1.f : angular ? max(0.f,dot(d,l))*.31830988618f : phaseEval(m,x,dot(d,l)))/r2;
    huge=r2<0x1p-100f || hugeFactors(light[1].xyz,1,q);
    f=light[1].xyz*q;
    return true;
}
// Area and ellipse lights advance the pair by 128 whether or not they contribute.
uint areaStep(device const float4 *light) { return finiteLight(light) ? 128u : 0u; }

// Shadow glass and interior media on a light-sampling shadow ray o+t*d, t in (0,limit), that the any-hit
// query found unblocked (render.rs shadow, cuda_trace.cuh lightPass). Walks the closest hits: noshadow faces
// (c.w=-1, or <=-3 with a bump) pass, shadow glass (c.w=-2) multiplies by its tint (the frame after its record) and, with
// `medium` (sp.z), moves the ray in or out; any other face blocks (0). Interior media, media[nmOut..nmAll),
// attenuate the parts inside. Glass allows 12 crossings. The graph directory stores the transparent limit plus one.
// With an emission offset, world lighting or a next scatter, return incident volume radiance including the segment
// up to an opaque blocker. This also handles scenes without shadow glass or interior media.
float3 lightPass(constant Job &j,device const float4 *tris,
#ifdef BR_BVH
                 device const float4 *nodes,device const float4 *bvhTris,
#endif
                 device const float4 *corners,device const float4 *media,int nmAll,int nmOut,
                 int crossings,float3 o,float3 d,float limit,unsigned inside,int offset,thread VolumeNext *next=nullptr,int target=-1,bool world=false,ShaderPath path={},int group=0) {
    float3 incoming=0;
    float3 tint=1;
    float2 uv;
    int glass=0;
    device const float4 *data=tris-6;
    for(int k=0;k<=j.ntri;k++) {
        float t=limit;
        int i=group ? LINK_RAY(o,d,t,group,uv) : HIT(o,d,t,false);
        if(offset || next || world) {
            int nm=inside ? nmAll : nmOut;
            float end=i<0 ? limit : t;
            FieldSegment segment=volumeSegment(media,nm,offset,o,d,end,inside,16);
            if(offset) incoming+=tint*segment.emission;
            if(next) {
                uint dim=next->dim+0x1000u*uint(k);
                float dist,pdf;
                int pick=scatterDistance(media,nm,o,d,end,next->key,next->mask,next->s,dim,dist,pdf, inside,16);
                if(pick>=0) {
                    float u=0,v;
                    if(++next->count>1) strata(next->key,next->mask,next->s,dim+0x08000000u,u,v);
                    if(u*next->count<1) {
                        next->x=o+d*dist;
                        next->pick=pick;
                        next->inside=inside;
                        next->crossings=crossings;
                        next->weight=exactQuotient(scatteringAt(media+6*pick,next->x,d),tint,transmittance(media,nm,o,d,dist, inside,16),pdf);
                    }
                }
            }
            tint*=segment.tr;
            // tris = data + 6. Only a phase ray that escapes sees the world.
            if(i<0) return world ? incoming+tint*worldRadiance(tris-6,d)*skyFactor(tris-6,d,path) : incoming;
        } else if(inside && nmAll>nmOut) tint*=transmittance(media+6*nmOut,nmAll-nmOut,o,d,i<0 ? limit : t,inside);
        // Offsetting the origin at glass can put the sampled emitter inside
        // the remaining segment. Reaching that triangle completes the ray.
        if(i<0 || i==target) return tint;
        device const float4 *tri=tris+4*i;
        int flag=as_type<int>(tri[2].w);
        float3 g=hitNormal(tri,d);
        if(flag==-2) {
            device const float4 *sp=corners+3*(-as_type<int>(tri[3].w)-1);
            if(++glass+crossings>=int(sp[1].w)) return incoming;
            tint*=sp[1].xyz;
            if(sp[0].z!=0) inside=crossBoundary(inside,sp[0].z,dot(d,g)<0);
        } else if(flag>=0) {
            return incoming;
        } else if(int(data[5].z)&1024) {
            float4 entry=data[as_type<int>(data[0].w)+j.ntri+i];
            if(entry.z<0) inside=crossBoundary(inside,-entry.z,dot(d,g)<0);
            else if(entry.w>0) {
                if(++crossings+glass>=int(entry.w)) return incoming;
                auto surface=shaderSurface(data+as_type<int>(entry.x),data+as_type<int>(data[4].w),corners,
                    as_type<int>(entry.y),uv,o+d*t,
                    shaderContext(tri,corners,as_type<int>(entry.y),uv,d,0,filterPath(path,crossings+glass-1,t,offset || next || world)),
                    float3(0),0,0,float3(0));
                tint*=surface.transparent;
                inside=crossBoundary(inside, surface.passBoundary,dot(d,g)<0);
            }
        }
        if(!(max3(tint.x,tint.y,tint.z)>0)) return incoming;
        o=o+t*d+(dot(d,g)>0 ? g : -g)*(volumeSheet(data,j.ntri,i)>0 ? 1e-6f : 1e-4f);
        limit-=t;
    }
    return incoming;
}
#ifdef BR_WATER
#ifdef BR_BVH
#define GROUP_PASS(o,d,limit,group) lightPass(j,tris,nodes,bvhTris,corners,media,nmAll,nmOut,crossings,o,d,limit,inside,0,nullptr,-1,false,path,group)
#else
#define GROUP_PASS(o,d,limit,group) lightPass(j,tris,corners,media,nmAll,nmOut,crossings,o,d,limit,inside,0,nullptr,-1,false,path,group)
#endif
#define WATER_PASS(x,o,d,limit) x*=GROUP_PASS(o,d,limit,0)
#define LINK_PASS(x,o,d,limit,group) x*=GROUP_PASS(o,d,limit,group)
#define WATER_PARAMS ,int crossings,int nmOut,int nmAll,unsigned inside,device const float4 *corners
#define WATER_ARGS ,crossings,nmOut,nmAll,inside,corners
#else
// Without shadow glass or interior media every medium is global: the outside count is nm.
#define nmOut nm
#define WATER_PASS(x,o,d,limit)
#define LINK_PASS(x,o,d,limit,group)
#define WATER_PARAMS
#define WATER_ARGS
#endif

float phaseBalance(device const float4 *light,bool centered,float distancePdf,
                   float3 o,float3 d,float a,float b,float t) {
    if(!centered || !volumeLocalLight(light)) return 1.f;
    return distancePdf/(distancePdf+equiangular(light,o,d,a,b,t,0,false).pdf);
}

// Direct lighting at one scattering event. The order rotates area, sun and grouped
// light draws while preserving the original dimensions at the first scatter.
float3 scatterLights(constant Job &j,device const float4 *tris,device const float4 *lights,
#ifdef BR_BVH
                 device const float4 *nodes,device const float4 *bvhTris,
#endif
                 device const float4 *media,int nm,float3 x,float3 d,device const float4 *m,uint key,uint mask,int s,
                 int bounce,uint id,uint order,ShaderPath path WATER_PARAMS,float3 pathWeight,float cap,float3 throughput,int receiver=-1,
                 float3 segO=0,float3 segD=0,float segA=0,float segB=0,float segT=0,float segEnd=0,
                 float distancePdf=0,thread float3 *centered=nullptr,int segKind=1) {
    if(receiver>=0) { ++path.depth; path.volume=false; }
    device const float4 *data=tris-6;
    int excluded=receiver<0 ? 8 : (4|excludedLights(data,receiver));
    float3 sum=0;
    uint shift=order*0x9e3779b9u;
    uint dim=129u+uint(bounce)+shift;
    float2 uv;
#if defined(BR_GROUPED)
    uint ikey=strataHash(strataHash(strataHash(uint(j.seed)^0x9e3779b9u)^id)^strataHash(uint(s)^0x85ebca6bu));
    ikey=strataHash(ikey^strataHash(0x27d4eb2fu+uint(bounce)+shift));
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
            bool ok=scatterTerm(light,m,x,d,key,mask,s,dim,wl,r,f,q,huge,excluded,receiver>=0);
            dim+=areaStep(light);
            if(!ok || beyondLightLimit(data,li,path.depth)) continue;
            if(huge) {
                // Its own shadow ray, out of the pick.
                float3 tr=transmittance(media,nmOut,x,wl,r);
                float limit=r*(1-1e-4f);
                if(!sealed(tr) && HIT(x,wl,limit,true)<0) {
                    WATER_PASS(tr,x,wl,r*(1-1e-4f));
                    sum+=volumeClamp(exactProduct(light[1].xyz*lampFactor(data,light,li,x,wl,r,path),tr,q,1)*phaseBalance(light,centered!=nullptr,distancePdf,segO,segD,segA,segB,segT),pathWeight,cap);
                }
                continue;
            }
            f*=lampFactor(data,light,li,x,wl,r,path);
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
        scatterTerm(lights+5*(4*g+kk),m,x,d,key,mask,s,dk,wk,rk,fk,qk2,hk,excluded,receiver>=0);
        fk*=lampFactor(data,lights+5*(4*g+kk),4*g+kk,x,wk,rk,path);
        // Attenuate before dividing by the pick probability, so a sealed pick never forms inf*0.
        float3 tk=transmittance(media,nmOut,x,wk,rk);
        float limit=rk*(1-1e-4f);
        if(sealed(tk) || HIT(x,wk,limit,true)>=0) continue;
        WATER_PASS(tk,x,wk,rk*(1-1e-4f));
        sum+=volumeClamp(attenuate(fk,tk)*(phaseBalance(lights+5*(4*g+kk),centered!=nullptr,distancePdf,segO,segD,segA,segB,segT)*tot/qk),pathWeight,cap);
    }
    int start=j.nlight;
#else
    int start=0;
#endif
#ifdef BR_WATER
    unsigned segInside=inside;
#else
    unsigned segInside=0;
#endif
    // With a segment, each point or spot light gets a second pass at a light-centered distance
    // (render.rs in_scatter). Both passes share one shadow test site.
    int passes=centered ? 2*j.nlight : j.nlight;
    for(int n=start;n<passes;n++) {
        bool second=n>=j.nlight;
        int li=second ? n-j.nlight : n;
        device const float4 *light=lights+5*li;
        float3 wl,f,at=x;
        float r,q;
        bool huge;
        Equiangular e={0.f,0.f};
        uint dm=dim;
        if(second) {
            if(!volumeLocalLight(light)) continue;
            float u,v;
            dm=0x63000000u+uint(bounce)+128u*uint(li);
            strata(key,mask,uint(s),0x6a000000u+uint(bounce)+128u*uint(li),u,v);
            e=equiangular(light,segO,segD,segA,segB,0,u,true);
            if(!(e.pdf>0)) continue;
            at=segO+segD*e.t;
        }
        bool ok=scatterTerm(light,m,at,d,key,mask,s,dm,wl,r,f,q,huge,excluded,second ? 2 : int(receiver>=0));
        if(!second) dim+=areaStep(light);
        if(!ok || beyondLightLimit(data,li,path.depth)) continue;
        float3 tr=transmittance(media,nmOut,at,wl,r);
        float limit=r*(1-1e-4f);
        if(sealed(tr) || (castsShadow(light) && !shadowGroup(light) && HIT(at,wl,limit,true)>=0)) continue;
        if(castsShadow(light)) { LINK_PASS(tr,at,wl,r*(1-1e-4f),shadowGroup(light)); }
        float3 term=huge ? exactProduct(light[1].xyz,tr,q,1) : attenuate(f,tr);
        term*=lampFactor(data,light,li,at,wl,r,path);
        if(second) {
            // Sum the media at the drawn point, each balanced against its own distance density.
            float total=0,a,b;
            for(int i=0;i<nm;i++) total+=scatterWeight(media+6*i,segO,segD,segEnd,a,b,segInside,segKind);
            float3 local=0;
            for(int i=0;i<nm;i++) {
                device const float4 *mi=media+6*i;
                float w=scatterWeight(mi,segO,segD,segEnd,a,b,segInside,segKind);
                if(!(w>0) || e.t<a || e.t>b) continue;
                float len=b-a,k=mi[3].w;
                float pa=w/total*(k*len<1e-6f ? 1/len : k*exp(-k*(e.t-a))/-expm1Small(-k*len));
                if (fieldProposal(mi)) pa=w/total*fieldDistance(mi,segO,segD,a,b,-1,e.t).y;
                local+=scatteringAt(mi,at,d)*(phaseEval(mi,at,dot(d,wl))/(e.pdf+pa));
            }
            *centered+=volumeClamp(term*local*transmittance(media,nm,segO,segD,e.t,segInside,segKind),throughput,cap);
            continue;
        }
        sum+=volumeClamp(term*phaseBalance(light,centered!=nullptr,distancePdf,segO,segD,segA,segB,segT),pathWeight,cap);
    }
    for(int k=0,nsun=j.sun_offset ? int(data[j.sun_offset].x) : 0;k<nsun;k++) {
        device const float4 *sun=data+j.sun_offset+1+3*k;
        if(receiver<0 ? sun[2].x!=0 : !(int(sun[1].w)&excluded)) {
            float su,sv;
            strata(key,mask,uint(s),0x59000000u+(uint(k)<<16)+2u*uint(bounce)+shift,su,sv);
            float3 l=sunDirection(sun[0].xyz,sun[0].w,su,sv);
            float limit=3.4e38f;
            if(sun[2].z || HIT(x,l,limit,true)<0) {
                float3 tr=transmittance(media,nmOut,x,l,3.4e38f);
                if(sun[2].z>=0) { LINK_PASS(tr,x,l,3.4e38f,int(sun[2].z)); }
                sum+=volumeClamp(sun[1].xyz*sunTint(data+j.sun_offset,k,l)*skyFactor(data,l,path,1+j.nlight+k)*tr*(2.f/(1.f+cos(.5f*sun[0].w))*(receiver>=0 ? max(0.f,dot(d,l))*.31830988618f : phaseEval(m,x,dot(d,l)))),pathWeight,cap);
            }
        }
    }
    // Only the point sample estimates surface emission. Phase rays collect
    // volume emission, so the mesh light gets its full solid-angle weight.
    int surface=as_type<int>(data[2].w);
    int table=receiver>=0 ? surface : as_type<int>(media[-2].x);
    if(table) {
        float u,v,density;
        float2 lb;
        strata(key,mask,uint(s),0x28000000u+uint(bounce)+shift,u,v);
        int li=sampleEmitter(data+table,u,v,lb,density);
        device const float4 *lt=tris+4*li;
        ScatterEmitter proposal=scatterEmitter(lt[0].xyz,lt[1].xyz,lt[2].xyz,lt[1].w,x,lb.x,lb.y,density,m,d,receiver);
        EmitterPoint ep=proposal.point;
        lb=float2(ep.u,ep.v);
        float3 l=ep.offset;
        float r2=dot(l,l);
        if(r2>0) {
            float r=sqrt(r2),limit=r*1.001f;
            l/=r;
            int k=LIGHT_HIT(x,l,limit);
            if(ep.pdf>0 && !rayHidden(data,li,receiver>=0 ? 2 : 64) && (emitterGroup(data,li) || k<0 || k==li || limit>=r)) {
                device const float4 *maps=lights+5*j.nlight;
                int special=as_type<int>(lt[3].w);
                float3 e;
                if(special<0 && maps[3*(-special-1)].w==2) {
                    device const float4 *gate=maps+3*(-special-1);
                    float3 c=sampleImage(data+as_type<int>(data[4].w),maps+3*(as_type<int>(lt[0].w)-1),lb);
                    float strength=max(gate[0].z,gate[0].y+gate[0].x*float(path.diffuse));
                    for(int n=1;n<=2;n++) strength*=float(path.portals)>gate[n].x ? gate[n].z : gate[n].y;
                    e=c*c*strength;
                } else e=emittedAt(data,maps,j.ntri,li,lb,x+ep.offset,l,lightPath(path,path.transparent,r,false));
                float3 tr=transmittance(media,nmOut,x,l,r);
#ifdef BR_WATER
                tr*=lightPass(j,tris,
#ifdef BR_BVH
                              nodes,bvhTris,
#endif
                              corners,media,nmAll,nmOut,crossings,x,l,r,inside,0,nullptr,li,false,path,emitterGroup(data,li));
#endif
                sum+=volumeClamp(attenuate(e,tr)*((proposal.phaseWeight>=0 ? proposal.phaseWeight : receiver>=0 ? max(0.f,dot(d,l))*.31830988618f : phaseEval(m,x,dot(d,l)))/ep.pdf),pathWeight,cap);
            }
        }
    }
    if(receiver>=0 && !(int(data[5].z)&32)) {
        float u,v;
        strata(key,mask,uint(s),0x5e000000u+uint(bounce)+shift,u,v);
        float3 wi=directionAbout(d,sqrt(u),v);
        float limit=3.4e38f;
        if(HIT(x,wi,limit,true)<0) {
            float3 tr=transmittance(media,nmOut,x,wi,3.4e38f);
            WATER_PASS(tr,x,wi,3.4e38f);
            sum+=volumeClamp(tr*worldRadiance(data,wi)*skyFactor(data,wi,path),pathWeight,cap);
        }
    }
    return sum;
}

float3 inScatter(constant Job &j,device const float4 *tris,device const float4 *lights,
#ifdef BR_BVH
                 device const float4 *nodes,device const float4 *bvhTris,
#endif
                 device const float4 *media,int nm,float3 o,float3 d,float tend,uint key,uint mask,int s,
                 int bounce,uint id,ShaderPath path WATER_PARAMS,float3 throughput,float sampleCap,float indirectCap) {
#ifndef BR_WATER
    unsigned inside=0;
#endif
    unsigned initial=inside;
    float t,pdf;
    int kind=mediumRay(path);
    int pick=scatterDistance(media,nm,o,d,tend,key,mask,uint(s),0x10000000u+uint(bounce),t,pdf,inside,kind);
    if(pick<0) return 0;
    device const float4 *m=media+6*pick;
    float3 x=o+d*t, sum=0;
    float3 weight=1,axis=d;
    float3 initialWeight=0;
    if(sampleCap>0 || indirectCap>0)
        initialWeight=exactQuotient(scatteringAt(m,x,d),throughput,transmittance(media,nm,o,d,t,initial,kind),pdf);
    device const float4 *current=m;
    int offset=as_type<int>(media[-1].z);
    bool world=!(int(tris[-1].z)&4) && any(tris[-2].xyz>0);
    int extra=min(as_type<int>(media[-1].w),j.depth-bounce-1);
#ifndef BR_WATER
    int nmAll=nm;
    int crossings=0;
    device const float4 *corners=lights+5*j.nlight;
#endif
    // Interval covered by scattering media, for the light-centered proposal in scatterLights.
    float segA=3.4e38f,segB=0;
    float3 centered=0;
    bool center=false;
    for(int i=0;i<nm;i++) {
        float a,b;
        if(scatterWeight(media+6*i,o,d,tend,a,b,inside,kind)>0) { segA=min(segA,a); segB=max(segB,b); }
    }
    center=segB>segA;
    for(int order=0;order<=extra;order++) {
        if(order) ++path.depth;
        path.volume=true;
        path.transparent=crossings;
        sum+=weight*scatterLights(j,tris,lights,
#ifdef BR_BVH
                                  nodes,bvhTris,
#endif
                                  media,nm,x,axis,current,key,mask,s,bounce,id,uint(order),path WATER_ARGS,initialWeight*weight,order ? indirectCap : sampleCap,throughput,-1,
                                  o,d,segA,segB,t,tend,pdf,order==0 && center ? &centered : nullptr,kind);
        if(!offset && !world && order==extra) break;
        // Henyey-Greenstein proposal and Draine phase / pdf (render.rs in_scatter).
        uint dim=0x10000u*uint(order)+uint(bounce);
        float su,sv;
        strata(key,mask,uint(s),0x18000000u+dim,su,sv);
        float3 phase=phaseAt(current,x);
        float g=phase.x,alpha=phase.y,z=phaseCosine(phase,su);
        float3 dir=directionAbout(axis,z,sv);
        float correction=phase.z<0 ? 1.f : (1+alpha*z*z)/(1+alpha*(1+2*g*g)/3);
        VolumeNext next={key,mask,uint(s),0x30000000u+dim,0};
        float3 incoming=lightPass(j,tris,
#ifdef BR_BVH
                                  nodes,bvhTris,
#endif
                                  corners,media,nmAll,nmOut,crossings,x,dir,3.4e38f,inside,offset,
                                  order<extra ? &next : nullptr,-1,world,path,-64);
        incoming=volumeClamp(incoming,initialWeight*weight*correction,order ? indirectCap : sampleCap);
        if(order<extra && (path.diffuse<j.max_diffuse || path.glossy<j.max_glossy)) {
            float distance=3.4e38f;
            float2 uv;
            int h=LINK_RAY(x,dir,distance,-64,uv);
            if(h>=0) {
                device const float4 *face=tris+4*h;
                device const float4 *data=tris-6;
                int po=as_type<int>(data[0].w);
                float diffuse=po ? 1.f-max(data[po+h].x,0.f) : 1.f;
                if(as_type<int>(face[3].w)>=0) {
                    int mapping=as_type<int>(face[0].w);
                    float3 base=mapping ? sampleImage(data+as_type<int>(data[4].w),corners+3*(mapping-1),uv) : face[3].xyz;
                    if(int(data[5].z)&1024) {
                        float4 entry=data[po+j.ntri+h];
                        int code=as_type<int>(entry.x);
                        if(code && data[code+3].w==0) {
                            ShaderPath arrival=path;
                            ++arrival.depth;
                            arrival.distance=distance;
                            base=shaderSurface(data+code,data+as_type<int>(data[4].w),corners,
                                as_type<int>(entry.y),uv,x+dir*distance,
                                shaderContext(face,corners,as_type<int>(entry.y),uv,dir,0,arrival),
                                base,data[po+h].x,data[po+h].y,float3(0)).base;
                        }
                    }
                    float3 ng=hitNormal(face,dir);
                    if(dot(ng,dir)>0) ng=-ng;
                    float3 p=x+dir*distance+ng*1e-4f;
                    float3 tr=transmittance(media,inside ? nmAll : nmOut,x,dir,distance,inside,16);
                    if(diffuse>0 && path.diffuse<j.max_diffuse) {
                        float3 reflected=scatterLights(j,tris,lights,
#ifdef BR_BVH
                            nodes,bvhTris,
#endif
                        media,nm,p,ng,current,key,mask,s,bounce,id,uint(order)+0x10000u,path WATER_ARGS,
                        initialWeight*weight*correction*tr*base*diffuse,indirectCap,throughput,h);
                        incoming+=tr*base*reflected*diffuse;
                    }
                    if(diffuse<1 && path.glossy<j.max_glossy && path.depth+2<=j.depth) {
                        float a,beta;
                        strata(key,mask,uint(s),0x71000000u+dim,a,beta);
                        VolumeReflection sample=phaseReflection(data+po-289,base,ng,dir*(-1.f),data[po+h].y,data[po+h].w!=0,a,beta);
                        if(dot(ng,sample.wi)>0) {
                            float3 wi=sample.wi, throughput=tr*sample.weight*(1.f-diffuse);
                            float end=3.4e38f;
                            int target=LINK_RAY(p,wi,end,-4,uv);
                            if(target<0) end=3.4e38f;
                            ShaderPath arrival=path;
                            arrival.depth+=2;
                            ++arrival.glossy;
                            arrival.volume=false;
                            arrival.fromDiffuse=false;
                            arrival.distance=end;
                            float3 le=float3(0);
                            if(target<0) {
                                if(!(int(data[5].z)&64)) le=worldRadiance(data,wi)*skyFactor(data,wi,arrival);
                            } else if(as_type<int>(data[1].w)!=0) le=emittedAt(data,corners,j.ntri,target,uv,p+wi*end,wi,arrival);
                            int count=inside ? nmAll : nmOut;
                            FieldSegment segment=volumeSegment(media,count,offset,p,wi,end,inside,4);
                            float3 light=segment.tr*le;
                            if(offset) light=light+segment.emission;
                            incoming=incoming+throughput*volumeClamp(light,initialWeight*weight*correction*throughput,indirectCap);
                            float dist,pdf2;
                            int pick2=arrival.depth<j.depth ? scatterDistance(media,count,p,wi,end,key,mask,uint(s),0x72000000u+dim,dist,pdf2,inside,4) : -1;
                            if(pick2>=0) {
                                strata(key,mask,uint(s),0x73000000u+dim,a,beta);
                                if(a*float(++next.count)<1) {
                                    next.pick=pick2;
                                    next.x=p+wi*dist;
                                    next.inside=inside;
                                    next.crossings=crossings;
                                    next.weight=exactQuotient(scatteringAt(media+6*pick2,next.x,wi),throughput,transmittance(media,count,p,wi,dist,inside,4),pdf2);
                                    dir=wi;
                                    ++path.depth;
                                    ++path.glossy;
                                    extra=min(extra,order+j.depth-path.depth-1);
                                }
                            }
                        }
                    }
                }
            }
        }
        sum+=weight*correction*incoming;
        if(!next.count) break;
        weight*=correction*next.count*next.weight;
        if(sealed(weight)) break;
        x=next.x;
        axis=dir;
        inside=next.inside;
        crossings=next.crossings;
        current=media+6*next.pick;
    }
    if(all(sum==0)) return centered;
    return centered+exactQuotient(scatteringAt(m,o+d*t,d),sum,transmittance(media,nm,o,d,t,initial,kind),pdf);
}

// Clamp the mean absolute RGB of each throughput-weighted contribution.
// cap <= 0 (unconfigured) returns rgb untouched.
float3 capHit(float3 rgb,float cap) {
    if(!(cap>0)) return rgb;
    // As in CUDA, rescale extreme values before adding. The limit is at most 1e12.
    if(max3(abs(rgb.x),abs(rgb.y),abs(rgb.z))>1e35f) rgb*=0x1p-64f;
    float mean=(abs(rgb.x)+abs(rgb.y)+abs(rgb.z))/3;
    return mean>cap ? (rgb/mean)*cap : rgb;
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
    int stopped=as_type<int>(data[j.camera_offset+4].x);
    if(stopped && data[stopped+id/4][id%4]!=0) { pixels[tid]=float4(0); return; }
    device const float4 *tris=data+6, *lights=tris+4*j.ntri;
#ifdef BR_MEDIA
    device const float4 *media=data+as_type<int>(data[5].x);
#else
    // No media (metal.mm): the medium statements below are left out, so fast math schedules the kernel
    // exactly as before media existed and frames stay byte-identical; a constant nm alone does not.
    device const float4 *media=data;
    const int nm=0;
#endif
    device const float4 *corners=lights+5*j.nlight;
#ifdef BR_WATER
    // Interior media follow the global ones (gpu.rs); the frame before them holds the global count.
    // nm is the count the current path segment sees: nmOut outside every `medium` glass, nmAll inside.
#ifndef BR_MEDIA
    const int nmAll=0, nmOut=0;
#endif
#endif
    // Emissive scenes keep the ray after the last bounce, which can hit an emitter.
    // Image and volume emitters (data[5].z bit 0) also need the final segment.
    int last=j.depth-int(skipBlack && all(data[4].xyz==0) && !as_type<int>(data[1].w) && !(int(data[5].z)&1));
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
    int indices=as_type<int>(data[j.camera_offset+5].w);
    for(int slot=begin;slot<end;slot++) {
        int s=indices ? int(data[indices+slot-j.sample_start].x) : slot;
        float jx,jy;
        bool cyclesBoxMode=j.jitter_offset==-1;
        uint sequence=0;
        // kernel/camera/camera.h camera_sample: a pixel filter table maps each draw to a raster offset.
        int filterAt=as_type<int>(data[j.camera_offset+5].z);
        if(cyclesBoxMode) {
            sequence=cyclesIndex(id%j.width,id/j.width,uint(j.seed),uint(j.sample_total),uint(s));
            float3 jitter=s==0 ? float3(.5f) : cyclesDraw(sequence,0);
            jx=filterAt ? filterLookup(data+filterAt,jitter.x) : cyclesBox(jitter.x);
            jy=filterAt ? filterLookup(data+filterAt,jitter.y) : cyclesBox(jitter.y);
        } else if(j.jitter_offset < -1) {
            unsigned at=tabulatedIndex(id%j.width,id/j.width,j.seed,j.sample_total,s,0);
            float4 pairXY=data[-j.jitter_offset+int(at>>1)];
            float u=s==0 ? .5f : ((at&1u) ? pairXY.z : pairXY.x);
            float v=s==0 ? .5f : ((at&1u) ? pairXY.w : pairXY.y);
            jx=filterAt ? filterLookup(data+filterAt,u) : cyclesBox(u);
            jy=filterAt ? filterLookup(data+filterAt,v) : cyclesBox(v);
        } else if(j.jitter_offset) {
            float2 offset=data[j.jitter_offset+slot-j.sample_start].xy;
            jx=offset.x;
            jy=offset.y;
        } else {
            strata(key,mask,uint(s),0,jx,jy);
            if(filterAt) { jx=filterLookup(data+filterAt,jx); jy=filterLookup(data+filterAt,jy); }
        }
        float x=(id%j.width+jx)*2.f/j.width-1.f;
        float y=(id/j.width+jy)*2.f/j.height-1.f;
        float4 camera=data[j.camera_offset], axis=data[j.camera_offset+2];
        float3 initialSum=sum, guide=0;
        int filmPass=int(data[j.camera_offset+4].z);
        float glassLimit=data[j.camera_offset+4].y;
#ifdef BR_MEDIA
        int nm=as_type<int>(data[5].y);
#ifdef BR_WATER
        int nmAll=nm, nmOut=as_type<int>(media[-1].x);
#endif
#endif
        float survival=1;
        bool catcherHit=false;
        int glassDepth=0;
        float coverage=1, lensU=0, lensV=0;
        if(camera.y>0 && cyclesBoxMode) {
            float3 lens=cyclesDraw(sequence,1);
            lensU=lens.y; lensV=lens.z;
        } else if(camera.y>0) strata(key,mask,uint(s),0x53000000u,lensU,lensV);
        CameraRay primary=primaryRay(data,data+j.camera_offset,x,y,j.width,j.height,lensU,lensV,cyclesBoxMode);
        float3 o=primary.origin,d=primary.direction;
        // Clip Start moves the origin only. Ray length and the footprint still count from the lens.
        float rayDP=primary.dp+primary.clip*primary.dd,rayDD=primary.dd;
        float3 weight=primary.response;
        int worldFlags=int(data[5].z);
        float worldMask=worldVisibility(worldFlags,2);
        float minPdf=3.4e38f;
        float bsdfPdf=0;  // solid-angle pdf of the BSDF sample that produced d (bounce > 0)
        float wavelength=0;
        bool noMis=false;  // no mesh light sample matches this direction
        ShaderPath path={};
        if(primary.dd<0) continue;
        path.window=float2(.5f*(1+x),.5f*(1+y));
        int lastTrial=0;
        // Analytic light hits only: 1 glossy, 2 transmission, 4 diffuse.
        // A positive PDF competes with a filtered glass light sample.
        int sheetHits=0;
        int crossings=0;
        float passedDistance=primary.clip;
        int previousExcluded=0;
        int lightRay=0;
        float lightPdf=0;
        int portals=0;  // translations do not count as scatters
        unsigned inside=j.camera_media;
#if defined(BR_WATER) && defined(BR_MEDIA)
        inside=cameraInteriors(media,nmOut,nmAll,o,inside);
        nm=inside ? nmAll : nmOut;
#endif
        // A segment eligible for analytic hits is traced up to the full depth even where the black skip ends the loop at
        // last: it can reach a light.
        for(int bounce=0;bounce<=last || (lightRay && bounce<=j.depth);bounce++) {
            // The first over-limit ray can still hit lights and escape to the world.
            bool canScatter=bounce<j.depth && scatterAllowed(path,j.max_diffuse,j.max_glossy,j.max_transmission);
            if(!cyclesBoxMode && j.roulette>=0 && path.depth>j.roulette && path.depth>lastTrial) {
                lastTrial=path.depth;
                float u,v,probability=continuation(weight);
                strata(key,mask,uint(s),0x61000000u+uint(path.depth),u,v);
                if(u>=probability) break;
                weight/=probability;
            }
            int lightEvent=lightRay;
            float hitPdf=lightPdf;
            lightPdf=0;
            lightRay=0;
            // Non-portal scatters 0 and 1 clamp as direct, 2 and more as indirect.
            float sampleCap=limits ? (bounce>0 ? data[limits].y : data[limits].x) : 0.f;
            float cap=limits ? (bounce>1 ? data[limits].y : data[limits].x) : 0.f;
            float dist=INFINITY;
            float2 uv;
            // Clip End limits the camera ray through transparent crossings, not past a portal.
            if(bounce==0 && portals==0 && primary.far<3.0e38f) dist=max(primary.far-passedDistance,0.f);
            int i=HIT(o,d,dist,false);
            int rayKind = path.depth==0 ? 1 : (path.fromDiffuse ? 2 : 4)|(path.transmitted ? 8 : 0);
            bool cameraPath=bounce==glassDepth;
            if(!cameraPath && (camera.w==1 || (!catcherHit && (filmPass==FILM_REFERENCE || filmPass==FILM_BACKGROUND)))) break;
            int visibilityKind=rayKind | ((catcherHit && filmPass==FILM_REFERENCE) ? 16 : 0);
            if(rayHidden(data,i,visibilityKind)) {
                dist=bounce==0 && portals==0 && primary.far<3.0e38f ? max(primary.far-passedDistance,0.f) : INFINITY;
                i=LINK_RAY(o,d,dist,-visibilityKind,uv);
            }
#ifdef BR_MEDIA
            for(int k=0;bounce==0 && i>=0 && k<nm && boxExit(media,nm,tris+4*i,o+d*dist,d);++k) {
                float start=dist+1e-5f;
                dist=portals==0 && primary.far<3.0e38f ? max(primary.far-passedDistance-start,0.f) : INFINITY;
                i=LINK_RAY(o+d*start,d,dist,-visibilityKind,uv);
                if(i>=0) dist+=start;
            }
#endif
#if defined(BR_WATER) && defined(BR_MEDIA)
            float sheet=volumeSheet(data,j.ntri,i);
            if(sheet==0) sheetHits=0;
            else if(++sheetHits>j.ntri) break;
            if(sheet>0 && (camera.w==2 || camera.w>=4 || filmPass==FILM_NORMAL)) {
                o+=d*dist+d*1e-6f;
                passedDistance+=dist;
                --bounce;
                continue;
            }
#endif
            int role=filmRole(data,i);
            bool holdout=cameraPath && (role&32);
            if((camera.w==2 || filmPass==FILM_NORMAL) && i>=0) {
                path.distance=passedDistance+dist;
                path.transparent=crossings;
                if(crossings>data[j.camera_offset+5].x) {
                    float trial, unused, survival=continuation(weight);
                    if(cyclesBoxMode) trial=cyclesDraw(sequence,16+16*crossings).x;
                    else strata(key,mask,uint(s),0x61000000u+uint(crossings),trial,unused);
                    if(trial>=survival) break;
                    weight=weight*(1.f/survival);
                }
                float pick, unused;
                if(cyclesBoxMode) pick=cyclesDraw(sequence,19+16*crossings).z;
                else strata(key,mask,uint(s),0x5d000000u+uint(crossings),pick,unused);
                FilmDataHit event=filmDataHit(data,corners,j.ntri,i,uv,o+d*dist,d,rayDP+dist*rayDD,path,
                                       data[j.camera_offset+4].w,crossings,pick);
                if(event.action<0 || (event.action==2 && filmPass==FILM_NORMAL)) break;
                if(event.action==1) {
                    weight=weight*event.weight;
                    o=o+d*(dist+1e-4f);
                    passedDistance=path.distance;
                    ++crossings;
                    --bounce;
                    continue;
                }
                if(holdout) break;
            }
            if(camera.w==2) {
                if(i>=0 && !holdout) {
                    float3 delta=o+d*dist-data[0].xyz;
                    float z=camera.x>=2 ? sqrt(dot(delta,delta)) : dot(delta,axis.xyz);
                    sum=initialSum+float3(1)*z;
                }
                break;
            }
            if(camera.w>=4 && i<0) break;

            float pathDistance=passedDistance+dist;
            passedDistance=0;
            if(bounce==0 && camera.w==0) {
                for(int k=0;k<j.nlight;k++) {
                    device const float4 *lamp=lights+5*k;
                    float t=cameraLampDistance(lamp,o,d);
                    if(!(t>0 && (i<0 || t<dist))) continue;
                    float3 le=cameraLampPower(lamp,t)*lampFactor(data,lamp,k,o,d,t,path);
                    if(lamp[0].w==3) le*=spotAt(lamp,o,-d);
#ifdef BR_MEDIA
                    if(nm) le=attenuate(le,transmittance(media,nm,o,d,t,inside,rayKind));
#endif
                    float area=cameraLampArea(lamp);
                    sum+=capHit(weight*le,cap*area)/area;
                }
            }
            if(lightEvent) {
                // Analytic lights: added where the ray meets them before the closest triangle,
                // attenuated from the origin. They neither block nor end the path. light[3].w: 1 noglossy,
                // 2 notransmission.
                for(int k=0;k<j.nlight;k++) {
                    device const float4 *light=lights+5*k;
                    if(lampFlags(light)&(8388608|previousExcluded|(lightEvent==8 ? 5 : lightEvent))) continue;
                    float stop=i<0 ? INFINITY : dist;
                    if(unblocked(data,i)&shadowGroup(light)) {
                        float2 unused;
                        stop=INFINITY;
                        LINK_RAY(o,d,stop,shadowGroup(light),unused);
                    }
                    if(light[0].w==0 || light[0].w==3) {
                        // Finite point (radius light[1].w, intensity light[1].xyz): a disk at the center facing
                        // the segment origin, radiance intensity/(pi R^2).
                        float radius=diskRadius(light);
                        if(!(radius>0)) continue;
                        if(sphereLight(light)) {
                            SphereHit ball=sphereLightHit(light,o,d);
                            float t=ball.t, solid=ball.solid;
                            if(!(t>0 && t<stop)) continue;
                            float3 le=light[1].xyz*lampFactor(data,light,k,o,d,t,path)/(M_PI_F*radius*radius);
                            if(light[0].w==3) le*=spotAt(light,o,-d);
                            if(hitPdf>0) le*=misPower(hitPdf*solid,1.f);
#ifdef BR_MEDIA
                            if(nm) le=attenuate(le,transmittance(media,nm,o,d,t, inside,rayKind));
#endif
                            sum+=capHit(weight*le,cap);
                            continue;
                        }
                        float3 c=light[0].xyz-o;
                        float r=length(c);
                        if(!(r>0)) continue;
                        float3 nrm=c/r;
                        float facing=dot(d,nrm);
                        if(!(facing>0)) continue;
                        float t=r/facing;
                        if(!(t>0 && t<stop)) continue;
                        float3 off=d*t-c;
                        if(!(dot(off,off)<=radius*radius)) continue;
                        float3 le=light[1].xyz*lampFactor(data,light,k,o,d,t,path)/(M_PI_F*radius*radius);
                        if(light[0].w==3) le*=spotAt(light,o,-d);
                        if(hitPdf>0) le*=misPower(hitPdf*(M_PI_F*radius*radius*facing/(t*t)),1.f);
#ifdef BR_MEDIA
                        if(nm) le=attenuate(le,transmittance(media,nm,o,d,t, inside,rayKind));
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
                    if(!(t>0 && t<stop)) continue;
                    // Full-width axes, possibly skewed: local coordinates from cross products.
                    float3 p=o+t*d-light[0].xyz,ax=light[2].xyz,ay=light[3].xyz,nrm=cross(ax,ay);
                    float nn=dot(nrm,nrm);
                    if(!(nn>0)) continue;
                    float x=dot(cross(p,ay),nrm)/nn,y=dot(cross(ax,p),nrm)/nn;
                    if(ellipse ? x*x+y*y>.25f : (abs(x)>.5f || abs(y)>.5f)) continue;
                    float area=sqrt(nn)*(ellipse ? M_PI_F/4 : 1.f);
                    float3 le=light[1].xyz*lampFactor(data,light,k,o,d,t,path)/area*areaFalloff(light,t*t);
                    if(hitPdf>0) le*=misPower(hitPdf*(lightEvent==8 ? spreadRatio(light,t*dn,area)*area*dn/(t*t) : glassAreaInvPdf(light,o,area,dn,t)),1.f);
#ifdef BR_MEDIA
                    if(nm) le=attenuate(le,transmittance(media,nm,o,d,t, inside,rayKind));
#endif
                    sum+=capHit(weight*le,cap);
                }
                // Finite Sun disks an escaping segment points into: uniform radiance E/(pi sin^2(angle/2)),
                // as Cycles shows them to glossy and transmission rays (never to camera rays).
                for(int k=0,nsun=lightEvent!=8 && j.sun_offset ? int(data[j.sun_offset].x) : 0;k<nsun;k++) {
                    device const float4 *sun=data+j.sun_offset+1+3*k;
                    float ha=.5f*sun[0].w;
                    if((int(sun[1].w)&(lightEvent|previousExcluded)) || !(ha>0) || dot(d,sun[0].xyz)<cos(ha)) continue;
                    if(i>=0) {
                        int group=max(0,int(sun[2].z));
                        float stop=INFINITY;
                        float2 unused;
                        if(!(unblocked(data,i)&group) || LINK_RAY(o,d,stop,group,unused)>=0) continue;
                    }
                    float3 le=sun[1].xyz*sunTint(data+j.sun_offset,k,d)*skyFactor(data,d,path,1+j.nlight+k)/(M_PI_F*sin(ha)*sin(ha));
                    if(hitPdf>0) le*=misPower(hitPdf*(2*M_PI_F*(1-cos(ha))),1.f);
#ifdef BR_MEDIA
                    if(nm) le=attenuate(le,transmittance(media,nm,o,d,3.4e38f, inside,rayKind));
#endif
                    sum+=capHit(weight*le,cap);
                }
            }
#ifdef BR_MEDIA
            if(nm) {
                // The segment to the hit, or past every box on escape: in-scattering while surface NEE
                // would still run, with the throughput before the segment, then its extinction. A segment
                // no box touches (T exactly 1, no in-scattering) leaves sum and weight untouched, so an
                // unreached medium renders the frame of no medium.
                float tend=i<0 ? 3.4e38f : dist;
                if(canScatter && (filmPass!=FILM_REFERENCE || catcherHit)) {
#ifdef BR_BVH
                    float3 scattered=inScatter(j,tris,lights,nodes,bvhTris,media,nm,o,d,tend,key,mask,s,bounce,id,path WATER_ARGS,weight,sampleCap,limits ? data[limits].y : 0.f);
#else
                    float3 scattered=inScatter(j,tris,lights,media,nm,o,d,tend,key,mask,s,bounce,id,path WATER_ARGS,weight,sampleCap,limits ? data[limits].y : 0.f);
#endif
                    if(any(as_type<uint3>(scattered)!=0u)) sum+=weight*scattered;
                }
                int offset=as_type<int>(media[-1].z);
                FieldSegment segment=volumeSegment(media,nm,offset,o,d,tend,inside,rayKind);
                if(offset) sum+=capHit(weight*segment.emission,cap);
                float3 tr=segment.tr;
                if(!untouched(tr)) {
                    weight*=tr;
                    if(!(max3(abs(weight.x),abs(weight.y),abs(weight.z))>0)) break;  // opaque: nothing further can add light
                }
            }
#endif
#if defined(BR_WATER) && defined(BR_MEDIA)
            if(sheet>0) {
                inside=crossBoundary(inside,sheet,dot(d,hitNormal(tris+4*i,d))<0);
                nm=inside ? nmAll : nmOut;
                o+=d*dist+d*1e-6f;
                rayDP+=dist*rayDD;
                lightRay=lightEvent;
                lightPdf=hitPdf;
                passedDistance=pathDistance;
                --bounce;
                continue;
            }
#endif
            // Integrate the last uncompensated transparent roulette trial.
            float matteProbability=1;
            if(filmPass==FILM_MATTE_ALPHA && crossings>data[j.camera_offset+5].x && survival>0) {
                matteProbability=min(1.f,sqrt(max3(abs(weight.x),abs(weight.y),abs(weight.z))/survival));
                survival*=matteProbability;
                if(i>=0 && as_type<int>(data[1].w)) {
                    auto emission=data[as_type<int>(data[1].w)+i];
                    if(emission.x>0 || emission.y>0 || emission.z>0) matteProbability=1;
                }
            }
            if(cameraPath && !catcherHit && role==16) {
                catcherHit=true;
                if(filmPass==FILM_MATTE) break;
                if(filmPass==FILM_MATTE_ALPHA) {coverage-=matteProbability*filmMeanRGB(weight); break;}
                if(filmPass==FILM_BACKGROUND) {sum=initialSum+weight*worldRadiance(data,d)*skyFactor(data,d,path)*worldMask; break;}
                if(filmPass==FILM_REFERENCE) {
                    sum=initialSum;
#ifdef BR_MEDIA
                    nm=0;
#ifdef BR_WATER
                    nmOut=0;
#endif
#endif
                }
            }
            if(i<0) {
                if(cameraPath && filmPass==FILM_BACKGROUND) {
                    catcherHit=true;
                    sum=initialSum+weight*worldRadiance(data,d)*skyFactor(data,d,path)*worldMask;
                    break;
                }
                if(camera.w==1) {
                    if(cameraPath && (axis.w || filmPass==FILM_ALPHA)) coverage-=filmMeanRGB(weight);
                    break;
                }
                if(axis.w && cameraPath) break;
                float3 sky=worldMask*worldRadiance(data,d)*skyFactor(data,d,path);
                // Camera rays see each camera-visible finite Sun disk: radiance E/(pi sin^2(angle/2)).
                for(int k=0,nsun=bounce==0 && j.sun_offset ? int(data[j.sun_offset].x) : 0;k<nsun;k++) {
                    device const float4 *sun=data+j.sun_offset+1+3*k;
                    float ha=.5f*sun[0].w;
                    if(sun[2].y!=0 && ha>0 && dot(d,sun[0].xyz)>=cos(ha)) {
                        float3 disk=sun[1].xyz*sunTint(data+j.sun_offset,k,d)*skyFactor(data,d,path,1+j.nlight+k)/(M_PI_F*sin(ha)*sin(ha));
                        if(cap>0) sum+=capHit(weight*disk,cap);
                        else sky+=disk;
                    }
                }
                sum+=capHit(weight*sky,cap); break;
            }
            path.distance=pathDistance;
            path.transparent=crossings;
            int excluded=excludedLights(data,i);
            ShaderPath shaderPath=path;
            for(int groups=bounce>0 ? unblocked(data,i) : 0; groups;groups&=groups-1) {
                int bit=groups&-groups;
                float t=INFINITY;
                float2 bary;
                int lamp=LINK_RAY(o,d,t,bit,bary);
                if(emitterGroup(data,lamp)!=bit || !as_type<int>(data[1].w)) continue;
                ShaderPath p=path;
                p.distance=pathDistance-dist+t;
                float3 le=emittedAt(data,corners,j.ntri,lamp,bary,o+d*t,d,p,rayDP+t*rayDD);
                if(em && !noMis) {
                    device const float4 *lt=tris+4*lamp;
                    float pdf=emitterPdf(lt[0].xyz,lt[1].xyz,lt[2].xyz,lt[1].w,o-d*(pathDistance-dist),d,p.distance,emitterDensity(em,lamp));
                    le*=misPower(bsdfPdf,pdf);
                }
                sum+=capHit(weight*le,cap);
            }
            // Emission, found by camera and BSDF rays; emitters in the light table are also light-sampled.
            bool hasTint=(worldFlags&1024) && data[as_type<int>(data[0].w)+j.ntri+i].w!=0;
            float3 beforeEmission=sum;
            if(holdout && !hasTint) { coverage-=filmMeanRGB(weight); break; }
            if(!holdout && as_type<int>(data[1].w)) {
                float3 le=emittedAt(data,corners,j.ntri,i,uv,o+d*dist,d,shaderPath,rayDP+dist*rayDD);
                if(bounce>0 && em && !noMis && max3(le.x,le.y,le.z)>0) {
                    // BSDF hit on a light-sampled emitter: weight against its light density in solid angle.
                    // Triangles missing from the table (zero probability) keep full weight.
                    float density=emitterDensity(em,i);
                    if(density>0) {
                        device const float4 *lt=tris+4*i;
                        float pdf=emitterPdf(lt[0].xyz,lt[1].xyz,lt[2].xyz,lt[1].w,o-d*(pathDistance-dist),d,pathDistance,density);
                        le*=misPower(bsdfPdf,pdf);
                    }
                }
                sum+=capHit(weight*le,cap);
            }
            // Specials (scene.rs Special): color.w a negative one-based triplet into corners, {params, kind}.
            int special=as_type<int>(tris[4*i+3].w);
            if(!cyclesBoxMode && j.roulette<0 && path.depth>~j.roulette && path.depth>lastTrial) {
                lastTrial=path.depth;
                float u,v,probability=continuation(weight);
                strata(key,mask,uint(s),0x61000000u+uint(path.depth),u,v);
                if(u>=probability) break;
                weight/=probability;
            }
            if(cyclesBoxMode && path.depth>(j.roulette<0 ? ~j.roulette : j.roulette) && path.depth>lastTrial) {
                lastTrial=path.depth;
                float probability=continuation(weight);
                if(cyclesDraw(sequence,16*(1+bounce+crossings)).x>=probability) break;
                weight/=probability;
            }
            if(filmPass==FILM_DIRECT && bounce>0 && !hasTint) break;
            float baseIor=0;
            ShaderSurface lobe={};
            bool composed=false;
            if(worldFlags&1024) {
                float4 entry=data[as_type<int>(data[0].w)+j.ntri+i];
                int code=as_type<int>(entry.x);
                composed=code && data[code+3].w>0;
                if(composed) {
                    float pick,unused;
                    strata(key,mask,uint(s),0x52000000u+uint(bounce+crossings),pick,unused);
                    lobe=shaderSurface(data+code,data+as_type<int>(data[4].w),corners,as_type<int>(entry.y),
                        uv,o+d*dist,shaderContext(tris+4*i,corners,as_type<int>(entry.y),uv,d,rayDP+dist*rayDD,shaderPath),
                        float3(0),-1,0,float3(0),pick,canScatter,crossings+1<int(abs(entry.w)),
                        !path.fromDiffuse || !(worldFlags&512));
                    if(filmPass==FILM_NORMAL) {
                        guide=dot(lobe.holdout,float3(1))==3 ? float3(0) : lobe.averageNormal;
                        break;
                    }
                    if(holdout) {
                        coverage-=dot(weight,float3(1)-lobe.transparent)/3.f;
                        if(crossings+1>=int(abs(entry.w)) || dot(lobe.transparent,float3(1))<=0) break;
                        lobe.weight=1;
                        lobe.base=lobe.transparent;
                        lobe.attenuation=1;
                        lobe.crossing=true;
                    } else if(cameraPath) {
                        coverage-=dot(weight,lobe.holdout)/3.f;
                        if(dot(lobe.holdout,float3(1))==3) { sum=beforeEmission; break; }
                    }
                    if(lobe.weight==0) break;
                    if(lobe.invAbbe>0 && lobe.ior!=1) {
                        if(lobe.glassFlags&4) baseIor=lobe.ior;
                        if(wavelength==0) {
                            float band,unusedBand;
                            if(cyclesBoxMode) band=cyclesDraw(sequence,28).x; else strata(key,mask,uint(s),0x5a000000u,band,unusedBand);
                            SpectralDraw draw=spectralDraw(data,j.ntri,band,(lobe.glassFlags&4)!=0);
                            wavelength=draw.wave;
                            weight*=draw.rgb;
                        }
                        lobe.ior=dispersedIndex(lobe.ior,lobe.invAbbe,wavelength);
                    }
                    weight*=lobe.weight*lobe.attenuation;
                    if(lobe.portal && !lobe.crossing) {
                        weight*=lobe.base;
                        o=lobe.portalPosition;
                        if(dot(lobe.portalDirection,lobe.portalDirection)>0) d=lobe.portalDirection;
                        rayDP+=dist*rayDD;
                        path.portals=++portals;
                        ++crossings;
                        --bounce;
                        noMis=true;
                        continue;
                    }
                    if(lobe.crossing) {
                        float3 gn=hitNormal(tris+4*i,d);
#if defined(BR_WATER) && defined(BR_MEDIA)
                        inside=crossBoundary(inside, lobe.passBoundary,dot(d,gn)<0);
                        nm=inside ? nmAll : nmOut;
#endif
                        weight*=lobe.base;
                        o=o+d*dist+gn*(dot(gn,d)<0 ? -1e-4f : 1e-4f);
                        lightRay=lightEvent;
                        lightPdf=hitPdf;
                        passedDistance=pathDistance;
                        ++crossings;
                        --bounce;
                        continue;
                    }
                }
            }
            if(filmPass==FILM_DIRECT && bounce>0 && composed) break;
            float alphaFloor=minPdf<j.filter_glossy ? .5f*sqrt(1-minPdf/j.filter_glossy) : 0.f;
            GlassFilter gf={};
            float3 glassNormal=0;
            if(camera.w>=4 && (special<0 || lobe.ior>0) &&
               !(filmPass==FILM_NORMAL && special<0 && corners[3*(-special-1)].w==3)) {
                float3 gn=tris[4*i+1].w>=2.f ? ribbonNormal(curveAxis(tris[4*i+1].xyz-tris[4*i].xyz,tris[4*i+1].w,tris[4*i+2].z,uv.x),d,uv.x,uv.y) : triNormal(tris+4*i);
                guide=camera.w==4 ? (composed ? lobe.base : tris[4*i+3].xyz) :
                    (dot(lobe.normal,lobe.normal)>0 ? lobe.normal : (dot(gn,d)<0 ? gn : -gn));
                break;
            }
            if(special<0 || lobe.ior>0) {
                float4 sp=composed ? float4(lobe.ior,(lobe.glassFlags&4) ? 1.f : -1.f,lobe.boundary,3) : corners[3*(-special-1)];
                if(sp.w==3) {
                    // Glass: sp=(ior, Principled transmission or -1, medium, 3).
                    if((!canScatter && filmPass!=FILM_NORMAL) || (filmPass==FILM_DIRECT && bounce>0)) break;
                    rayDP+=dist*rayDD;
                    device const float4 *tri=tris+4*i;
                    float3 g=hitNormal(tri,d);
                    bool enter=dot(d,g)<0;
                    float3 ng=enter ? g : -g;  // geometric normal on the incident side
                    float ior=sp.x;
                    float3 x=o+dist*d, w=d, tint=composed ? lobe.base : tri[3].xyz;
                    bool mirror=false;
                    // b.w: one-based smooth corner triplet, aligned with the oriented geometric facing.
                    float3 n=ng;
                    if(tri[1].w>=2.f) n=ribbonNormal(curveAxis(tri[1].xyz-tri[0].xyz,tri[1].w,tri[2].z,uv.x),d,uv.x,uv.y);
                    else if(int sm=composed ? special : as_type<int>(tri[1].w)) {
                        device const float4 *sn=corners+3*(sm-1);
                        float3 q=sn[0].xyz*(1-uv.x-uv.y)+sn[1].xyz*uv.x+sn[2].xyz*uv.y;
                        if(dot(q,q)>1e-12f) { q=normalize(q); n=dot(q,ng)<0 ? -q : q; }
                    }
                    if(composed && dot(lobe.normal,lobe.normal)>0) n=lobe.normal;
                    if(!composed) n=glassBumps(corners+3*(-special-1),x,n,ng,rayDP);
                    if(filmPass==FILM_NORMAL) { guide=n; break; }
                    float az,u;
                    strata(key,mask,uint(s),uint(1+bounce),az,u);
                    float3 glassDraw=cyclesBoxMode ? cyclesDraw(sequence,19+16*(bounce+crossings)) : float3(0);
                    if(cyclesBoxMode) az=glassDraw.z;
                    // Only the glass fraction reverses the IOR on exit.
                    bool opaque=sp.y>=0 && sp.y<1 && u>=sp.y;
#if defined(BR_WATER) && defined(BR_MEDIA)
                    if(!opaque && sp.z>0) ior/=exteriorIor(media,nmOut,nmAll,inside,sp.z);
#endif
                    float eta=(enter || opaque) ? 1/ior : ior;
                    float3 film=lobe.film;
                    film.z=1/eta;
                    if(!enter) film.y*=film.z;
                    float alpha=composed ? lobe.roughness*lobe.roughness : corners[3*(-special-1)+2].y;
                    if(alpha*alpha<=2e-10f) alpha=0;
                    bool sheet=(lobe.glassFlags&8)!=0;
                    if(sheet) {
                        if(!(dot(d,n)<0) || dot(d-2*dot(d,n)*n,ng)<=0) n=ng;
                        SheetEvent se=sampleSheet(data+as_type<int>(data[0].w)-289,-dot(d,n),lobe.base,
                                                  lobe.sheetTint,lobe.film,alpha,az,path.depth>0);
                        mirror=se.mirror;
                        w=mirror ? d-2*dot(d,n)*n : d;
                        tint=se.tint;
                        alpha=se.alpha;
                        film=0;
                    } else if(alpha>0) {
                        if(!(dot(d,n)<0)) n=ng;
                    } else if(ior!=1 || film.x>0) {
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
                                fr=dispersiveFresnel(.5f*(rs*rs+rp*rp),eta,baseIor);
                            }
                            if(film.x>0) fr=filmMean(filmFresnel(ci,film));
                            mirror=st2>=1 || az<fr;  // total internal reflection takes no random decision
                            w=normalize(mirror ? d+2*ci*m : eta*d+(eta*ci-ct)*m);
                            ok=mirror ? dot(w,ng)>0 : dot(w,ng)<0;
                            if(ok) n=m;
                        }
                        // Neither normal scatters (only by rounding): continue straight, as the CPU does.
                        if(!ok) { w=d; mirror=false; }
                        // Principled reflects white; Glass BSDF tints reflection by its color too.
                        if(mirror && sp.y>=0) tint=1;
                    }
                    gf={n,-d,composed ? lobe.base : tri[3].xyz,ior==1 ? 0.f : max(alpha,alphaFloor),ior,enter ? ior : 1/ior,
                        sp.y<0 ? 1.f : sp.y,sp.y>=0,
                        !path.fromDiffuse || !(worldFlags&256),!path.fromDiffuse || !(worldFlags&512),
                        lobe.tangent,film,lobe.aspect,lobe.refraction>0, (lobe.glassFlags&16)!=0 || (lobe.refraction>0 && !lobe.ggxRefraction),baseIor,sheet ? (mirror ? 1 : -1) : 0};
                    if(sheet) { gf.tint=tint; gf.alpha=max(alpha,alphaFloor); }
                    if(!composed) gf.tint=glassCompensate(gf,corners+3*(-special-1),enter);
                    if(gf.alpha>0) {
                        int nsun=j.sun_offset ? int(data[j.sun_offset].x) : 0;
                        for(int k=0;k<j.nlight+nsun;k++) {
                            bool sun=k>=j.nlight;
                            int idx=sun ? k-j.nlight : k;
                            device const float4 *lamp=sun ? data+j.sun_offset+1+3*idx : lights+5*k;
                            float a,b;
                            strata(key,mask,uint(s),(sun ? 0x70000000u+(uint(idx)<<16) : 129u+128u*uint(k))+uint(bounce),a,b);
                            int hidden=(sun ? int(lamp[1].w) : lampFlags(lamp));
                            if((hidden&excluded) || (!sun && beyondLightLimit(data,idx,path.depth))) continue;
                            if((hidden&3)==3 && gf.transmission==1) continue;
                            if(cyclesBoxMode && !sun) {
                                float3 lightDraw=cyclesDraw(sequence,17+16*(bounce+crossings));
                                a=lightDraw.x; b=lightDraw.y;
                            }
                            GlassLight src=glassLight(lamp,sun,x,a,b,cyclesBoxMode);
                            if(sun) src.power*=sunTint(data+j.sun_offset,idx,src.l)*skyFactor(data,src.l,path,1+j.nlight+idx);
                            if(!(src.dist>0)) continue;
                            if(!sun) src.power*=lampFactor(data,lamp,k,x,src.l,src.dist,path);
                            float3 origin=x+ng*(dot(ng,src.l)<0 ? -1e-4f : 1e-4f);
                            float limit=src.dist*(1-1e-4f);
                            int group=sun ? int(lamp[2].z) : shadowGroup(lamp);
                            if((!sun && !castsShadow(lamp)) || group || HIT(origin,src.l,limit,true)<0) {
                                Principled e=glassEvalVisible(gf,src.l,hidden);
                                float3 value=weight*src.power*e.f*misPower(1.f,e.pdf*src.invPdf);
#ifdef BR_MEDIA
                                if(nmOut) value*=transmittance(media,nmOut,origin,src.l,src.dist);
#endif
#ifdef BR_WATER
                                unsigned previous=inside;
                                if(dot(ng,src.l)<0) inside=crossBoundary(inside,sp.z,enter);
                                if(sun ? group>=0 : castsShadow(lamp)) { LINK_PASS(value,origin,src.l,src.dist*(1-1e-4f),group); }
                                inside=previous;
#endif
                                sum+=capHit(value,sampleCap);
                            }
                        }
                        float a,b;
                        strata(key,mask,uint(s),0x49000000u+uint(bounce),a,b);
                        if(cyclesBoxMode) { a=glassDraw.x; b=glassDraw.y; }
                        GlassSample gs=glassSample(gf,u,a,b,az,cyclesBoxMode);
                        if(!gs.valid || ((dot(ng,gs.l)>0)!=gs.reflect)) break;
                        if(!gs.diffuse && !(gs.reflect ? gf.allowReflect : gf.allowRefract)) break;
                        Principled e=glassSampleEval(gf,gs);
                        if(!(e.pdf>0)) break;
                        weight*=e.f/e.pdf;
                        if(!(max3(abs(weight.x),abs(weight.y),abs(weight.z))>0)) break;
                        minPdf=min(minPdf,e.pdf);
#ifdef BR_WATER
                        if(sp.z!=0 && !gs.reflect) {
                            inside=crossBoundary(inside,sp.z,enter);
#ifdef BR_MEDIA
                            nm=inside ? nmAll : nmOut;
#endif
                        }
#endif
                        o=x+ng*(gs.reflect ? 1e-4f : -1e-4f);
                        d=gs.l;
                        previousExcluded=excluded;
                        lightRay=gs.diffuse ? 4 : gs.reflect ? 1 : 2;
                        lightPdf=e.pdf;
                        rayDD=max(rayDD,min(1.f,j.filter_glossy)*(gs.diffuse ? 1.f : glassWidth(gf,alpha,alphaFloor)));
                        noMis=true;
                        worldMask=worldVisibility(worldFlags,gs.diffuse ? 32 : gs.reflect ? 64 : 128);
                        if(cameraPath && !gs.diffuse && !gs.reflect && alpha<=glassLimit) ++glassDepth;
                        path=advancePath(path,gs.diffuse,gs.reflect);
                        continue;
                    }
                    if(opaque && (!mirror || !gf.allowReflect)) {
                        glassNormal=n;
                    } else {
                        if(!(mirror ? gf.allowReflect : gf.allowRefract)) break;
#ifdef BR_WATER
                        // Transmission through `medium` glass (sp.z) moves the path in or out of its interior media.
                        if(sp.z!=0 && !mirror) {
                            inside=crossBoundary(inside,sp.z,enter);
#ifdef BR_MEDIA
                            nm=inside ? nmAll : nmOut;
#endif
                        }
#endif
                        // Leave from the side the ray continues on, so the next ray does not rehit this triangle.
                        o=x+(dot(w,g)>0 ? g : -g)*1e-4f;
                        if(film.x>0) weight*=filmWeight(-dot(n,d),film,mirror);
                        d=w;
                        weight*=gf.principled ? tint : gf.tint;
                        if(!(max3(abs(weight.x),abs(weight.y),abs(weight.z))>0)) break;
                        noMis=true;
                        worldMask=worldVisibility(worldFlags,mirror ? 64 : 128);
                        if(cameraPath && !mirror && alpha<=glassLimit) ++glassDepth;
                        path=advancePath(path,false,mirror);
                        path.singular=true;
                        previousExcluded=excluded;
                        lightRay=mirror ? 1 : 2;
                        continue;
                    }
                } else if(sp.w==2) {
                    // Image emission, hit only: squared filtered linear texel times the diffuse-depth strength.
                    float3 c=sampleImage(data+as_type<int>(data[4].w),corners+3*(as_type<int>(tris[4*i].w)-1),uv);
                    float strength=max(sp.z,sp.y+sp.x*float(path.diffuse));
                    for(int k=1;k<=2;k++) {
                        float4 gain=corners[3*(-special-1)+k];
                        strength*=float(portals)>gain.x ? gain.z : gain.y;
                    }
                    sum+=capHit(weight*(c*c)*strength,cap);
                    break;
                } else {
                    // Portal: the hit point times the mirror signs plus sp.xyz, the direction times the signs,
                    // throughput times the tint. As in Cycles it counts as a transparent bounce, not a depth
                    // step: no diffuse depth, no light sample and no scattering. gate[1].w is the crossing
                    // budget + 1, negative with a radial mix.
                    device const float4 *gate=corners+3*(-special-1);
                    if(crossings+1>=int(abs(gate[1].w))) break;
                    rayDP+=dist*rayDD;
                    float3 x=o+dist*d, mirror=gate[1].xyz, offset=sp.xyz, tint=tris[4*i+3].xyz;
                    if(gate[1].w<0) {
                        // Portal Depth counts prior crossings. Only odd sectors beyond the scaled radius switch.
                        if(portals>0) tint=gate[2].xyz;
                        float3 p=x-gate[3].xyz;
                        if(float(portals)<gate[2].w && length(p*gate[4].xyz)>gate[3].w) {
                            float y=p.y*gate[6].w-p.z*gate[5].w;
                            float turn=atan2(y,p.x)/(2*M_PI_F)+(y<0 ? 1.f : 0.f);
                            if(int(floor(gate[4].w*turn))&1) {
                                tint=gate[5].xyz;
                                offset=gate[6].xyz;
                                mirror=gate[7].xyz;
                            }
                        }
                    }
                    o=x*mirror+offset;
                    d*=mirror;
                    weight*=tint;
                    if(!(max3(abs(weight.x),abs(weight.y),abs(weight.z))>0)) break;
                    noMis=true;
                    path.portals=++portals;
                    ++crossings;
                    --bounce;
                    continue;
                }
            }
            if(camera.w<4 && !canScatter && !(worldFlags&1024)) break;
            if(special>=0) rayDP+=dist*rayDD;
            device const float4 *tri=tris+4*i;
            float3 n=hitNormal(tri,d);
            if(dot(d,n)>0) n=-n;
            float3 surfacePosition=o+dist*d;
            o+=dist*d+n*1e-4f;
            float3 ng=n;
            // Only diffuse glass falls through with a negative index. Its packed color
            // is sqrt(base), and the normal has already been interpolated and bumped.
            int index=special;
            if(index<0) n=glassNormal;
            else if(index) {
                device const float4 *ns=corners+3*(index-1);
                float3 q=ns[0].xyz*(1-uv.x-uv.y)+ns[1].xyz*uv.x+ns[2].xyz*uv.y;
                if(dot(q,q)>1e-12f) n=normalize(dot(q,ng)<0 ? -q : q);
            }
            bool strand=tri[1].w>=2.f;
            if(strand && index>=0) n=ribbonNormal(curveAxis(tri[1].xyz-tri[0].xyz,tri[1].w,tri[2].z,uv.x),d,uv.x,uv.y);
            int normalMap=special<0 || strand ? 0 : as_type<int>(tri[1].w);
            float3 ns=n;
            if(normalMap) {
                device const float4 *m=corners+3*(abs(normalMap)-1);
                float3 rgb=sampleImage(data+as_type<int>(data[4].w),m,uv);
                n=normalMap>0 ? tangentNormal(m+3,rgb,uv.x,uv.y,n,ng) : objectNormal(m+3,rgb,uv.x,uv.y,n,ng);
            }
            // c.w (gpu.rs): bump >= 0, or noshadow -1 / -(bump+2) on ordinary triangles.
            int bump=as_type<int>(tri[2].w);
            bump=bump>=0 ? bump : (bump<=-3 ? -bump-2 : 0);
            if(bump) n=bumpNormal(corners+3*(bump-1),uv.x,uv.y,n,ng,rayDP);
            bool mapped=normalMap || bump;
            if(composed && dot(lobe.normal,lobe.normal)>0) { n=lobe.normal; mapped=true; }
            int mapping=as_type<int>(tri[0].w);
            device const float4 *mp=mapping ? corners+3*(mapping-1) : corners;
            float3 albedo=mapping ? sampleImage(data+as_type<int>(data[4].w),mp,uv) : tri[3].xyz;
            if(special<0) albedo*=albedo;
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
                    float3 hn=ht[1].w>=2.f ? ribbonNormal(curveAxis(ht[1].xyz-ht[0].xyz,ht[1].w,ht[2].z,huv.x),ng*c[0].z,huv.x,huv.y) : triNormal(ht);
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
            bool mirror=false;  // Cycles-singular roughness: Suns see a perfect mirror (principledSingular)
            PrincipledMs ms={};
            bool glossyOnly=false;  // every lobe glossy: bump shadowing keeps only its side test (B18)
#define BR_SURFACE_EVAL(dir) principledEval(albedo,metallic,a2,n,wo,dir,ms)
            if(int po=as_type<int>(data[0].w)) {
                float4 pr=data[po+i];
                if(composed) {
                    albedo=lobe.base;
                    pr=float4(lobe.metallic,lobe.roughness,0,lobe.multi);
                } else if(worldFlags&1024) {
                    float4 entry=data[po+j.ntri+i];
                    int code=as_type<int>(entry.x);
                    if(code) {
                        ShaderSurface surface=shaderSurface(data+code,data+as_type<int>(data[4].w),corners,
                            as_type<int>(entry.y),uv,surfacePosition,
                            shaderContext(tri,corners,as_type<int>(entry.y),uv,d,rayDP,shaderPath),
                            albedo,pr.x,pr.y,float3(0));
                        if(dot(surface.normal,surface.normal)>0) { n=surface.normal; mapped=true; }
                        albedo=surface.base;
                        float3 tint=surface.transparent;
                        if(filmPass==FILM_NORMAL) { guide=n; break; }
                        if(holdout) {
                        coverage-=dot(weight,float3(1)-tint)/3.f;
                        if(crossings+1>=int(abs(entry.w)) || dot(tint,float3(1))<=0) break;
                    }
                    float passWeight=max3(tint.x,tint.y,tint.z);
                        if(passWeight>0 && crossings+1<int(abs(entry.w))) {
                            float reflectWeight=canScatter && !holdout ? max(0.f,max3(albedo.x,albedo.y,albedo.z)) : 0.f;
                            float chance=passWeight/(passWeight+reflectWeight);
                            float pick,unused;
                            strata(key,mask,uint(s),0x52000000u+uint(bounce+crossings),pick,unused);
                            if(reflectWeight==0 || pick<chance) {
                                weight*=tint/chance;
                                o=surfacePosition-ng*1e-4f;
                                lightRay=lightEvent;
                                lightPdf=hitPdf;
                                passedDistance=pathDistance;
                                ++crossings;
                                --bounce;
                                continue;
                            }
                            weight*=(passWeight+reflectWeight)/reflectWeight;
                        }
                        pr.x=surface.metallic;
                        pr.y=surface.roughness;
                    }
                }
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
                    mirror=principledSingular(rough);
                    float alpha=rough*rough;
                    int ci=as_type<int>(pr.w);
                    device const float4 *coat=ci<0 ? corners+3*(-ci-1) : nullptr;
                    bool multi=coat ? coat[1].w!=0 : pr.w!=0;
                    ms=principledEnergy(data+po-289,albedo,rough,dot(n,-d),multi,lobe.glossy,lobe.edgeLoss);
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
                            float3 axis=tube>0 ? decodeAxis(int(tube)-1) : curveAxis(tri[1].xyz-tri[0].xyz,tri[1].w,tri[2].z,uv.x);
                            float across=tube>0 ? dot(n,normalize(cross(d,axis))) : uv.y;
                            float radius=tri[2].x*(1-uv.x)+tri[2].y*uv.x;
                            float coverage=strand && path.depth==0 && radius>0 ? .5f*rayDP/radius : 1.f;
                            ms.hair=surfaceHair(lobe,albedo,n,ng,-d,axis,tri[2].xyz-tri[0].xyz,
                                                strand || tube>0,across,alphaFloor,coverage);
                            if(!ms.hair.kind) break;
                            // Lights hidden from one ray type treat hair as glossy.
                            ms.graphIor=1;
                        }
                    }
                    // Reflective Caustics off after a diffuse scatter (kernel/svm/closure.h): drop the metallic lobe,
                    // which still attenuates the layers below, and the specular lobe, which then does not.
                    if(path.fromDiffuse && (worldFlags&256) && !(ms.graphIor>0) && !(ms.sheen>0) && !ms.hair.kind) {
                        ms.conductor=float3(0);
                        ms.dielectric=0;
                        ms.diffuse=1;
                        ms.film.x=0;
                    }
                    if(coat) {
                        device const float4 *pixels=data+as_type<int>(data[4].w);
                        device const float4 *table=corners+3*(as_type<int>(coat[2].z)-1);
                        float wc=coat[2].x, rc=coat[2].y;
                        float w=wc!=0 ? coatChannel(sampleImage(pixels,coat+3,uv),wc) : coat[0].x;
                        float r=rc!=0 ? coatChannel(sampleImage(pixels,coat+(wc!=0 ? 6 : 3),uv),rc) : coat[0].y;
                        ms=principledCoat(ms,coat,table,dot(n,-d),w,r);
                    }
                    if(alphaFloor*alphaFloor>2e-10f) {
                        mirror=false;
                        alpha=max(alpha,alphaFloor);
                        ms.coatA2=max(ms.coatA2,alphaFloor*alphaFloor);
                    }
                    a2=mirror && (composed || ms.film.x>0 || ms.graphIor>0 || ms.coatScale>0 || (j.sun_offset && data[j.sun_offset].y!=0)) ? 0.f : alpha*alpha;
                    // A fully metallic lobe is all glossy: raise a shading normal that reflects below the surface.
                    if(metallic>=1 && !ms.hair.kind && !(ms.sheen>0)) {
                        float3 up=dot(ng,d)>0 ? -ng : ng;
                        if(distance_squared(n,up)>1e-12f) n=validSpecularNormal(up,-d,n);
                    }
                    glossyOnly=!ms.hair.kind && !(ms.sheen>0) && (metallic>=1 || ms.graphIor>0);
                }
            }
            if(camera.w>=4) { guide=camera.w==4 ? albedo : n; break; }
            if(!canScatter || (filmPass==FILM_DIRECT && bounce>0)) break;
            if(lobe.translucent) {
                ng=ng*(-1.f); n=n*(-1.f); ns=ns*(-1.f);
                o=o+ng*2e-4f;
            }
            if(lobe.refraction>0) {
                float u,v;
                strata(key,mask,uint(s),1u+uint(bounce),u,v);
                float eta=dot(hitNormal(tri,d),d)<0 ? 1/lobe.refraction : lobe.refraction;
                float alpha=lobe.roughness*lobe.roughness;
                float z=1/sqrt(1-alpha*alpha*log(higher(1-u,1e-12f)));
                float3 micro=directionAbout(n,z,v);
                float ci=-dot(d,micro), k=1-eta*eta*(1-ci*ci);
                if(k<0 || ci<=0) break;
                float3 outDir=d*eta+micro*(eta*ci-sqrt(k));
                if(dot(outDir,ng)>=0 || dot(outDir,n)>=0) break;
                float nv=higher(-dot(d,n),1e-8f);
                weight=weight*albedo*(ci*beckmannMask(nv,alpha)*beckmannMask(-dot(outDir,n),alpha)/(nv*z));
                d=outDir;
                o=o-ng*2e-4f;
                noMis=true;
                worldMask=worldVisibility(worldFlags,128);
                path=advancePath(path,false,false);
                path.singular=alpha==0;
                previousExcluded=excluded;
                lightRay=2;
                continue;
            }
            int exitIndex=i;
            if(composed && lobe.walk && dot(lobe.radius,lobe.radius)>0) {
                device const int *objects=(device const int *)(data+as_type<int>(data[3].w));
                int object=objects[i];
                uint flightDim=0x58000000u+uint(bounce+crossings)*1024u;
                float u,v;
                strata(key,mask,uint(s),++flightDim,u,v);
                Walk walk=walkStart(ng,albedo,lobe.radius,lobe.walkG,u,v,lobe.walkMode);
                bool escaped=walk.radius==0;
                if(!escaped && lobe.walkIor>0) {
                    walk.dir=walkEntry(lobe,n,d,u,v);
                    if(dot(walk.dir,ng)>=0) break;
                }
                float3 pos=surfacePosition;
                for(int step=0;step<256 && !escaped;step++) {
                    strata(key,mask,uint(s),++flightDim,u,v);
                    float distance=walkDistance(walk,lobe.radius,u);
                    float2 bary;
                    int k=LOCAL(pos,walk.dir,distance,false,(step==0 ? -3-i : -2),bary);
                    if(walk.balance) walk.weight=walkBalance(walk.weight,lobe.radius,distance,k>=0);
                    pos+=walk.dir*distance;
                    if(k>=0) {
                        exitIndex=k;
                        ng=hitNormal(tris+4*k,walk.dir);
                        if(dot(ng,walk.dir)<0) ng=-ng;
                        n=ng;
                        index=as_type<int>(tris[4*k+3].w);
                        if(index>0) {
                            device const float4 *normals=corners+3*(index-1);
                            float3 q=normals[0].xyz*(1-bary.x-bary.y)+normals[1].xyz*bary.x+normals[2].xyz*bary.y;
                            if(dot(q,q)>1e-12f) n=normalize(dot(ng,q)<0 ? -q : q);
                        }
                        ns=n;
                        mapped=false;
                        o=pos+ng*1e-4f;
                        escaped=true;
                        break;
                    }
                    walk.weight*=walk.alpha;
                    if(step>=3) {
                        float survive=min(.99f,max3(walk.weight.x,walk.weight.y,walk.weight.z));
                        if(v>=survive) break;
                        walk.weight/=survive;
                    }
                    strata(key,mask,uint(s),++flightDim,u,v);
                    walk.dir=directionAbout(walk.dir,walkCosine(lobe.walkG,u),v);
                }
                if(!escaped) break;
                albedo=walk.weight;
            } else if(composed && dot(lobe.radius,lobe.radius)>0) {
                float u,v;
                strata(key,mask,uint(s),0x57000000u+uint(bounce+crossings),u,v);
                int ch=min(int(3*u),2);
                float r=-lobe.radius[ch]*log(max(1-v,1e-7f));
                float reach=r+1e-3f, limit=2*reach;
                float3 start=surfacePosition+ng*reach+directionAbout(ng,0.f,fract(3*u))*r;
                float2 uv;
                int k=HIT(start,-ng,limit,false);
                auto dir=data+as_type<int>(data[0].w)+j.ntri;
                if(k>=0 && as_type<int>(dir[k].x)==as_type<int>(dir[i].x)) o=start-ng*(limit-1e-4f);
                weight*=diffusionWeight(lobe.radius,r,lobe.radius[ch]);
            }
            bool principled=metallic>=0;
            float3 wo=-d;
            if(!principled) weight*=albedo;
            uint dim=129u+uint(bounce);
#if defined(BR_GROUPED)
            bool sphereMis=false;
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
                    bool spot=light[0].w==3, area=light[0].w && !spot;
                    float u=0,v=0;
                    if(finiteLight(light)) {
                        strata(key,mask,uint(s),dim,u,v);
                        dim+=128u;
                    }
                    LampTarget target=lampTarget(light,o,u,v,false);
                    float3 l=target.w;
                    float r=length(l);
                    if(r<=1e-5f) continue;
                    l/=r;
                    float cosine=(ms.hair.kind ? 1.f : dot(n,l))*target.projection;
                    if(area) cosine*=max(0.f,dot(light[4].xyz,l));
                    if(area) cosine*=areaFalloff(light,r*r);
                    if(spot && cosine>0) cosine*=spotAt(light,o,-l);
                    if((lampFlags(light)&excluded) || beyondLightLimit(data,k,path.depth)) continue;
                    if(cosine>0) cosine*=toonWeight(lobe,n,wo,l)*lampVisibility(lampFlags(light),principled,albedo,metallic,a2,n,wo,l,ms);
                    if(cosine>0 && principled && (worldFlags&2048))
                        cosine*=localLightWeight(light,target.projection,l,r,BR_SURFACE_EVAL(l).pdf);
                    if(mapped && cosine>0) cosine*=glossyOnly ? bumpHemisphere(ns,n,l) : bumpShadowing(ns,n,l);
                    if(!(cosine>0 && (!(index || mapped) || dot(ng,l)>0))) continue;
                    // f=a*power*geo, the same products as the exhaustive loop.
                    float3 a=principled ? weight*BR_SURFACE_EVAL(l).f : weight;
                    float geo=principled ? cosine/(r*r) : cosine/(M_PI_F*r*r);
                    // Lambert terms carry the Oren-Nayar weight with the power (closure 17).
                    float3 lampPower=light[1].xyz*lampFactor(data,light,k,o,l,r,path)*(principled ? float3(1) : orenWeight(lobe,n,wo,l));
                    float3 f=a*lampPower*geo;
                    gf[m]=f; gl[m]=l; gr[m]=r;
                    // Fast math may fold any finiteness test of f, so decide from its finite factors.
                    if(hugeFactors(a,lampPower,geo)) {
                        // No finite pdf represents an inf or NaN term: shadow-test it on its own and keep it
                        // out of the pick. Its contribution is the exact product of its factors (and T with
                        // media), finite whenever the light it adds is, and a sealed light adds nothing.
                        float3 tr=1;
                        if(nmOut) tr=transmittance(media,nmOut,o,l,r);
                        float limit=r;
                        if(!sealed(tr) && HIT(o,l,limit,true)<0) {
                            WATER_PASS(tr,o,l,r);
                            sum+=exactProduct(a,lampPower,geo,tr);
                        }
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
                WATER_PASS(fk,o,lk,rk);
#ifdef BR_MEDIA
                // The pick used unattenuated terms; only the traced light is attenuated.
                float3 tk=transmittance(media,nmOut,o,lk,rk);
                if(!untouched(tk)) fk=attenuate(fk,tk);
#endif
                sum+=fk*(tot/qk);
            }
#else
            bool sphereMis=cyclesBoxMode && (worldFlags&2048) && j.nlight==1 && sphereLight(lights);
            // Opt-in point light clamp (scene.rs PointClamp, render.rs): data[limits].z holds the mode as a
            // number, 0 none, 1 uniform, 2 tree. Each light's weighted contribution is capped at p*cap, p its
            // probability of being the one light Cycles would select: 1/N, or with the tree (at most two point
            // lights) mean RGB power * max(0, cos) / d^2 normalized, before shadows. The first non-portal
            // scatter takes the direct cap, later ones the indirect cap. Mode 0 leaves sum's arithmetic as is.
            float pointCap=0, pointP[2]={0,0};
            int pointMode=limits ? int(data[limits].z) : 0;
            if(pointMode==1 || pointMode==2) pointCap=bounce>0 ? data[limits].y : data[limits].x;
            bool pair=cyclesBoxMode && pointCap==0 && j.nlight==2 && lights[0].w==0 && lights[5].w==0
                      && !finiteLight(lights) && !finiteLight(lights+5);
            float3 lightDraw=cyclesBoxMode ? cyclesDraw(sequence,17+16*(bounce+crossings)) : float3(0);
            if(pair || (pointCap>0 && pointMode==2)) {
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
                if(pair && (k!=int(fract(2*lightDraw.z)<pointP[1]) || pointP[k]<=0)) continue;
                // Light k's selection probability, read only with pointCap > 0. A light with p 0 still draws its
                // Sobol dimensions below and adds nothing.
                float pointK=pointCap>0 ? (pointMode==1 ? 1.f/float(j.nlight) : (k<2 ? pointP[k] : 0.f)) : 0.f;
                bool spot=light[0].w==3, area=light[0].w && !spot;
                float u=0,v=0;
                if(cyclesBoxMode) { u=lightDraw.x; v=lightDraw.y; }
                else if(finiteLight(light)) {
                    if(j.jitter_offset < -1 && j.nlight==1 && area) {
                        unsigned at=tabulatedIndex(id%j.width,id/j.width,j.seed,j.sample_total,s,17+16*(bounce+crossings));
                        float4 xy=data[-j.jitter_offset+int(at>>1)];
                        u=(at&1u) ? xy.z : xy.x;
                        v=(at&1u) ? xy.w : xy.y;
                    } else strata(key,mask,uint(s),dim,u,v);
                    dim+=128u;
                }
                LampTarget target=lampTarget(light,o,u,v,!principled,cyclesBoxMode);
                float3 l=target.w;
                float ratio=target.ratio;
                float r=length(l);
                if(r<=1e-5f) continue;
                l/=r;
                float cosine=(ms.hair.kind ? 1.f : dot(n,l))*target.projection;
                if(pair) cosine/=pointP[k];
                if(ratio>0) {
                    // The estimate is f L cos_n omega: only the emitter's facing test, no 1/r^2 or emitter cosine.
                    if(!(dot(light[4].xyz,l)>0)) continue;
                } else if(area) cosine*=max(0.f,dot(light[4].xyz,l));
                if(area) cosine*=areaFalloff(light,r*r);
                if(spot && cosine>0) cosine*=spotAt(light,o,-l);
                if((lampFlags(light)&excluded) || beyondLightLimit(data,k,path.depth)) continue;
                if(cosine>0) cosine*=toonWeight(lobe,n,wo,l)*lampVisibility(lampFlags(light),principled,albedo,metallic,a2,n,wo,l,ms);
                if(cosine>0 && principled && (worldFlags&2048))
                    cosine*=localLightWeight(light,target.projection,l,r,BR_SURFACE_EVAL(l).pdf);
                if(mapped && cosine>0) cosine*=glossyOnly ? bumpHemisphere(ns,n,l) : bumpShadowing(ns,n,l);
                if(cosine>0 && !principled && sphereMis)
                    cosine*=localLightWeight(light,target.projection,l,r,dot(n,l)*M_1_PI_F);
                // cosine holds every geometric factor (n.l, emitter facing, spot cone, bump shadowing);
                // the surface supplies f(wo,l) without the cosine.
                float3 lampPower=light[1].xyz*lampFactor(data,light,k,o,l,r,path)*(principled ? float3(1) : orenWeight(lobe,n,wo,l));
                if(pointCap>0) {
                    if(!(cosine>0 && (!(index || mapped) || dot(ng,l)>0) && (!castsShadow(light) || shadowGroup(light) || HIT(o,l,r,true)<0))) continue;
                    // Point clamp: the Lambert contribution, capped at p*cap after the weight. The parser admits
                    // it only for diffuse, media-free scenes. A p*cap that underflows binds to zero rather than
                    // leaving the term unclamped.
                    float3 c=weight*lampPower*(cosine/(M_PI_F*r*r));
                    if(castsShadow(light)) { LINK_PASS(c,o,l,r,shadowGroup(light)); }
                    float pc=pointK*pointCap;
                    if(pc>0) sum+=capHit(c,pc);  // p 0, or p*cap underflowed: nothing
                } else if(cosine>0 && (!(index || mapped) || dot(ng,l)>0) && (!castsShadow(light) || shadowGroup(light) || HIT(o,l,r,true)<0)) {
#ifdef BR_WATER
                    // Shadow glass tint and interior media scale this light's term through the weight.
                    float3 unpassed=weight;
                    if(castsShadow(light)) weight*=lightPass(j,tris,
#ifdef BR_BVH
                                      nodes,bvhTris,
#endif
                                      corners,media,nmAll,nmOut,crossings,o,l,r,inside,0,nullptr,-1,false,path,shadowGroup(light));
#endif
#ifdef BR_MEDIA
                    // Media attenuate the light over its full distance. With T exactly 1 the expressions are
                    // those without media; otherwise T scales the factors exactly (no inf*0, no overflow
                    // of a term only before attenuation).
                    float3 tr=transmittance(media,nmOut,o,l,r);
                    if(untouched(tr)) {
                        if(principled) sum+=capHit(weight*BR_SURFACE_EVAL(l).f*lampPower*(cosine/(r*r)),sampleCap);
                        else if(ratio>0) sum+=capHit(weight*lampPower*(cosine*ratio/M_PI_F),sampleCap);
                        else sum+=capHit(weight*lampPower*(cosine/(M_PI_F*r*r)),sampleCap);
                    } else if(!sealed(tr)) {
                        float3 a=principled ? weight*BR_SURFACE_EVAL(l).f : weight;
                        sum+=capHit(exactProduct(a,lampPower,principled ? cosine/(r*r) : ratio>0 ? cosine*ratio/M_PI_F :
                                          cosine/(M_PI_F*r*r),tr),sampleCap);
                    }
#else
                    if(principled) sum+=capHit(weight*BR_SURFACE_EVAL(l).f*lampPower*(cosine/(r*r)),sampleCap);
                    else if(ratio>0) sum+=capHit(weight*lampPower*(cosine*ratio/M_PI_F),sampleCap);
                    else sum+=capHit(weight*lampPower*(cosine/(M_PI_F*r*r)),sampleCap);
#endif
#ifdef BR_WATER
                    weight=unpassed;
#endif
                }
            }
#endif
            // Blender Suns: one uniform solid-angle sample each, infinitely distant shadow ray.
            for(int k=0,nsun=j.sun_offset ? int(data[j.sun_offset].x) : 0;k<nsun;k++) {
                device const float4 *sun=data+j.sun_offset+1+3*k;
                float su,sv;
                strata(key,mask,uint(s),0x70000000u+(uint(k)<<16)+uint(bounce),su,sv);
                float3 l=sunDirection(sun[0].xyz,sun[0].w,su,sv);
                if(int(sun[1].w)&excluded) continue;
                float cosine=(ms.hair.kind ? 1.f : max(0.f,dot(n,l)))*toonWeight(lobe,n,wo,l)*lampVisibility(int(sun[1].w),principled,albedo,metallic,a2,n,wo,l,ms);
                if(cosine>0 && (!(index || mapped) || dot(ng,l)>0)) {
                    float limit=3.4e38f;
                    if(sun[2].z || HIT(o,l,limit,true)<0) {
                        float c=cos(.5f*sun[0].w);
                        float3 f=!principled ? orenWeight(lobe,n,wo,l)/M_PI_F : mirror && ms.coatScale==0 ? albedo*((1-metallic)*ms.diffuse/M_PI_F)
                            : BR_SURFACE_EVAL(l).f;
                        float3 direct=weight*f*sun[1].xyz*sunTint(data+j.sun_offset,k,l)*skyFactor(data,l,path,1+j.nlight+k)*(2.f/(1.f+c)*cosine);
                        if(mapped) direct*=glossyOnly ? bumpHemisphere(ns,n,l) : bumpShadowing(ns,n,l);
#ifdef BR_MEDIA
                        if(nmOut) direct*=transmittance(media,nmOut,o,l,3.4e38f);
#endif
                        if(sun[2].z>=0) { LINK_PASS(direct,o,l,3.4e38f,int(sun[2].z)); }
                        sum+=capHit(direct,sampleCap);
                    }
                }
            }
            if(em) {
                // One emitter sample: pick a triangle by power with u (remapped), a uniform point with (u, v).
                float u,v;
                strata(key,mask,uint(s),0x20000000u+uint(bounce),u,v);
                float2 lb;
                float density;
                int li=sampleEmitter(em,u,v,lb,density);
                // A Map Range emitter is evaluated where it is sampled; a dark point needs no shadow ray.
                device const float4 *lt=tris+4*li;
                EmitterPoint ep=emitterPoint(lt[0].xyz,lt[1].xyz,lt[2].xyz,lt[1].w,o,lb.x,lb.y,density);
                lb=float2(ep.u,ep.v);
                float3 l=ep.offset;
                float r2=dot(l,l),r=sqrt(r2);
                if(r>0) l/=r;
                float3 e=ep.pdf>0 && li!=exitIndex ? emittedAt(data,corners,j.ntri,li,lb,o+ep.offset,l,lightPath(path,path.transparent,r,false)) : float3(0);
                if(max3(e.x,e.y,e.z)>0) {
                    float cosine=ms.hair.kind ? 1.f : dot(n,l);
                    float shadow=mapped && cosine>0 ? (glossyOnly ? bumpHemisphere(ns,n,l) : bumpShadowing(ns,n,l)) : 1.f;
                    // Visible when the closest hit up to just past the sample is the sampled triangle itself,
                    // or lies at or beyond the sample (the sample missed by rounding at an edge). A blocker any
                    // distance in front of the emitter is the closest hit, so it shadows without a margin.
                    // HIT writes uv: this one shadows the hit's, which is no longer read.
                    float limit=r*1.001f;
                    float2 uv;
                    int k=-1;
                    if(r2>0 && cosine>0 && shadow>0 && (!(index || mapped) || dot(ng,l)>0) &&
                       (emitterGroup(data,li) || (k=LIGHT_HIT(o,l,limit))<0 || k==li || limit>=r)) {
                        float lp=ep.pdf;
                        float3 f;
                        float bp;
                        if(principled) {
                            Principled pe=BR_SURFACE_EVAL(l);
                            f=pe.f;
                            bp=pe.pdf;
                        } else {
                            f=M_1_PI_F*toonWeight(lobe,n,wo,l)*orenWeight(lobe,n,wo,l);
                            bp=cosine*M_1_PI_F;
                        }
#ifdef BR_MEDIA
                        float3 tr=transmittance(media,nmOut,o,l,r);
                        if(!untouched(tr)) e=attenuate(e,tr);
#endif
#ifdef BR_WATER
                        e*=lightPass(j,tris,
#ifdef BR_BVH
                                     nodes,bvhTris,
#endif
                                     corners,media,nmAll,nmOut,crossings,o,l,r*(1-1e-4f),inside,0,nullptr,li,false,path,emitterGroup(data,li));
#endif
                        int hidden=(rayHidden(data,li,2) ? 4 : 0) | (rayHidden(data,li,4) ? 1 : 0);
                        f*=lampVisibility(hidden,principled,albedo,metallic,a2,n,wo,l,ms);
                        sum+=capHit(meshContribution(weight,f,e,cosine,shadow,lp,bp),sampleCap);
                    }
                }
            }
            float3 tangent=normalize(cross(n,abs(n.x)>.8f?float3(0,1,0):float3(1,0,0)));
            float az,u;
            strata(key,mask,uint(s),(special<0 ? 0x48000000u : 1u)+uint(bounce),az,u);
            PrincipledPick pick=principledPick(metallic,a2,ms,az);
            bool diffuseLobe=!principled || pick.diffuse;
            bool hairReflect=true;
            if(ms.hair.kind) {
                // Hair draws its lobe from a third number and may leave through the strand.
                float third,unusedHair;
                strata(key,mask,uint(s),0x5b000000u+uint(bounce+crossings),third,unusedHair);
                HairSample hs=hairSample(ms.hair,wo,az,u,third);
                if(!(hs.pdf>0)) break;
                d=hs.wo;
                weight*=hs.weight;
                if(!(max3(abs(weight.x),abs(weight.y),abs(weight.z))>0)) break;
                if(dot(ng,d)<0) o=o-ng*2e-4f;
                hairReflect=hs.reflected;
                diffuseLobe=false;
                worldMask=worldVisibility(worldFlags,hairReflect ? 64 : 128);
                bsdfPdf=hs.pdf;
            } else
            // Continue the exact reflection to the next surface or escaping disk.
            if(!diffuseLobe && pick.a2==0) {
                float co=dot(n,wo);
                if(!(co>0)) break;
                d=normalize(n*(2*co)-wo);
                if((index || mapped) && dot(ng,d)<=0) break;
                weight*=principledDelta(albedo,metallic,co,ms,pick);
                if(!(max3(abs(weight.x),abs(weight.y),abs(weight.z))>0)) break;
                worldMask=worldVisibility(worldFlags,64);
                previousExcluded=excluded;
                lightRay=1;
            } else if(principled) {
                // az picks the lobe and is remapped to the azimuth; u drives the polar angle.
                d=principledSample(pick,n,tangent,cross(n,tangent),wo,u,ms);
                Principled e=principledEval(albedo,metallic,a2,n,wo,d,ms);
                if(!(e.pdf>0)) break;
                if((index || mapped) && dot(ng,d)<=0) break;
                worldMask=principledWorldVisibility(worldFlags,albedo,metallic,a2,n,wo,d,ms);
                weight*=e.f*(dot(n,d)/e.pdf);
                if(!(max3(abs(weight.x),abs(weight.y),abs(weight.z))>0)) break;
                bsdfPdf=e.pdf;
            } else {
                float a=2*M_PI_F*az;
                if((worldFlags&65536) && special>=0 && !lobe.translucent) {
                    SkySample sky=sampleSky(data,n,tangent,az,u);
                    if(!(sky.weight>0)) break;
                    d=sky.direction;
                    weight*=sky.weight;
                } else if(cyclesBoxMode && special>=0) d=cyclesDiffuse(n,cyclesDraw(sequence,19+16*(bounce+crossings)));
                else d=sqrt(1-u)*n+sqrt(u)*(cos(a)*tangent+sin(a)*cross(n,tangent));
                if((index || mapped) && dot(ng,d)<=0) break;
                worldMask=worldVisibility(worldFlags,lobe.translucent ? 32|128 : 32);  // translucent: diffuse and transmitted
                bsdfPdf=dot(n,d)*M_1_PI_F;
                weight*=orenWeight(lobe,n,wo,d)*toonWeight(lobe,n,wo,d);
            }
            // A sampled glossy lobe takes no bump shadowing term (B18).
            if(mapped && diffuseLobe) {
                weight*=bumpShadowing(ns,n,d);
                if(all(weight<=0)) break;
            }
            rayDD=max(rayDD,bumpWiden());
            if(!lightRay) minPdf=min(minPdf,special<0 ? glassEval(gf,d).pdf : bsdfPdf);
            noMis=lightRay!=0;
            if(!lightRay && (principled || sphereMis) && (worldFlags&2048)) {
                previousExcluded=excluded;
                lightRay=8;
                lightPdf=bsdfPdf;
            }
            path=advancePath(path,diffuseLobe,hairReflect);
            // Translucent scatter is LABEL_TRANSMIT | LABEL_DIFFUSE: a transmission bounce (B17).
            if(lobe.translucent && diffuseLobe) { --path.diffuse; ++path.transmission; }
            path.transmitted=lobe.translucent || !hairReflect;
            path.singular=lightRay==1;
        }
        if(!catcherHit && (filmPass==FILM_REFERENCE || filmPass==FILM_BACKGROUND)) sum=initialSum;
        if(camera.w>=4) sum=initialSum+guide;
        if(camera.w==1) sum=initialSum+coverage;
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
