// SPDX-License-Identifier: MIT AND BSD-3-Clause AND Apache-2.0
// Integer Math adapted for br from Cycles integer_math.h, copyright 2026 Blender Authors.
// Fresnel fit from Cycles bsdf_util.h, adapted from Open Shading Language.
// Copyright (c) 2009-2010 Sony Pictures Imageworks Inc., et al. All Rights Reserved.
// Copyright (c) 2011-2022 Blender Foundation. See licenses/BSD-3-Clause.txt.
// Shared CUDA and Metal interpreter for shader.rs. Literals occupy the
// operand lane directly and must never be converted to register indices.
BR_SHADER(
BR_FN float safe_div(float a, float b) { return b == 0 ? 0 : a / b; }
BR_FN float safe_asin(float x) { return asin(x < -1.f ? -1.f : x > 1.f ? 1.f : x); }
BR_FN float safe_mod(float a, float b) { return b == 0 ? 0 : fmod(a, b); }
BR_FN float safe_floor_mod(float a, float b) { return b == 0 ? 0 : a - floor(a / b) * b; }
BR_FN float natural_log(float a) { return a>0 ? log(a) : 0.f; }
BR_FN float safe_pow(float a, float b) {
    if (b == 0) return 1;
    if (a == 0 || (a < 0 && b != floor(b))) return 0;
    // Metal pow requires a nonnegative base. Determine parity without an integer cast.
    float magnitude = pow(fabs(a), b);
    return a < 0 && fmod(b, 2.0f) != 0 ? -magnitude : magnitude;
}
BR_FN float lower(float a, float b) { return a < b ? a : b; }
BR_FN float higher(float a, float b) { return a > b ? a : b; }
// Reduce periodic coordinates before conversion to bounded texel indices.
BR_FN float imageAxis(float u, int n, int flags) {
    if (flags & (32|1)) return lower(higher(u*n,-3.f),float(n+3));
    float period = (flags & 64) ? 2.f : 1.f;
    return (u - floor(u/period)*period)*n;
}
BR_FN int imageTap(int i, int n, int flags) {
    if (flags & 32) return i<0 || i>=n ? -1 : i;
    if (flags & 1) return i<0 ? 0 : i>=n ? n-1 : i;
    int period = (flags & 64) ? 2*n : n;
    i = (i%period + period)%period;
    return i<n ? i : period-1-i;
}
BR_FN float imageWeight(int k, float t, int flags) {
    if (!(flags & 16)) return k==0 ? 1-t : t;
    float q = k<1 ? t : 1-t;
    if (k==0 || k==1) return (4-6*q*q+3*q*q*q)/6;
    q = 1-q;
    return q*q*q/6;
}
BR_FN BR_VEC filteredImage(BR_FRAME pixels, int w, int h, float u, float v, int flags, bool nearest) {
    float x=imageAxis(u,w,flags)-(nearest ? 0.f : .5f);
    float y=imageAxis(v,h,flags)-(nearest ? 0.f : .5f);
    int ix=int(floor(x)), iy=int(floor(y));
    int start=(flags&16) ? -1 : 0, end=(flags&16) ? 3 : nearest ? 1 : 2;
    BR_VEC c={0,0,0};
    for (int j=start; j<end; ++j) {
        int b=imageTap(iy+j,h,flags);
        if (b<0) continue;
        float wy=nearest ? 1.f : imageWeight(j,y-iy,flags);
        for (int i=start; i<end; ++i) {
            int a=imageTap(ix+i,w,flags);
            float wx=nearest ? 1.f : imageWeight(i,x-ix,flags);
            if (a>=0) c=c+BR_GET(pixels[b*w+a])*(wx*wy);
        }
    }
    return c;
}
BR_FN int shaderInt(float x) {
    if (x>=2147483648.f) return 2147483647;
    return int(higher(x,-2147483648.f));
}
BR_FN unsigned shaderMagnitude(int x) { return x<0 ? 0u-unsigned(x) : unsigned(x); }
BR_FN int integer_math(int op,int a,int b,int c) {
    unsigned x=unsigned(a), y=unsigned(b);
    if (op==0) return int(x+y);
    if (op==1) return int(x-y);
    if (op==2) return int(x*y);
    if (op==3) return int(x*y+unsigned(c));
    if (op<=9) {
        if (!b) return 0;
        if (x==0x80000000u && b==-1) return op>=8 ? 0 : a;
        int q=a/b, r=a%b;
        bool opposite=(a<0)!=(b<0);
        if (op==5 && opposite && r) return q-1;
        if (op==6 && !opposite && r) return q+1;
        if (op==7 && 2u*shaderMagnitude(r)>=shaderMagnitude(b)) return q+(opposite?-1:1);
        if (op==8) return r;
        if (op==9) return opposite && r ? r+b : r;
        return q;
    }
    if (op==10) {
        if (b<0 && shaderMagnitude(a)!=1) return 0;
        unsigned power=1;
        while (y) {
            if (y&1u) power*=x;
            x*=x;
            y>>=1;
        }
        return int(power);
    }
    if (op==11) return a<b?a:b;
    if (op==12) return a>b?a:b;
    if (op==13) return int(shaderMagnitude(a));
    if (op==14) return int(0u-x);
    if (op==15) return int(a>0)-int(a<0);
    x=shaderMagnitude(a);
    y=shaderMagnitude(b);
    while (y) {
        unsigned rem=x%y;
        x=y;
        y=rem;
    }
    if (op==17 && x) x=(shaderMagnitude(a)/x)*shaderMagnitude(b);
    return int(x);
}
BR_FN float shaderUnit(float x) { return lower(higher(x, 0), 1); }
BR_FN float shaderBase(float x, bool diffuseWeight) {
    return diffuseWeight ? higher(x, 0) : shaderUnit(x);
}
)
#include "context.inc"
#include "shader_ops.inc"
BR_SHADER(
BR_FN float shaderFinite(float v) {
    // Check exponent bits even when the device compiler assumes finite math.
    return (BR_BITS(v) & 0x7f800000) == 0x7f800000 ? 0 : v;
}
BR_FN float2 mappedUV(BR_FRAME m, float2 hit) {
    float2 uv = {
        m[0].x + (m[1].x-m[0].x)*hit.x + (m[2].x-m[0].x)*hit.y,
        m[0].y + (m[1].y-m[0].y)*hit.x + (m[2].y-m[0].y)*hit.y
    };
    return uv;
}
BR_FN float shaderCoord(float x) {
    return lower(higher(x, -1e30f), 1e30f);
}
// Match noise::distorted's Cycles random_float3_offset seeds 0..2.
BR_FN float shaderNoise(BR_VEC p, float detail, float rough, float distortion) {
    if (distortion != 0) {
        BR_VEC offset = {
            perlin3(p.x+186.03128f, p.y+114.955956f, p.z+154.44751f),
            perlin3(p.x+199.84f, p.y+162.2926f, p.z+154.04823f),
            perlin3(p.x+111.63384f, p.y+157.36938f, p.z+199.0881f)
        };
        p = p + offset * shaderCoord(distortion);
    }
    return noiseFactor(p, lower(higher(detail, 0), 15), shaderUnit(rough));
}
)
#include "procedural.inc"
BR_SHADER(
BR_FN float diffusionDensity(float radius, float distance, bool localOnly) {
    if (localOnly) return radius==0 ? 1.f : 0.f;
    return radius>0 ? exp(-distance/higher(radius,1e-20f))/higher(radius,1e-20f) : 0.f;
}
BR_FN BR_VEC diffusionWeight(BR_VEC radii, float distance, float radius) {
    BR_VEC pdf={diffusionDensity(radii.x,distance,radius==0),
                diffusionDensity(radii.y,distance,radius==0),
                diffusionDensity(radii.z,distance,radius==0)};
    return pdf*(3.f/(pdf.x+pdf.y+pdf.z));
}
// Single-scatter albedo from diffuse reflectance (d'Eon, Eq. 53.7).
BR_FN float walkAlbedo(float color, float g) {
    float s = 4.20863f*color - sqrt(9.59217f + 41.6808f*color + 17.7126f*color*color) + 4.09712f;
    return shaderUnit((1-s*s)/(1-g*s*s));
}
BR_FN float skinRadius(float c,float eta) {
    float f=(.710f-1.440f/eta)/eta+.668f+.0636f*eta;
    float a=4.f/3*(1+f)/(1-f);
    float lo=0, hi=1, mid=0;
    for(int i=0;i<12;i++) {
        mid=.5f*(lo+hi);
        float s=sqrt(3*(1-mid));
        if(.5f*mid*(1+exp(-a*s))*exp(-s)<c) lo=mid; else hi=mid;
    }
    return sqrt(3*(1-(c<1e-4f ? 0.f : c>=.995f ? .999999f : mid)));
}
BR_FN float legacyAlbedo(float albedo,float g) {
  const float g2 = g * g;
  const float g3 = g2 * g;
  const float g4 = g3 * g;
  const float g5 = g4 * g;
  const float g6 = g5 * g;
  const float g7 = g6 * g;

  const float A = 1.8260523782f + -1.28451056436f * g + -1.79904629312f * g2 +
                  9.19393289202f * g3 + -22.8215585862f * g4 + 32.0234874259f * g5 +
                  -23.6264803333f * g6 + 7.21067002658f * g7;
  const float B = 4.98511194385f +
                  0.127355959438f *
                      exp(31.1491581433f * g + -201.847017512f * g2 + 841.576016723f * g3 +
                           -2018.09288505f * g4 + 2731.71560286f * g5 + -1935.41424244f * g6 +
                           559.009054474f * g7);
  const float C = 1.09686102424f + -0.394704063468f * g + 1.05258115941f * g2 +
                  -8.83963712726f * g3 + 28.8643230661f * g4 + -46.8802913581f * g5 +
                  38.5402837518f * g6 + -12.7181042538f * g7;
  const float D = 0.496310210422f + 0.360146581622f * g + -2.15139309747f * g2 +
                  17.8896899217f * g3 + -55.2984010333f * g4 + 82.065982243f * g5 +
                  -58.5106008578f * g6 + 15.8478295021f * g7;
  const float E = 4.23190299701f +
                  0.00310603949088f *
                      exp(76.7316253952f * g + -594.356773233f * g2 + 2448.8834203f * g3 +
                           -5576.68528998f * g4 + 7116.60171912f * g5 + -4763.54467887f * g6 +
                           1303.5318055f * g7);
  const float F = 2.40602999408f + -2.51814844609f * g + 9.18494908356f * g2 +
                  -79.2191708682f * g3 + 259.082868209f * g4 + -403.613804597f * g5 +
                  302.85712436f * g6 + -87.4370473567f * g7;

  const float blend = pow(albedo, 0.25f);

  float alpha = (1.0f - blend) * A * pow(atan(B * albedo), C) +
           blend * D * pow(atan(E * albedo), F);
    return lower(.999999f,higher(0.f,alpha));
}
struct Walk {
    BR_VEC weight, alpha, dir;
    float radius;
    bool balance;
};
BR_FN float walkDistance(Walk walk, BR_VEC radii, float u) {
    float r=walk.radius;
    if(walk.balance) {
        BR_VEC w=walk.weight;
        float x=u*(w.x+w.y+w.z);
        if(x<w.x) {r=radii.x; u=x/w.x;}
        else if(x<w.x+w.y) {r=radii.y; u=(x-w.x)/w.y;}
        else {r=radii.z; u=(x-w.x-w.y)/higher(w.z,1e-30f);}
    }
    return -r*log(lower(1,higher(1-u,1e-12f)));
}
BR_FN BR_VEC walkBalance(BR_VEC w, BR_VEC r, float t, bool escaped) {
    BR_VEC sigma={1/r.x,1/r.y,1/r.z};
    BR_VEC pdf={exp(-t*sigma.x),exp(-t*sigma.y),exp(-t*sigma.z)};
    if(!escaped) pdf=pdf*sigma;
    return w*pdf*((w.x+w.y+w.z)/higher(dot(w,pdf),1e-30f));
}
BR_FN Walk walkStart(BR_VEC n, BR_VEC color, BR_VEC radii, float g, float u, float az, int mode) {
    Walk walk = {};
    walk.weight = BR_VEC{1,1,1};
    int c = int(3*u);
    bool point=radii.x==0 || radii.y==0 || radii.z==0;
    walk.balance=!point && (radii.x!=radii.y || radii.x!=radii.z);
    if (point)
        walk.weight = BR_VEC{c==0 ? 3.f:0.f, c==1 ? 3.f:0.f, c==2 ? 3.f:0.f};
    walk.radius = c==0 ? radii.x : c==1 ? radii.y : radii.z;
    if (walk.radius==0) walk.weight = walk.weight*color;
    walk.alpha = BR_VEC{walkAlbedo(color.x,g),walkAlbedo(color.y,g),walkAlbedo(color.z,g)};
    if(mode!=0 && g>=0)
        walk.alpha=BR_VEC{legacyAlbedo(color.x,g),legacyAlbedo(color.y,g),legacyAlbedo(color.z,g)};
    walk.dir = directionAbout(n*(-1.f),sqrt(3*u-floor(3*u)),az);
    return walk;
}
BR_FN float walkCosine(float g, float u) {
    if (fabs(g) < 1e-3f) return 2*u-1;
    float q = (1-g*g)/(1-g+2*g*u);
    return lower(1,higher(-1,(1+g*g-q*q)/(2*g)));
}
struct ShaderSurface {
    BR_VEC base;
    float metallic, roughness;
    BR_VEC emission, transparent, holdout;
    float ior, multi, weight;
    bool crossing;
    BR_VEC normal;
    BR_VEC attenuation, tangent, radius, film;
    float invAbbe;
    float aspect, coatIor, sheen, walkG, walkIor, walkRough;
    bool walk;
    int walkMode;
    int glassFlags;
    BR_VEC sheetTint;
    float boundary, passBoundary;
    bool translucent, toon, glossyToon, ggxRefraction;
    float size, refraction;
    BR_VEC averageNormal;
    float dataWeight;
    int hairKind;
    BR_VEC hairParams, hairMajor;
    float hairIor, hairOffset;
    BR_FRAME hairTable;
    BR_VEC etaMetal, kMetal;
    bool physicalMetal, beckmann, glossy, ashikhmin;
    BR_VEC edgeLoss;
    bool portal;
    BR_VEC portalPosition, portalDirection;
};
// Keep hair parameters in the selected closure through the by-value
// ShaderSurface and PrincipledMs calls, including nested Mix Shader graphs.
BR_FN Hair surfaceHair(ShaderSurface lobe, BR_VEC albedo, BR_VEC n, BR_VEC ng, BR_VEC view,
                       BR_VEC axis, BR_VEC e2, bool curve, float across, float blur, float coverage) {
    Hair hair=hairSetup(lobe.hairKind,albedo,lobe.tangent,lobe.hairParams.x,lobe.hairParams.y,
                        lobe.hairParams.z,lobe.hairIor,lobe.hairOffset,n,ng,view,axis,e2,curve,across,blur);
    if(hair.kind==4) {
        hair.table=lobe.hairTable;
        hair.m0=coverage>1e-6f ? coverage : 1e-6f;
        BR_VEC major=lobe.hairMajor-hair.tangent*dot(lobe.hairMajor,hair.tangent);
        if(hair.b!=1 && dot(major,major)>1e-12f) {
            hair.normal=BR_NORM(major);
            float ix=dot(hair.normal,view), iz=dot(cross(hair.normal,hair.tangent),view);
            float radius=sqrt(1-(1-hair.b*hair.b)*ix*ix/higher(ix*ix+iz*iz,1e-20f));
            hair.m0/=radius;
            hair.h=hairClamp(hair.h/radius);
        }
    }
    return hair;
}
BR_FN float toonWeight(ShaderSurface lobe, BR_VEC n, BR_VEC wo, BR_VEC wi) {
    // A negative size marks Oren-Nayar (closure 17), weighted by orenWeight instead.
    if (!lobe.toon || lobe.size<0) return 1;
    float limit=lower(1.f,lobe.size+lobe.roughness)*1.57079632679f;
    float c=dot(n,wi);
    float axis=lobe.glossyToon ? 2*dot(n,wo)*c-dot(wo,wi) : c;
    float theta=acos(lower(1.f,higher(axis,0.f)));
    if (theta>=limit || c<=0) return 0;
    float falloff=lobe.roughness>0 ? lower(1.f,(lobe.size+lobe.roughness-theta*0.63661977237f)/lobe.roughness) : 1.f;
    return falloff/(2*(1-cos(limit))*c);
}
BR_FN float orenG(float c) {
    if (c<1e-6f) return 1.57079632679f-.666666667f-c;
    float s=sqrt(higher(1-c*c,0.f));
    return s*(acos(lower(c,1.f))-.666666667f-s*c)+.666666667f*(s/c)*(1-s*s*s);
}
// Cycles' energy-conserving Oren-Nayar (kernel/closure/bsdf_oren_nayar.h) relative to
// cosine-weighted Lambert, pi f / cos(l), per channel. Lobe size holds -1 - sigma.
BR_FN BR_VEC orenWeight(ShaderSurface lobe, BR_VEC n, BR_VEC wo, BR_VEC wl) {
    BR_VEC one={1,1,1};
    if (!lobe.toon || lobe.size>=0) return one;
    // Negative size tags rough diffuse lobes. Burley uses [-4,-3].
    if (lobe.size<=-3.f) {
        float k=(-3.f-lobe.size)*(1.f+dot(wo,wl))-.5f;
        float a=1.f-shaderUnit(dot(n,wo)), b=1.f-shaderUnit(dot(n,wl));
        return one*((1.f+k*a*a*a*a*a)*(1.f+k*b*b*b*b*b));
    }
    float sigma=lower(1.f,higher(0.f,-1-lobe.size));
    float a=1/(3.14159265359f+sigma*(1.57079632679f-.666666667f)), b=sigma*a;
    float nl=higher(dot(n,wl),0.f);
    if (nl<=0) return one*0.f;
    if (b<=0) return one;
    float nv=higher(dot(n,wo),0.f);
    float t=dot(wo,wl)-nl*nv;
    if (t>0) t/=higher(nl,nv)+1e-30f;
    float eavg=a*3.14159265359f+((6.28318530718f-5.6f)/3)*b;
    float k=(1-(a*3.14159265359f+b*orenG(nv)))*(1-(a*3.14159265359f+b*orenG(nl)));
    float single=a+b*t;
    BR_VEC c={lower(1.f,higher(0.f,lobe.base.x)),lower(1.f,higher(0.f,lobe.base.y)),lower(1.f,higher(0.f,lobe.base.z))};
    float q=.318309886f*eavg/(1-eavg);
    BR_VEC w={single+q*c.x/(1-c.x*(1-eavg))*k,single+q*c.y/(1-c.y*(1-eavg))*k,single+q*c.z/(1-c.z*(1-eavg))*k};
    return w*3.14159265359f;
}
BR_FN float beckmannMask(float c, float alpha) {
    float a=c/higher(alpha*sqrt(higher(1-c*c,0.f)),1e-12f);
    return a>=1.6f ? 1.f : (3.535f*a+2.181f*a*a)/(1+2.276f*a+2.577f*a*a);
}
BR_FN BR_VEC walkEntry(ShaderSurface lobe, BR_VEC n, BR_VEC d, float u, float az) {
    if(lobe.walkMode==1) {
        if(az<.5f) return directionAbout(n*(-1.f),sqrt(3*u-floor(3*u)),2*az);
        az=2*az-1;
    }
    float alpha=lobe.walkRough*lobe.walkRough;
    BR_VEC view=BR_NORM(d*(-alpha)+n*((alpha-1)*dot(n,d)));
    float z=1-az*(1+dot(view,n));
    BR_VEC w=directionAbout(n,z,3*u-floor(3*u))+view;
    BR_VEC h=BR_NORM(w*alpha+n*((1-alpha)*dot(w,n)));
    float eta=1/lower(3.8f,higher(1.01f,lobe.walkIor)), vh=-dot(d,h);
    return BR_NORM(d*eta+h*(eta*vh-sqrt(1-eta*eta*(1-vh*vh))));
}
BR_FN BR_VEC shaderTriple(float packed, BR_LOCAL const float *r) {
    int ref = int(packed);
    BR_VEC n = {r[ref & 255], r[(ref >> 8) & 255], r[ref >> 16]};
    return n;
}
BR_FN BR_VEC shaderNormal(float packed, BR_LOCAL const float *r) {
    BR_VEC n = shaderTriple(packed,r);
    return dot(n,n)>1e-30f ? BR_NORM(n) : BR_VEC{};
}
// Stackless geometry hierarchy shared with shader/raycast.rs. The escape
// offset is measured in frames from this node, including its descendants.
BR_NOINLINE BR_VEC shaderRaycast(BR_FRAME tree, BR_VEC o, BR_VEC d, float limit,
                                  int object, bool localOnly, int field, float minT,
                                  BR_VEC center, BR_VEC normal, float radius, float radial, float prob, BR_VEC sourceC) {
    BR_VEC result = {0,0,field == 0 ? limit : 0.f};
    int end = BR_BITS(tree[0].w);
    for (int j=0; j<end;) {
        auto lo=tree[j], hi=tree[j+1];
        int next=j+BR_BITS(lo.w);
        float nearT=minT, farT=limit;
        for (int k=0; k<3; ++k) {
            float a=k==0 ? lo.x : k==1 ? lo.y : lo.z;
            float b=k==0 ? hi.x : k==1 ? hi.y : hi.z;
            float x=k==0 ? o.x : k==1 ? o.y : o.z;
            float v=k==0 ? d.x : k==1 ? d.y : d.z;
            if (v==0) {
                if (x<a || x>b) farT=-1;
            } else {
                float s=(a-x)/v, t=(b-x)/v;
                nearT=higher(nearT,lower(s,t));
                farT=lower(farT,higher(s,t));
            }
        }
        if (nearT>farT) { j=next; continue; }
        if (hi.w==0) { j+=2; continue; }
        auto face=tree+j+2;
        j=next;
        bool same=BR_BITS(face[0].w)==object;
        if (localOnly ? !same : (int(face[1].w) & (field==20 ? 2 : 1))!=0) continue;
        BR_VEC a=BR_GET(face[0]), b=BR_GET(face[1]), c=BR_GET(face[2]);
        if (field==20 && same && a.x==center.x && a.y==center.y && a.z==center.z &&
            b.x==normal.x && b.y==normal.y && b.z==normal.z &&
            c.x==sourceC.x && c.y==sourceC.y && c.z==sourceC.z) continue;
        b=b-a; c=c-a;
        bool curve=hi.w==2;
        BR_VEC curveN={};
        float u,v,t;
        if (curve) {
            BR_VEC radii=BR_GET(face[3]);
            float tag=face[3].w;
            float len=sqrt(dot(d,d));
            if (!(len>0)) continue;
            BR_VEC dir=d*(1.f/len);
            BR_VEC hit=ribbonHit(a,tag==2.5f ? BR_GET(face[1]) : a+b,radii,o,dir,tag);
            u=hit.x; v=0; t=hit.z/len;
            if (!(t>minT && t<limit)) continue;
            curveN=(tag!=2.5f && u==1.f && (curveFlags(tag,radii.z)&1)) ? BR_NORM(o+d*t-a-b)
                : ribbonNormal(curveAxis(b,tag,radii.z,u),dir,u,hit.y);
            if(tag==2.5f) u=0;
        } else {
            BR_VEC p=cross(d,c), s=o-a, q=cross(s,b);
            float det=dot(b,p);
            if (det==0) continue;
            u=dot(s,p)/det; v=dot(d,q)/det; t=dot(c,q)/det;
            if (!(u>=0 && v>=0 && u+v<=1 && t>minT && t<limit)) continue;
        }
        if (field==20) return BR_VEC{1,1,1};
        if (field==19) {
            BR_VEC g=curve ? curveN : BR_NORM(cross(b,c)), delta=o+d*t-center;
            BR_VEC n=curve ? curveN : BR_GET(face[3])*(1-u-v)+BR_GET(face[4])*u+BR_GET(face[5])*v;
            if (dot(n,n)<1e-20f) n=g;
            float pdf=prob*fabs(dot(g,d)), cosine=dot(g,normal);
            float falloff=higher(0,safe_div(radius-sqrt(dot(delta,delta)),radius-radial));
            result=result+BR_NORM(n)*(pdf*16/(1+3*cosine*cosine)*falloff*falloff*falloff);
            continue;
        }
        limit=t;
        if (field==0) result=BR_VEC{1.f,same ? 1.f : 0.f,t};
        else if (field==1) result=o+d*t;
        else if (field==2 && curve) result=curveN;
        else if (field==2) {
            BR_VEC n=BR_GET(face[3])*(1-u-v)+BR_GET(face[4])*u+BR_GET(face[5])*v;
            BR_VEC g=cross(b,c);
            if (dot(n,n)<1e-20f) n=g;
            result=BR_NORM(n)*((dot(g,d)>0)==(dot(n,g)>0) ? -1.f : 1.f);
        } else {
            int slot=(field-3)/2;
            result=BR_VEC{};
            if (slot<int(face[2].w)) {
                auto attr=face+6+3*slot;
                result=BR_GET(attr[0])*(1-u-v)+BR_GET(attr[1])*u+BR_GET(attr[2])*v;
                if ((field-3)%2) result.x=attr[0].w*(1-u-v)+attr[1].w*u+attr[2].w*v;
            }
        }
    }
    return result;
}
// Cosine-weighted hemisphere at the shading point. Field 20 stops at
// the first shadow-visible blocker within the requested distance.
BR_NOINLINE BR_VEC shaderOcclusion(BR_FRAME tree, ShaderContext ctx, BR_VEC p, BR_VEC n,
                                    float radius, int object, int flags, int samples) {
    if (radius<=0 || dot(n,n)<=1e-20f) return BR_VEC{1,1,1};
    n=BR_NORM(n)*((flags&2) ? -1.f : 1.f);
    BR_VEC a=bumpAxis(n), b=cross(n,a);
    unsigned y=unsigned(BR_BITS(ctx.bary.y));
    unsigned state=unsigned(BR_BITS(ctx.bary.x)) ^ ((y<<16)|(y>>16));
    state=1664525u*state+1013904223u;
    float rotation=(state>>8)*(6.28318530718f/16777216.f);
    state=1664525u*state+1013904223u;
    float jitter=(state>>8)/16777216.f;
    float visible=0;
    for(int i=0;i<samples;++i) {
        float r2=(i+jitter)/samples, angle=rotation+i*2.39996323f;
        BR_VEC d=(a*cos(angle)+b*sin(angle))*sqrt(r2)+n*sqrt(1.f-r2);
        BR_VEC hit=shaderRaycast(tree,p,d,radius,object,(flags&1)!=0,20,
                                ctx.queryMin,ctx.sourceA,ctx.sourceB,0,0,0,ctx.sourceC);
        if (hit.x==0) visible+=1.f;
    }
    return BR_VEC{1,1,1}*(visible/samples);
}
// Cubic disk samples with the three projection axes of Cycles bevel.h.
BR_NOINLINE BR_VEC shaderBevel(BR_FRAME tree, ShaderContext ctx, BR_VEC p, float radius,
                                int object, int samples) {
    if (radius<=0 || ctx.path.fromDiffuse || ctx.path.shadow || dot(ctx.geometric,ctx.geometric)==0)
        return ctx.normal;
    BR_VEC n=ctx.geometric, a=bumpAxis(n), b=cross(n,a), sum={};
    unsigned y=unsigned(BR_BITS(ctx.bary.y));
    unsigned state=unsigned(BR_BITS(ctx.bary.x)) ^ ((y<<16)|(y>>16));
    for (int i=0; i<samples; ++i) {
        state=1664525u*state+1013904223u;
        float pick=(i+((state>>8)+.5f)/16777216.f)/samples;
        BR_VEC axis=n, tangent=a, bitangent=b;
        float angle=pick*2, prob=.5f;
        if (pick>=.75f) { axis=b; bitangent=n; angle=pick*4-3; prob=.25f; }
        else if (pick>=.5f) { axis=a; tangent=n; angle=pick*4-2; prob=.25f; }
        state=1664525u*state+1013904223u;
        float xi=((state>>8)+.5f)/16777216.f, x=.25f;
        for (int step=0; step<10; ++step) {
            float f=x*x*(10+x*(-20+x*(15-4*x)))-xi;
            float slope=20*x*(1-x)*(1-x)*(1-x);
            if (fabs(f)<1e-6f || slope==0) break;
            x=lower(1,higher(0,x-f/slope));
        }
        float radial=radius*x, h=sqrt(higher(0,radius*radius-radial*radial));
        angle*=6.28318530718f;
        BR_VEC origin=p+axis*h+(tangent*cos(angle)+bitangent*sin(angle))*radial;
        sum=sum+shaderRaycast(tree,origin,axis*(-1.f),2*h,object,true,19,0,p,n,radius,radial,prob,BR_VEC{});
    }
    return dot(sum,sum)<=1e-20f ? ctx.normal : BR_NORM(sum)*(ctx.backfacing ? -1.f : 1.f);
}
BR_FN int integerOperand(BR_LOCAL float *r, int i) {
    return i<0 ? BR_BITS(r[-i]) : shaderInt(r[i]);
}
BR_NOINLINE int shaderValues(BR_FRAME program, BR_FRAME pixels, BR_FRAME corners, int uvIndex,
                       ShaderContext ctx, BR_LOCAL float *r, int begin, int end, bool shifted) {
    const int first = 7;
    for (int i = begin; i < end; ++i) {
        auto inst = program[4 + i];
        if (inst.x <= -100) {
            int v = inst.x == -100 ? BR_BITS(inst.y) :
                integer_math(-101-int(inst.x),integerOperand(r,int(inst.y)),
                             integerOperand(r,int(inst.z)),integerOperand(r,int(inst.w)));
            r[first+i]=float(v);
            r[first+i+1]=BR_INT_BITS(v);
            ++i;
            continue;
        }
        if (inst.x == -42) {
            auto args = program[4+i+1];
            BR_VEC o=shaderTriple(inst.y,r), d=shaderTriple(inst.z,r);
            float minT = higher(ctx.queryMin, args.z>=2 ? 1e-5f : 0.f);
            auto tree=program-BR_BITS(args.x);
            BR_VEC result=args.z>=4 ? shaderOcclusion(tree,ctx,o,d,r[int(inst.w)],BR_BITS(args.y),
                                                      int(args.z),int(args.w)-18)
                : args.w>18 ? shaderBevel(tree,ctx,o,r[int(inst.w)],BR_BITS(args.y),int(args.w)-18)
                : shaderRaycast(tree,o,d,r[int(inst.w)],BR_BITS(args.y),int(args.z)%2!=0,int(args.w),
                                minT,BR_VEC{},BR_VEC{},0,0,0,BR_VEC{});
            r[first+i]=shaderFinite(result.x);
            r[first+i+1]=shaderFinite(result.y);
            r[first+i+2]=shaderFinite(result.z);
            i+=2;
            continue;
        }
        if (inst.x == -20) {
            if (!shifted) return i;
            // Normal layers from earlier bumps were copied from the center.
            i += 2;
            continue;
        }
        if (inst.x == -41) {
            auto arg = program[4+i+1];
            float s = higher(r[int(arg.x)],0);
            float x = 2*r[int(inst.y)]-1, y = 2*r[int(inst.z)]-1, z = 2*r[int(inst.w)]-1;
            BR_VEC base = shaderTriple(arg.w,r);
            BR_VEC v = shaderTriple(arg.y,r)*(x*s) + shaderTriple(arg.z,r)*(y*s)
                     + base*(1+(z-1)*lower(s,1));
            BR_VEC n = dot(v,v)>1e-30f && s>0 ? BR_NORM(v)*(dot(base,ctx.geometric)<0 ? -1.f : 1.f) : ctx.normal;
            r[first+i] = shaderFinite(n.x);
            r[first+i+1] = shaderFinite(n.y);
            r[first+i+2] = shaderFinite(n.z);
            i += 2;
            continue;
        }
        if (inst.x == -3) {
            auto b = program[4+i+1];
            auto c = program[4+i+2];
            float pairs[9] = {inst.w,b.x,b.y,b.z,b.w,c.x,c.y,c.z,c.w};
            float args[18];
            for (int j=0; j<9; ++j) {
                int pair = int(pairs[j]);
                args[2*j] = r[pair & 255];
                args[2*j+1] = r[pair >> 8];
            }
            BR_VEC rgb = shaderTexture(int(inst.y),int(inst.z),args);
            r[first+i] = shaderFinite(rgb.x);
            r[first+i+1] = shaderFinite(rgb.y);
            r[first+i+2] = shaderFinite(rgb.z);
            i+=2;
            continue;
        }
        if (inst.x == -21) {
            r[first+i] = shaderFinite(shaderContextValue(ctx, int(inst.y), int(inst.z), corners, uvIndex));
            continue;
        }
        if (inst.x == -2) {
            auto args = program[4 + i + 1];
            float scale = r[int(args.x)];
            BR_VEC p = {shaderCoord(r[int(inst.y)] * scale), shaderCoord(r[int(inst.z)] * scale),
                        shaderCoord(r[int(inst.w)] * scale)};
            r[first + i] = shaderNoise(p, r[int(args.y)], r[int(args.z)], r[int(args.w)]);
            ++i;
            continue;
        }
        if (inst.x == -1) {
            auto mapping = program + 4 + int(program[0].x) + 3 * int(program[3].w) + 3 * int(inst.w);
            float2 coord = {r[int(inst.y)], r[int(inst.z)]};
            BR_VEC rgb = sampleImage(pixels, mapping, coord);
            r[first + i] = shaderFinite(rgb.x);
            r[first + i + 1] = shaderFinite(rgb.y);
            r[first + i + 2] = shaderFinite(rgb.z);
            i += 2;
            continue;
        }
        float v = inst.x == 0 ? inst.y : shaderApply(int(inst.x), r[int(inst.y)], r[int(inst.z)], r[int(inst.w)]);
        r[first + i] = shaderFinite(v);
    }
    return end;
}
// Interpolate the same Cycles directional and mean glass albedos
// that the CPU slices per roughness and relative index of refraction.
BR_FN BR_VEC graphGlassEnergy(BR_FRAME table, BR_VEC tint, float rough, float eta, float mu, bool refract) {
    float x = rough*31, y = sqrt(mu)*31, z = sqrt(fabs(eta-1)/(eta+1))*31;
    int i = int(lower(x,30)), j = int(lower(y,30)), k = int(lower(z,30));
    x-=i; y-=j; z-=k;
    float e=0, avg=0;
    for (int n=0;n<8;n++) {
        float w = ((n&1)?x:1-x)*((n&2)?y:1-y)*((n&4)?z:1-z);
        auto a = table[1024*(k+(n>>2))+32*(j+((n>>1)&1))+i+(n&1)];
        e += w*(eta<1 ? a.y : a.x);
        avg += w*(eta<1 ? a.w : a.z);
    }
    float missing = (1-e)/higher(e,1e-6f);
    float f=1;
    if (!refract) {
        // Cycles hemispherical Fresnel fit, matching GlassEnergy.
        float f0=(eta-1)/(eta+1);
        float mean=eta<1 ? .997118f+eta*(.1014f-eta*(.965241f+eta*.130607f))
                         : (eta-1)/(4.08567f+1.00071f*eta);
        f=lower(higher(mean,f0*f0),1);
    }
    return BR_VEC{glassChannel(tint.x,f,avg,missing),glassChannel(tint.y,f,avg,missing),
                  glassChannel(tint.z,f,avg,missing)};
}
// Evaluate an offset height prefix through second order without GPU recursion.
BR_FN void shaderBumpOffset(BR_FRAME program, BR_FRAME pixels, BR_FRAME corners, int uvIndex,
                            BR_VEC position, ShaderContext ctx, BR_LOCAL float *r, int end) {
    const int first = 7;
    for (int begin = 0; begin < end;) {
        int i = shaderValues(program, pixels, corners, uvIndex, ctx, r, begin, end, false);
        if (i == end) break;
        auto inst = program[4+i];
        auto args = program[4+i+1];
        float width = higher(r[int(args.w)],0);
        BR_VEC v = {r[int(inst.y)],r[int(inst.z)],r[int(inst.w)]};
        BR_VEC n = dot(v,v)>1e-30f ? BR_NORM(v) : ctx.normal;
        float height[2];
        for (int axis = 0; axis < 2; ++axis) {
            ShaderContext shifted = ctx;
            BR_VEC dp = axis ? ctx.dpdy : ctx.dpdx;
            shifted.queryMin = 1.1f*width*sqrt(dot(dp,dp));
            float2 db = axis ? ctx.dbdy : ctx.dbdx;
            shifted.bary.x += db.x*width;
            shifted.bary.y += db.y*width;
            float scratch[256];
            for (int k=0; k<first+i; ++k) scratch[k]=r[k];
            BR_VEC p = position + dp*width;
            scratch[1]=p.x; scratch[2]=p.y; scratch[3]=p.z;
            float2 duv = axis ? ctx.duvdy : ctx.duvdx;
            scratch[4]+=duv.x*width; scratch[5]+=duv.y*width;
            shaderValues(program, pixels, corners, uvIndex, shifted, scratch, 0, i, true);
            height[axis] = scratch[int(args.x)];
        }
        BR_VEC q = applyBump(n,ctx.dpdx,ctx.dpdy,higher(r[int(args.y)],0),r[int(args.z)],width,
                             r[int(args.x)],height[0],height[1]);
        r[first+i]=shaderFinite(q.x); r[first+i+1]=shaderFinite(q.y); r[first+i+2]=shaderFinite(q.z);
        begin = i+3;
    }
}
// Metal cannot lower the out-of-line return of the full ShaderSurface with
// hair data. Write into caller storage and keep the interpreter out of line.
BR_NOINLINE void evaluateSurface(BR_LOCAL ShaderSurface &result,
                                 BR_FRAME program, BR_FRAME pixels, BR_FRAME corners,
                                 int uvIndex, float2 hit, BR_VEC position, ShaderContext ctx, BR_VEC base,
                                 float metallic, float roughness, BR_VEC emission,
                                 float pick, bool scatter, bool allowPass, bool refract, bool domain) {
    const int first = 7;
    float r[256];
    r[0] = 0;
    r[1] = position.x;
    r[2] = position.y;
    r[3] = position.z;
    r[4] = domain ? hit.x : 0;
    r[5] = domain ? hit.y : 0;
    r[6] = 0;
    if (uvIndex) {
        float2 uv = mappedUV(corners + 3 * (uvIndex - 1), hit);
        r[4] = uv.x;
        r[5] = uv.y;
    }
    // Stop at each Bump, replay its height prefix on both footprint axes,
    // then resume the center stream with the resulting normal in registers.
    int end = int(program[0].x);
    for (int begin = 0; begin < end;) {
        int i = shaderValues(program, pixels, corners, uvIndex, ctx, r, begin, end, false);
        if (i == end) break;
        auto inst = program[4+i];
        auto args = program[4+i+1];
        float width = higher(r[int(args.w)],0);
        BR_VEC v = {r[int(inst.y)],r[int(inst.z)],r[int(inst.w)]};
        BR_VEC n = dot(v,v)>1e-30f ? BR_NORM(v) : ctx.normal;
        float height[2];
        for (int axis = 0; axis < 2; ++axis) {
            ShaderContext shifted = ctx;
            BR_VEC dp = axis ? ctx.dpdy : ctx.dpdx;
            shifted.queryMin = 1.1f*width*sqrt(dot(dp,dp));
            float2 db = axis ? ctx.dbdy : ctx.dbdx;
            shifted.bary.x += db.x*width;
            shifted.bary.y += db.y*width;
            float scratch[256];
            for (int k=0; k<first+i; ++k) scratch[k]=r[k];
            BR_VEC p = position + dp*width;
            scratch[1]=p.x; scratch[2]=p.y; scratch[3]=p.z;
            float2 duv = axis ? ctx.duvdy : ctx.duvdx;
            scratch[4]+=duv.x*width; scratch[5]+=duv.y*width;
            if (begin > 0 && program[4+i+2].x==0) {
                shaderBumpOffset(program,pixels,corners,uvIndex,p,shifted,scratch,i);
            } else {
                shaderValues(program,pixels,corners,uvIndex,shifted,scratch,0,i,true);
            }
            height[axis] = scratch[int(args.x)];
        }
        BR_VEC q = applyBump(n,ctx.dpdx,ctx.dpdy,higher(r[int(args.y)],0),r[int(args.z)],width,
                             r[int(args.x)],height[0],height[1]);
        r[first+i]=shaderFinite(q.x); r[first+i+1]=shaderFinite(q.y); r[first+i+2]=shaderFinite(q.z);
        begin = i+3;
    }
    int count = int(program[3].w);
    if (count > 0) {
        // Child references are topologically sorted. Propagating RGB
        // weights allows a coat to tint shared BSDFs as well as emission.
        auto nodes = program + 4 + int(program[0].x);
        BR_VEC weights[64] = {};
        BR_VEC white = {1,1,1};
        weights[count - 1] = white;
        BR_VEC avgN = {};
        float dataWeight = 0;
        bool diffuseOnly = true;
        BR_VEC diffuse = {}, tint = {}, le = {}, holdout = {};
        float total = 0, passBoundary = 0;
        for (int i = count - 1; i >= 0; --i) {
            BR_VEC w = weights[i];
            float magnitude = higher(w.x,higher(w.y,w.z));
            if (magnitude == 0) continue;
            auto leaf = nodes[3*i];
            auto arg = nodes[3*i+1];
            int kind = int(leaf.x);
            if (kind == 16) holdout = holdout + w;
            else if (kind == 6 || kind == 7) {
                float f = kind == 7 ? shaderUnit(r[int(arg.z)]) : 1;
                weights[int(arg.x)] = weights[int(arg.x)] + w*(kind == 7 ? 1-f : 1.f);
                weights[int(arg.y)] = weights[int(arg.y)] + w*f;
            } else if (kind == 8 || kind == 9) {
                BR_VEC n = shaderNormal(arg.w,r);
                if (dot(n,n)==0) n = ctx.normal;
                float nv = shaderUnit(dot(n,ctx.incoming));
                float amount = shaderUnit(r[int(arg.z)]);
                float f = 0, albedo = 1;
                BR_VEC tr = white;
                if (kind == 8) {
                    float eta = lower(higher(r[int(nodes[3*i+2].x)],1),1000);
                    f = coatFresnel(nv,eta);
                    float depth = eta/sqrt(higher(eta*eta-1+nv*nv,1e-12f));
                    tr = BR_VEC{pow(shaderUnit(r[int(leaf.y)]),depth),pow(shaderUnit(r[int(leaf.z)]),depth),
                                pow(shaderUnit(r[int(leaf.w)]),depth)};
                }
                if(kind==9) {
                    float rough=shaderUnit(r[int(arg.y)]);
                    float a=sheenLookup(0,nv,rough);
                    albedo=sheenLookup(2,nv,rough);
                    if(a*a<1e-10f || albedo<1e-5f) albedo=0;
                    f=albedo*shaderUnit(higher(r[int(leaf.y)],higher(r[int(leaf.z)],r[int(leaf.w)])));
                }
                if(kind==8 && nodes[3*i+2].y!=0) tr=white;
                weights[int(arg.x)] = weights[int(arg.x)] + w*(white*(1-amount)+tr*(amount*(1-f)));
                weights[i] = w*(amount*albedo);
                if (scatter) total += higher(weights[i].x,higher(weights[i].y,weights[i].z));
            } else if (kind >= 4 || (kind == 1 && arg.w != 0)) {
                if (kind==5 && (int(arg.z)&8) && ctx.path.depth>0) {
                    float eta=lower(higher(r[int(arg.x)],1e-5f),1e5f), rough=shaderUnit(r[int(arg.y)]);
                    if (sheetAlpha(rough*rough,eta)==0) {
                        auto extra=nodes[3*i+2];
                        BR_VEC n=shaderNormal(arg.w,r);
                        if(dot(n,n)==0) n=ctx.normal;
                        BR_VEC color={shaderUnit(r[int(leaf.y)]),shaderUnit(r[int(leaf.z)]),shaderUnit(r[int(leaf.w)])};
                        BR_VEC spec=shaderTriple(extra.x,r);
                        spec=BR_VEC{shaderUnit(spec.x),shaderUnit(spec.y),shaderUnit(spec.z)};
                        BR_VEC film={r[int(extra.z)],r[int(extra.w)],eta};
                        tint=tint+w*sheetTerms(shaderUnit(dot(n,ctx.incoming)),color,spec,film).t;
                    }
                }
                if (kind==18 ? allowPass : scatter) total += magnitude;
            } else {
                BR_VEC rgb = {higher(r[int(leaf.y)],0),higher(r[int(leaf.z)],0),higher(r[int(leaf.w)],0)};
                if (kind == 1 && scatter) {
                    BR_VEC bounded = {shaderUnit(rgb.x),shaderUnit(rgb.y),shaderUnit(rgb.z)};
                    diffuse = diffuse + (arg.x!=0 ? rgb : bounded)*w;
                }
                if (kind == 2) { tint = tint + rgb*w; passBoundary = arg.x; }
                if (kind == 3) {
                    if (arg.y!=0) le=le+BR_VEC{r[int(leaf.y)],r[int(leaf.z)],r[int(leaf.w)]}*w;
                    else le=le+rgb*w*higher(r[int(arg.x)],0);
                }
            }
            if(kind!=0 && kind!=3 && kind!=6 && kind!=7 && kind!=16) {
                BR_VEC nw=weights[i];
                if(kind==1 || kind==2 || kind==5 || kind==12 || kind==13 || kind==14 || kind==17 || kind==18)
                    nw=nw*BR_VEC{higher(r[int(leaf.y)],0),higher(r[int(leaf.z)],0),higher(r[int(leaf.w)],0)};
                BR_VEC n=shaderNormal(arg.w,r);
                float normalWeight=nw.x+nw.y+nw.z;
                bool diffuseLeaf=kind==1 || kind==17 || kind==18;
                diffuseOnly=diffuseOnly && (diffuseLeaf || kind==2);
                if(!diffuseLeaf || normalWeight/3>=1e-5f) {
                    avgN=avgN+(dot(n,n)>0 ? n : ctx.normal)*normalWeight;
                    dataWeight+=normalWeight/3;
                }
            }
        }
        result = ShaderSurface{};
        result.averageNormal=dot(avgN,avgN)>1e-30f ? BR_NORM(avgN) : ctx.normal;
        result.emission = {lower(higher(le.x,-1e12f),1e12f),lower(higher(le.y,-1e12f),1e12f),
                           lower(higher(le.z,-1e12f),1e12f)};
        result.transparent = tint;
        result.dataWeight=diffuseOnly ? dataWeight : 0;
        result.passBoundary = passBoundary;
        result.holdout = holdout;
        result.metallic = -1;
        result.attenuation = white;
        float d = higher(diffuse.x,higher(diffuse.y,diffuse.z));
        float t = allowPass ? higher(tint.x,higher(tint.y,tint.z)) : 0;
        float sum = total+d+t, choice = pick*sum;
        if (t>0 && (choice<t || (d==0 && total==0))) {
            result.crossing = true;
            result.base = tint;
            result.weight = sum/t;
        } else if (total==0 || choice<t+d) {
            result.base = diffuse;
            result.weight = d==0 ? 0 : sum/d;
        } else {
            float end = t+d;
            int selected = -1;
            for (int i=count-1; i>=0; --i) {
                auto leaf = nodes[3*i];
                auto arg = nodes[3*i+1];
                BR_VEC w = weights[i];
                float magnitude = higher(w.x,higher(w.y,w.z));
                if (leaf.x==16 || magnitude==0 || (leaf.x!=4 && leaf.x!=5 && leaf.x<8 && !(leaf.x==1 && arg.w!=0))) continue;
                if (leaf.x==18 ? !allowPass : !scatter) continue;
                selected = i;
                result.attenuation = w*(1/magnitude);
                end += magnitude;
                if (choice<end) break;
            }
            if (selected>=0) {
                auto leaf = nodes[3*selected];
                auto arg = nodes[3*selected+1];
                auto extra = nodes[3*selected+2];
                result.normal = shaderNormal(arg.w,r);
                result.base = {shaderUnit(r[int(leaf.y)]),shaderUnit(r[int(leaf.z)]),shaderUnit(r[int(leaf.w)])};
                result.roughness = shaderUnit(r[int(arg.y)]);
                result.weight = sum;
                int kind = int(leaf.x);
                if (kind==1 && arg.x!=0)
                    result.base = BR_VEC{higher(r[int(leaf.y)],0),higher(r[int(leaf.z)],0),higher(r[int(leaf.w)],0)};
                if (kind==18) {
                    result.portal=true;
                    result.portalPosition=shaderTriple(extra.x,r);
                    result.portalDirection=shaderNormal(extra.y,r);
                } else if (kind==12) result.translucent=true;
                else if (kind==13) {
                    result.toon=true;
                    result.glossyToon=arg.z!=0;
                    result.size=shaderUnit(r[int(arg.x)]);
                } else if (kind==17) {
                    result.toon=true;
                    result.size=(arg.z!=0 ? -3.f : -1.f)-shaderUnit(r[int(arg.x)]);
                    result.roughness=1;
                } else if (kind==14) {
                    result.ggxRefraction=arg.z!=0;
                    result.refraction=lower(higher(r[int(arg.x)],1e-5f),1e5f);
                    float a=result.roughness*result.roughness;
                    if(a*a>2e-10f && fabs(result.refraction-1)>=1e-4f) result.ior=result.refraction;
                }
                else if (kind==15) {
                    result.metallic = 0;
                    result.roughness = 1;
                    result.hairKind = int(extra.w)+1;
                    // An absorption coefficient is unbounded, unlike a color.
                    if (int(extra.w)>=2) result.base = BR_VEC{higher(r[int(leaf.y)],0),higher(r[int(leaf.z)],0),higher(r[int(leaf.w)],0)};
                    bool huang = result.hairKind==4;
                    result.hairParams = BR_VEC{r[int(arg.x)],r[int(arg.y)],huang ? 0.f : r[int(arg.z)]};
                    if(huang) {
                        result.hairTable=nodes+3*selected-BR_BITS(arg.z);
                        result.hairMajor=result.normal;
                        result.normal=BR_VEC{};
                    }
                    result.hairIor = r[int(extra.x)];
                    result.hairOffset = r[int(extra.y)];
                    result.tangent = shaderTriple(extra.z,r);
                }
                else if (kind == 5) {
                    result.ior = lower(higher(r[int(arg.x)],1e-5f),1e5f);
                    result.glassFlags = int(arg.z)&255;
                    if(result.glassFlags&8) {
                        BR_VEC spec=shaderTriple(extra.x,r);
                        result.sheetTint=BR_VEC{shaderUnit(spec.x),shaderUnit(spec.y),shaderUnit(spec.z)};
                        result.film=BR_VEC{r[int(extra.z)],r[int(extra.w)],result.ior};
                    } else if(extra.z!=0) {
                        result.film=shaderTriple(extra.z,r);
                        result.invAbbe=(result.glassFlags&4) ? higher(0.f,result.film.z) : shaderUnit(result.film.z);
                        result.film.z=0;
                    }
                    if (result.glassFlags&2) result.boundary = extra.y;
                    if (result.glassFlags&4) {
                        result.base = BR_VEC{sqrt(result.base.x),sqrt(result.base.y),sqrt(result.base.z)};
                    }
                    if ((result.glassFlags&1) && !principledSingular(result.roughness)) {
                        BR_VEC n = dot(result.normal,result.normal)>0 ? result.normal : ctx.normal;
                        float eta = ctx.backfacing ? 1/result.ior : result.ior;
                        result.base = graphGlassEnergy(nodes+3*selected-BR_BITS(extra.x),result.base,
                                                      result.roughness,eta,shaderUnit(dot(n,ctx.incoming)),refract);
                    }
                } else if (kind==4 || kind==11) {
                    result.physicalMetal = (int(arg.z)&4)!=0;
                    result.beckmann = (int(arg.z)&2)!=0;
                    result.multi = int(arg.z)&1;
                    result.glossy=(int(arg.z)&8)!=0;
                    result.ashikhmin=(int(arg.z)&16)!=0;
                    bool f82=(int(arg.z)&32)!=0;
                    result.metallic = (result.physicalMetal || f82) ? 1.f : shaderUnit(r[int(arg.x)]);
                    if(f82) {
                        BR_VEC tint=shaderTriple(arg.x,r);
                        result.edgeLoss=BR_VEC{1-shaderUnit(tint.x),1-shaderUnit(tint.y),1-shaderUnit(tint.z)};
                    }
                    if(result.physicalMetal) {
                        result.etaMetal=shaderTriple(extra.w,r);
                        result.kMetal=shaderTriple(arg.x,r);
                        if(int(arg.z)>>8) result.film=BR_VEC{r[(int(arg.z)>>8)&255],r[int(arg.z)>>16],1.f};
                    } else if(extra.w!=0) {
                        result.film=shaderTriple(extra.w,r);
                        result.film.z=lower(higher(result.film.z,1e-5f),1e5f);
                    }
                } else if (kind==8 || kind==9) {
                    result.metallic = 0;
                    if (kind==8) {
                        if(extra.y!=0) {
                            result.edgeLoss=BR_VEC{1-shaderUnit(r[int(leaf.y)]),1-shaderUnit(r[int(leaf.z)]),
                                                   1-shaderUnit(r[int(leaf.w)])};
                        }
                        result.coatIor = lower(higher(r[int(extra.x)],1),1000);
                        result.base = BR_VEC{};
                    } else result.sheen = higher(result.roughness,.001f);
                } else if (kind==10) {
                    result.walk = extra.y!=0;
                    if (result.walk) {
                        BR_VEC params=shaderTriple(extra.y,r);
                        result.walkMode=int(extra.z);
                        result.walkG=lower(result.walkMode ? .9f : .99f,higher(-.99f,params.x));
                        result.walkIor=params.y;
                        result.walkRough=result.walkMode==1 ? 1.f : shaderUnit(params.z);
                    }
                    BR_VEC radius = shaderTriple(extra.x,r)*r[int(arg.x)];
                    result.radius = BR_VEC{lower(higher(radius.x,0),1e6f),lower(higher(radius.y,0),1e6f),
                                           lower(higher(radius.z,0),1e6f)};
                    if(result.walkMode==1) {
                        float eta=lower(3.8f,higher(1.01f,result.walkIor));
                        result.radius=result.radius*BR_VEC{skinRadius(result.base.x,eta),skinRadius(result.base.y,eta),
                                                          skinRadius(result.base.z,eta)};
                    }
                    if(result.walkMode && result.walkG>=0) result.radius=result.radius*(1-result.walkG);
                }
                if (kind==11 || (kind==5 && !(result.glassFlags&8) && extra.z!=0)) {
                        BR_VEC n = dot(result.normal,result.normal)>0 ? result.normal : ctx.normal;
                        BR_VEC axis = shaderNormal(kind==11 ? extra.z : extra.w,r);
                        if (dot(axis,axis)==0) axis=ctx.tangent;
                        axis = axis-n*dot(n,axis);
                        if (dot(axis,axis)>1e-12f) {
                            axis = BR_NORM(axis);
                            float phi = r[kind==11 ? int(extra.y) : int(arg.z)>>16]*6.28318530718f;
                            result.tangent = axis*cos(phi)+cross(n,axis)*sin(phi);
                            float amount = r[kind==11 ? int(extra.x) : (int(arg.z)>>8)&255];
                            if((kind==5 && !(result.glassFlags&4)) || (kind==11 && result.glossy)) {
                                amount=lower(.99f,higher(-.99f,amount));
                                result.aspect = amount<0 ? 1+amount : 1/(1-amount);
                            } else result.aspect = sqrt(1-.9f*shaderUnit(amount));
                        }
                }
            }
        }
        return;
    }
    if (program[0].y != 0) {
        bool diffuseWeight = program[1].z != 0;
        base.x = shaderBase(r[int(program[0].y)], diffuseWeight);
        base.y = shaderBase(r[int(program[0].z)], diffuseWeight);
        base.z = shaderBase(r[int(program[0].w)], diffuseWeight);
    }
    if (program[1].x != 0) metallic = shaderUnit(r[int(program[1].x)]);
    if (program[1].y != 0) roughness = shaderUnit(r[int(program[1].y)]);
    auto outRGB = program[2];
    if (outRGB.x != 0) {
        emission.x = r[int(outRGB.x<0 ? -1-outRGB.x : outRGB.x)];
        emission.y = r[int(outRGB.y)];
        emission.z = r[int(outRGB.z)];
    }
    float strength = outRGB.w != 0 ? higher(r[int(outRGB.w)], 0) : 1;
    float minimum = outRGB.x<0 ? -1e12f : 0.f;
    emission.x = lower(higher(emission.x * strength, minimum), 1e12f);
    emission.y = lower(higher(emission.y * strength, minimum), 1e12f);
    emission.z = lower(higher(emission.z * strength, minimum), 1e12f);
    auto pass = program[3];
    BR_VEC tint = {higher(r[int(pass.x)], 0), higher(r[int(pass.y)], 0), higher(r[int(pass.z)], 0)};
    result = ShaderSurface{base, metallic, roughness, emission, tint, {}, 0, 0, 1, false, shaderNormal(program[1].w,r)};
}
BR_FN ShaderSurface shaderSurface(BR_FRAME program, BR_FRAME pixels, BR_FRAME corners,
                                 int uvIndex, float2 hit, BR_VEC position, ShaderContext ctx, BR_VEC base,
                                 float metallic, float roughness, BR_VEC emission,
                                 float pick = 0, bool scatter = false, bool allowPass = false, bool refract = true, bool domain = false) {
    ShaderSurface result;
    evaluateSurface(result, program, pixels, corners, uvIndex, hit, position, ctx, base,
                    metallic, roughness, emission, pick, scatter, allowPass, refract, domain);
    return result;
}
// Evaluate at the actual triangle sample for both path hits and mesh light samples.
BR_FN BR_VEC shaderEmission(BR_FRAME data, BR_FRAME corners, int ntri, int h, float2 uv, BR_VEC fallback,
                                BR_VEC position, BR_VEC d, ShaderPath path, float dp) {
    auto entry = data[BR_BITS(data[0].w) + ntri + h];
    if (entry.z <= 0) return fallback;
    auto tri = data + 6 + 4 * h;
    return shaderSurface(data + BR_BITS(entry.x), data + BR_BITS(data[4].w), corners,
                         BR_BITS(entry.y), uv, position,
                         shaderContext(tri, corners, BR_BITS(entry.y), uv, d, dp, path),
                         fallback, 0, 0, fallback).emission * entry.z;
}
)

#undef BR_LOCAL
