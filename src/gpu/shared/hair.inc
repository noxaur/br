// SPDX-License-Identifier: BSD-3-Clause AND Apache-2.0
// Adapted for br from Cycles bsdf_hair.h (copyright 2009-2010 Sony Pictures
// Imageworks Inc., et al., 2011-2022 Blender Foundation, BSD-3-Clause) and
// bsdf_principled_hair_chiang.h (copyright 2018-2022 Blender Foundation,
// Apache-2.0).
// Cycles Hair BSDF and Chiang Principled Hair, shared by cuda_trace.cuh and
// trace.metal.inc. See src/cpu/hair.rs for the reference. Both scatter over
// the whole sphere around the strand, so f already includes the cosine. wi
// points back along the incoming ray, wo toward the light or the next vertex.
BR_SHADER(
// kind: 0 none, 1 reflection, 2 transmission, 3 Chiang. color is the
// reflectance of the legacy lobes and the absorption coefficient for Chiang.
// Legacy: a, b = roughness U, V. Chiang: longitudinal variance, logistic scale.
struct Hair {
    int kind;
    BR_VEC color, tangent, normal;
    float a, b, offset, eta, m0, h;
    BR_VEC weights;
    BR_FRAME table;
};
struct HairValue { BR_VEC f; float pdf; };
struct HairSample { BR_VEC wo, weight; float pdf; bool reflected; };
struct HairLobes {
    BR_VEC z, w0, w1, w2, w3;
    float sinO, cosO, phiO, gammaO, gammaT;
    float e0, e1, e2, e3;
    float s0, c0, s1, c1, s2, c2;
};
BR_FN float hairCos(float s) { float c=1-s*s; return c>0 ? sqrt(c) : 0.f; }
BR_FN float hairClamp(float x) { return x<-1 ? -1.f : x>1 ? 1.f : x; }
BR_FN float hairFresnel(float cosi, float eta) {
    float c=fabs(cosi), g=eta*eta-1+c*c;
    if(!(g>0)) return 1;
    g=sqrt(g);
    float a=(g-c)/(g+c), b=(c*(g+c)-1)/(c*(g-c)+1);
    return .5f*a*a*(1+b*b);
}
BR_FN float hairLogistic(float x, float s) {
    float v=exp(-fabs(x)/s);
    return v/(s*(1+v)*(1+v));
}
BR_FN float hairLogisticCdf(float x, float s) {
    float a=-x/s;
    return a>88 ? 0.f : 1/(1+exp(a));
}
BR_FN float hairTrimmed(float x, float s) {
    float scale=1-2*hairLogisticCdf(-3.14159265f,s);
    return scale!=0 ? hairLogistic(x,s)/scale : 0.f;
}
BR_FN float hairSampleLogistic(float u, float s) {
    float low=hairLogisticCdf(-3.14159265f,s);
    float x=-s*log(1/(u*(1-2*low)+low)-1);
    return x<-3.14159265f ? -3.14159265f : x>3.14159265f ? 3.14159265f : x;
}
BR_FN float hairWrap(float a) {
    return (a+3.14159265f)-6.28318531f*floor((a+3.14159265f)/6.28318531f)-3.14159265f;
}
BR_FN float hairDeltaPhi(int p, float gammaO, float gammaT) {
    return 2*p*gammaT-2*gammaO+p*3.14159265f;
}
BR_FN float hairBessel(float x) {
    x=x*x;
    float value=1+.25f*x, power=x*x, factorial=1, four=16;
    for(int i=2;i<10;i++) {
        factorial*=float(i*i);
        float next=value+power/(four*factorial);
        if(next==value) break;
        value=next;
        power*=x;
        four*=4;
    }
    return value;
}
BR_FN float hairLogBessel(float x) {
    return x>12 ? x+.5f*(1/(8*x)-1.83787707f-log(x)) : log(hairBessel(x));
}
BR_FN float hairLongitudinal(float sinI, float cosI, float sinO, float cosO, float v) {
    float inv=1/v, c=cosI*cosO*inv, s=sinI*sinO*inv;
    if(v<=.1f) return exp(hairLogBessel(c)-s-inv+.6931f+log(.5f*inv));
    return exp(-s)*hairBessel(c)/(sinh(inv)*2*v);
}
BR_FN float hairGray(BR_VEC c) { return .2126f*c.x+.7152f*c.y+.0722f*c.z; }
BR_FN float hairResidual(float x) { return 1-x!=0 ? x/(1-x) : 0.f; }
// kind is the closure kind plus one and p0..p4 its parameters. across is the
// signed ribbon coordinate. On a triangle e1 and e2 are dPdu and dPdv. blur is
// the Filter Glossy roughness floor, which Cycles applies to Chiang only.
BR_FN Hair hairSetup(int kind, BR_VEC color, BR_VEC linked, float p0, float p1, float p2, float p3, float p4,
                     BR_VEC n, BR_VEC ng, BR_VEC wi, BR_VEC e1, BR_VEC e2, bool ribbon, float across, float blur) {
    Hair hair={};
    hair.color=color;
    bool given=dot(linked,linked)>1e-24f;
    if(kind<3) {
        BR_VEC t=given ? linked : ribbon ? e1 : e2;
        if(!(dot(t,t)>0)) return hair;
        hair.kind=kind;
        hair.tangent=BR_NORM(t);
        hair.normal=n;
        hair.offset=given || ribbon ? -p0 : 0.f;
        hair.a=p1<.001f ? .001f : p1>1 ? 1.f : p1;
        hair.b=p2<.001f ? .001f : p2>1 ? 1.f : p2;
        return hair;
    }
    if(!(dot(e1,e1)>0)) return hair;
    BR_VEC x=BR_NORM(e1), y=BR_NORM(cross(x,wi)), z=BR_NORM(cross(x,y));
    float v=p0<.001f ? .001f : p0>1 ? 1.f : p0;
    float s=p1<.001f ? .001f : p1>1 ? 1.f : p1;
    if(kind==4) {
        hair.kind=4;
        hair.tangent=x;
        hair.normal=y;
        hair.a=blur>v ? blur : v;
        hair.b=p1>1 ? 1/p1 : s;
        hair.offset=-p4;
        hair.eta=p3>.001f ? p3 : .001f;
        hair.h=hairClamp(ribbon ? -across : -dot(n,y));
        hair.weights=BR_VEC{linked.x>0 ? linked.x : 0.f,linked.y>0 ? linked.y : 0.f,linked.z>0 ? linked.z : 0.f};
        return hair;
    }
    float coat=p2<0 ? 0.f : p2>1 ? 1.f : p2;
    float m0=(1-coat)*v;
    m0=m0<.001f ? .001f : m0>1 ? 1.f : m0;
    float v20=v*v*v*v*v; v20=v20*v20; v20=v20*v20;
    float m20=m0*m0*m0*m0*m0; m20=m20*m20; m20=m20*m20;
    float s22=s*s*s*s*s; s22=s22*s22; s22=s22*s22*s*s;
    float av=.726f*v+.812f*v*v+3.7f*v20, am=.726f*m0+.812f*m0*m0+3.7f*m20;
    hair.kind=3;
    hair.tangent=x;
    hair.normal=y;
    hair.a=av*av;
    hair.m0=am*am;
    hair.b=(.265f*s+1.194f*s*s+5.372f*s22)*.626657069f;
    if(hair.a<blur) hair.a=blur;
    if(hair.m0<blur) hair.m0=blur;
    if(hair.b<blur) hair.b=blur;
    hair.offset=-p4;
    hair.eta=p3;
    hair.h=hairClamp(ribbon ? -across : dot(cross(ng,x),z));
    return hair;
}
BR_FN HairLobes hairLobes(Hair hair, BR_VEC wi) {
    HairLobes l;
    l.z=BR_NORM(cross(hair.tangent,hair.normal));
    l.sinO=hairClamp(dot(wi,hair.tangent));
    l.cosO=hairCos(l.sinO);
    l.phiO=atan2(dot(wi,l.z),dot(wi,hair.normal));
    float cosT=hairCos(l.sinO/hair.eta);
    float sinGammaO=hair.h, cosGammaO=hairCos(sinGammaO);
    float under=hair.eta*hair.eta-l.sinO*l.sinO;
    float sinGammaT=sinGammaO*l.cosO/sqrt(under>1e-12f ? under : 1e-12f);
    float cosGammaT=hairCos(sinGammaT), depth=2*cosGammaT/cosT;
    BR_VEC t={exp(-hair.color.x*depth),exp(-hair.color.y*depth),exp(-hair.color.z*depth)};
    float f=hairFresnel(l.cosO*cosGammaO,hair.eta);
    l.w0=BR_VEC{f,f,f};
    l.w1=t*((1-f)*(1-f));
    l.w2=l.w1*t*f;
    l.w3=l.w2*BR_VEC{hairResidual(t.x*f),hairResidual(t.y*f),hairResidual(t.z*f)};
    l.e0=f; l.e1=hairGray(l.w1); l.e2=hairGray(l.w2); l.e3=hairGray(l.w3);
    float total=l.e0+l.e1+l.e2+l.e3, scale=total!=0 ? 1/total : 0.f;
    l.e0*=scale; l.e1*=scale; l.e2*=scale; l.e3*=scale;
    l.gammaO=asin(hairClamp(sinGammaO));
    l.gammaT=asin(hairClamp(sinGammaT));
    float s1=sin(hair.offset), c1=hairCos(s1);
    float s2=2*s1*c1, c2=c1*c1-s1*s1, s4=2*s2*c2, c4=c2*c2-s2*s2;
    l.s0=l.sinO*c2-l.cosO*s2; l.c0=fabs(l.cosO*c2+l.sinO*s2);
    l.s1=l.sinO*c1+l.cosO*s1; l.c1=fabs(l.cosO*c1-l.sinO*s1);
    l.s2=l.sinO*c4+l.cosO*s4; l.c2=fabs(l.cosO*c4-l.sinO*s4);
    return l;
}
BR_FN HairValue hairChiang(Hair hair, HairLobes l, float sinI, float phi) {
    float cosI=hairCos(sinI);
    float m=hairLongitudinal(sinI,cosI,l.s0,l.c0,hair.m0)*hairTrimmed(hairWrap(phi-hairDeltaPhi(0,l.gammaO,l.gammaT)),hair.b);
    HairValue r;
    r.f=l.w0*m;
    r.pdf=l.e0*m;
    m=hairLongitudinal(sinI,cosI,l.s1,l.c1,.25f*hair.a)*hairTrimmed(hairWrap(phi-hairDeltaPhi(1,l.gammaO,l.gammaT)),hair.b);
    r.f=r.f+l.w1*m;
    r.pdf+=l.e1*m;
    m=hairLongitudinal(sinI,cosI,l.s2,l.c2,4*hair.a)*hairTrimmed(hairWrap(phi-hairDeltaPhi(2,l.gammaO,l.gammaT)),hair.b);
    r.f=r.f+l.w2*m;
    r.pdf+=l.e2*m;
    m=hairLongitudinal(sinI,cosI,l.sinO,l.cosO,4*hair.a)*.159154943f;
    r.f=r.f+l.w3*m;
    r.pdf+=l.e3*m;
    return r;
}
BR_FN bool hairFinite(float x) { return x>-3.0e38f && x<3.0e38f; }
BR_FN HairValue hairChecked(HairValue r) {
    if(!(r.pdf>0) || !hairFinite(r.pdf) || !hairFinite(r.f.x) || !hairFinite(r.f.y) || !hairFinite(r.f.z)) {
        r.f=BR_VEC{0.f,0.f,0.f};
        r.pdf=0;
    }
    return r;
}
)
#include "huang.inc"
BR_SHADER(
BR_FN HairValue hairEval(Hair hair, BR_VEC wi, BR_VEC wo) {
    HairValue r;
    r.f=BR_VEC{0.f,0.f,0.f};
    r.pdf=0;
    if(hair.kind==4) return hairChecked(huangEval(hair,wi,wo));
    if(hair.kind==3) {
        HairLobes l=hairLobes(hair,wi);
        float phi=atan2(dot(wo,l.z),dot(wo,hair.normal))-l.phiO;
        return hairChecked(hairChiang(hair,l,hairClamp(dot(wo,hair.tangent)),phi));
    }
    bool front=dot(hair.normal,wo)>=0;
    if(front!=(hair.kind==1)) return r;
    BR_VEC t=hair.tangent;
    float iz=dot(t,wi), oz=dot(t,wo);
    BR_VEC y=BR_NORM(wi-t*iz);
    float thetaR=1.57079633f-acos(hairClamp(iz)), thetaI=1.57079633f-acos(hairClamp(oz));
    float cosPhi=dot(BR_NORM(wo-t*oz),y);
    if(1.57079633f-fabs(thetaI)<.001f || (hair.kind==1 && cosPhi<0)) return r;
    float a=atan(((1.57079633f+thetaR)*.5f-hair.offset)/hair.a);
    float b=atan(((-1.57079633f+thetaR)*.5f-hair.offset)/hair.a);
    float h=(thetaI+thetaR)*.5f-hair.offset;
    float thetaPdf=hair.a/(2*(h*h+hair.a*hair.a)*(a-b)*cos(thetaI));
    float phiI=acos(hairClamp(cosPhi)), phiPdf;
    if(hair.kind==1) {
        float scaled=phiI/hair.b;
        phiPdf=cos((scaled<3.14159265f ? scaled : 3.14159265f)*.5f)*.25f/hair.b;
    } else {
        float p=3.14159265f-phiI, c=2*atan(1.57079633f/hair.b);
        phiPdf=hair.b/(c*(p*p+hair.b*hair.b));
    }
    r.pdf=phiPdf*thetaPdf;
    r.f=hair.color*r.pdf;
    return hairChecked(r);
}
BR_FN HairSample hairSample(Hair hair, BR_VEC wi, float u0, float u1, float u2) {
    HairSample s;
    s.wo=wi;
    s.weight=BR_VEC{0.f,0.f,0.f};
    s.pdf=0;
    s.reflected=true;
    if(hair.kind==4) return huangSample(hair,wi,u0,u1,u2);
    if(hair.kind==3) {
        HairLobes l=hairLobes(hair,wi);
        int p=0;
        float pick=u2, energy=l.e0;
        if(pick>=energy) { pick-=energy; energy=l.e1; p=1;
            if(pick>=energy) { pick-=energy; energy=l.e2; p=2;
                if(pick>=energy) { pick-=energy; energy=l.e3; p=3; } } }
        pick/=energy;
        if(!(pick>1e-5f)) pick=1e-5f;
        float v=hair.a*(p==0 ? 1.f : p==1 ? .25f : 4.f);
        float sinO=p==0 ? l.s0 : p==1 ? l.s1 : p==2 ? l.s2 : l.sinO;
        float cosO=p==0 ? l.c0 : p==1 ? l.c1 : p==2 ? l.c2 : l.cosO;
        float fac=1+v*log(pick+(1-pick)*exp(-2/v));
        float sinI=hairClamp(-fac*sinO+hairCos(fac)*cos(6.28318531f*u1)*cosO);
        float phi=p<3 ? hairDeltaPhi(p,l.gammaO,l.gammaT)+hairSampleLogistic(u0,hair.b) : 6.28318531f*u0;
        HairValue e=hairChecked(hairChiang(hair,l,sinI,phi));
        if(!(e.pdf>0)) return s;
        float cosI=hairCos(sinI), angle=l.phiO+phi;
        s.wo=hair.normal*(cosI*cos(angle))+l.z*(cosI*sin(angle))+hair.tangent*sinI;
        s.weight=e.f*(1/e.pdf);
        if(!hairFinite(s.weight.x) || !hairFinite(s.weight.y) || !hairFinite(s.weight.z)) return s;
        s.pdf=e.pdf;
        s.reflected=p==0;
        return s;
    }
    BR_VEC t=hair.tangent;
    float iz=dot(t,wi);
    BR_VEC y=BR_NORM(wi-t*iz), x=cross(y,t);
    float thetaR=1.57079633f-acos(hairClamp(iz));
    float a=atan(((1.57079633f+thetaR)*.5f-hair.offset)/hair.a);
    float b=atan(((-1.57079633f+thetaR)*.5f-hair.offset)/hair.a);
    float h=hair.a*tan(u0*(a-b)+b);
    float thetaI=2*(h+hair.offset)-thetaR;
    float sinI=sin(thetaI), cosI=cos(thetaI);
    float thetaPdf=hair.a/(2*(h*h+hair.a*hair.a)*(a-b)*cosI);
    float phi, phiPdf;
    if(hair.kind==1) {
        phi=2*asin(hairClamp(1-2*u1))*hair.b;
        phiPdf=cos(phi*.5f)*.25f/hair.b;
    } else {
        float c=2*atan(1.57079633f/hair.b), p=hair.b*tan(c*(u1-.5f));
        phi=p+3.14159265f;
        phiPdf=hair.b/(c*(p*p+hair.b*hair.b));
    }
    float pdf=fabs(phiPdf*thetaPdf);
    if(1.57079633f-fabs(thetaI)<.001f || !(pdf>0) || !hairFinite(pdf)) return s;
    s.wo=y*(cos(phi)*cosI)-x*(sin(phi)*cosI)+t*sinI;
    s.weight=hair.color;
    s.pdf=pdf;
    s.reflected=hair.kind==1;
    return s;
}
)
