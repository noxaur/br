// Principled BSDF, metallic-roughness subset, shared by cuda_trace.cuh and
// trace.metal.inc. Single-scatter isotropic GGX with height-correlated Smith,
// D*Vis*F with Vis = 1/(2*(nl*sqrt(a2+(1-a2)*nv^2) + nv*sqrt(a2+(1-a2)*nl^2)))
// (zero for nv <= 0), the term the energy LUT integrates, and
// Fresnel F = metallic*Schlick(base) + (1-metallic)*Fd, where Fd is the
// exact dielectric reflectance of the default IOR 1.5 (.04 at normal incidence),
// plus a Lambert lobe (1-metallic)*base*(1-ED/E)/pi under that dielectric. ED/E
// is the mean Fresnel reflectance of the light the microsurface sends back out:
// ED(roughness, nv) is the dielectric lobe's escaping albedo at the view and
// E(roughness, nv) the same with F = 1. It is F(nv) on a smooth surface.
// alpha = max(.01, roughness^2) and a2 = alpha^2. n is the shading
// normal, wo points back toward the viewer and wi toward the light or bounce.
// Directions are sampled from the mixture p(spec) = .5+.5*metallic: specular
// draws a GGX NDF half vector, diffuse a cosine-weighted direction.
// Multiscatter materials scale each Fresnel term by
// C(F) = 1 + (1-E)/E * F*Eavg/(1-F*(1-Eavg)):
// m*Schlick(base)*C(base+(1-base)/21) + (1-m)*Fd*C(Fd_avg), with Fd_avg the
// cosine-weighted average of Fd, and the diffuse remainder becomes
// clamp(1-ED*C(Fd_avg), 0, 1), the rest of the compensated dielectric albedo.
// Single scattering uses C = 1 and the remainder 1-ED/E above. E, Eavg(roughness) and
// ED(roughness, nv), the albedo weighted by Fd(VdotH), come from the 17x17 LUT
// (br::ggx_energy) that gpu.rs packs just before the per-triangle frames.
// Sampling is unchanged.
#include "sheenTable.inc"
#include "filmTable.inc"
BR_SHADER(
BR_FN float sheenLookup(int plane,float mu,float roughness) {
    float x=(mu>1 ? 1 : mu<0 ? 0 : mu)*31;
    float y=(roughness<.001f ? .001f : roughness)*31;
    int i=x>=31 ? 30 : int(x), j=y>=31 ? 30 : int(y);
    int k=1024*plane+32*j+i;
    float u=x-i, v=y-j;
    float lo=sheenTable[k]*(1-u)+sheenTable[k+1]*u;
    float hi=sheenTable[k+32]*(1-u)+sheenTable[k+33]*u;
    return lo*(1-v)+hi*v;
}
struct Principled { BR_VEC f; float pdf; };
// data[5].z flags from gpu.rs. Only apply the mask on escape; surfaces,
// volume light and emitters still see the full path weight.
BR_FN float worldVisibility(int flags, int eventBit) {
    return (flags & eventBit) ? 0.f : 1.f;
}
// Per-hit compensation factors: C for the conductor Fresnel per channel and
// for the dielectric Fresnel (1 for single scattering), and the diffuse
// remainder under the dielectric.
struct PrincipledMs {
    BR_VEC conductor, tangent, film, etaMetal, kMetal;
    bool physicalMetal, beckmann, glossy, ashikhmin;
    BR_VEC edgeLoss;
    float aspect, graphIor, sheen;
    float dielectric, diffuse, energy;
    BR_VEC transmission;
    float coatA2, coatIor, coatScale, coatProb, coatAlbedo;
    Hair hair;
};
BR_FN float metalChannel(float c,float n,float k) {
    n=n>0 ? n : 0.f; k=k>0 ? k : 0.f;
    float s2=1-c*c,t=n*n-k*k-s2,q=sqrt(t*t+4*n*n*k*k);
    float b=2*c*sqrt(q+t>0 ? .5f*(q+t) : 0.f);
    float rs=(q+c*c-b)/(q+c*c+b+1e-30f),p=q*c*c+s2*s2;
    return .5f*rs*(1+(p-b*s2)/(p+b*s2+1e-30f));
}
BR_FN BR_VEC metalFresnel(float c,PrincipledMs ms) {
    return BR_VEC{metalChannel(c,ms.etaMetal.x,ms.kMetal.x),metalChannel(c,ms.etaMetal.y,ms.kMetal.y),
                  metalChannel(c,ms.etaMetal.z,ms.kMetal.z)};
}
BR_FN BR_VEC f82Coefficient(BR_VEC base, BR_VEC edgeLoss) {
    float x=6.f/7, x5=x*x*x*x*x;
    return (base+(BR_VEC{1,1,1}-base)*x5)*edgeLoss*(7/(x5*x));
}
BR_FN BR_VEC conductorReflectance(BR_VEC base, float s, PrincipledMs ms) {
    if(ms.glossy) return base;
    if(ms.physicalMetal) return metalFresnel(1-s,ms);
    float s5=s*s*s*s*s;
    BR_VEC f=base+(BR_VEC{1,1,1}-base)*s5-f82Coefficient(base,ms.edgeLoss)*((1-s)*s5*s);
    return BR_VEC{f.x>0 ? f.x : 0.f, f.y>0 ? f.y : 0.f, f.z>0 ? f.z : 0.f};
}
BR_FN float beckmannLambda(float c,float alpha) {
    float a=c/(alpha*sqrt(1-c*c>0 ? 1-c*c : 0.f)+1e-12f);
    return a>=1.6f ? 0.f : (1-1.259f*a+.396f*a*a)/(3.535f*a+2.181f*a*a);
}
// Fourier series of the Airy function, integrated over Gaussian bands
// in reciprocal wavelength. See coat::iridescence for the CPU counterpart.
BR_FN float airyBand(float a,float b,float phase,float width) {
    float x=a*b, den=1-x*x;
    float k=(1-a*a)*(1-b*b)/(den>1e-12f ? den : 1e-12f);
    float sum=1, power=1;
    for(int m=1;m<=4;m++) {
        float phi=m*phase, sigma=width*phi;
        power*=-x;
        sum+=2*power*cos(phi)*exp(-.5f*sigma*sigma);
    }
    return 1-k*sum;
}
BR_FN float filmBand(float c,float nf2,float cf,float eta,float phase,float width) {
    float eta2=eta*eta, ct2=eta2+c*c-1;
    if(ct2<=0) return 1;
    float ct=sqrt(ct2);
    float s=airyBand((c-cf)/(c+cf),(cf-ct)/(cf+ct),phase,width);
    float p=airyBand((nf2*c-cf)/(nf2*c+cf),(eta2*cf-nf2*ct)/(eta2*cf+nf2*ct),phase,width);
    float r=(s+p)*.5f;
    return r<0 ? 0.f : r>1 ? 1.f : r;
}
BR_FN BR_VEC iridescence(float c,BR_VEC film,BR_VEC eta) {
    c=c<0 ? 0.f : c>1 ? 1.f : c;
    float nf=film.y<1e-5f ? 1e-5f : film.y>1e5f ? 1e5f : film.y;
    float cf2=nf*nf+c*c-1;
    if(cf2<=0) return BR_VEC{1,1,1};
    float cf=sqrt(cf2), path=12.5663706f*cf*(film.x>1e7f ? 1e7f : film.x);
    return BR_VEC{filmBand(c,nf*nf,cf,eta.x,path/610,.052f),
                  filmBand(c,nf*nf,cf,eta.y,path/545,.05f),
                  filmBand(c,nf*nf,cf,eta.z,path/450,.049f)};
}
BR_FN float filmSensitivity(int channel,float x) {
    x=x>511 ? 511.f : x;
    int i=x>=511 ? 510 : int(x);
    int k=channel*512+i;
    return filmTable[k]+(filmTable[k+1]-filmTable[k])*(x-i);
}
BR_FN float metalAiry(int channel,float a,float r23,float re,float im,float opd) {
    float r12=a*a, den=1-r12*r23;
    float rs=(1-r12)*(1-r12)*r23/(den>1e-12f ? den : 1e-12f);
    float value=rs+r12, cm=value-1, phase=atan2(im,re)+(a>=0 ? 3.14159265f : 0.f);
    for(int m=1;m<=3;m++) {
        cm*=sqrt(r12*r23);
        value+=2*cm*(cos(m*phase)*filmSensitivity(channel,m*opd)+sin(m*phase)*filmSensitivity(channel+3,m*opd));
    }
    return value;
}
BR_FN float metalFilm(int channel,float c,BR_VEC film,float f0,bool physical,float eta,float k,float edgeLoss) {
    float nf=film.y>1e-5f ? film.y : 1e-5f, s2=1-c*c;
    if(nf*nf<=s2) return 1;
    float cf=sqrt(nf*nf-s2), ct=cf/nf, r=f0>.999f ? .999f : f0;
    float f=6.f/7, f5=f*f*f*f*f, g=(f0+(1-f0)*f5)*(1-edgeLoss);
    float n=(1-g)*(1+sqrt(r))/(1-sqrt(r))+g*(1-r)/(1+r);
    float k2=(r*(n+1)*(n+1)-(n-1)*(n-1))/(1-r);
    k2=k2>0 ? k2 : 0.f;
    if(physical) {n=eta; k2=k*k;}
    float q=n*n-k2,nk=2*n*sqrt(k2),t=q-s2,len=sqrt(t*t+nk*nk);
    float u=sqrt(len+t>0 ? .5f*(len+t) : 0.f),v=sqrt(len-t>0 ? .5f*(len-t) : 0.f);
    f0=((n-nf)*(n-nf)+k2)/((n+nf)*(n+nf)+k2);
    float b=7*(f0+(1-f0)*f5-g)/(f5*f), w=1-ct;
    float r23=f0+(1-f0-b*ct*w)*w*w*w*w*w;
    r23=r23<0 ? 0.f : r23>1 ? 1.f : r23;
    float opd=12.5663706f*cf*film.x*511/60000;
    float z=(n*n+k2)*ct;
    float rs=r23,rp=r23;
    if(physical) {
        float den=(cf+u)*(cf+u)+v*v;
        rs=den>0 ? ((cf-u)*(cf-u)+v*v)/den : 0.f;
        float x=z*z+nf*nf*len,y=2*cf*(q*u+nk*v);
        rp=x+y>0 ? (x-y)/(x+y) : 0.f;
    }
    float s=metalAiry(channel,(c-cf)/(c+cf),rs,cf*cf-len,-2*cf*v,opd);
    float p=metalAiry(channel,(nf*c-ct)/(nf*c+ct),rp,z*z-nf*nf*len,2*cf*(nk*u-q*v),opd);
    float result=.5f*(s+p);
    return result<0 ? 0.f : result>1 ? 1.f : result;
}
BR_FN BR_VEC filmSpecular(float c,BR_VEC base,float m,PrincipledMs ms) {
    BR_VEC fd=iridescence(c,ms.film,BR_VEC{1,1,1}*ms.film.z);
    if(m==0) return fd*ms.dielectric;
    BR_VEC fm={metalFilm(0,c,ms.film,base.x,ms.physicalMetal,ms.etaMetal.x,ms.kMetal.x,ms.edgeLoss.x),
               metalFilm(1,c,ms.film,base.y,ms.physicalMetal,ms.etaMetal.y,ms.kMetal.y,ms.edgeLoss.y),
               metalFilm(2,c,ms.film,base.z,ms.physicalMetal,ms.etaMetal.z,ms.kMetal.z,ms.edgeLoss.z)};
    return fm*ms.conductor*m+fd*((1-m)*ms.dielectric);
}
BR_FN float principledC(float e, float eavg, float f) {
    return 1 + (1-e)/e*f*eavg/(1 - f*(1-eavg));
}
// Exact unpolarized Fresnel reflectance at cosine c in [0, 1] of a dielectric
// with IOR 1.5 seen from outside: 1/2*((g-c)/(g+c))^2*(1+((c(g+c)-1)/(c(g-c)+1))^2)
// with g = sqrt(1.5^2-1+c^2). It is .04 at c = 1 and 1 at c = 0.
BR_FN float principledFresnel(float c) {
    float g = sqrt(1.25f + c*c);
    float a = (g-c)/(g+c), b = (c*(g+c)-1)/(c*(g-c)+1);
    return .5f*a*a*(1 + b*b);
}
// Bilinear LUT read: row 16*roughness, column 16*sqrt(nv), both clamped, entry
// 17*row+col holding E in x, Eavg in y and ED in z. Without compensation
// (single scattering) the diffuse remainder is 1-ED/E and E counts as 1, so
// every C is 1.
BR_FN PrincipledMs principledEnergy(BR_FRAME lut, BR_VEC base, float rough, float nv, bool compensate, bool glossy=false, BR_VEC edgeLoss=BR_VEC{}) {
    float y = 16*(rough > 0 ? rough < 1 ? rough : 1.f : 0.f);
    float x = 16*sqrt(nv > 0 ? nv < 1 ? nv : 1.f : 0.f);
    int r0 = int(y), c0 = int(x);
    r0 = r0 < 15 ? r0 : 15;
    c0 = c0 < 15 ? c0 : 15;
    float ty = y - float(r0), tx = x - float(c0);
    int i = 17*r0 + c0;
    float e = (lut[i].x*(1-tx) + lut[i+1].x*tx)*(1-ty) + (lut[i+17].x*(1-tx) + lut[i+18].x*tx)*ty;
    float eavg = (lut[i].y*(1-tx) + lut[i+1].y*tx)*(1-ty) + (lut[i+17].y*(1-tx) + lut[i+18].y*tx)*ty;
    float ed = (lut[i].z*(1-tx) + lut[i+1].z*tx)*(1-ty) + (lut[i+17].z*(1-tx) + lut[i+18].z*tx)*ty;
    e = e > 1e-6f ? e : 1e-6f;
    if (!compensate) {
        ed /= e;
        e = 1;
    }
    PrincipledMs m = {};
    BR_VEC avg=glossy ? base : base+(BR_VEC{1,1,1}-base)*(1.f/21)-f82Coefficient(base,edgeLoss)*(1.f/126);
    m.conductor = BR_VEC{principledC(e,eavg,avg.x),principledC(e,eavg,avg.y),principledC(e,eavg,avg.z)};
    // br::ggx_energy::DIELECTRIC_FAVG, the cosine-weighted average of Fd.
    m.dielectric = principledC(e, eavg, .0917779593f);
    float rest = 1 - ed*m.dielectric;
    m.energy = e;
    m.transmission = BR_VEC{1.f,1.f,1.f};
    m.diffuse = rest > 0 ? rest < 1 ? rest : 1.f : 0.f;
    return m;
}
BR_FN float coatFresnel(float c, float eta) {
    if (eta == 1.f) return 0.f;
    c = c > 0 ? c < 1 ? c : 1.f : 0.f;
    float g = sqrt(eta*eta-1+c*c);
    float a = (g-c)/(g+c), b = (c*(g+c)-1)/(c*(g-c)+1);
    return .5f*a*a*(1+b*b);
}
BR_FN float coatChannel(BR_VEC rgb, float channel) {
    float v = channel == 1 ? rgb.x : channel == 2 ? rgb.y : channel == 3 ? rgb.z :
              dot(rgb,BR_VEC{.2126f,.7152f,.0722f});
    return v < 0 ? 0.f : v > 1 ? 1.f : v;
}
// See br::coat::Coat and Bsdf::with_coat. The dielectric reflection is
// white. Only the lower layers see the tint of the refracted path.
BR_FN PrincipledMs principledCoat(PrincipledMs m, BR_FRAME coat, BR_FRAME table, float nv, float w, float r) {
    nv = nv > 0 ? nv < 1 ? nv : 1.f : 0.f;
    if (coat[0].w != 0) { m.dielectric = 0; m.diffuse = 1; }
    if (w == 0) return m;
    float eta = coat[0].z;
    float x = 32*sqrt(nv);
    int i = x < 32 ? int(x) : 31;
    float t = x-float(i);
    bool delta = r*r*r*r <= 2e-10f;
    // Row 0 is constant. Rows 1 through 65 interpolate mapped roughness.
    float y = 64*r;
    int row = y < 64 ? int(y) : 63;
    bool mapped = coat[2].y != 0;
    int a = i + (mapped ? 33*(row+1) : 0);
    float f = delta ? coatFresnel(nv,eta) : table[a].x*(1-t)+table[a+1].x*t;
    float c = delta ? 1.f : table[a].y*(1-t)+table[a+1].y*t;
    if (mapped && !delta) {
        float u = y-float(row);
        f = f*(1-u) + (table[a+33].x*(1-t)+table[a+34].x*t)*u;
        c = c*(1-u) + (table[a+33].y*(1-t)+table[a+34].y*t)*u;
    }
    float g = eta*eta-1+nv*nv;
    float depth = eta/sqrt(g > 1e-12f ? g : 1e-12f);
    BR_VEC tint = BR_VEC{pow(coat[1].x,depth),pow(coat[1].y,depth),pow(coat[1].z,depth)};
    m.transmission = BR_VEC{1.f,1.f,1.f}*(1-w)+tint*(w*(1-f));
    m.coatIor = eta;
    m.coatA2 = delta ? 0.f : r*r*r*r;
    m.coatScale = w*c;
    m.coatAlbedo = w*f;
    m.coatProb = eta == 1.f ? 0.f : w*f < .1f ? .1f : w*f > .9f ? .9f : w*f;
    return m;
}
BR_FN float specProbability(float metallic, PrincipledMs ms) {
    if (ms.graphIor>0) return 1;
    if (ms.sheen>0) return 0;
    return ms.dielectric == 0 ? metallic : .5f+.5f*metallic;
}
// Evaluate sin²(theta) via a cross product. For nearly smooth coats,
// float precision can round n.h to one across an entire highlight.
BR_FN float coatD(float a2, BR_VEC n, BR_VEC h, float nh) {
    BR_VEC tangent = cross(n,h);
    float k = dot(tangent,tangent) + a2*nh*nh;
    return a2/(3.14159265f*k*k);
}
BR_FN float principledD(float a2, float c) {
    float k = c*c*(a2-1) + 1;
    return a2/(3.14159265f*k*k);
}
// As in Bsdf::diffuse_share, condition the Cycles closure choice on the
// outgoing direction, using its albedo weights and visible-normal GGX PDF.
BR_FN float principledWorldVisibility(int flags, BR_VEC base, float metallic, float a2,
                                       BR_VEC n, BR_VEC wo, BR_VEC wi, PrincipledMs ms) {
    if (ms.sheen>0) return worldVisibility(flags,32);
    if (ms.graphIor>0) return worldVisibility(flags,64);
    bool noDiffuse = (flags & 32) != 0, noGlossy = (flags & 64) != 0;
    if (noDiffuse == noGlossy || (a2 == 0 && ms.coatScale == 0)) return worldVisibility(flags, 32);
    float nv = dot(n,wo);
    nv = nv > 0 ? nv < 1 ? nv : 1.f : 0.f;
    float s = 1-nv;
    BR_VEC metal = conductorReflectance(base,s,ms)*ms.conductor;
    float glossy = metallic*(metal.x+metal.y+metal.z)/3*ms.energy + (1-metallic)*(1-ms.diffuse);
    float diffuse = (1-metallic)*(base.x+base.y+base.z)/3*ms.diffuse;
    BR_VEC h = wo+wi;
    float nh = dot(n,h)/sqrt(dot(h,h));
    nh = nh > 0 ? nh < 1 ? nh : 1.f : 0.f;
    float ggx = a2 == 0 ? 0.f : principledD(a2,nh)/(2*(nv + sqrt(a2+(1-a2)*nv*nv)));
    float pd = diffuse*dot(n,wi)*.318309886f;
    float pg = glossy*ggx;
    if (ms.coatScale > 0) {
        float tr = (ms.transmission.x+ms.transmission.y+ms.transmission.z)/3;
        pd *= tr;
        pg *= tr;
        float a = ms.coatA2;
        if (a > 0) pg += ms.coatAlbedo*coatD(a,n,BR_NORM(h),nh)/(2*(nv+sqrt(a+(1-a)*nv*nv)));
    }
    float share = pd > 0 ? pd/(pd+pg) : 0.f;
    return noGlossy ? share : 1-share;
}
BR_FN BR_VEC dielectricRGB(float f, PrincipledMs ms) {
    BR_VEC white={1,1,1};
    if(ms.graphIor<=0) return white*f;
    float a=(ms.graphIor-1)/(ms.graphIor+1), f0=a*a;
    float s=f<=f0 ? 0.f : f>=1 ? 1.f : (f-f0)/(1-f0);
    return (white-ms.edgeLoss)*(f0*(1-s))+white*s;
}
BR_FN float principledEllipse(BR_VEC n, BR_VEC w, BR_VEC t, float aspect) {
    float x=dot(t,w)*aspect, y=dot(cross(n,t),w)/aspect;
    return x*x+y*y;
}
// Hair replaces every other lobe. Its f includes the cosine.
BR_FN Principled hairPrincipled(Hair hair, BR_VEC wo, BR_VEC wi) {
    HairValue value = hairEval(hair,wo,wi);
    Principled r;
    r.f = value.f;
    r.pdf = value.pdf;
    return r;
}
// f (without the cosine) and the mixture pdf of wi. pdf 0 marks an invalid wi.
BR_FN Principled principledEval(BR_VEC base, float metallic, float a2, BR_VEC n, BR_VEC wo, BR_VEC wi, BR_MS_PARAM ms) {
    if(ms.hair.kind) return hairPrincipled(ms.hair,wo,wi);
    Principled r;
    r.f = BR_VEC{0.f, 0.f, 0.f};
    r.pdf = 0;
    float ci = dot(n,wi), co = dot(n,wo);
    BR_VEC hv = wo + wi;
    float l2 = dot(hv,hv);
    // wo == -wi (only reachable when wo is below n) has no half vector: invalid.
    if (!(ci > 0) || !(l2 > 1e-20f)) return r;
    co = co > 0 ? co : 0.f;
    BR_VEC h = hv*(1/sqrt(l2));
    float voh = dot(wo,h), ch = dot(n,h);
    float s = 1-(voh > 0 ? voh < 1 ? voh : 1.f : 0.f);
    if (ms.sheen>0) {
        float a=sheenLookup(0,co,ms.sheen), b=sheenLookup(1,co,ms.sheen);
        BR_VEC tangent=wo-n*co;
        float t2=dot(tangent,tangent);
        float x=t2>1e-14f ? dot(tangent,wi)/sqrt(t2) : 0;
        float y2=1-ci*ci-x*x;
        float q=a/((a*x+b*ci)*(a*x+b*ci)+a*a*(y2>0 ? y2 : 0.f)+ci*ci);
        r.f=base*(.318309886f*q*q);
        r.pdf=ci*.318309886f;
        return r;
    }
    float fd = ms.graphIor>0 ? coatFresnel(1-s,ms.graphIor) : principledFresnel(1-s);
    BR_VEC Fm = conductorReflectance(base,s,ms);
    r.f = base*((1-metallic)*ms.diffuse*.318309886f);
    if(ms.film.x>0) r.f=base*(BR_VEC{1,1,1}-iridescence(co,ms.film,BR_VEC{1,1,1}*ms.film.z))*((1-metallic)*.318309886f);
    float ps = specProbability(metallic,ms);
    r.pdf = (1-ps)*ci*.318309886f;
    // a2=0 marks a delta lobe. Only the diffuse component has a solid-angle density.
    if (a2 > 0 && ch > 0 && voh > 0) {
        float D = principledD(a2, ch);
        if (ms.aspect>0 && ms.aspect!=1) {
            float b=principledEllipse(n,h,ms.tangent,ms.aspect)+a2*ch*ch;
            D=a2/(3.14159265f*b*b);
        }
        if (co > 0) {
            BR_VEC Fc = Fm*ms.conductor*metallic + dielectricRGB(fd,ms)*((1-metallic)*ms.dielectric);
            if(ms.film.x>0) Fc=filmSpecular(voh,base,metallic,ms);
            float k = ci*sqrt(a2 + (1-a2)*co*co) + co*sqrt(a2 + (1-a2)*ci*ci);
            if (ms.aspect>0 && ms.aspect!=1) {
                k=ci*sqrt(a2*principledEllipse(n,wo,ms.tangent,1/ms.aspect)+co*co)
                 +co*sqrt(a2*principledEllipse(n,wi,ms.tangent,1/ms.aspect)+ci*ci);
            }
            if(ms.ashikhmin) {
                float a=ms.aspect>0 ? ms.aspect : 1.f;
                float nx=2*a*a/a2-2, ny=2/(a*a*a2)-2;
                nx=nx>0 ? nx : 0.f; ny=ny>0 ? ny : 0.f;
                float hx=dot(h,ms.tangent),hy=dot(h,cross(n,ms.tangent));
                float e=a==1 ? nx : (nx*hx*hx+ny*hy*hy)/(1-ch*ch>1e-12f ? 1-ch*ch : 1e-12f);
                float den=voh*(co>ci ? co : ci);
                r.f=r.f+Fc*(sqrt((nx+1)*(ny+1))*pow(ch<1 ? ch : 1.f,e)*.03978873577f/(den>1e-6f ? den : 1e-6f));
            } else if(ms.beckmann) {
                float s2=dot(cross(n,h),cross(n,h));
                float av=sqrt(a2), al=av;
                if(ms.aspect>0 && ms.aspect!=1) {
                    s2=principledEllipse(n,h,ms.tangent,ms.aspect);
                    av=sqrt(a2*principledEllipse(n,wo,ms.tangent,1/ms.aspect)/(1-co*co+1e-7f));
                    al=sqrt(a2*principledEllipse(n,wi,ms.tangent,1/ms.aspect)/(1-ci*ci+1e-7f));
                }
                float db=exp(-s2/(a2*ch*ch))*.318309886f/(a2*ch*ch*ch*ch);
                float g=1/(1+beckmannLambda(co,av)+beckmannLambda(ci,al));
                r.f=r.f+Fc*(.25f*db*g/(co*ci));
            } else r.f = r.f + Fc*(.5f*D/k);
        }
        r.pdf += ps*D*ch/(4*voh);
    }
    if (ms.coatScale > 0) {
        r.f = r.f*ms.transmission;
        r.pdf *= 1-ms.coatProb;
        float a = ms.coatA2;
        if (a > 0 && ch > 0 && voh > 0 && co > 0) {
            float D = coatD(a,n,h,ch);
            float k = ci*sqrt(a+(1-a)*co*co) + co*sqrt(a+(1-a)*ci*ci);
            r.f = r.f + BR_VEC{1.f,1.f,1.f}*(ms.coatScale*coatFresnel(voh,ms.coatIor)*.5f*D/k);
            r.pdf += ms.coatProb*D*ch/(4*voh);
        }
    }
    return r;
}
// Cycles makes GGX singular (a perfect mirror, no eval) when alpha_x*alpha_y <= 2e-10, that is
// roughness^4 <= 2e-10. Suns on such a surface (principled.rs Bsdf::mirror): the reflectance of the
// mirror direction, the Fresnel above at v.h = n.v = co with its compensation, while light sampling
// keeps only the Lambert lobe base*(1-metallic)*ms.diffuse/pi.
// kernel/closure/bsdf_util.h ensure_valid_specular_reflection (render.rs valid_specular_normal): rotate n
// toward ng, which faces the view i, until the mirror reflection of i clears the surface.
BR_FN BR_VEC validSpecularNormal(BR_VEC ng, BR_VEC i, BR_VEC n) {
    BR_VEC r=n*(2*dot(n,i))-i;
    float iz=dot(i,ng), threshold=.9f*iz<.01f ? .9f*iz : .01f;
    if(dot(ng,r)>=threshold) return n;
    BR_VEC x=n-ng*dot(n,ng);
    x=dot(x,x)>0 ? x*(1/sqrt(dot(x,x))) : n;
    float ix=dot(i,x), a=ix*ix+iz*iz, b=2*(a+iz*threshold), c=(threshold+iz)*(threshold+iz);
    float disc=b*b-4*a*c, root=disc>0 ? sqrt(disc) : 0.f;
    float nz2=ix<0 ? .25f*(b+root)/a : .25f*(b-root)/a;
    float nx2=1-nz2;
    return x*sqrt(nx2>0 ? nx2 : 0.f)+ng*sqrt(nz2>0 ? nz2 : 0.f);
}
BR_FN bool principledSingular(float rough) { return rough*rough*rough*rough <= 2e-10f; }
BR_FN BR_VEC principledMirror(BR_VEC base, float metallic, float co, PrincipledMs ms) {
    float s = 1-(co > 0 ? co < 1 ? co : 1.f : 0.f);
    BR_VEC Fm = conductorReflectance(base,s,ms);
    if(ms.film.x>0) return filmSpecular(co,base,metallic,ms);
    if (ms.graphIor>0) return dielectricRGB(coatFresnel(co,ms.graphIor),ms);
    return Fm*ms.conductor*metallic + BR_VEC{1.f, 1.f, 1.f}*((1-metallic)*principledFresnel(1-s)*ms.dielectric);
}
struct PrincipledPick { float a2, u, ps; bool coat, diffuse; };
BR_FN PrincipledPick principledPick(float metallic, float a2, PrincipledMs ms, float u) {
    PrincipledPick p;
    p.coat = u < ms.coatProb;
    p.a2 = p.coat ? ms.coatA2 : a2;
    p.u = p.coat ? u/ms.coatProb : (u-ms.coatProb)/(1-ms.coatProb);
    if (p.u >= 1.f) p.u = .99999994f;
    p.ps = p.coat ? 1.f : specProbability(metallic,ms);
    p.diffuse = !(p.u < p.ps);
    return p;
}
BR_FN BR_VEC principledDelta(BR_VEC base, float metallic, float co, PrincipledMs ms, PrincipledPick p) {
    if (p.coat) return BR_VEC{1.f,1.f,1.f}*(ms.coatScale*coatFresnel(co,ms.coatIor)/ms.coatProb);
    return principledMirror(base,metallic,co,ms)*ms.transmission*(1.f/((1-ms.coatProb)*p.ps));
}
// Sampled direction for uniforms (u, v), in the frame tu, tv, n. u picks the
// lobe and is remapped to the azimuth, v drives the polar angle. Returns 0 when
// the GGX half vector faces away from wo; callers reject wi via principledEval.
BR_FN BR_VEC principledSample(PrincipledPick p, BR_VEC n, BR_VEC tu, BR_VEC tv, BR_VEC wo, float v, PrincipledMs ms) {
    float ps = p.ps, u = p.u, a2 = p.a2;
    bool spec = !p.diffuse;
    u = spec ? u/ps : (u-ps)/(1-ps);
    float phi = 6.28318530718f*u, c = cos(phi), sn = sin(phi);
    if (spec) {
        float ct2, st;
        if (p.coat) {
            float st2 = a2*v/((1-v)+a2*v);
            st = sqrt(st2);
            ct2 = 1-st2;
        } else {
            ct2 = (1-v)/(1 + (a2-1)*v);
            st = sqrt(1-ct2 > 0 ? 1-ct2 : 0.f);
        }
        BR_VEC h = BR_NORM(tu*(st*c) + tv*(st*sn) + n*sqrt(ct2));
        if (!p.coat && ms.aspect>0 && ms.aspect!=1)
            h=BR_NORM(ms.tangent*(st*c/ms.aspect)+cross(n,ms.tangent)*(st*sn*ms.aspect)+n*sqrt(ct2));
        float voh = dot(wo,h);
        if (!(voh > 0)) return BR_VEC{0.f, 0.f, 0.f};
        return BR_NORM(h*(2*voh) - wo);
    }
    float r = sqrt(v);
    return BR_NORM(tu*(r*c) + tv*(r*sn) + n*sqrt(1-v > 0 ? 1-v : 0.f));
}
// A phase ray reaching a metallic receiver can reflect back through
// scattering media. Use the same GGX proposal as a camera-path bounce.
struct VolumeReflection { BR_VEC wi, weight; };
BR_FN VolumeReflection phaseReflection(BR_FRAME lut, BR_VEC base, BR_VEC n, BR_VEC wo,
                                        float rough, bool multi, float u,float v) {
    float co=dot(n,wo);
    PrincipledMs ms=principledEnergy(lut,base,rough,co,multi);
    float alpha=rough*rough>.01f ? rough*rough : .01f;
    float a2=principledSingular(rough) ? 0.f : alpha*alpha;
    PrincipledPick pick=principledPick(1.f,a2,ms,u);
    VolumeReflection result={};
    if(a2==0) {
        result.wi=BR_NORM(n*(2*co)-wo);
        result.weight=principledDelta(base,1.f,co,ms,pick);
    } else {
        BR_VEC up=fabs(n.x)>.8f ? BR_VEC{0.f,1.f,0.f} : BR_VEC{1.f,0.f,0.f};
        BR_VEC t=BR_NORM(cross(n,up));
        result.wi=principledSample(pick,n,t,cross(n,t),wo,v,ms);
        Principled e=principledEval(base,1.f,a2,n,wo,result.wi,ms);
        if(e.pdf>0) result.weight=e.f*(dot(n,result.wi)/e.pdf);
    }
    return result;
}
)
