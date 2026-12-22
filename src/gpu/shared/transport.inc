// Shared CUDA / Metal path transitions. The closure evaluator, emitter and
// integrator use the same ShaderPath. A null crossing leaves its event intact.
BR_SHADER(
// Serialized Pass discriminants in camera[4].z. camera[0].w still selects
// radiance, coverage, depth or a denoising guide in the existing kernels.
enum FilmPass {
    FILM_ALPHA=1, FILM_NORMAL=3, FILM_MATTE=7, FILM_MATTE_ALPHA=8,
    FILM_REFERENCE=9, FILM_BACKGROUND=10, FILM_DIRECT=13
};
// Clamp before summing without applying the common path factors twice.
BR_FN BR_VEC volumeClamp(BR_VEC value,BR_VEC weight,float cap) {
    if(!(cap>0)) return value;
    BR_VEC c=value*weight;
    float sum=fabs(c.x)+fabs(c.y)+fabs(c.z);
    return sum>3*cap ? value*(3*cap/sum) : value;
}
BR_FN float filmMeanRGB(BR_VEC w) {
    BR_VEC scale={1.f/3,1.f/3,1.f/3};
    return dot(w,scale);
}
// Direct-light masks share the conditional lobe probabilities of world
// visibility. A Lambert closure has no specular share.
BR_FN int excludedLights(BR_FRAME data,int triangle) {
    return (int(data[5].z)&4096) ? int(data[BR_BITS(data[3].w)-1-triangle].x)<<4 : 0;
}
BR_FN int shadowGroup(BR_FRAME lamp) {
    int n=(lampFlags(lamp)>>20)&7;
    return n ? 1<<(n-1) : 0;
}
BR_FN int unblocked(BR_FRAME data,int i) {
    return i>=0 && (int(data[5].z)&4096) ? int(data[BR_BITS(data[3].w)-1-i].y) : 0;
}
BR_FN int emitterGroup(BR_FRAME data,int i) {
    return i>=0 && (int(data[5].z)&4096) ? int(data[BR_BITS(data[3].w)-1-i].z) : 0;
}
// Ray kinds: 1 camera, 2 diffuse or 4 glossy, plus 8 after transmission. Cycles tests a
// transmitted ray against transmission visibility only (path_state_ray_visibility).
// -1: full holdout, 0: keep this surface, 1: continue through it, 2: the sample scatters at a
// surface below the Alpha Threshold (kernel/film/data_passes.h): its first-sample depth stays
// there and it writes no normal. u picks the transparent closure with its weight.
struct FilmDataHit { int action; BR_VEC weight; };
BR_FN FilmDataHit filmDataHit(BR_FRAME data, BR_FRAME corners, int ntri, int h, float2 uv,
                      BR_VEC p, BR_VEC d, float dp, ShaderPath path, float threshold, int crossings, float u) {
    if(!(int(data[5].z)&1024)) return FilmDataHit{0,{}};
    auto entry=data[BR_BITS(data[0].w)+ntri+h];
    int code=BR_BITS(entry.x);
    if(!code) return FilmDataHit{0,{}};
    BR_VEC zero={};
    ShaderSurface lobe=shaderSurface(data+code,data+BR_BITS(data[4].w),corners,BR_BITS(entry.y),
        uv,p,shaderContext(data+6+4*h,corners,BR_BITS(entry.y),uv,d,dp,path),zero,-1,0,zero,u,true,true);
    if(lobe.holdout.x==1 && lobe.holdout.y==1 && lobe.holdout.z==1) return FilmDataHit{-1,{}};
    float transparency=filmMeanRGB(lobe.transparent);
    BR_VEC t=lobe.transparent;
    float alpha=filmMeanRGB(BR_VEC{lower(higher(1-t.x,0),1),lower(higher(1-t.y,0),1),lower(higher(1-t.z,0),1)});
    if(alpha<threshold) {
        if(crossings+1>=int(fabs(entry.w))) return FilmDataHit{-1,{}};
        float probability=lobe.dataWeight>0 ? transparency/lobe.dataWeight : transparency;
        bool pass=lobe.dataWeight>0 ? u>=1-probability :
            (int(data[code+3].w)>0 ? lobe.crossing : u<transparency);
        if(!pass) return FilmDataHit{2,{}};
        return FilmDataHit{1,lobe.transparent*(1.f/probability)};
    }
    return FilmDataHit{0,{}};
}
BR_FN float volumeSheet(BR_FRAME data,int ntri,int h) {
    if(h<0 || !(int(data[5].z)&1024)) return 0;
    return higher(0,-data[BR_BITS(data[0].w)+ntri+h].z);
}
BR_FN int filmRole(BR_FRAME data,int i) {
    return i>=0 && (int(data[5].z)&4096) ? int(data[BR_BITS(data[3].w)-1-i].w)&48 : 0;
}
BR_FN bool rayHidden(BR_FRAME data,int i,int kind) {
    if (i>=0 && (kind&16) && filmRole(data,i)!=16) return true;
    if(!(i>=0 && (int(data[5].z)&4096))) return false;
    int flags=int(data[BR_BITS(data[3].w)-1-i].w);
    // Cycles path_state_ray_visibility: a transmitted ray tests transmission visibility only.
    return (kind&8) ? (flags&8)!=0 : (flags&kind&71)!=0;
}
BR_FN bool cameraHidden(BR_FRAME data,int i) {
    return rayHidden(data,i,1);
}
BR_FN float lampVisibility(int hidden, bool principled, BR_VEC base, float metallic, float a2,
                           BR_VEC n, BR_VEC wo, BR_VEC wi, PrincipledMs ms) {
    if (!principled || (hidden&5)==0 || (hidden&5)==5) return hidden&4 ? 0.f : 1.f;
    return principledWorldVisibility((hidden&4 ? 32 : 0)|(hidden&1 ? 64 : 0),base,metallic,a2,n,wo,wi,ms);
}
// Area proposal transformed to solid angle. A BSDF hit uses its
// complementary power weight. Delta and visibility-masked lamps use NEE.
BR_FN float localLightWeight(BR_FRAME light, float projection, BR_VEC wi, float dist, float pdf) {
    if (!finiteLight(light) || (lampFlags(light)&5)) return 1;
    float projected;
    if (light[0].w==0 || light[0].w==3) {
        projected=3.14159265359f*diskRadius(light)*diskRadius(light)*projection;
    } else {
        BR_VEC normal=cross(BR_GET(light[2]),BR_GET(light[3]));
        float area=sqrt(dot(normal,normal))*(light[0].w==2 ? .785398163397f : 1.f);
        float facing=dot(BR_GET(light[4]),wi);
        projected=area*facing*spreadRatio(light,dist*facing,area);
    }
    float r=pdf*projected/(dist*dist);
    return 1.f/(1.f+r*r);
}
BR_FN bool scatterAllowed(ShaderPath p, int d, int g, int t) {
    return p.diffuse<=d && p.glossy<=g && p.transmission<=t;
}
BR_FN ShaderPath advancePath(ShaderPath p, bool diffuse, bool reflected) {
    ++p.depth;
    p.singular=false;
    p.fromDiffuse=diffuse;
    p.transmitted=!diffuse && !reflected;
    if(diffuse) ++p.diffuse;
    else if(reflected) ++p.glossy;
    else ++p.transmission;
    return p;
}
// Like Cycles, sampled light evaluation and shadow traversal see the
// next depth while retaining the parent event counters.
BR_FN ShaderPath lightPath(ShaderPath p, int crossings, float distance, bool shadow) {
    ++p.depth;
    p.transparent=crossings;
    p.distance=distance;
    p.shadow=shadow;
    p.sampled=!shadow;
    return p;
}
BR_FN ShaderPath filterPath(ShaderPath p,int crossings,float distance,bool phase) {
    p=lightPath(p,crossings,distance,true);
    if(phase) {
        p.shadow=false;
        p.volume=true;
        p.singular=false;
    }
    return p;
}
BR_FN unsigned crossBoundary(unsigned mask, float slot, bool enter) {
    if(slot<=0) return mask;
    unsigned bit=1u<<(int(slot)-1);
    return enter ? mask|bit : mask&~bit;
}
BR_FN bool mediumActive(BR_FRAME m, unsigned mask, int kind) {
    int hidden=int(m[5].x)&63;
    if ((hidden&kind&~8) && (!(kind&8) || (hidden&8))) return false;
    if(m[4].x==0) return true;
    return (mask & (1u<<(int(m[4].x)-1)))!=0;
}
BR_FN float continuation(BR_VEC w) {
    float m=higher(fabs(w.x),higher(fabs(w.y),fabs(w.z)));
    return sqrt(lower(1.f,higher(m,0.f)));
}
)
