// SPDX-License-Identifier: MIT AND Apache-2.0
// SPDX-FileCopyrightText: 2011-2022 Blender Foundation
// SPDX-FileCopyrightText: 2024 Blender Foundation (Gabor)
// SPDX-FileCopyrightText: 2013 Inigo Quilez (Voronoi, MIT)
// Modified for br. See THIRD_PARTY_NOTICES.md for upstream terms.
#ifdef __CUDACC__
#define BR_LOCAL
#else
#define BR_LOCAL thread
#endif
BR_SHADER(
BR_FN unsigned shaderRot(unsigned v, int k) { return (v << k) | (v >> (32-k)); }
BR_FN unsigned shaderHash(unsigned x, unsigned y, unsigned z, unsigned w, int n) {
    unsigned seed = 0xdeadbeefu + 13u + 4u*n;
    unsigned a = seed + x, b = seed + (n>1 ? y : 0u), c = seed + (n>2 ? z : 0u);
    if (n==4) {
        const int mixSteps[6] = {4,6,8,16,19,4};
        for (int i=0; i<6; ++i) {
            unsigned t = (a-c) ^ shaderRot(c,mixSteps[i]);
            a=b; b=c+b; c=t;
        }
        a+=w;
    }
    const int steps[7] = {14,11,25,16,4,14,24};
    for (int i=0; i<7; ++i) {
        unsigned t = (c^b) - shaderRot(b,steps[i]);
        c=a; a=b; b=t;
    }
    return b;
}
)
#include "pattern.inc"
// Fractal recurrences adapted from Blender Cycles kernel/svm/fractal_noise.h,
// noisetex.h, wave.h, gabor.h and voronoi.h (Blender Foundation, Apache-2.0).
BR_SHADER(
struct NoisePoint { BR_VEC p; float w; };
BR_FN int noiseDimensions(int mode) {
    int code=mode>>4;
    return code==0 ? 3 : code==1 ? 1 : code==2 ? 2 : 4;
}
BR_FN float procPerlin(NoisePoint v,int n) {
    if (n==3) return perlin3(shaderCoord(v.p.x),shaderCoord(v.p.y),shaderCoord(v.p.z));
    float p[4]={v.p.x,v.p.y,v.p.z,v.w};
    float frac[4],fade[4];
    for (int i=0;i<n;++i) {
        p[i]=noiseCoord(shaderCoord(p[i]));
        frac[i]=p[i]-floor(p[i]);
        fade[i]=fade3(frac[i]);
    }
    float sum=0;
    for (int corner=0;corner<(1<<n);++corner) {
        float weight=1;
        unsigned cell[4]={};
        float q[4]={};
        for (int i=0;i<n;++i) {
            int bit=(corner>>i)&1;
            weight*=bit==1 ? fade[i] : 1-fade[i];
            cell[i]=unsigned(int(floor(p[i]))+bit);
            q[i]=frac[i]-bit;
        }
        int h=int(shaderHash(cell[0],cell[1],cell[2],cell[3],n)&31u);
        float x=q[0],y=q[1],z=q[2],w=q[3];
        float grad;
        if (n==1) grad=((h&8)?-1:1)*(1+(h&7))*x;
        else if (n==2) grad=((h&1)?-1:1)*((h&4)?y:x)+((h&2)?-2:2)*((h&4)?x:y);
        else grad=((h&1)?-1:1)*(h<24?x:y)+((h&2)?-1:1)*(h<16?y:z)+((h&4)?-1:1)*(h<8?z:w);
        sum+=weight*grad;
    }
    return sum*(n==1?0.25f:n==2?0.6616f:0.8344f);
}
BR_FN NoisePoint procOffset(NoisePoint p,float seed,int n) {
    BR_VEC q={100+100*patternHash(seed,0,0,0,n==1?1:2),100+100*patternHash(seed,1,0,0,2),
              100+100*patternHash(seed,2,0,0,2)};
    return {p.p+q,p.w+(100+100*patternHash(seed,3,0,0,2))};
}
BR_FN float fractalNoise(NoisePoint p, int mode, float detail, float rough, float lac, float bias, float gain) {
    detail=lower(higher(detail,0),15);
    int kind=mode&7;
    float sum=kind==1 ? 1 : 0, amp=1, weight=1, total=0;
    for (int i=0;i<=int(ceil(detail));++i) {
        float fraction=i>detail ? detail-floor(detail) : 1;
        float t=procPerlin(p,noiseDimensions(mode));
        if (kind==1) sum*=1+fraction*amp*t;
        else if (kind==2) {
            if (fraction<1) break;
            float ridge=bias-fabs(t);
            weight*=ridge*ridge;
            sum+=weight*amp;
            weight=shaderUnit(weight*gain);
        } else if (kind==3) {
            if (weight<=0.001f) break;
            float signal=(bias+t)*amp;
            weight=lower(weight,1);
            sum+=fraction*weight*signal;
            weight*=gain*signal;
        } else if (kind==4) sum+=fraction*(bias+t)*amp*(i==0?1:sum);
        else {
            if (fraction<1 && (mode&8)) {
                float x=sum/total;
                return 0.5f+0.5f*(x+fraction*((sum+t*amp)/(total+amp)-x));
            }
            sum+=t*amp*fraction;
            total+=amp;
        }
        amp*=higher(rough,0);
        p.p=p.p*lac;
        p.w*=lac;
    }
    return (kind==0 && (mode&8)) ? 0.5f+0.5f*sum/total : sum;
}
BR_FN BR_VEC procNoise(BR_VEC p,bool rgb,int mode,BR_LOCAL const float *a) {
    int n=noiseDimensions(mode);
    NoisePoint q={p,shaderCoord(a[10]*a[3])};
    if (a[9]!=0) {
        BR_VEC d={procPerlin(procOffset(q,0,n),n),n>1?procPerlin(procOffset(q,1,n),n):0,
                  n>2?procPerlin(procOffset(q,2,n),n):0};
        if (n==4) q.w+=a[9]*procPerlin(procOffset(q,3,n),n);
        q.p=q.p+d*a[9];
    }
    float r=fractalNoise(q,mode,a[4],a[5],a[6],a[7],a[8]);
    if (!rgb) return {r,r,r};
    return {r,fractalNoise(procOffset(q,float(n),n),mode,a[4],a[5],a[6],a[7],a[8]),
              fractalNoise(procOffset(q,float(n+1),n),mode,a[4],a[5],a[6],a[7],a[8])};
}
)
#ifdef __CUDACC__
#define BR_WAVE_SINE(n) (0.5f-0.5f*cos(n))
#else
BR_SHADER(
BR_FN float waveSine(float n) {
    // Near a minimum, even a one-ulp cosine error changes Divide by a
    // large factor. Evaluate the half angle, then reproduce the rounding
    // of (1 - float(cos(n))) / 2 for cosine in [0.5, 1].
    float s=precise::sin(0.5f*n);
    return fabs(s)<0.5f ? rint(33554432.f*s*s)*0x1p-25f : 0.5f-0.5f*precise::cos(n);
}
)
#define BR_WAVE_SINE(n) waveSine(n)
#endif
BR_SHADER(
BR_FN float procWave(BR_VEC p,int mode,BR_LOCAL const float *a) {
    BR_VEC eps={1e-6f,1e-6f,1e-6f};
    p=(p+eps)*0.999999f;
    int axis=mode&3;
    float n;
    if (mode&4) {
        BR_VEC q={axis==0?0:p.x,axis==1?0:p.y,axis==2?0:p.z};
        n=sqrt(dot(q,q))*20;
    } else n=axis==3 ? (p.x+p.y+p.z)*10 : (axis==0?p.x:axis==1?p.y:p.z)*20;
    n+=a[8];
    if (a[4]!=0) n+=a[4]*(fractalNoise({p*a[6],0},8,a[5],a[7],2,0,0)*2-1);
    float t=n/6.283185307179586f;
    return (mode>>3)==1 ? t-floor(t) : (mode>>3)==2 ? 2*fabs(t-floor(t+0.5f)) : BR_WAVE_SINE(n);
}
BR_FN float gaborSeed(BR_VEC cell,float seed,bool volume) {
    return volume ? patternHash(cell.x,cell.y,cell.z,seed,4) : patternHash(cell.x,cell.y,seed,0,3);
}
BR_FN float gaborSecond(BR_VEC cell,float seed,bool volume) {
    return volume ? patternHash(cell.z,cell.x,seed,cell.y,4) : patternHash(seed,cell.x,cell.y,0,3);
}
BR_FN BR_VEC procGabor(BR_VEC p,bool volume,BR_LOCAL const float *a) {
    const float pi=3.141592653589793f;
    float freq=higher(a[4],0.001f), isotropy=1-shaderUnit(a[5]);
    BR_VEC axis={a[6],a[7],a[8]};
    float inclination=acos(lower(1,higher(-1,axis.z/higher(sqrt(dot(axis,axis)),1e-15f))));
    float azimuth=atan2(axis.y,axis.x);
    float re=0, im=0;
    int zmax=volume?1:0;
    BR_VEC base={floor(p.x),floor(p.y),floor(p.z)};
    for (int z=-zmax;z<=zmax;++z) for (int y=-1;y<=1;++y) for (int x=-1;x<=1;++x) {
        BR_VEC delta={float(x),float(y),float(z)};
        BR_VEC cell=base+delta;
        for (int i=0;i<8;++i) {
            float s=float(i*3);
            BR_VEC center={gaborSeed(cell,s+1,volume),gaborSecond(cell,s+1,volume),
                           volume?patternHash(s+1,cell.z,cell.y,cell.x,4):0};
            BR_VEC q=p-base-delta-center;
            if (!volume) q.z=0;
            float r2=dot(q,q);
            if (r2>=1) continue;
            float angle;
            if (volume) {
                float theta=inclination+pi*isotropy*gaborSeed(cell,s,true);
                float phi=azimuth+pi*isotropy*gaborSecond(cell,s,true);
                BR_VEC dir={sin(theta)*cos(phi),sin(theta)*sin(phi),cos(theta)};
                angle=dot(q,dir);
            } else {
                float theta=axis.x+pi*isotropy*(gaborSeed(cell,s,false)-0.5f);
                angle=q.x*cos(theta)+q.y*sin(theta);
            }
            angle*=2*pi*freq;
            float weight=gaborSeed(cell,s+2,volume)<0.5f?-1:1;
            float envelope=weight*exp(-pi*r2)*(0.5f+0.5f*cos(pi*r2));
            re+=envelope*cos(angle);
            im+=envelope*sin(angle);
        }
    }
    float norm=volume?6*0.8408964f:6;
    return {0.5f+0.5f*im/norm,(atan2(im,re)+pi)/(2*pi),sqrt(re*re+im*im)/norm};
}
)
BR_SHADER(
BR_FN NoisePoint voronoiRandom(BR_VEC cell,float fourth,int dims) {
    if (dims==1) return {{patternHash(cell.x,0,0,0,1),patternHash(cell.x,1,0,0,2),
                         patternHash(cell.x,2,0,0,2)},0};
    bool volume=dims>=3;
    unsigned w=unsigned(int(fourth))*1664525u+1013904223u;
    unsigned x=unsigned(int(cell.x))*1664525u+1013904223u;
    unsigned y=unsigned(int(cell.y))*1664525u+1013904223u;
    unsigned z=unsigned(int(cell.z))*1664525u+1013904223u;
    for (int round=0;round<2;++round) {
        if (round==1) {
            x^=unsigned(int(x)>>16);
            y^=unsigned(int(y)>>16);
            z^=unsigned(int(z)>>16);
            w^=unsigned(int(w)>>16);
        }
        if (dims==4) {
            x+=y*w;
            y+=z*x;
            z+=x*y;
            w+=y*z;
            continue;
        }
        unsigned k=volume ? z : 1664525u;
        x+=y*k;
        y+=x*k;
        if (volume) z+=x*y;
    }
    return {{float(x&0x7fffffffu)/2147483648.f,float(y&0x7fffffffu)/2147483648.f,
             float(z&0x7fffffffu)/2147483648.f},float(w&0x7fffffffu)/2147483648.f};
}
BR_FN float voronoiDistance(BR_VEC q,float fourth,int metric,float e) {
    float x=fabs(q.x),y=fabs(q.y),z=fabs(q.z),w=fabs(fourth);
    if (metric==1) return x+y+z+w;
    if (metric==2) return higher(higher(x,y),higher(z,w));
    if (metric==3) return pow(pow(x,e)+pow(y,e)+pow(z,e)+pow(w,e),1/e);
    return sqrt(dot(q,q)+w*w);
}
struct VoronoiCell {float d; BR_VEC point,color; float w;};
BR_FN VoronoiCell voronoiOctave(BR_VEC p,float pw,int dims,int mode,BR_LOCAL const float *a) {
    int feature=mode&7;
    int metric=feature>=3 || dims==1 ? 0 : (mode>>3)&3;
    float sm=feature==2 ? shaderUnit(a[7])*0.5f : 0;
    int radius=sm>0 ? 2 : 1, depth=dims>=3?radius:0;
    int width=dims>=2?radius:0, extent=dims==4?radius:0;
    float jitter=shaderUnit(a[9]);
    if (dims<3) p.z=0;
    if (dims==1) p.y=0;
    BR_VEC base={float(patternCell(p.x)),float(patternCell(p.y)),float(patternCell(p.z))};
    BR_VEC rel=p-base, nearest={}, zero={};
    float baseW=float(patternCell(pw)), nearestW=0;
    VoronoiCell first={1e30f,zero,zero,0}, second=first;
    if (dims==1 && feature==3) {
        float mid=jitter*patternHash(base.x,0,0,0,1);
        float left=jitter*patternHash(base.x-1,0,0,0,1)-1;
        float right=jitter*patternHash(base.x+1,0,0,0,1)+1;
        first.d=lower(fabs((left+mid)*0.5f-rel.x),fabs((right+mid)*0.5f-rel.x));
        return first;
    }
    for (int pass=0;pass<=(feature>=3?1:0);++pass) {
        BR_VEC center=pass==1 && feature==4 ? nearest : zero;
        for (int w=-extent;w<=extent;++w) for (int z=-depth;z<=depth;++z)
        for (int y=-width;y<=width;++y) for (int x=-radius;x<=radius;++x) {
            BR_VEC delta={float(x),float(y),float(z)};
            delta=delta+center;
            BR_VEC key=base+delta;
            float dw=w+(pass==1 && feature==4 ? nearestW : 0);
            NoisePoint rnd=voronoiRandom(key,baseW+dw,dims);
            BR_VEC q=delta+rnd.p*jitter-rel;
            float qw=dims==4 ? dw+jitter*rnd.w-(pw-baseW) : 0;
            if (dims<3) q.z=0;
            if (dims==1) q.y=0;
            if (pass==1) {
                BR_VEC d=q-first.point;
                float diff=qw-first.w;
                float l2=dot(d,d)+diff*diff;
                if (feature==4) {
                    if (x||y||z||w) second.d=lower(second.d,0.5f*sqrt(l2));
                } else if (l2>0.0001f) second.d=lower(second.d,(dot((q+first.point)*0.5f,d)+(qw+first.w)*0.5f*diff)/sqrt(l2));
                continue;
            }
            float d=voronoiDistance(q,qw,metric,a[8]);
            BR_VEC color=dims==2 ? voronoiRandom(key,0,3).p : rnd.p;
            VoronoiCell candidate={d,q,color,qw};
            if (sm>0) {
                float t=shaderUnit(0.5f+0.5f*(first.d-d)/sm);
                float h=t*t*(3-2*t), c=sm*h*(1-h);
                first.d=first.d*(1-h)+d*h-c;
                c/=1+3*sm;
                BR_VEC correction={c,c,c};
                first.color=first.color*(1-h)+color*h-correction;
                first.point=first.point*(1-h)+q*h-correction;
                first.w=first.w*(1-h)+qw*h-c;
            } else if (d<first.d) {
                if (feature==1) second=first;
                first=candidate;
                nearest=delta;
                nearestW=dw;
            } else if (feature==1 && d<second.d) second=candidate;
        }
    }
    VoronoiCell hit=feature==1 || feature>=3 ? second : first;
    hit.point=hit.point+p;
    if (dims<3) hit.point.z=0;
    hit.w+=pw;
    return hit;
}
BR_FN BR_VEC procVoronoi(BR_VEC p,int kind,int mode,BR_LOCAL const float *a) {
    int feature=mode&7;
    float rough=shaderUnit(a[5]);
    float detail=feature==4 || rough==0 ? 0 : lower(higher(a[4],0),15);
    float radius=0.5f+0.5f*shaderUnit(a[9]);
    int dims=kind>=13 ? 4 : kind>=10 ? 1 : (mode&32)?3:2;
    float pw=dims==4 ? shaderCoord(a[10]*a[3]) : 0;
    BR_VEC corner={radius,radius,dims>=3?radius:0};
    float bound=dims==1 ? radius : voronoiDistance(corner,dims==4?radius:0,(mode>>3)&3,a[8]);
    bool color=kind==6 || kind==11 || kind==14;
    bool position=kind==7 || kind==12 || kind==15 || kind==16;
    float start=feature==3?8:0, total=feature==3?radius:0, scale=1, amp=1;
    BR_VEC sum={start,start,start};
    for (int i=0;i<=int(ceil(detail));++i) {
        VoronoiCell cell=voronoiOctave(p*scale,pw*scale,dims,mode,a);
        float w=amp*(i>detail ? detail-floor(detail):1);
        if (feature==3) {
            sum.x+=w*(lower(cell.d/scale,sum.x)-sum.x);
            total+=w*(radius/scale-total);
        } else {
            total+=w;
            BR_VEC d={cell.d,cell.d,cell.d};
            if (kind==16) cell.point=BR_VEC{cell.w,cell.w,cell.w};
            sum=sum+(color?cell.color:position?cell.point*(1/scale)-sum:d)*w;
        }
        amp*=rough;
        scale*=a[6];
        if (scale==0) break;
    }
    if (position) return sum*safe_div(1,a[3]);
    if ((mode&64) && feature!=4) {
        float k=color||feature==3 ? 1 : feature==1 ? 2*bound : bound;
        sum=sum*safe_div(1,total*k);
    }
    return sum;
}
BR_FN BR_VEC shaderTexture(int kind,int mode,BR_LOCAL const float *a) {
    if (kind>=32) return shaderPattern(kind,mode,a);
    BR_VEC p={shaderCoord(a[0]*a[3]),shaderCoord(a[1]*a[3]),shaderCoord(a[2]*a[3])};
    if (kind==1 || kind==2 || kind==8 || kind==9) return procNoise(p,kind==2 || kind==9,mode,a);
    if (kind==3) return {procWave(p,mode,a),0,0};
    if (kind==4) return procGabor(p,mode==1,a);
    return procVoronoi(p,kind,mode,a);
}
)
#undef BR_WAVE_SINE
