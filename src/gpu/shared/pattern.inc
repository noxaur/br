// SPDX-License-Identifier: MIT AND Apache-2.0
// SPDX-FileCopyrightText: 2011-2022 Blender Foundation
// Modified for br. See THIRD_PARTY_NOTICES.md for upstream terms.
// Device counterpart of pattern.rs. Formulas adapted from Blender Cycles
// kernel/svm/{brick,checker,gradient,magic,white_noise}.h
// Copyright 2011-2022 Blender Foundation, Apache-2.0.
BR_SHADER(
BR_FN float patternHash(float x, float y, float z, float w, int n) {
    return float(shaderHash(BR_BITS(x),BR_BITS(y),BR_BITS(z),BR_BITS(w),n)) / 4294967296.0f;
}
BR_FN int patternCell(float v) {
    return int(lower(higher(floor(v),-2147483520.0f),2147483520.0f));
}
BR_FN float patternGamma(float x, float g) {
    return g==0 ? 1 : x>0 ? pow(x,g) : x;
}
BR_FN float patternSRGB(float c) {
    return c<.04045f ? higher(c,0.f)/12.92f : pow((c+.055f)/1.055f,2.4f);
}
BR_FN BR_VEC shaderPattern(int kind, int mode, BR_LOCAL const float *a) {
    float x=a[0], y=a[1], z=a[2], w=a[3];
    const float tau=6.283185307179586f;
    if (kind==43) {
        x=fabs(x); y=fabs(y); z=fabs(z);
        float b=shaderUnit(w), h=(1+b)*.5f, l=1-h;
        if (x>h*(x+y) && x>h*(x+z)) return {1,0,0};
        if (y>h*(x+y) && y>h*(y+z)) return {0,1,0};
        if (z>h*(x+z) && z>h*(y+z)) return {0,0,1};
        if (b==0 || x+y+z==0) return {1,0,0};
        if (z<l*(x+y)) { float t=shaderUnit((x/(x+y)-l)/b); return {t,1-t,0}; }
        if (x<l*(y+z)) { float t=shaderUnit((y/(y+z)-l)/b); return {0,t,1-t}; }
        if (y<l*(x+z)) { float t=shaderUnit((x/(x+z)-l)/b); return {t,0,1-t}; }
        float k=(2-h)/(x+y+z);
        return {(k*x-l)/b,(k*y-l)/b,(k*z-l)/b};
    }
    if (kind==44) {
        float radial=x*x+y*y;
        float u=radial>0 ? .5f-atan2(x,y)/tau : 0.f;
        float v=mode==1 ? (radial>0 ? (z+1)*.5f : 0.f) :
                radial+z*z>0 ? .5f+atan2(z,sqrt(radial))*2/tau : 0.f;
        return {u,v,0};
    }
    if (kind==32) {
        float t=shaderUnit(x), r=higher(0.999999f-sqrt(x*x+y*y+z*z),0);
        float f=mode==0 ? x : mode==1 ? t*t : mode==2 ? t*t*(3-2*t) :
            mode==3 ? (x+y)*0.5f : mode==4 ? atan2(y,x)/tau+0.5f : mode==5 ? r*r : r;
        return {shaderUnit(f),0,0};
    }
    if (kind==33) {
        bool odd=false;
        for (int i=0;i<3;i++)
            odd ^= fmod(fabs(floor((a[i]*w+1e-6f)*0.999999f)),2.0f)==1;
        return {odd ? 1.0f : 0.0f,0,0};
    }
    if (kind==34) {
        float p=fmod(x*w,tau), q=fmod(y*w,tau), r=fmod(z*w,tau);
        float d=a[4], k=mode>0 ? d : 1;
        x=sin((p+q+r)*5)*k;
        y=cos((-p+q-r)*5)*k;
        z=-cos((-p-q+r)*5)*k;
        if (mode>0) y=-cos(x-y+z)*d;
        if (mode>1) x=cos(x-y-z)*d;
        if (mode>2) z=sin(-x-y-z)*d;
        if (mode>3) x=-cos(-x+y-z)*d;
        if (mode>4) y=-sin(-x+y+z)*d;
        if (mode>5) y=-cos(-x+y+z)*d;
        if (mode>6) x=cos(x+y+z)*d;
        if (mode>7) z=sin(x+y-z)*d;
        if (mode>8) x=-cos(-x-y+z)*d;
        if (mode>9) y=-sin(x-y+z)*d;
        float divby=d==0 ? 1 : 2*d;
        return {0.5f-x/divby,0.5f-y/divby,0.5f-z/divby};
    }
    if (kind==35) {
        if (mode<=1) return {patternHash(w,0,0,0,1),patternHash(w,1,0,0,2),patternHash(w,2,0,0,2)};
        if (mode==2) return {patternHash(x,y,0,0,2),patternHash(x,y,1,0,3),patternHash(x,y,2,0,3)};
        if (mode==3) return {patternHash(x,y,z,0,3),patternHash(x,y,z,1,4),patternHash(x,y,z,2,4)};
        return {patternHash(x,y,z,w,4),patternHash(z,x,w,y,4),patternHash(w,z,y,x,4)};
    }
    if (kind==36) {
        float size=a[4], smoothness=a[5], width=a[7], height=a[8];
        int of=mode&255, sf=mode>>8;
        if (height==0) return {};
        int row=patternCell(y*w/height);
        float u=x*w;
        if (of!=0 && sf!=0) {
            if (row%sf==0) width*=a[10];
            if (row%of==0) u+=width*a[9];
        }
        if (width==0) return {};
        int col=patternCell(u/width);
        x=u-width*float(col);
        y=y*w-height*float(row);
        unsigned n=(((unsigned(row)<<16)|(unsigned(col)&65535u))+1013u)&0x7fffffffu;
        n^=n>>13;
        unsigned m=n*n*60493u+19990303u;
        float tint=shaderUnit(float((n*m+1376312589u)&0x7fffffffu)/2147483648.0f+a[6]);
        float dist=lower(lower(x,y),lower(width-x,height-y));
        float mortar=0;
        if (dist<size) {
            if (smoothness==0 || size==0) mortar=1;
            else {
                float t=shaderUnit((1-dist/size)/smoothness);
                mortar=t*t*(3-2*t);
            }
        }
        return {tint,mortar,0};
    }
    if (kind==37) return {patternGamma(x,w),patternGamma(y,w),patternGamma(z,w)};
    if (kind==39) return blackbody(x);
    if (kind==40) {
        float v=higher(x,higher(y,z)), d=v-lower(x,lower(y,z));
        if (d==0 || v==0) return {0,0,v};
        float h=(v==x ? (y-z)/d : v==y ? 2+(z-x)/d : 4+(x-y)/d)/6;
        return {h<0 ? h+1 : h,d/v,v};
    }
    if (kind==41) {
        float h=x==1 ? 0.f : x*6;
        if (h<0 || h>=6) return {z,z*(1-y),z*(1-y*(h-floor(h)))};
        return {z*(1+y*(shaderUnit(fabs(h-3)-1)-1)),
                z*(1+y*(shaderUnit(2-fabs(h-2))-1)),
                z*(1+y*(shaderUnit(2-fabs(h-4))-1))};
    }
    if (kind==42) return {patternSRGB(x),patternSRGB(y),patternSRGB(z)};
    if (kind==38) {
        float l=sqrt(a[6]*a[6]+a[7]*a[7]+a[8]*a[8]);
        if (l==0) return {x,y,z};
        float p[3]={x-w,y-a[4],z-a[5]}, u[3]={a[6]/l,a[7]/l,a[8]/l};
        float d=u[0]*p[0]+u[1]*p[1]+u[2]*p[2], s=sin(a[9]), c=cos(a[9]);
        float v[3];
        for (int i=0;i<3;i++) {
            int j=(i+1)%3,k=(i+2)%3;
            v[i]=a[3+i]+p[i]*c+(u[j]*p[k]-u[k]*p[j])*s+u[i]*d*(1-c);
        }
        return {v[0],v[1],v[2]};
    }
    return {};
}
)
