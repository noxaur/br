// SPDX-License-Identifier: Apache-2.0
// Adapted from Cycles bsdf_principled_hair_huang.h, copyright 2023 Blender Foundation.
// See cpu/huang.rs. Local Y follows the hair and X crosses the ray.
BR_SHADER(
BR_FN BR_VEC huRadial(float p) { return BR_VEC{sin(p),0.f,cos(p)}; }
BR_FN BR_VEC huTilt(BR_VEC n,float a) { return n*cos(a)+BR_VEC{0.f,sin(a),0.f}; }
BR_FN float huLambda(float a,float c) {
    float c2=c*c;
    return .5f*(sqrt(1+a*a*(1/(c2>1e-16f ? c2 : 1e-16f)-1))-1);
}
BR_FN float huGo(float a,float i,float o) {
    float l=1+huLambda(a,i);
    return l/(l+huLambda(a,o));
}
BR_FN float huDg(float a,float h,float i,float o) {
    if(h<=0 || i<=0 || o<=0) return 0;
    float d=1+(a*a-1)*h*h;
    return a*a/(3.14159265f*d*d*(1+huLambda(a,i)+huLambda(a,o)));
}
BR_FN BR_VEC huRefract(BR_VEC v,BR_VEC h,float eta) {
    float c=dot(v,h), s=1-(1-c*c)/(eta*eta);
    return h*(c/eta-sqrt(s>0 ? s : 0.f))-v*(1/eta);
}
BR_FN BR_VEC huReflect(BR_VEC v,BR_VEC h) { return h*(2*dot(v,h))-v; }
BR_FN float huMean(BR_VEC c) { return (c.x+c.y+c.z)/3; }
BR_FN float huRandom(unsigned state) {
    state^=state>>16;
    state*=0x7feb352du;
    state^=state>>15;
    state*=0x846ca68bu;
    state^=state>>16;
    return float(state>>8)*0x1p-24f;
}
BR_FN BR_VEC huFacet(BR_VEC i,BR_VEC n,float a,unsigned key) {
    BR_VEC v=BR_NORM(i*a+n*((1-a)*dot(i,n)));
    float z=1-huRandom(key)*(1+dot(v,n));
    BR_VEC x=BR_NORM(cross(fabs(n.y)<.99f ? BR_VEC{0.f,1.f,0.f} : BR_VEC{1.f,0.f,0.f},n));
    float p=6.28318531f*huRandom(key+1);
    BR_VEC h=v+n*z+(x*cos(p)+cross(n,x)*sin(p))*hairCos(z);
    return BR_NORM(h*a+n*((1-a)*dot(h,n)));
}
BR_FN BR_VEC huLocal(Hair hair,BR_VEC w) {
    return BR_VEC{dot(w,hair.normal),dot(w,hair.tangent),dot(w,cross(hair.normal,hair.tangent))};
}
BR_FN BR_VEC huAdvance(float b,BR_VEC g,BR_VEC v) {
    return huReflect(g,BR_NORM(BR_VEC{b*v.x,0.f,v.z}));
}
BR_FN BR_VEC huArc(float b,BR_VEC g) { return BR_VEC{b*g.x,0.f,g.z}; }
BR_FN float huLength(BR_VEC v) { return sqrt(dot(v,v)); }
BR_FN BR_VEC huAbsorb(Hair hair,BR_VEC v,BR_VEC chord) {
    BR_VEC color=hair.color;
    float c=hairCos(v.y);
    float d=-huLength(BR_VEC{chord.x,0.f,hair.b*chord.z})/(c>1e-5f ? c : 1e-5f);
    return BR_VEC{exp(color.x*d),exp(color.y*d),exp(color.z*d)};
}
BR_FN float huScale(Hair hair,float c,bool enter) {
    float x=sqrt(hair.a)*31,y=sqrt(hairClamp(fabs(c)))*31,z=sqrt(fabs(hair.eta-1)/(hair.eta+1))*31;
    int i=x<30 ? int(x) : 30,j=y<30 ? int(y) : 30,k=z<30 ? int(z) : 30;
    x-=i; y-=j; z-=k;
    float e=0;
    for(int l=0;l<8;l++) {
        float w=((l&1)?x:1-x)*((l&2)?y:1-y)*((l&4)?z:1-z);
        auto value=hair.table[1024*(k+(l>>2))+32*(j+((l>>1)&1))+i+(l&1)];
        e+=w*((hair.eta>=1)==enter ? value.x : value.y);
    }
    return 1/(e>1e-6f ? e : 1e-6f);
}
BR_FN float huExit(BR_VEC v,BR_VEC o,BR_VEC m,float ci,float a,float eta) {
    BR_VEC h=v+o*(1/eta);
    float len=dot(h,h);
    if(len<1e-14f) return 0;
    h=h*(1/sqrt(len));
    float c=dot(v,h);
    if(c<=0 || dot(o,h)>=0) return 0;
    return (1-hairFresnel(c,1/eta))*huDg(a,dot(m,h),ci,-dot(m,o))*c*(-dot(o,h))/(len*eta*eta);
}
BR_FN float huTail(float x,float r) {
    float t=1-r>1e-5f ? 1-r : 1e-5f;
    return x*x*x*t/(1-x*(1-t));
}
BR_FN BR_VEC huSection(float b,BR_VEC i,float h) {
    if(b==1 || (i.x==0 && i.z>0)) return BR_VEC{-h,0.f,hairCos(h)};
    // Subtract acos(-h) from the angle of the scaled view in the XZ plane.
    BR_VEC v=BR_NORM(BR_VEC{b*i.x,0.f,i.z});
    float c=hairCos(h);
    return BR_VEC{v.x*c-v.z*h,0.f,v.x*h+v.z*c};
}
BR_FN HairValue huangEval(Hair hair,BR_VEC view,BR_VEC light) {
    BR_VEC i=huLocal(hair,view),o=huLocal(hair,light),weights=hair.weights;
    float a=hair.a,eta=hair.eta;
    float lo=hair.m0<1 ? hairClamp(hair.h-hair.m0) : -1.f;
    float hi=hair.m0<1 ? hairClamp(hair.h+hair.m0) : 1.f;
    // Include the projected radius in the Jacobian, as in cpu/huang.rs.
    float projected=hair.b==1 ? hairCos(i.y) : sqrt(hair.b*hair.b*i.x*i.x+i.z*i.z);
    float area=projected*(hi-lo);
    lo=lo<-.999f ? -.999f : lo;
    hi=hi>.999f ? .999f : hi;
    HairValue result={};
    if(hi<=lo || area<=0) return result;
    int intervals=2*int(ceil((hi-lo)/(1.4f*a)));
    float step=(hi-lo)/float(intervals);
    BR_VEC sum={}, bisect=BR_NORM(i+o);
    float residual=hairLongitudinal(i.y,hairCos(i.y),o.y,hairCos(o.y),4*a)/9.8696044f;
    unsigned key=unsigned((hair.h+1)*8388608);
    for(int k=0;k<=intervals;k++) {
        float h=lo+step*k;
        BR_VEC g=huSection(hair.b,i,h),n=BR_NORM(huArc(hair.b,g)),m=huTilt(n,hair.offset);
        float ci=dot(m,i);
        if(ci<=0) continue;
        float w=(k==0 || k==intervals ? 1.f : (k&1) ? 4.f : 2.f)/hairCos(h);
        float s1=huScale(hair,ci,true);
        if(dot(o,n)>0 && dot(i,bisect)>0) {
            float r=w*huLength(huArc(hair.b,g))*weights.x*.25f*hairFresnel(dot(i,bisect),eta)*s1*huDg(a,dot(m,bisect),ci,dot(m,o));
            sum=sum+BR_VEC{r,r,r};
        }
        if(weights.y==0 && weights.z==0) continue;
        BR_VEC f=huFacet(i,m,a,key+4*k),t=huRefract(i,f,eta);
        float co=-dot(m,t);
        if(co<=0 || dot(t,n)>=0 || dot(t,f)>=0) continue;
        BR_VEC g2=huAdvance(hair.b,g,t),n2=BR_NORM(huArc(hair.b,g2)),m2=huTilt(n2,-hair.offset);
        float ci2=-dot(t,m2);
        if(ci2<=0) continue;
        float trans=(1-hairFresnel(dot(i,f),eta))*s1;
        BR_VEC att=huAbsorb(hair,t,g+g2);
        float factor=w*trans*huGo(a,ci,co)*ci/co,s2=huScale(hair,ci2,false);
        sum=sum+att*(factor*huLength(huArc(hair.b,g2))*weights.y*s2*huExit(t*-1.f,o,m2,ci2,a,eta));
        if(weights.z==0) continue;
        BR_VEC f2=huFacet(t*-1.f,m2,a,key+4*k+2),tr=huReflect(t,f2);
        float r2=hairFresnel(-dot(t,f2),1/eta);
        BR_VEC tail={huTail(att.x,r2),huTail(att.y,r2),huTail(att.z,r2)};
        sum=sum+tail*(w*trans*r2*r2*residual);
        float co2=-dot(tr,m2);
        if(co2<=0 || dot(tr,n2)>=0) continue;
        BR_VEC g3=huAdvance(hair.b,g2,tr)*-1.f,n3=BR_NORM(huArc(hair.b,g3)),m3=huTilt(n3,-hair.offset);
        float ci3=dot(tr,m3);
        if(ci3<=0 || dot(n3,o)>=0) continue;
        sum=sum+att*huAbsorb(hair,tr,g2-g3)*(weights.z*huLength(huArc(hair.b,g3))*factor*r2*s2*huGo(a,ci2,co2)*ci2/co2
            *huScale(hair,ci3,false)*huExit(tr,o,m3,ci3,a,eta));
    }
    result.f=sum*(step/(3*area));
    result.pdf=1;
    return result;
}
BR_FN float huSeries(float x,float t) { return sqrt(x)*t/(1-sqrt(x)*(1-t)); }
BR_FN HairSample huangSample(Hair hair,BR_VEC view,float u,float v,float rand3) {
    unsigned key=unsigned(rand3*16777216)*13u;
    BR_VEC i=huLocal(hair,view),weights=hair.weights;
    float a=hair.a,eta=hair.eta;
    float h=hair.m0<1 ? hair.h : 2*v-1;
    BR_VEC g=huSection(hair.b,i,h),n=BR_NORM(huArc(hair.b,g)),m=huTilt(n,hair.offset);
    float ci=dot(i,m);
    HairSample result={};
    if(ci<=0) return result;
    BR_VEC f=huFacet(i,m,a,key),r=huReflect(i,f);
    float r1=hairFresnel(dot(i,f),eta),s1=huScale(hair,ci,true);
    BR_VEC dirs[4]={},energy[4]={};
    dirs[0]=r;
    if(dot(r,n)>0) {
        float e=weights.x*r1*s1*huGo(a,ci,dot(r,m));
        energy[0]=BR_VEC{e,e,e};
    }
    BR_VEC t=huRefract(i,f,eta),g2=huAdvance(hair.b,g,t),n2=BR_NORM(huArc(hair.b,g2)),m2=huTilt(n2,-hair.offset);
    float ci2=-dot(t,m2);
    if(ci2>0 && dot(t,n)<0 && dot(t,n2)<0) {
        BR_VEC f2=huFacet(t*-1.f,m2,a,key+2);
        float r2=hairFresnel(-dot(t,f2),1/eta);
        BR_VEC att=huAbsorb(hair,t,g+g2);
        BR_VEC w=att*((1-r1)*s1*huGo(a,ci,-dot(t,m))*huScale(hair,ci2,false));
        BR_VEC tt=huRefract(t*-1.f,f2,1/eta);
        if(dot(tt,n2)<0 && dot(tt,m2)<0) {
            dirs[1]=tt;
            energy[1]=w*(weights.y*(1-r2)*huGo(a,ci2,-dot(tt,m2)));
        }
        BR_VEC tr=huReflect(t,f2),g3=huAdvance(hair.b,g2,tr)*-1.f,n3=BR_NORM(huArc(hair.b,g3)),m3=huTilt(n3,-hair.offset);
        float ci3=dot(tr,m3);
        if(ci3>0) {
            BR_VEC f3=huFacet(tr,m3,a,key+4);
            float r3=hairFresnel(dot(tr,f3),1/eta);
            BR_VEC trt=huRefract(tr,f3,1/eta),att2=huAbsorb(hair,tr,g2-g3);
            w=w*att2*(r2*huGo(a,ci2,-dot(tr,m2))*huScale(hair,ci3,false));
            if(dot(trt,n3)<0 && dot(tr,n3)>0) {
                dirs[2]=trt;
                energy[2]=w*(weights.z*(1-r3)*huGo(a,ci3,-dot(trt,m3)));
            }
            float trans=1-.5f*(r2+r3);
            trans=trans>1e-5f ? trans : 1e-5f;
            BR_VEC x=att*att2;
            BR_VEC tail={huSeries(x.x,trans),huSeries(x.y,trans),huSeries(x.z,trans)};
            energy[3]=w*tail*(r3*huGo(a,ci3,dot(huReflect(tr,f3),m3)));
            float q=huRandom(key+6);
            q=q>1e-5f ? q : 1e-5f;
            float fac=1+4*a*log(q+(1-q)*exp(-.5f/a));
            float y=hairClamp(-fac*i.y+hairCos(fac)*cos(6.28318531f*huRandom(key+7))*hairCos(i.y));
            dirs[3]=huRadial(6.28318531f*huRandom(key+8))*hairCos(y)+BR_VEC{0.f,y,0.f};
        }
    }
    float total=huMean(energy[0]+energy[1]+energy[2]+energy[3]);
    float pick=u*total;
    for(int k=0;k<4;k++) {
        float probability=huMean(energy[k]);
        if(pick<probability && hairFinite(total)) {
            BR_VEC d=dirs[k];
            result.wo=BR_NORM(hair.normal*d.x+hair.tangent*d.y+cross(hair.normal,hair.tangent)*d.z);
            result.weight=energy[k]*(total/probability);
            result.pdf=1;
            result.reflected=true;  // All Huang events carry the glossy reflection label.
            break;
        }
        pick-=probability;
    }
    return result;
}
)
