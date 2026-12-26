// Positive flags select fields via an integer offset. Negative offsets address box transforms or hulls.
BR_SHADER(
// A camera ray leaving a volume-only box passes a coplanar surface.
// Test the plane of all three corners to keep nearby surfaces visible.
BR_FN bool boxExit(BR_FRAME media, int nm, BR_FRAME face, BR_VEC p, BR_VEC d) {
    if(face[1].w>=2.f) return false;
    for(int k=0;k<nm;++k) {
        BR_FRAME m=media+6*k;
        if(m[4].w!=0 || m[4].y!=-1.f || (int(m[5].x)&1)) continue;
        BR_VEC lo=BR_GET(m[0]), hi=BR_GET(m[1]);
        BR_VEC a=BR_GET(face[0]), b=BR_GET(face[1]), c=BR_GET(face[2]);
        bool x=p.x>=lo.x && p.x<=hi.x, y=p.y>=lo.y && p.y<=hi.y, z=p.z>=lo.z && p.z<=hi.z;
        if(y && z && d.x!=0 && a.x==b.x && a.x==c.x && a.x==(d.x>0 ? hi.x : lo.x)) return true;
        if(x && z && d.y!=0 && a.y==b.y && a.y==c.y && a.y==(d.y>0 ? hi.y : lo.y)) return true;
        if(x && y && d.z!=0 && a.z==b.z && a.z==c.z && a.z==(d.z>0 ? hi.z : lo.z)) return true;
    }
    return false;
}
BR_FN BR_VEC boxLocal(BR_FRAME m, BR_VEC v, float w) {
    BR_FRAME rows=m[4].w>0 ? m+BR_BITS(m[5].w)+1 : m-int(m[4].w);
    return BR_VEC{dot(BR_GET(rows[0]),v)+w*rows[0].w,
                  dot(BR_GET(rows[1]),v)+w*rows[1].w,
                  dot(BR_GET(rows[2]),v)+w*rows[2].w};
}
// See Medium::clip_ray for camera initialization and self crossings.
BR_FN BR_VEC pointInterval(BR_FRAME m, BR_VEC o, BR_VEC d, float end, int kind) {
    BR_FRAME points=m+BR_BITS(m[5].w);
    float inv=1.f/dot(d,d), first=end, second=end, back=end, inside=0.f;
    for(int i=0;i<-int(m[4].y);++i) {
        BR_VEC delta=BR_GET(points[i])-o;
        float center=dot(delta,d)*inv;
        BR_VEC perp=delta-d*center;
        float chord=points[i].w*points[i].w-dot(perp,perp);
        if(chord>=0.f) {
            float halfChord=sqrt(chord*inv);
            float front=center-halfChord;
            if(front<0.f) inside=fmaxf(inside,center+halfChord);
            else if(front<first) {
                second=first;
                first=front;
                back=center+halfChord;
            } else second=fminf(second,front);
        }
    }
    bool twoSided=m[4].w!=-2.f;
    if(inside>0.f && kind!=1) {
        first=0.f;
        if(twoSided) end=fminf(end,inside);
    } else if(twoSided) {
        if(second<back) end=fminf(end,back);
        if(inside>first) end=fminf(end,inside);
    }
    return BR_VEC{end>=3.e38f ? end : first,end,0.f};
}
BR_FN BR_VEC hullInterval(BR_FRAME m, BR_VEC o, BR_VEC d, float end) {
    BR_FRAME planes=m-int(m[4].w);
    float start=0;
    for(int i=0; i<int(m[4].y); ++i) {
        BR_VEC n=BR_GET(planes[i]);
        float dist=planes[i].w-dot(n,o), rate=dot(n,d);
        if(rate>0) end=fminf(end,dist/rate);
        else if(rate<0) start=fmaxf(start,dist/rate);
        else if(dist<0) end=0;
    }
    return BR_VEC{start,end,0.f};
}
BR_FN BR_VEC shellCrossing(BR_FRAME grid, BR_VEC o, BR_VEC d, float t) {
    int count=-int(grid[0].w);
    float nearest=3.4e38f;
    bool exiting=false, entered=false;
    float previous=-3.4e38f;
    for(int i=0;i<count;++i) {
        BR_FRAME face=grid+4+3*i;
        BR_VEC q=o-BR_GET(face[0]), e=BR_GET(face[1]), f=BR_GET(face[2]);
        BR_VEC p=cross(d,f), r=cross(q,e);
        float det=dot(e,p);
        if(det==0) continue;
        float x=dot(q,p)/det, y=dot(d,r)/det;
        if(x>=0 && y>=0 && x+y<=1) {
            float hit=dot(f,r)/det;
            if(hit>t && hit<nearest) {nearest=hit; exiting=det<0;}
            if(grid[0].x!=0 && hit<=t && hit>previous) {previous=hit; entered=det>0;}
        }
    }
    return BR_VEC{nearest,(grid[0].x!=0 ? entered : exiting) ? 1.f : 0.f,0.f};
}
BR_FN unsigned cameraInteriors(BR_FRAME media, int outside, int count, BR_VEC o, unsigned mask) {
    for(int i=outside;i<count;++i) {
        BR_FRAME m=media+6*i;
        int offset=BR_BITS(m[4].z);
        if(!offset) continue;
        unsigned bit=1u<<(int(m[4].x)-1);
        bool inside=shellCrossing(m+offset,o,BR_VEC{1.f,.373f,.511f},0).y>0;
        mask=inside ? mask|bit : mask&~bit;
    }
    return mask;
}
BR_FN float exteriorIor(BR_FRAME media, int outside, int count, unsigned mask, float slot) {
    float span=3.4e38f, ior=1;
    bool closed=false;
    for(int i=outside;i<count;++i) {
        BR_FRAME m=media+6*i;
        if(m[4].x==slot) {closed=BR_BITS(m[4].z)!=0; continue;}
        BR_VEC size=BR_GET(m[1])-BR_GET(m[0]);
        float next=size.x+size.y+size.z;
        if(m[4].y>0 && next<span && (mask&(1u<<(int(m[4].x)-1)))) {
            span=next;
            ior=m[4].y;
        }
    }
    return closed ? ior : 1.f;
}
BR_FN float densityValue(BR_FRAME grid, int i) {
    int count=int(grid[0].w);
    grid+=4;
    if(count>0) {
        int begin=0, end=count;
        while(begin<end) {
            int mid=(begin+end)/2;
            if(BR_BITS(grid[mid].x)<i) begin=mid+1;
            else end=mid;
        }
        return begin<count && BR_BITS(grid[begin].x)==i ? grid[begin].y : 0.f;
    }
    int j=i&3;
    return j==0 ? grid[i/4].x : j==1 ? grid[i/4].y : j==2 ? grid[i/4].z : grid[i/4].w;
}
BR_FN BR_VEC fieldValue(BR_FRAME grid, int i, int lane) {
    if(lane<0) {
        float v=densityValue(grid,i);
        return BR_VEC{v,v,v};
    }
    int count=int(grid[0].w);
    grid+=4;
    if(count>0) {
        int a=0,b=count;
        while(a<b) {
            int mid=(a+b)/2;
            if(BR_BITS(grid[4*mid].w)<i) a=mid+1;
            else b=mid;
        }
        if(a==count || BR_BITS(grid[4*a].w)!=i) return BR_VEC{0.f,0.f,0.f};
        i=a;
    }
    return BR_GET(grid[4*i+lane]);
}
BR_NOINLINE BR_VEC gridValue(BR_FRAME grid, BR_VEC p, int lane) {
    int nx=int(grid[0].x), ny=int(grid[0].y), nz=int(grid[0].z);
    float x=fminf(1.f,fmaxf(0.f,p.x))*(nx-1);
    float y=fminf(1.f,fmaxf(0.f,p.y))*(ny-1);
    float z=fminf(1.f,fmaxf(0.f,p.z))*(nz-1);
    int i=x>=nx-1 ? nx-2 : int(x), j=y>=ny-1 ? ny-2 : int(y), k=z>=nz-1 ? nz-2 : int(z);
    x-=i; y-=j; z-=k;
    int base=i+nx*(j+ny*k);
    BR_VEC result={0.f,0.f,0.f};
    for (int a=0; a<2; ++a) {
        for (int b=0; b<2; ++b) {
            int r=base+nx*(a+ny*b);
            result=result+(fieldValue(grid,r,lane)*(1-x)+fieldValue(grid,r+1,lane)*x)*(a ? y : 1-y)*(b ? z : 1-z);
        }
    }
    return result;
}
BR_FN int mediumRay(ShaderPath path) {
    return path.depth==0 ? 1 : (path.fromDiffuse ? 2 : 4)|(path.transmitted ? 8 : 0);
}
BR_FN BR_VEC fieldInterval(BR_FRAME m, BR_VEC o, BR_VEC d, float a) {
    int shell=BR_BITS(m[5].z);
    return shell ? shellCrossing(m+shell,boxLocal(m,o,1),boxLocal(m,d,0),a) : BR_VEC{3.4e38f,1.f,0.f};
}
BR_FN BR_VEC inverseDomain(BR_FRAME m) {
    BR_VEC size=BR_GET(m[1])-BR_GET(m[0]);
    return BR_VEC{1.f/size.x,1.f/size.y,1.f/size.z};
}
BR_FN BR_VEC coefficient(BR_FRAME m, BR_VEC x, int lane, BR_VEC scale) {
    if(m[4].w<=0 || (!m[5].y && BR_BITS(m[5].z))) return scale;
    BR_VEC p=(boxLocal(m,x,1)-BR_GET(m[0]))*inverseDomain(m);
    BR_VEC value=gridValue(m+BR_BITS(m[5].w),p,m[5].y ? lane : -1);
    return m[5].y ? value : value*scale;
}
// Lane three holds scattering-weighted phase parameters and signed
// normalization. A negative weight selects Fournier-Forand.
BR_FN BR_VEC phaseAt(BR_FRAME m, BR_VEC x) {
    if(m[5].y) {
        BR_VEC p=coefficient(m,x,3,BR_VEC{0.f,0.f,0.f});
        if(p.z!=0) return p*(1.f/fabs(p.z));
    }
    return BR_VEC{m[0].w,m[1].w,1.f};
}
// Cycles volume_util.h (Blender Foundation, Apache-2.0).
BR_FN float fournier(BR_VEC phase,float mu,bool cone) {
    if(fabs(mu)>=1.f) return cone && mu<0 ? 1.f : 0.f;
    float k=4.f/(3.f*(phase.x-1.f)*(phase.x-1.f));
    float r=k*.5f-1.f;
    float v=fabs(r)<1e-4f ? -2.f*phase.y : -BR_LOG(1.f+2.f*phase.y*r)/BR_LOG(k*.5f);
    float c=fabs(k-1.f)<1e-4f ? -v : (BR_EXP(-v*BR_LOG(k))-1.f)/(k-1.f);
    float s=.5f*(1.f-mu), d=k*s, t=1.f-d;
    float pdf,cdf;
    if(fabs(t)<.01f) {
        pdf=v*((v-1.f)-(v+1.f)/s)*.5f+v*(v+1.f)*t*(2.f*(v-1.f)-(2.f*v+1.f)/s)/6.f;
        cdf=1.f+v*(1.f-s)*(1.f-.5f*(v+1.f)*t);
    } else {
        float p=BR_EXP(v*BR_LOG(d));
        pdf=(v*t-(1.f-p)+(d*(1.f-p)-v*t)/s)/(t*t*p);
        cdf=(1.f-p*d-(1.f-p)*s)/(t*p);
    }
    return cone ? cdf+c*mu*(1.f-mu*mu)/8.f : fmaxf(0.f,(pdf+.25f*c*(3.f*mu*mu-1.f))/12.5663706144f);
}
BR_FN float phaseEval(BR_FRAME m,BR_VEC x,float mu) {
    BR_VEC phase=phaseAt(m,x);
    if(phase.z<0) return fournier(phase,mu,false);
    float g=phase.x, alpha=phase.y, den=1.f+g*g-2.f*g*mu;
    float hg=(1.f-g*g)/(12.5663706144f*den*sqrt(den));
    return hg*(1.f+alpha*mu*mu)/(1.f+alpha*(1.f+2.f*g*g)/3.f);
}
BR_FN float phaseCosine(BR_VEC phase,float u) {
    if(phase.z<0) {
        float lo=-1.f,hi=1.f;
        for(int i=0;i<25;i++) {
            float mid=.5f*(lo+hi);
            if(fournier(phase,mid,true)>u) lo=mid; else hi=mid;
        }
        return .5f*(lo+hi);
    }
    float g=fabs(phase.x),ratio=(1.f-g)/(1.f-g+2.f*g*u);
    float z=fminf(1.f,fmaxf(-1.f,1.f-2.f*(1.f-u)*(1.f+g*u)*ratio*ratio));
    return phase.x<0 ? -z : z;
}
// With a nearby mesh emitter, sample the phase instead of its area.
// The phase PDF cancels analytically, even at a sharp forward peak.
struct ScatterEmitter { EmitterPoint point; float phaseWeight; };
BR_FN ScatterEmitter scatterEmitter(BR_VEC a,BR_VEC b,BR_VEC c,float tag,BR_VEC origin,
                                    float u,float v,float density,BR_FRAME m,BR_VEC axis,int receiver) {
    if(receiver<0 && m && (int(m[5].x)&64) && tag<2) {
        BR_VEC e1=b-a,e2=c-a,n=cross(e1,e2),delta=a-origin,center=delta+(e1+e2)*(1.f/3.f);
        float area=.5f*sqrt(dot(n,n)),h=dot(delta,n);
        if(dot(center,center)<2.f*area && fabs(h)<2.f*area*sqrt(.1f*area)) {
            BR_VEC phase=phaseAt(m,origin),x=sphereAxis(axis);
            float z=phaseCosine(phase,u),phi=6.28318530718f*v,g=phase.x,alpha=phase.y;
            float correction=phase.z<0 ? 1.f : (1+alpha*z*z)/(1+alpha*(1+2*g*g)/3);
            BR_VEC d=axis*z+(x*cos(phi)+cross(axis,x)*sin(phi))*sqrt(1.f-z*z);
            float t=h/dot(d,n);
            BR_VEC w=d*t-delta;
            float bu=dot(cross(w,e2),n)/dot(n,n),bv=dot(cross(e1,w),n)/dot(n,n);
            if(!(t>0 && bu>=0 && bv>=0 && bu+bv<=1))
                return ScatterEmitter{EmitterPoint{BR_VEC{0,0,0},0,0,0},0};
            return ScatterEmitter{EmitterPoint{d*t,bu,bv,density*area},correction};
        }
    }
    return ScatterEmitter{emitterPoint(a,b,c,tag,origin,u,v,density),-1.f};
}
BR_FN BR_VEC scatteringAt(BR_FRAME m, BR_VEC x, BR_VEC d) {
    int offset=BR_BITS(m[5].z);
    BR_VEC direction=offset && m[offset].x!=0 ? d : BR_VEC{1.f,.373f,.511f};
    return coefficient(m,x,0,BR_GET(m[2]))*fieldInterval(m,x,direction,0).y;
}
BR_FN int fieldSteps(BR_FRAME m, BR_VEC d, float length, float rate) {
    if(m[4].w<=0 || (!m[5].y && BR_BITS(m[5].z))) return 1;
    BR_VEC delta=boxLocal(m,d,0)*length*inverseDomain(m);
    BR_VEC cells=delta*(BR_GET(m[BR_BITS(m[5].w)])-BR_VEC{1.f,1.f,1.f});
    float span=fmaxf(fabs(cells.x),fmaxf(fabs(cells.y),fabs(cells.z)));
    return int(fminf(4096.f,fmaxf(1.f,ceil(rate*span))));
}
BR_FN bool fieldProposal(BR_FRAME m) {
    return m[4].w>0;
}
BR_FN float fieldRate(BR_FRAME m, BR_VEC x) {
    BR_VEC k=coefficient(m,x,1,BR_GET(m[3]));
    return (k.x+k.y+k.z)/3.f;
}
// The same joint proposal is evaluated at the light-centered distance.
BR_NOINLINE BR_VEC fieldDistance(BR_FRAME m, BR_VEC o, BR_VEC d, float a, float b, float u, float t) {
    float tau=0, pdf=0;
    bool drawn=u<0;
    for(int pass=0;pass<2;++pass) {
        tau=0;
        float start=a;
        while(start<b) {
            BR_VEC interval=fieldInterval(m,o,d,start);
            float stop=fminf(b,interval.x);
            if(stop<=start) break;
            if(interval.y>0) {
                int n=fieldSteps(m,d,stop-start,2.f);
                float dt=(stop-start)/float(n);
                for(int i=0;i<n;++i) {
                    float left=start+float(i)*dt;
                    float k=fieldRate(m,o+d*(left+.5f*dt));
                    float end=tau+k*dt;
                    if(!drawn && k>0 && u<.98f*(1-BR_EXP(-end))) {
                        t=fminf(stop,fmaxf(left,left+(-BR_LOG(1-u/.98f)-tau)/k));
                        drawn=true;
                    }
                    if(drawn && t>=left && (i==n-1 ? t<=stop : t<start+float(i+1)*dt))
                        pdf=k*BR_EXP(-(tau+k*(t-left)));
                    tau=end;
                }
            }
            start=stop;
        }
        if(drawn) break;
        float mass=.98f*(1-BR_EXP(-tau));
        t=fminf(b,fmaxf(a,a+(b-a)*(u-mass)/(1-mass)));
        drawn=true;
    }
    return BR_VEC{t,.98f*pdf+(.02f+.98f*BR_EXP(-tau))/(b-a),0.f};
}
BR_FN BR_VEC beer(BR_VEC tau) {
    return BR_VEC{BR_EXP(-tau.x),BR_EXP(-tau.y),BR_EXP(-tau.z)};
}
// Split at domain endpoints. Every active source sees the extinction of
// every other domain on the same subinterval, before advancing throughput.
struct FieldSegment { BR_VEC emission, tr; };
BR_NOINLINE FieldSegment fieldIntegral(BR_FRAME media,int nm,int offset,BR_VEC o,BR_VEC d,float end,unsigned mask,int kind) {
    BR_VEC sum={0.f,0.f,0.f}, tr={1.f,1.f,1.f};
    float t=0;
    while(t<end) {
        unsigned shells=0;
        float next=end;
        bool found=false;
        for(int i=0;i<nm;++i) {
            BR_FRAME m=media+6*i;
            float a,b;
            if(!mediumActive(m,mask,kind) || !clipMedium(m,o,d,end,a,b,kind) || b<=t) continue;
            found=true;
            next=fminf(next,a>t ? a : b);
            if(a<=t && BR_BITS(m[5].z)) {
                BR_VEC hit=fieldInterval(m,o,d,t);
                next=fminf(next,hit.x);
                if(i<32 && hit.y==0) shells|=1u<<i;
            }
        }
        if(!found || next<=t) break;
        // Clip once per interval. Empty shell intervals still affect the step count.
        unsigned members=0;
        int n=1;
        for(int i=0;i<nm;++i) {
            BR_FRAME m=media+6*i;
            float a,b;
            if(mediumActive(m,mask,kind) && clipMedium(m,o,d,next,a,b,kind) && b>t) {
                if(i<32) members|=1u<<i;
                int count=fieldSteps(m,d,next-t,4.f);
                if(count>n) n=count;
            }
        }
        float dt=(next-t)/float(n);
        for(int j=0;j<n;++j) {
            float start=t+float(j)*dt;
            BR_VEC x=o+d*(start+.5f*dt);
            BR_VEC k={0.f,0.f,0.f}, source={0.f,0.f,0.f};
            for(int i=0;i<nm;++i) {
                BR_FRAME m=media+6*i;
                if(i<32) {
                    if(!(members & ~shells & (1u<<i))) continue;
                } else {
                    float a,b;
                    if(!mediumActive(m,mask,kind) || !clipMedium(m,o,d,next,a,b,kind) || b<=t) continue;
                    if(fieldInterval(m,o,d,t).y==0) continue;
                }
                k=k+coefficient(m,x,1,BR_GET(m[3]));
                if(offset>=0) source=source+coefficient(m,x,2,BR_GET(media[offset+i]));
            }
            if(offset>=0) sum=sum+tr*source*BR_VEC{emissionLength(k.x,dt),emissionLength(k.y,dt),emissionLength(k.z,dt)};
            tr=tr*beer(k*dt);
        }
        t=next;
    }
    return FieldSegment{sum,tr};
}
BR_FN BR_VEC fieldTransmittance(BR_FRAME media,int nm,BR_VEC o,BR_VEC d,float end,unsigned mask,int kind) {
    // Cycles drops unbounded object volumes when the ray escapes.
    if(mask && end>=3.e38f) {
        for(int i=0;i<nm;++i) {
            BR_FRAME m=media+6*i;
            if((int(m[5].x)&64) && mediumActive(m,mask,kind)) mask=crossBoundary(mask,m[4].x,false);
        }
    }
    return fieldIntegral(media,nm,-1,o,d,end,mask,kind).tr;
}
BR_FN FieldSegment fieldTransport(BR_FRAME media,int nm,int offset,BR_VEC o,BR_VEC d,float end,unsigned mask,int kind) {
    if(!offset) return FieldSegment{BR_VEC{0.f,0.f,0.f},fieldTransmittance(media,nm,o,d,end,mask,kind)};
    if(mask && end>=3.e38f) {
        for(int i=0;i<nm;++i) {
            BR_FRAME m=media+6*i;
            if(!(int(m[5].x)&64) || !mediumActive(m,mask,kind)) continue;
            // Open sheets attenuate finite emitters, but drop out on world escape.
            // These two integrals have different endpoints and cannot share a grid.
            float last=0;
            for(int j=0;j<nm;++j) {
                BR_FRAME source=media+6*j;
                BR_VEC le=BR_GET(media[offset+j]);
                float a,b;
                if(!(int(source[5].x)&64) && dot(le,le)>0 && mediumActive(source,mask,kind) && clipMedium(source,o,d,end,a,b,kind))
                    last=fmaxf(last,b);
            }
            BR_VEC sum=fieldIntegral(media,nm,offset,o,d,last,mask,kind).emission;
            return FieldSegment{sum,fieldTransmittance(media,nm,o,d,end,mask,kind)};
        }
    }
    return fieldIntegral(media,nm,offset,o,d,end,mask,kind);
}
)
