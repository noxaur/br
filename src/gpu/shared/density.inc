// Positive flags select fields via an integer offset. Negative offsets address box transforms or hulls.
BR_SHADER(
BR_FN BR_VEC boxLocal(BR_FRAME m, BR_VEC v, float w) {
    BR_FRAME rows=m[4].w>0 ? m+BR_BITS(m[5].w)+1 : m-int(m[4].w);
    return BR_VEC{dot(BR_GET(rows[0]),v)+w*rows[0].w,
                  dot(BR_GET(rows[1]),v)+w*rows[1].w,
                  dot(BR_GET(rows[2]),v)+w*rows[2].w};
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
    bool exiting=false;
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
        }
    }
    return BR_VEC{nearest,exiting ? 1.f : 0.f,0.f};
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
            if(BR_BITS(grid[3*mid].w)<i) a=mid+1;
            else b=mid;
        }
        if(a==count || BR_BITS(grid[3*a].w)!=i) return BR_VEC{0.f,0.f,0.f};
        i=a;
    }
    return BR_GET(grid[3*i+lane]);
}
BR_FN BR_VEC gridValue(BR_FRAME grid, BR_VEC p, int lane) {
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
    return shell ? shellCrossing(m+shell,o,d,a) : BR_VEC{3.4e38f,1.f,0.f};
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
BR_FN BR_VEC scatteringAt(BR_FRAME m, BR_VEC x) {
    return coefficient(m,x,0,BR_GET(m[2]))*fieldInterval(m,x,BR_VEC{1.f,.373f,.511f},0).y;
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
BR_FN BR_VEC fieldDistance(BR_FRAME m, BR_VEC o, BR_VEC d, float a, float b, float u, float t) {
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
BR_FN BR_VEC fieldTransmittance(BR_FRAME media, int nm, BR_VEC o, BR_VEC d, float end, unsigned mask, int kind) {
    BR_VEC tau={0.f,0.f,0.f};
    for(int i=0;i<nm;++i) {
        BR_FRAME m=media+6*i;
        float a,b;
        if(!mediumActive(m,mask,kind) || !clipMedium(m,o,d,end,a,b)) continue;
        while(a<b) {
            BR_VEC interval=fieldInterval(m,o,d,a);
            float stop=BR_BITS(m[5].z) ? fminf(b,interval.x) : b;
            if(interval.y>0) {
                int n=fieldSteps(m,d,stop-a,2.f);
                float dt=(stop-a)/float(n);
                BR_VEC sum={0.f,0.f,0.f};
                for(int j=0;j<n;++j)
                    sum=sum+coefficient(m,o+d*(a+(float(j)+.5f)*dt),1,BR_GET(m[3]));
                tau=tau+sum*dt;
            }
            if(stop<=a) break;
            a=stop;
        }
    }
    return beer(tau);
}
// Split at domain endpoints. Every active source sees the extinction of
// every other domain on the same subinterval, before advancing throughput.
BR_FN BR_VEC fieldEmission(BR_FRAME media,int nm,int offset,BR_VEC o,BR_VEC d,float end,unsigned mask,int kind) {
    BR_VEC sum={0.f,0.f,0.f}, tr={1.f,1.f,1.f};
    float t=0;
    while(t<end) {
        unsigned shells=0;
        float next=end;
        bool found=false;
        for(int i=0;i<nm;++i) {
            BR_FRAME m=media+6*i;
            float a,b;
            if(!mediumActive(m,mask,kind) || !clipMedium(m,o,d,end,a,b) || b<=t) continue;
            found=true;
            next=fminf(next,a>t ? a : b);
            if(a<=t && BR_BITS(m[5].z)) {
                BR_VEC hit=fieldInterval(m,o,d,t);
                next=fminf(next,hit.x);
                if(hit.y==0) shells|=1u<<i;
            }
        }
        if(!found || next<=t) break;
        int n=1;
        for(int i=0;i<nm;++i) {
            BR_FRAME m=media+6*i;
            float a,b;
            if(mediumActive(m,mask,kind) && clipMedium(m,o,d,next,a,b) && b>t) {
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
                float a,b;
                if(!mediumActive(m,mask,kind) || !clipMedium(m,o,d,next,a,b) || b<=t) continue;
                if(i<32 && (shells&(1u<<i))) continue;
                k=k+coefficient(m,x,1,BR_GET(m[3]));
                source=source+coefficient(m,x,2,BR_GET(media[offset+i]));
            }
            sum=sum+tr*source*BR_VEC{emissionLength(k.x,dt),emissionLength(k.y,dt),emissionLength(k.z,dt)};
            tr=tr*beer(k*dt);
        }
        t=next;
    }
    return sum;
}
)
