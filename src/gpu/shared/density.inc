// Positive offsets address fields and negative offsets address box transforms or hulls.
BR_SHADER(
BR_FN BR_VEC boxLocal(BR_FRAME m, BR_VEC v, float w) {
    BR_FRAME rows=m[4].w>0 ? m+int(m[4].w)+1 : m-int(m[4].w);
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
BR_FN float shellFraction(BR_FRAME grid, BR_VEC o, BR_VEC d, float a, float b) {
    int count=-int(grid[0].w);
    float t=a, sum=0;
    for(int j=0;j<count;++j) {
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
        if(exiting) {
            if(a==b) return 1;
            sum+=fminf(b,nearest)-t;
        }
        if(nearest>=b) break;
        t=nearest;
    }
    return a==b ? 0.f : fminf(1.f,fmaxf(0.f,sum/(b-a)));
}
BR_FN unsigned cameraInteriors(BR_FRAME media, int outside, int count, BR_VEC o, unsigned mask) {
    for(int i=outside;i<count;++i) {
        BR_FRAME m=media+5*i;
        int offset=BR_BITS(m[4].z);
        if(!offset) continue;
        unsigned bit=1u<<(int(m[4].x)-1);
        bool inside=shellFraction(m+offset,o,BR_VEC{1.f,.373f,.511f},0,0)>0;
        mask=inside ? mask|bit : mask&~bit;
    }
    return mask;
}
BR_FN float exteriorIor(BR_FRAME media, int outside, int count, unsigned mask, float slot) {
    float span=3.4e38f, ior=1;
    bool closed=false;
    for(int i=outside;i<count;++i) {
        BR_FRAME m=media+5*i;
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
BR_FN float gridDensity(BR_FRAME grid, BR_VEC p) {
    int nx=int(grid[0].x), ny=int(grid[0].y), nz=int(grid[0].z);
    float x=fminf(1.f,fmaxf(0.f,p.x))*(nx-1);
    float y=fminf(1.f,fmaxf(0.f,p.y))*(ny-1);
    float z=fminf(1.f,fmaxf(0.f,p.z))*(nz-1);
    int i=x>=nx-1 ? nx-2 : int(x), j=y>=ny-1 ? ny-2 : int(y), k=z>=nz-1 ? nz-2 : int(z);
    x-=i; y-=j; z-=k;
    int base=i+nx*(j+ny*k);
    float result=0;
    for (int a=0; a<2; ++a) {
        for (int b=0; b<2; ++b) {
            int r=base+nx*(a+ny*b);
            result+=((1-x)*densityValue(grid,r)+x*densityValue(grid,r+1))*(a ? y : 1-y)*(b ? z : 1-z);
        }
    }
    return result;
}
BR_FN BR_VEC scatteringAt(BR_FRAME m, BR_VEC x) {
    if (m[4].w<=0) return BR_GET(m[2]);
    BR_FRAME grid=m+int(m[4].w);
    if(grid[0].w<0) return BR_GET(m[2])*shellFraction(grid,x,BR_VEC{1.f,.373f,.511f},0,0);
    return BR_GET(m[2])*gridDensity(grid,(boxLocal(m,x,1)-BR_GET(m[0]))*BR_GET(m[4]));
}
BR_FN float averageDensity(BR_FRAME m, BR_VEC o, BR_VEC d, float a, float b) {
    if (m[4].w<=0) return 1;
    BR_FRAME grid=m+int(m[4].w);
    if(grid[0].w<0) return shellFraction(grid,o,d,a,b);
    BR_VEC start=(boxLocal(m,o+d*a,1)-BR_GET(m[0]))*BR_GET(m[4]);
    BR_VEC delta=boxLocal(m,d,0)*(b-a)*BR_GET(m[4]);
    BR_VEC cells=delta*(BR_GET(grid[0])-BR_VEC{1.f,1.f,1.f});
    float span=fmaxf(fabs(cells.x),fmaxf(fabs(cells.y),fabs(cells.z)));
    int n=int(fminf(1024.f,fmaxf(1.f,ceil(span))));
    float sum=0;
    for (int i=0; i<n; ++i)
        sum+=gridDensity(grid,start+delta*((float(i)+.5f)/float(n)));
    return sum/float(n);
}
)
