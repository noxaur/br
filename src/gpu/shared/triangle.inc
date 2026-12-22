// Pluecker side tests in ray-relative coordinates. Both incident triangles
// use the very same endpoints. Reversing an edge negates the difference
// while preserving the sum, even with fused multiply-add. Independent
// rounded barycentric bounds can instead reject a ray on both sides.
BR_SHADER(
// In a ray's image plane, the foot on the projected segment determines
// its intercept u. The signed distance in radii gives the rounded normal.
// Return (u, v, distance) and a negative distance for a miss.
BR_FN BR_VEC sphereAxis(BR_VEC d) {
    BR_VEC x={1.f,0.f,0.f}, y={0.f,1.f,0.f};
    BR_VEC q=cross(d,fabs(d.x)>.8f ? y : x);
    return q*(1.f/sqrt(dot(q,q)));
}
BR_FN BR_VEC decodeAxis(int code) {
    float x=float((code&2047)-1023)/1023.f, y=float((code>>11)-1023)/1023.f;
    float z=1-fabs(x)-fabs(y);
    if(z<0) {
        float orig=x;
        x=(1-fabs(y))*(orig<0 ? -1.f : 1.f);
        y=(1-fabs(orig))*(y<0 ? -1.f : 1.f);
    }
    BR_VEC q={x,y,z};
    return q*(1.f/sqrt(dot(q,q)));
}
BR_FN int curveFlags(float tag,float code) {
    if(tag==2.5f) return 5;
    return tag>2 ? (int(code)&3) : int(code);
}
BR_FN BR_VEC curveAxis(BR_VEC axis,float tag,float code,float u) {
    if(tag==2.5f) return BR_VEC{0.f,0.f,0.f};
    return tag>2 ? decodeAxis(int(tag)-3)*(1-u)+decodeAxis(int(code)>>2)*u : axis;
}
// Stateless opacity sampling as in Cycles gsplat_intersect_test
// (Blender Foundation, 2026, Apache-2.0). Hash the world-space hit.
BR_FN unsigned splatStep(unsigned x, unsigned y, int s) {
    return (x^y)-((y<<s)|(y>>(32-s)));
}
BR_FN float splatRandom(BR_VEC p) {
    unsigned seed=0xdeadbeefu+25u;
    unsigned a=seed+unsigned(BR_BITS(p.x)), b=seed+unsigned(BR_BITS(p.y)), c=seed+unsigned(BR_BITS(p.z));
    c=splatStep(c,b,14); a=splatStep(a,c,11); b=splatStep(b,a,25);
    c=splatStep(c,b,16); a=splatStep(a,c,4); b=splatStep(b,a,14);
    return float(splatStep(c,b,24))*(1.f/4294967296.f);
}
BR_FN BR_VEC splatLocal(BR_VEC v, BR_VEC x, BR_VEC y, BR_VEC z, BR_VEC s) {
    return BR_VEC{dot(v,x)/s.x,dot(v,y)/s.y,dot(v,z)/s.z};
}
BR_FN BR_VEC ribbonHit(BR_VEC a, BR_VEC b, BR_VEC radii, BR_VEC o, BR_VEC d, float tag) {
    BR_VEC miss = {0.f,0.f,-1.f};
    BR_VEC axis=b-a, side=cross(d,axis), ao=o-a;
    float dd=dot(d,d);
    int flags=curveFlags(tag,radii.z);
    if(flags==5) {
        BR_VEC x=decodeAxis(int(radii.x)), y=decodeAxis(int(radii.y));
        y=y-x*dot(x,y);
        y=y*(1.f/sqrt(dot(y,y)));
        BR_VEC z=cross(x,y), v=splatLocal(d,x,y,z,b);
        float t=-dot(splatLocal(ao,x,y,z,b),v)/dot(v,v);
        BR_VEC q=o+d*t, offset=q-a;
        float extent=b.x>b.y ? b.x : b.y;
        if(b.z>extent) extent=b.z;
        if(!(dot(offset,offset)<=extent*extent*2.f*log(100.f*radii.z))) return miss;
        BR_VEC w=splatLocal(offset,x,y,z,b);
        if(splatRandom(q)>radii.z*exp(-.5f*dot(w,w))) return miss;
        BR_VEC n=b.x<=b.y&&b.x<=b.z ? x : b.y<=b.z ? y : z;
        if(dot(n,d)>0.f) n=n*(-1.f);
        BR_VEC u=sphereAxis(d);
        return BR_VEC{dot(n,u),dot(n,cross(d,u)),t};
    }
    if(tag>2 && flags<2) {
        BR_VEC wa=cross(d,decodeAxis(int(tag)-3)), wb=cross(d,decodeAxis(int(radii.z)>>2));
        if(dot(wa,wa)==0 || dot(wb,wb)==0) return miss;
        wa=wa*(radii.x/sqrt(dot(wa,wa)));
        wb=wb*(radii.y/sqrt(dot(wb,wb)));
        BR_VEC p=a-o-wa,q=b-o-wb,s=a-o+wa,w=b-o+wb;
        for(int i=0;i<2;i++) {
            BR_VEC origin=i ? w : p, e=(i ? s : q)-origin, f=(i ? q : s)-origin;
            BR_VEC ng=cross(e,f);
            float det=dot(ng,d);
            if(fabs(det)<1e-25f) continue;
            float u=dot(cross(f,origin),d)/det, v=dot(cross(origin,e),d)/det;
            if(u< -1e-6f || v< -1e-6f || u+v>1.000001f) continue;
            if(i) { u=1-u; v=1-v; }
            float t=dot(origin,ng)/det;
            if(t>2*(radii.x*(1-u)+radii.y*u)) {
                BR_VEC hit={u<0 ? 0.f : u>1 ? 1.f : u,v<0 ? -1.f : v>1 ? 1.f : 2*v-1,t};
                return hit;
            }
        }
        return miss;
    }
    if(flags==4) {
        float t=-dot(ao,d)/dd, r=radii.x;
        BR_VEC q=ao+d*t, x=sphereAxis(d);
        float h=r*r-dot(q,q);
        if(h<0) return miss;
        float dt=sqrt(h/dd);
        BR_VEC hit={dot(q,x)/r,dot(q,cross(d,x))/r,t<dt ? t+dt : t-dt};
        return hit;
    }
    float den=dot(side,side);
    if (!(den>0)) return miss;
    float u=dot(ao,cross(side,d))/den;
    float t=dot(axis*u-ao,d)/dd;
    float across=dot(ao,side)/sqrt(den);
    float r=radii.x*(1-u)+radii.y*u;
    if(flags&2) {
        float aa=dot(axis,axis), du=dot(axis,d)/aa, dr=(radii.y-radii.x)*du;
        float k=den/aa-dr*dr, disc=r*r*den/aa-k*across*across;
        if(disc>=0 && k!=0) {
            float dt=(r*dr-sqrt(disc))/k;
            float v=u+du*dt, width=radii.x*(1-v)+radii.y*v;
            if(v>=0 && v<=1 && width>0) {
                float w=across/width;
                BR_VEC hit={v,w<-1 ? -1.f : w>1 ? 1.f : w,t+dt};
                return hit;
            }
        }
        if(!(flags&1) || radii.y<=0) return miss;
        r=radii.y;
        t=dot(axis-ao,d)/dd;
        BR_VEC q=ao+d*t-axis;
        float h=r*r-dot(q,q), w=across/r;
        if(h<0) return miss;
        BR_VEC hit={1.f,w<-1 ? -1.f : w>1 ? 1.f : w,t-sqrt(h/dd)};
        return hit;
    }
    if(u<0 || u>1 || r<=0 || t<=2*r || fabs(across)>r) return miss;
    BR_VEC hit = {u,across/r,t};
    return hit;
}
// Triangles store probability per area. Spheres and round strands store
// selection probability and sample a cone around their enclosing sphere.
BR_FN float emitterWidth(BR_VEC axis, BR_VEC radii, BR_VEC center) {
    float radius=.5f*sqrt(dot(axis,axis))+(radii.x>radii.y ? radii.x : radii.y);
    float r2=radius*radius, d2=dot(center,center);
    if(d2<=r2) return 2.f;
    float s2=r2/d2;
    return s2/(1.f+sqrt(1.f-s2));
}
BR_FN float emitterPdf(BR_VEC a,BR_VEC b,BR_VEC c,float tag,BR_VEC origin,BR_VEC d,float r,float density) {
    if(tag>=2) {
        float width=emitterWidth(b-a,c,a-origin+(b-a)*.5f);
        return density/(6.28318530718f*width);
    }
    BR_VEC n=cross(b-a,c-a);
    return density*r*r/fabs(dot(n*(1.f/sqrt(dot(n,n))),d));
}
struct EmitterPoint { BR_VEC offset; float u,v,pdf; };
BR_FN EmitterPoint emitterPoint(BR_VEC a,BR_VEC b,BR_VEC c,float tag,BR_VEC origin,float u,float v,float density) {
    if(tag>=2) {
        BR_VEC center=a-origin+(b-a)*.5f;
        float width=emitterWidth(b-a,c,center);
        BR_VEC axis=width==2 ? BR_VEC{0,0,1} : center*(1.f/sqrt(dot(center,center)));
        BR_VEC x=sphereAxis(axis);
        float z=width*u, phi=6.28318530718f*v;
        BR_VEC d=axis*(1.f-z)+(x*cos(phi)+cross(axis,x)*sin(phi))*sqrt(z*(2.f-z));
        BR_VEC hit=ribbonHit(a,b,c,origin,d,tag);
        if(!(hit.z>0)) return EmitterPoint{BR_VEC{0,0,0},0,0,0};
        return EmitterPoint{d*hit.z,hit.x,hit.y,density/(6.28318530718f*width)};
    }
    float x=sqrt(u)*(1.f-v), y=sqrt(u)*v;
    BR_VEC delta=a+(b-a)*x+(c-a)*y-origin;
    float r=sqrt(dot(delta,delta));
    return EmitterPoint{delta,x,y,emitterPdf(a,b,c,tag,origin,delta*(1.f/r),r,density)};
}
BR_FN BR_VEC ribbonSide(BR_VEC axis, BR_VEC d) {
    BR_VEC side=cross(d,axis);
    return dot(side,side)>0 ? side*(1.f/sqrt(dot(side,side))) : sphereAxis(d);
}
BR_FN BR_VEC ribbonNormal(BR_VEC axis, BR_VEC d, float u, float v) {
    if(dot(axis,axis)==0) {
        BR_VEC x=sphereAxis(d);
        float h=1-u*u-v*v;
        return x*u+cross(d,x)*v-d*sqrt(h>0 ? h : 0.f);
    }
    BR_VEC side=ribbonSide(axis,d), center=cross(side,axis);
    return side*v+center*(sqrt(1.f-v*v)*(1.f/sqrt(dot(center,center))));
}
BR_FN float edgeSide(BR_VEC a, BR_VEC b, BR_VEC d) {
    return dot(cross(a-b,a+b),d);
}
BR_FN bool coversRay(BR_VEC a, BR_VEC b, BR_VEC c, BR_VEC d) {
    float x=edgeSide(a,b,d), y=edgeSide(b,c,d), z=edgeSide(c,a,d);
    return (x>=0 && y>=0 && z>=0) || (x<=0 && y<=0 && z<=0);
}
)
