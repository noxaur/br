// Domain directory ends immediately before the 17x17 energy table.
// Slot zero is the world, then local lamps, then distant lamps.
BR_SHADER(
// Same two-proposal estimator as domains::sky_sample. The CDF is
// immediately before the three environment mapping frames.
struct SkySample { BR_VEC direction; float weight; };
BR_FN SkySample sampleSky(BR_FRAME data, BR_VEC n, BR_VEC tangent, float u, float v) {
    BR_FRAME map=data+BR_BITS(data[4].w)-3;
    int w=int(map[0].z), h=int(map[1].z);
    BR_FRAME cells=map-w*h;
    const float pi=3.14159265359f;
    BR_VEC d;
    int i;
    if (u<.5f) {
        float x=2.f*u;
        int left=0,right=w*h;
        while(left<right) {
            int mid=left+(right-left)/2;
            if(cells[mid].x<=x) left=mid+1;
            else right=mid;
        }
        i=left;
        float prev=i>0 ? cells[i-1].x : 0.f;
        float angle=2*pi*(.5f-((i%w)+(x-prev)/(cells[i].x-prev))/w);
        float z=cells[i].z+(cells[i].w-cells[i].z)*v;
        float r=sqrt(higher(0.f,1-z*z));
        d=BR_VEC{r*cos(angle),r*sin(angle),z};
    } else {
        float angle=2*pi*(2*u-1);
        d=BR_NORM((tangent*cos(angle)+cross(n,tangent)*sin(angle))*sqrt(v)+n*sqrt(higher(0.f,1-v)));
        int x=int((.5f-atan2(d.y,d.x)/(2*pi))*w);
        int y=int((.5f+asin(lower(1.f,higher(-1.f,d.z)))/pi)*h);
        i=(y>=h ? h-1 : y<0 ? 0 : y)*w+(x>=w || x<0 ? 0 : x);
    }
    float pdf=dot(n,d)/pi;
    return SkySample{d,pdf>0 ? 2*pdf/(pdf+cells[i].y) : 0.f};
}
BR_FN int domainCode(BR_FRAME data, int slot) {
    if (!(int(data[5].z)&32768)) return 0;
    return BR_BITS(data[BR_BITS(data[0].w)-290-slot].x);
}
BR_FN BR_VEC domainEmission(BR_FRAME data, int code, BR_VEC p, BR_VEC n, BR_VEC d,
                            float2 uv, ShaderPath path) {
    ShaderContext ctx={};
    ctx.path=path;
    ctx.background=!path.sampled;
    ctx.normal=ctx.geometric=n;
    ctx.incoming=d*(-1.f);
    BR_VEC zero={0,0,0};
    return shaderSurface(data+code,data+BR_BITS(data[4].w),data,0,uv,p,ctx,zero,0,0,zero,0,false,false,true,true).emission;
}
BR_FN BR_VEC skyFactor(BR_FRAME data, BR_VEC d, ShaderPath path, int slot=0) {
    BR_VEC one={1,1,1};
    int code=domainCode(data,slot);
    if (!code) return one;
    path.distance=3.402823466e38f;
    if (slot) {
        ++path.depth;
        path.sampled=true;
        path.shadow=false;
    }
    float2 uv={0,0};
    return domainEmission(data,code,slot ? d*(-1.f) : d,d*(-1.f),d,uv,path);
}
BR_FN float cameraLampDistance(BR_FRAME light, BR_VEC o, BR_VEC d) {
    if (light[0].w==0) return cameraPointDistance(light,o,d);
    if (light[0].w==3) {
        // A camera-visible spot (cone raised by 4): the disk of its radius facing the ray, as for a point.
        if (!(light[1].w>2.f)) return -1.f;
        BR_VEC c=BR_GET(light[0])-o;
        float along=dot(c,d), r=diskRadius(light);
        BR_VEC off=c-d*along;
        float disc=r*r-dot(off,off);
        return disc>=0 ? along-sqrt(disc) : -1.f;
    }
    if (light[2].w>=0) return -1.f;
    BR_VEC n=BR_GET(light[4]), c=BR_GET(light[0])-o;
    float facing=dot(n,d);
    if (!(facing>0)) return -1.f;
    float t=dot(c,n)/facing;
    BR_VEC q=d*t-c,u=BR_GET(light[2]),v=BR_GET(light[3]),a=cross(u,v);
    float x=dot(cross(q,v),a)/dot(a,a),y=dot(cross(u,q),a)/dot(a,a);
    if (light[0].w==2 ? x*x+y*y>.25f : (fabs(x)>.5f || fabs(y)>.5f)) return -1.f;
    return t;
}
// Delay division by the disk area until after clamping in power units.
// An otherwise finite point can overflow when converted to radiance.
BR_FN float cameraLampArea(BR_FRAME light) {
    if (light[0].w!=0 && light[0].w!=3) return 1.f;
    float r=diskRadius(light);
    return 3.14159265359f*r*r;
}
BR_FN BR_VEC cameraLampPower(BR_FRAME light,float t) {
    if (light[0].w==0) return BR_GET(light[2]);
    if (light[0].w==3) return BR_GET(light[1]);
    BR_VEC n=cross(BR_GET(light[2]),BR_GET(light[3]));
    float area=sqrt(dot(n,n))*(light[0].w==2 ? .785398163397f : 1.f);
    return BR_GET(light[1])*(areaFalloff(light,t*t)/area);
}
BR_FN BR_VEC lampFactor(BR_FRAME data, BR_FRAME light, int k, BR_VEC o, BR_VEC d, float t, ShaderPath path) {
    BR_VEC one={1,1,1};
    float gain=1;
    if ((light[0].w==1 || light[0].w==2) && light[4].w>0) {
        BR_VEC back=BR_GET(light[4]), side=cross(back,d);
        float c=dot(back,d);
        float tangent=fabs(light[2].w);
        gain=c<=0 ? 0.f : tangent<1e-7f ? (dot(side,side)<=1e-10f ? 3.14159265359f : 0.f)
            : higher(tangent-sqrt(dot(side,side))/c,0)*light[4].w;
    }
    int code=domainCode(data,k+1);
    if (!code) return one*gain;
    path.distance=t;
    ++path.depth;
    path.sampled=true;
    path.shadow=false;
    BR_VEC p=o+d*t, q=p-BR_GET(light[0]), n=d*(-1.f);
    float2 uv={0,0};
    if (light[0].w==1 || light[0].w==2) {
        n=BR_GET(light[4])*(-1.f);
        BR_VEC u=BR_GET(light[2]),v=BR_GET(light[3]);
        uv.x=shaderUnit(.5f+dot(q,u)/dot(u,u));
        uv.y=shaderUnit(.5f+dot(q,v)/dot(v,v));
    } else if (sphereLight(light)) n=BR_NORM(q);
    return domainEmission(data,code,p,n,d,uv,path)*gain;
}
)
