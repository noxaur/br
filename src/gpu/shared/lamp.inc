// Shared local-light proposal for surface, transmission and volume vertices.
// A point with radius samples the projected disk facing the shading point.
BR_SHADER(
// Only the direct sampling proposal is gated. Rays that hit a lamp
// continue to see its radiance regardless of the sampling limit.
BR_FN bool beyondLightLimit(BR_FRAME data, int index, int depth) {
    int header=BR_BITS(data[5].w);
    if(!header || data[header].w==0) return false;
    float limit=data[header+1+index].x;
    return limit>=0 && depth>limit;
}
BR_FN bool castsShadow(BR_FRAME light) { return BR_BITS(light[3].w)>=0; }
BR_FN int lampFlags(BR_FRAME light) { return int(fabs(light[3].w)); }
BR_FN float areaFalloff(BR_FRAME light, float d2) {
    float smoothing = light[1].w;
    return smoothing > 0 ? d2/(d2+smoothing) : 1.f;
}
// Ratio of the projected spread disk area to the emitter area.
// Zero indicates a collimated source with no competing continuous PDF.
BR_FN float spreadRatio(BR_FRAME light,float height,float area) {
    if (!(light[4].w>0 && height>0)) return 1.f;
    float tangent=fabs(light[2].w);
    if (tangent<1e-7f) return 0;
    float radius=height*tangent;
    float ratio=3.14159265359f*radius*radius/area;
    return ratio<1 ? ratio : 1.f;
}
struct LampTarget { BR_VEC w; float projection, ratio; };
BR_FN float diskRadius(BR_FRAME light) { return fabs(light[4].w); }
BR_FN bool sphereLight(BR_FRAME light) { return light[4].w<0; }
// kernel/light/spot.h applies the cone only to points outside a sphere spot light (d_sq > r_sq).
BR_FN float spotAt(BR_FRAME light, BR_VEC p, BR_VEC ray) {
    BR_VEC c=BR_GET(light[0])-p;
    float r=diskRadius(light);
    return sphereLight(light) && dot(c,c)<=r*r ? 1.f : spotAttenuation(light,ray);
}
// Camera rays see the sphere silhouette. Its radiance is independent of
// the intensity sampled by indirect rays. A zero RGB leaves legacy lights hidden.
BR_FN float cameraPointDistance(BR_FRAME light, BR_VEC o, BR_VEC d) {
    if(light[0].w!=0 || !(light[2].x>0 || light[2].y>0 || light[2].z>0)) return -1.f;
    BR_VEC c=BR_GET(light[0])-o;
    float along=dot(c,d), r=diskRadius(light);
    BR_VEC off=c-d*along;
    float disc=r*r-dot(off,off);
    return disc>=0 ? along-sqrt(disc) : -1.f;
}
// Distance to a sphere light along o+t*d and the solid angle it subtends at o, or t<0.
struct SphereHit { float t, solid; };
BR_FN SphereHit sphereLightHit(BR_FRAME light, BR_VEC o, BR_VEC d) {
    BR_VEC c=BR_GET(light[0])-o;
    float r=diskRadius(light), r2=r*r, d2=dot(c,c), along=dot(c,d);
    float root=r2-d2+along*along;
    SphereHit hit={-1.f,0.f};
    if(!(root>=0)) return hit;
    bool outside=d2>r2;
    float x=outside ? r2/d2 : 0.f;
    hit.solid=outside ? 6.28318530718f*x/(1+sqrt(1-x)) : 12.5663706144f;
    hit.t=outside ? along-sqrt(root) : along+sqrt(root);
    return hit;
}
BR_FN bool finiteLight(BR_FRAME light) {
    return (light[0].w==0 || light[0].w==3) ? diskRadius(light)>0 : true;
}
BR_FN LampTarget lampTarget(BR_FRAME light, BR_VEC o, float u, float v, bool solid, bool cycles=false) {
    LampTarget sample={BR_GET(light[0])-o,1.f,0.f};
    float kind=light[0].w;
    if(kind==0 || kind==3) {
        float r=diskRadius(light), d2=dot(sample.w,sample.w);
        if(sphereLight(light)) {
            // Cycles samples the cone a sphere subtends, or every direction from inside it.
            // The projection keeps intensity*projection/t^2 equal to radiance/pdf.
            float r2=r*r, dist=sqrt(d2), cosine, spread;
            bool outside=d2>r2;
            BR_VEC disk={};
            if(cycles && outside) {
                disk=cyclesDisk(u,v);
                u=dot(disk,disk);
            }
            if(outside) {
                float x=r2/d2, cap=x/(1+sqrt(1-x));
                cosine=1-u*cap; spread=2*cap;
            } else { cosine=1-2*u; spread=4; }
            float root=r2-d2+d2*cosine*cosine;
            root=root>0 ? sqrt(root) : 0.f;
            float t=outside ? dist*cosine-root : dist*cosine+root;
            sample.projection=spread*t*t/r2;
            // At the center every axis gives the same uniform 4π proposal.
            BR_VEC axis=d2>0 ? BR_NORM(sample.w) : BR_VEC{0.f,0.f,1.f};
            if(cycles && outside) {
                BR_VEC a=cyclesTangent(axis);
                float scale=sqrt(spread*.5f*(1+cosine));
                sample.w=(axis*cosine+(a*disk.x+cross(axis,a)*disk.y)*scale)*t;
            } else sample.w=directionAbout(axis,cosine,v)*t;
        } else if(r>0 && d2>0) {
            float dist=sqrt(d2+u*r*r);
            sample.projection=sqrt(d2)/dist;
            sample.w=directionAbout(BR_NORM(sample.w),sample.projection,v)*dist;
        }
    } else if(kind!=3) {
        BR_VEC w;
        float ratio;
        if (light[4].w>0) {
            BR_VEC n=BR_GET(light[4]), a=BR_GET(light[2]), b=BR_GET(light[3]), normal=cross(a,b);
            float h=dot(sample.w,n), nn=dot(normal,normal);
            float area=sqrt(nn)*(kind==2 ? .785398163397f : 1.f);
            float fraction=spreadRatio(light,h,area);
            if (fraction<1) {
                BR_VEC axis=BR_NORM(a);
                float phi=6.28318530718f*v, r=fraction>0 ? h*fabs(light[2].w)*sqrt(u) : 0;
                BR_VEC offset=n*h+(axis*cos(phi)+cross(n,axis)*sin(phi))*r;
                BR_VEC q=offset-sample.w;
                float x=dot(cross(q,b),normal)/nn,y=dot(cross(a,q),normal)/nn;
                bool inside=kind==2 ? x*x+y*y<=.25f : fabs(x)<=.5f && fabs(y)<=.5f;
                sample.projection=inside ? (fraction>0 ? fraction : h*h/area) : 0.f;
                sample.w=offset;
                return sample;
            }
        }
        if(solid && kind==1 && rectSolidAngle(light,o,u,v,w,ratio)) {
            sample.w=w;
            sample.ratio=ratio;
        } else {
            float x=u-.5f,y=v-.5f;
            if(kind==2) {
                float r=.5f*sqrt(u), phi=6.28318530718f*v;
                x=r*cos(phi); y=r*sin(phi);
            }
            sample.w=sample.w+BR_GET(light[2])*x+BR_GET(light[3])*y;
        }
    }
    return sample;
}
// Light-centered distance proposal on [a,b] along o+t*d (Kulla and Fajardo 2012). It cancels
// the inverse-square peak of a point or spot light in a medium. With draw, choose t from u.
// Otherwise return the density at t. A zero density means the proposal does not apply.
struct Equiangular { float t, pdf; };
BR_FN bool volumeLocalLight(BR_FRAME light) {
    return (light[0].w==0 || light[0].w==3) && !(lampFlags(light)&8);
}
BR_FN Equiangular equiangular(BR_FRAME light, BR_VEC o, BR_VEC d, float a, float b, float t, float u, bool draw) {
    Equiangular e={0.f,0.f};
    BR_VEC c=BR_GET(light[0])-o;
    float along=dot(c,d);
    BR_VEC off=c-d*along;
    float near=sqrt(dot(off,off));
    if(!(near>0 && b>a)) return e;
    float lo=atan((a-along)/near), hi=atan((b-along)/near);
    if(!(hi>lo)) return e;
    float offset=t-along;
    if(draw) offset=near*tan(lo+u*(hi-lo));
    else if(!(t>=a && t<=b)) return e;
    e.t=along+offset;
    if(e.t<a) e.t=a;
    if(e.t>b) e.t=b;
    e.pdf=near/((hi-lo)*(near*near+offset*offset));
    return e;
}
// Analytic light sample for a broadened glass closure. The shadow origin
// must be on the outgoing side, including for transmitted light.
struct GlassLight { BR_VEC l, power; float dist, invPdf; };
// Match the same directional weights at the light sample and the BSDF hit.
// Cycles uses a rectangle's solid angle, or projected area for disks.
BR_FN float glassAreaInvPdf(BR_FRAME light, BR_VEC p, float area, float cosine, float dist) {
    BR_VEC offset;
    float ratio;
    float fraction=spreadRatio(light,dist*cosine,area);
    if (fraction<1) return fraction*area*cosine/(dist*dist);
    if (light[0].w == 1 && rectSolidAngle(light,p,.5f,.5f,offset,ratio)) return area*ratio;
    return area*cosine/(dist*dist);
}
// RGB factor on the uniform radiance of Sun k toward unit d inside its disk (scene Sun::tint):
// the Cycles sky Sun gradient between its bottom and top, limb darkening and horizon cut.
// table is the Sun header frame.
BR_FN BR_VEC sunTint(BR_FRAME table, int k, BR_VEC d) {
    BR_FRAME sun = table+1+3*k;
    BR_VEC axis = BR_GET(sun[0]);
    BR_VEC rgb = axis;
    rgb.x = 1; rgb.y = 1; rgb.z = 1;
    if (table[0].z == 0) return rgb;
    BR_FRAME disc = table+1+3*int(table[0].x)+2*k;
    if (disc[1].w == 0) return rgb;
    float dz = d.z < -1.f ? -1.f : d.z > 1.f ? 1.f : d.z;
    float az = axis.z < -1.f ? -1.f : axis.z > 1.f ? 1.f : axis.z;
    float elevation = asin(dz);
    if (!(elevation > disc[0].w)) return rgb*0.f;
    BR_VEC chord = d-axis;
    float span = .5f*sqrt(dot(chord,chord));
    float x = 2*asin(span > 1.f ? 1.f : span)/(.5f*sun[0].w);
    float limb = 1-.6f*(1-sqrt(x < 1.f ? 1-x*x : 0.f));
    float y = (elevation-asin(az))/sun[0].w+.5f;
    BR_VEC bottom = BR_GET(disc[0]);
    rgb = bottom+(BR_GET(disc[1])-bottom)*y;
    rgb.x = rgb.x > 0 ? rgb.x*limb : 0.f;
    rgb.y = rgb.y > 0 ? rgb.y*limb : 0.f;
    rgb.z = rgb.z > 0 ? rgb.z*limb : 0.f;
    return rgb;
}
BR_FN GlassLight glassLight(BR_FRAME light, bool sun, BR_VEC p, float u, float v, bool cycles) {
    GlassLight s = {};
    if (sun) {
        s.l = sunDirection(BR_GET(light[0]),light[0].w,u,v);
        s.dist = 3.4e38f;
        float c = cos(.5f*light[0].w);
        s.power = BR_GET(light[1])*(2.f/(1+c));
        s.invPdf = 6.28318530718f*(1-c);
        return s;
    }
    LampTarget target=lampTarget(light,p,u,v,true,cycles);
    BR_VEC w = target.w;
    bool spot = light[0].w==3, area = light[0].w!=0 && !spot;
    float r2 = dot(w,w);
    if (!(r2>0)) return s;
    s.dist = sqrt(r2);
    s.l = w*(1/s.dist);
    float scale = 1;
    if (area) {
        // GPU area power is already divided by pi.
        scale = dot(BR_GET(light[4]),s.l);
        BR_VEC normal = cross(BR_GET(light[2]),BR_GET(light[3]));
        float size = sqrt(dot(normal,normal))*(light[0].w==2 ? .785398163397f : 1.f);
        if (scale>0 && target.ratio>0) scale=target.ratio*r2;
        scale*=target.projection;
        s.invPdf = light[4].w>0 && fabs(light[2].w)<1e-7f ? 0.f : size*scale/r2;
        scale *= areaFalloff(light,r2);
    } else {
        float radius2 = diskRadius(light)*diskRadius(light);
        scale = target.projection;
        s.invPdf = 3.14159265359f*radius2*scale/r2;
        if(spot) scale*=spotAt(light,p,s.l*(-1.f));
    }
    if (scale > 0) s.power = BR_GET(light[1])*(scale/r2);
    return s;
}
)
