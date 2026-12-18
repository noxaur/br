// SPDX-License-Identifier: MIT AND Apache-2.0
// SPDX-FileCopyrightText: 2011-2013 Intel Corporation
// SPDX-FileCopyrightText: 2011-2022 Blender Foundation
// Frame convention from Cycles, adapted for br. See THIRD_PARTY_NOTICES.md.
// Shirley-Chiu concentric disk and Heitz projected-area GGX visible normals.
BR_SHADER(
BR_FN BR_VEC cyclesDisk(float u,float v) {
    float x=u*2-1,y=v*2-1;
    if(x==0 && y==0) return BR_VEC{};
    bool swap=fabs(y)>=fabs(x);
    float r=swap ? y : x;
    float a=.7853981634f*(swap ? x : y)/r;
    float p=r*cos(a),q=r*sin(a);
    return BR_VEC{swap?q:p,swap?p:q,0};
}
BR_FN BR_VEC cyclesTangent(BR_VEC n) {
    BR_VEC axis={n.x==n.y && n.y==n.z ? -1.f : 1.f,1,1};
    return BR_NORM(cross(axis,n));
}
BR_FN BR_VEC cyclesDiffuse(BR_VEC n,BR_VEC draw) {
    BR_VEC xy=cyclesDisk(draw.x,draw.y), t=cyclesTangent(n);
    float z2=1.f-dot(xy,xy);
    return t*xy.x+cross(n,t)*xy.y+n*sqrt(z2>0 ? z2 : 0.f);
}
BR_FN BR_VEC cyclesVisible(BR_VEC n,BR_VEC view,BR_VEC axis,float u,float v) {
    BR_VEC lateral=cross(n,view);
    bool oblique=dot(lateral,lateral)>1e-7f;
    BR_VEC a=oblique ? BR_NORM(lateral) : axis;
    BR_VEC b=cross(oblique ? view : n,a);
    BR_VEC disk=cyclesDisk(u,v);
    float rim2=1-disk.x*disk.x;
    float rim=sqrt(rim2>0 ? rim2 : 0.f);
    float y=disk.y+(rim-disk.y)*(.5f-.5f*dot(view,n));
    float z2=rim2-y*y;
    BR_VEC h=a*disk.x+b*y+view*sqrt(z2>0 ? z2 : 0.f);
    float height=dot(h,n);
    return height<0 ? h-n*height : h;
}
)
