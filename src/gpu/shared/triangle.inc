// Pluecker side tests in ray-relative coordinates. Both incident triangles
// use the very same endpoints. Reversing an edge negates the difference
// while preserving the sum, even with fused multiply-add. Independent
// rounded barycentric bounds can instead reject a ray on both sides.
BR_SHADER(
// In a ray's image plane, the foot on the projected segment determines
// its intercept u. The signed distance in radii gives the rounded normal.
// Return (u, v, distance) and a negative distance for a miss.
BR_FN BR_VEC ribbonHit(BR_VEC a, BR_VEC b, BR_VEC radii, BR_VEC o, BR_VEC d) {
    BR_VEC miss = {0.f,0.f,-1.f};
    BR_VEC axis=b-a, side=cross(d,axis), ao=o-a;
    float den=dot(side,side);
    if (!(den>0)) return miss;
    float u=dot(ao,cross(side,d))/den;
    if (!(u>=0 && u<=1)) return miss;
    float r=radii.x*(1-u)+radii.y*u;
    float t=dot(axis*u-ao,d)/dot(d,d);
    if (!(r>0 && t>2*r)) return miss;
    float v=dot(ao,side)/(sqrt(den)*r);
    if (!(v>=-1 && v<=1)) return miss;
    BR_VEC hit = {u,v,t};
    return hit;
}
BR_FN BR_VEC ribbonSide(BR_VEC axis, BR_VEC d) {
    BR_VEC side=cross(d,axis);
    return side*(1.f/sqrt(dot(side,side)));
}
BR_FN BR_VEC ribbonNormal(BR_VEC axis, BR_VEC d, float v) {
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
