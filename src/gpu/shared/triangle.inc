// Pluecker side tests in ray-relative coordinates. Both incident triangles
// use the very same endpoints. Reversing an edge negates the difference
// while preserving the sum, even with fused multiply-add. Independent
// rounded barycentric bounds can instead reject a ray on both sides.
BR_SHADER(
BR_FN float edgeSide(BR_VEC a, BR_VEC b, BR_VEC d) {
    return dot(cross(a-b,a+b),d);
}
BR_FN bool coversRay(BR_VEC a, BR_VEC b, BR_VEC c, BR_VEC d) {
    float x=edgeSide(a,b,d), y=edgeSide(b,c,d), z=edgeSide(c,a,d);
    return (x>=0 && y>=0 && z>=0) || (x<=0 && y<=0 && z<=0);
}
)
