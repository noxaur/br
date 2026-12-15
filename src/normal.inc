// Cycles svm_node_normal_map. Frames point at three object-space corner normals
// (strengths in w) followed by the object's inverse transpose columns. ng faces
// the incoming ray and n is the unmapped shading normal on the same side.
BR_SHADER(
BR_FN BR_VEC mapToWorld(BR_FRAME f, float x, float y, float z) {
    return BR_GET(f[3])*x + BR_GET(f[4])*y + BR_GET(f[5])*z;
}
// Cycles negates mapped normals on backfacing hits, after the object transform.
BR_FN float mapFacing(BR_FRAME f, BR_VEC base, BR_VEC ng) {
    return dot(mapToWorld(f, base.x, base.y, base.z), ng) < 0 ? -1.f : 1.f;
}
// Tangents with their bitangent signs precede the normals. Unlike Cycles' NaN
// path, a degenerate result keeps the unmapped normal directly.
BR_FN BR_VEC tangentNormal(BR_FRAME t, BR_VEC rgb, float u, float v, BR_VEC n, BR_VEC ng) {
    BR_FRAME f = t + 3;
    float w = 1-u-v, strength = f[0].w;
    BR_VEC base = BR_GET(f[0])*w + BR_GET(f[1])*u + BR_GET(f[2])*v;
    if (strength == 0 || !(dot(base,base) > 1e-20f)) return n;
    // Interpolate the tangent and sign unnormalized but normalize the base normal.
    base = BR_NORM(base);
    BR_VEC tangent = BR_GET(t[0])*w + BR_GET(t[1])*u + BR_GET(t[2])*v;
    float sign = t[0].w*w + t[1].w*u + t[2].w*v;
    float s = strength < 0 ? 0.f : strength < 1 ? strength : 1.f;
    BR_VEC q = tangent*((2*rgb.x-1)*strength) + cross(base,tangent)*(sign*(2*rgb.y-1)*strength)
             + base*(1+(2*rgb.z-2)*s);
    BR_VEC r = mapToWorld(f, q.x, q.y, q.z);
    if (!(dot(r,r) > 1e-30f)) return n;
    return BR_NORM(r) * mapFacing(f, base, ng);
}
// Object space maps blend linearly toward n by the interpolated corner strength.
BR_FN BR_VEC objectNormal(BR_FRAME f, BR_VEC rgb, float u, float v, BR_VEC n, BR_VEC ng) {
    float w = 1-u-v, strength = f[0].w*w + f[1].w*u + f[2].w*v;
    BR_VEC r = mapToWorld(f, 2*rgb.x-1, 2*rgb.y-1, 2*rgb.z-1);
    if (!(dot(r,r) > 1e-30f)) return n;
    BR_VEC base = BR_GET(f[0])*w + BR_GET(f[1])*u + BR_GET(f[2])*v;
    r = BR_NORM(r) * mapFacing(f, base, ng);
    if (strength == 1) return r;
    r = n + (r - n)*(strength > 0 ? strength : 0.f);
    return dot(r,r) > 1e-30f ? BR_NORM(r) : n;
}
)
