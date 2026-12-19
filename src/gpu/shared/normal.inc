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
// Cycles bump_shadowing_term for a diffuse closure with bump map correction on:
// ns is the unmapped normal (sd->N), n the mapped one (sc->N) and i the outgoing
// light or bounce direction. It removes light behind the unmapped surface and
// smooths the terminator with a GGX G1 whose roughness grows with the tilt.
// bump_shadowing_term of an evaluated glossy closure: only the side test, no softening (B18).
BR_FN float bumpHemisphere(BR_VEC ns, BR_VEC n, BR_VEC i) {
    if (ns.x == n.x && ns.y == n.y && ns.z == n.z) return 1.f;
    return dot(ns,i)*dot(ns,n)*dot(n,i) < 0 ? 0.f : 1.f;
}
BR_FN float bumpShadowing(BR_VEC ns, BR_VEC n, BR_VEC i) {
    if (ns.x == n.x && ns.y == n.y && ns.z == n.z) return 1.f;
    float cosNsI = dot(ns,i), cosNsN = dot(ns,n), cosNI = dot(n,i);
    if (cosNsI*cosNsN*cosNI < 0) return 0.f;
    float ci = fabs(cosNsI), cd = fabs(cosNsN);
    if (cd >= 1 || ci >= 1) return 1.f;
    if (!(ci >= 1e-6f)) return 0.f;
    // A mapped normal perpendicular to ns saturates the roughness instead of dividing by 0.
    float a2 = cd > 0 ? .125f*(1/(cd*cd)-1) : 1.f;
    a2 = a2 < 1 ? a2 : 1.f;
    float t2 = 1/(ci*ci)-1;
    return 1/(1+.5f*(sqrt(1+a2*(t2 > 0 ? t2 : 0.f))-1));
}
)
