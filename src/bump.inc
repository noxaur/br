// Cycles svm_node_set_bump over a 3D fBM Noise Fac height on Object coordinates.
// Frames hold the three noise-space corner positions (object corner times
// Noise Scale) with strength, signed distance and filter width in w, then the
// rows of Noise Scale times the inverse world 3x3 with detail, roughness and 0
// in w. The rows take a world-space offset to a noise-space offset. ng faces
// the incoming ray as Cycles' flipped sd->Ng, nIn is the Normal input (the
// smooth or mapped normal on the same side) and dP is the compact position
// differential at the hit. Requires overlay.inc for overlayAmount.
BR_SHADER(
// Cycles bsdf_widen_dD for a diffuse closure, whose squared roughness is 1:
// max(dD, differential_widen_scale), where the scale is min(1, Filter Glossy)
// and Filter Glossy defaults to 1.
BR_FN float bumpWiden() {
    return 1.f;
}
// Noise Fac: normalized fBM, 0.5*sum/maxamp + 0.5, lacunarity 2, no distortion.
BR_FN float bumpHeight(BR_FRAME f, float x, float y, float z) {
    return .5f*overlayAmount(x,y,z,1.f,int(f[3].w),f[4].w) + .5f;
}
BR_FN BR_VEC bumpNormal(BR_FRAME f, float u, float v, BR_VEC nIn, BR_VEC ng, float dP) {
    float w = 1-u-v, strength = f[0].w, scale = f[1].w, width = f[2].w;
    // differential_from_compact(Ng, dP) with Cycles' make_orthonormals.
    BR_VEC a = ng.x != ng.y || ng.x != ng.z ? BR_VEC{ng.z-ng.y, ng.x-ng.z, ng.y-ng.x}
                                            : BR_VEC{ng.z-ng.y, ng.x+ng.z, -ng.y-ng.x};
    a = BR_NORM(a);
    BR_VEC dx = a*dP, dy = cross(ng,a)*dP;
    BR_VEC rx = cross(dy,nIn), ry = cross(nIn,dx);
    // Height at P and at P + dPdx/dy * filter width, offsets taken to noise space.
    BR_VEC p = BR_GET(f[0])*w + BR_GET(f[1])*u + BR_GET(f[2])*v;
    BR_VEC r0 = BR_GET(f[3]), r1 = BR_GET(f[4]), r2 = BR_GET(f[5]);
    float hc = bumpHeight(f, p.x, p.y, p.z);
    float hx = bumpHeight(f, p.x + width*dot(r0,dx), p.y + width*dot(r1,dx), p.z + width*dot(r2,dx));
    float hy = bumpHeight(f, p.x + width*dot(r0,dy), p.y + width*dot(r1,dy), p.z + width*dot(r2,dy));
    float det = dot(dx,rx);
    BR_VEC grad = rx*(hx-hc) + ry*(hy-hc);
    BR_VEC r = nIn*(width*fabs(det)) - grad*(det < 0 ? -scale : scale);
    float l2 = dot(r,r);
    // safe_normalize; a zero result keeps the input normal, as in Cycles.
    if (!(l2 > 0)) return nIn;
    r = r*(1/sqrt(l2));
    if (strength == 1) return r;
    r = r*strength + nIn*(1-strength);
    // Unlike Cycles' NaN, a degenerate blend keeps the input normal.
    return dot(r,r) > 1e-30f ? BR_NORM(r) : nIn;
}
)
