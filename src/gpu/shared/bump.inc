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
BR_FN float noiseFactor(BR_VEC p, float detail, float rough) {
    float sum=0, weight=0, amp=1;
    for (int i=0; i<=int(detail); ++i) {
        sum += amp*perlin3(p.x,p.y,p.z);
        weight += amp;
        amp *= rough;
        p = p*2.f;
    }
    float base = sum/weight, fraction = detail-floor(detail);
    if (fraction > 0) {
        float next = (sum + amp*perlin3(p.x,p.y,p.z))/(weight+amp);
        base += fraction*(next-base);
    }
    return .5f*base + .5f;
}
BR_FN BR_VEC noiseRamp(BR_FRAME f, float u, float v) {
    BR_VEC p = BR_GET(f[3])*(1-u-v) + BR_GET(f[4])*u + BR_GET(f[5])*v;
    float fac = noiseFactor(p, f[0].x, f[0].y);
    float t = (fac-f[3].w)/(f[4].w-f[3].w);
    t = t < 0 ? 0 : (t > 1 ? 1 : t);
    return BR_GET(f[1])*(1-t) + BR_GET(f[2])*t;
}
// Noise Fac: normalized fBM, 0.5*sum/maxamp + 0.5, lacunarity 2, no distortion.
BR_FN float bumpHeight(BR_FRAME f, float x, float y, float z) {
    return noiseFactor(BR_VEC{x,y,z},f[3].w,f[4].w);
}
BR_FN BR_VEC bumpAxis(BR_VEC ng) {
    // differential_from_compact(Ng, dP) with Cycles' make_orthonormals.
    BR_VEC a = ng.x != ng.y || ng.x != ng.z ? BR_VEC{ng.z-ng.y, ng.x-ng.z, ng.y-ng.x}
                                            : BR_VEC{ng.z-ng.y, ng.x+ng.z, -ng.y-ng.x};
    return BR_NORM(a);
}
BR_FN BR_VEC applyBump(BR_VEC nIn, BR_VEC dx, BR_VEC dy, float strength, float scale, float width,
                       float hc, float hx, float hy) {
    BR_VEC rx = cross(dy,nIn), ry = cross(nIn,dx);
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
BR_FN BR_VEC bumpNormal(BR_FRAME f, float u, float v, BR_VEC nIn, BR_VEC ng, float dP) {
    float w = 1-u-v, strength = f[0].w, scale = f[1].w, width = f[2].w;
    BR_VEC a = bumpAxis(ng);
    BR_VEC dx = a*dP, dy = cross(ng,a)*dP;
    // Height at P and at P + dPdx/dy * filter width, offsets taken to noise space.
    BR_VEC p = BR_GET(f[0])*w + BR_GET(f[1])*u + BR_GET(f[2])*v;
    BR_VEC r0 = BR_GET(f[3]), r1 = BR_GET(f[4]), r2 = BR_GET(f[5]);
    float hc = bumpHeight(f, p.x, p.y, p.z);
    float hx = bumpHeight(f, p.x + width*dot(r0,dx), p.y + width*dot(r1,dx), p.z + width*dot(r2,dx));
    float hy = bumpHeight(f, p.x + width*dot(r0,dy), p.y + width*dot(r1,dy), p.z + width*dot(r2,dy));
    return applyBump(nIn,dx,dy,strength,scale,width,hc,hx,hy);
}
// World-space glass layer (scene.rs): Bump parameters, axis scales, Noise parameters.
// Cycles random_float3_offset seeds 0..2: 100 + 100 * hash_float2_to_float(seed, axis).
BR_FN float worldHeight(BR_FRAME f, BR_VEC position) {
    BR_VEC p = position*BR_GET(f[1]);
    float detail=f[2].x, rough=f[2].y, distortion=f[2].z;
    if (distortion != 0) {
        BR_VEC d = {
            perlin3(p.x+186.03128f,p.y+114.955956f,p.z+154.44751f),
            perlin3(p.x+199.84f,p.y+162.2926f,p.z+154.04823f),
            perlin3(p.x+111.63384f,p.y+157.36938f,p.z+199.0881f)
        };
        p = p + d*distortion;
    }
    return noiseFactor(p,detail,rough);
}
BR_FN BR_VEC glassBumps(BR_FRAME header, BR_VEC p, BR_VEC n, BR_VEC ng, float dP) {
    int count=int(header[2].x);
    for (int i=0; i<count; ++i) {
        BR_FRAME f = header+3*(i+1);
        BR_VEC a = bumpAxis(ng);
        BR_VEC dx = a*dP, dy = cross(ng,a)*dP;
        float width=f[0].z;
        n = applyBump(n,dx,dy,f[0].x,f[0].y,width,worldHeight(f,p),
                      worldHeight(f,p+dx*width),worldHeight(f,p+dy*width));
    }
    return n;
}
)
