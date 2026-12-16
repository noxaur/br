// Principled BSDF, metallic-roughness subset, shared by cuda_trace.cuh and
// trace.metal.inc. Single-scatter isotropic GGX with height-correlated Smith,
// D*Vis*F with Vis = 1/(2*(nl*sqrt(a2+(1-a2)*nv^2) + nv*sqrt(a2+(1-a2)*nl^2)))
// (zero for nv <= 0), the term the energy LUT integrates, and
// Fresnel F = metallic*Schlick(base) + (1-metallic)*Fd, where Fd is the
// exact dielectric reflectance of the default IOR 1.5 (.04 at normal incidence),
// plus a Lambert lobe (1-metallic)*base*(1-ED/E)/pi under that dielectric. ED/E
// is the mean Fresnel reflectance of the light the microsurface sends back out:
// ED(roughness, nv) is the dielectric lobe's escaping albedo at the view and
// E(roughness, nv) the same with F = 1. It is F(nv) on a smooth surface.
// alpha = max(.01, roughness^2) and a2 = alpha^2. n is the shading
// normal, wo points back toward the viewer and wi toward the light or bounce.
// Directions are sampled from the mixture p(spec) = .5+.5*metallic: specular
// draws a GGX NDF half vector, diffuse a cosine-weighted direction.
// Multiscatter materials scale each Fresnel term by
// C(F) = 1 + (1-E)/E * F*Eavg/(1-F*(1-Eavg)):
// m*Schlick(base)*C(base+(1-base)/21) + (1-m)*Fd*C(Fd_avg), with Fd_avg the
// cosine-weighted average of Fd, and the diffuse remainder becomes
// clamp(1-ED*C(Fd_avg), 0, 1), the rest of the compensated dielectric albedo.
// Single scattering uses C = 1 and the remainder 1-ED/E above. E, Eavg(roughness) and
// ED(roughness, nv), the albedo weighted by Fd(VdotH), come from the 17x17 LUT
// (br::ggx_energy) that gpu.rs packs just before the per-triangle frames.
// Sampling is unchanged.
BR_SHADER(
struct Principled { BR_VEC f; float pdf; };
// Per-hit compensation factors: C for the conductor Fresnel per channel and
// for the dielectric Fresnel (1 for single scattering), and the diffuse
// remainder under the dielectric.
struct PrincipledMs { BR_VEC conductor; float dielectric; float diffuse; };
BR_FN float principledC(float e, float eavg, float f) {
    return 1 + (1-e)/e*f*eavg/(1 - f*(1-eavg));
}
// Exact unpolarized Fresnel reflectance at cosine c in [0, 1] of a dielectric
// with IOR 1.5 seen from outside: 1/2*((g-c)/(g+c))^2*(1+((c(g+c)-1)/(c(g-c)+1))^2)
// with g = sqrt(1.5^2-1+c^2). It is .04 at c = 1 and 1 at c = 0.
BR_FN float principledFresnel(float c) {
    float g = sqrt(1.25f + c*c);
    float a = (g-c)/(g+c), b = (c*(g+c)-1)/(c*(g-c)+1);
    return .5f*a*a*(1 + b*b);
}
// Bilinear LUT read: row 16*roughness, column 16*sqrt(nv), both clamped, entry
// 17*row+col holding E in x, Eavg in y and ED in z. Without compensation
// (single scattering) the diffuse remainder is 1-ED/E and E counts as 1, so
// every C is 1.
BR_FN PrincipledMs principledEnergy(BR_FRAME lut, BR_VEC base, float rough, float nv, bool compensate) {
    float y = 16*(rough > 0 ? rough < 1 ? rough : 1.f : 0.f);
    float x = 16*sqrt(nv > 0 ? nv < 1 ? nv : 1.f : 0.f);
    int r0 = int(y), c0 = int(x);
    r0 = r0 < 15 ? r0 : 15;
    c0 = c0 < 15 ? c0 : 15;
    float ty = y - float(r0), tx = x - float(c0);
    int i = 17*r0 + c0;
    float e = (lut[i].x*(1-tx) + lut[i+1].x*tx)*(1-ty) + (lut[i+17].x*(1-tx) + lut[i+18].x*tx)*ty;
    float eavg = (lut[i].y*(1-tx) + lut[i+1].y*tx)*(1-ty) + (lut[i+17].y*(1-tx) + lut[i+18].y*tx)*ty;
    float ed = (lut[i].z*(1-tx) + lut[i+1].z*tx)*(1-ty) + (lut[i+17].z*(1-tx) + lut[i+18].z*tx)*ty;
    e = e > 1e-6f ? e : 1e-6f;
    if (!compensate) {
        ed /= e;
        e = 1;
    }
    PrincipledMs m;
    m.conductor = BR_VEC{principledC(e, eavg, base.x + (1-base.x)*(1.f/21)),
                     principledC(e, eavg, base.y + (1-base.y)*(1.f/21)),
                     principledC(e, eavg, base.z + (1-base.z)*(1.f/21))};
    // br::ggx_energy::DIELECTRIC_FAVG, the cosine-weighted average of Fd.
    m.dielectric = principledC(e, eavg, .0917779593f);
    float rest = 1 - ed*m.dielectric;
    m.diffuse = rest > 0 ? rest < 1 ? rest : 1.f : 0.f;
    return m;
}
)
#ifndef BR_SHARP
BR_SEP BR_SHADER(
BR_FN float principledD(float a2, float c) {
    float k = c*c*(a2-1) + 1;
)
#else /* BR_SHARP */
BR_SEP BR_SHADER(
// SCRATCH: s2 = |n x h|^2, so nh^2 (a2-1) + 1 = nh^2 a2 + s2 keeps narrow lobes resolved in f32.
BR_FN float principledD(float a2, float c, float s2) {
    float k = a2 < .0001f ? c*c*a2 + s2 : c*c*(a2-1) + 1;
)
#endif /* BR_SHARP */
BR_SEP BR_SHADER(
    return a2/(3.14159265f*k*k);
}
// f (without the cosine) and the mixture pdf of wi. pdf 0 marks an invalid wi.
BR_FN Principled principledEval(BR_VEC base, float metallic, float a2, BR_VEC n, BR_VEC wo, BR_VEC wi, PrincipledMs ms) {
    Principled r;
    r.f = BR_VEC{0.f, 0.f, 0.f};
    r.pdf = 0;
    float ci = dot(n,wi), co = dot(n,wo);
    BR_VEC hv = wo + wi;
    float l2 = dot(hv,hv);
    // wo == -wi (only reachable when wo is below n) has no half vector: invalid.
    if (!(ci > 0) || !(l2 > 1e-20f)) return r;
    co = co > 0 ? co : 0.f;
    BR_VEC h = hv*(1/sqrt(l2));
    float voh = dot(wo,h), ch = dot(n,h);
    float s = 1-(voh > 0 ? voh < 1 ? voh : 1.f : 0.f), s5 = s*s*s*s*s;
    float fd = principledFresnel(1-s);
    BR_VEC Fm = base + (BR_VEC{1.f, 1.f, 1.f} - base)*s5;
    r.f = base*((1-metallic)*ms.diffuse*.318309886f);
    float ps = .5f + .5f*metallic;
    r.pdf = (1-ps)*ci*.318309886f;
    if (ch > 0 && voh > 0) {
)
#ifndef BR_SHARP
BR_SEP BR_SHADER(
        float D = principledD(a2, ch);
)
#else /* BR_SHARP */
BR_SEP BR_SHADER(
        BR_VEC xh = cross(n,h);
        float D = principledD(a2, ch, dot(xh,xh));
)
#endif /* BR_SHARP */
BR_SEP BR_SHADER(
        if (co > 0) {
            BR_VEC Fc = Fm*ms.conductor*metallic + BR_VEC{1.f, 1.f, 1.f}*((1-metallic)*fd*ms.dielectric);
            float k = ci*sqrt(a2 + (1-a2)*co*co) + co*sqrt(a2 + (1-a2)*ci*ci);
            r.f = r.f + Fc*(.5f*D/k);
        }
        r.pdf += ps*D*ch/(4*voh);
    }
    return r;
}
// Sampled direction for uniforms (u, v), in the frame tu, tv, n. u picks the
// lobe and is remapped to the azimuth, v drives the polar angle. Returns 0 when
// the GGX half vector faces away from wo; callers reject wi via principledEval.
BR_FN BR_VEC principledSample(float metallic, float a2, BR_VEC n, BR_VEC tu, BR_VEC tv, BR_VEC wo, float u, float v) {
    float ps = .5f + .5f*metallic;
    bool spec = u < ps;
    u = spec ? u/ps : (u-ps)/(1-ps);
    float phi = 6.28318530718f*u, c = cos(phi), sn = sin(phi);
    if (spec) {
)
#ifndef BR_SHARP
BR_SEP BR_SHADER(
        float ct2 = (1-v)/(1 + (a2-1)*v), st = sqrt(1-ct2 > 0 ? 1-ct2 : 0.f);
)
#else /* BR_SHARP */
BR_SEP BR_SHADER(
        // SCRATCH: sin^2 directly (CPU form), not 1 - cos^2, which f32 cannot resolve for small a2.
        float den = 1 + (a2-1)*v, st2 = a2*v/den, ct2 = (1-v)/den, st = a2 < .0001f ? sqrt(st2 < 1 ? st2 : 1.f) : sqrt(1-ct2 > 0 ? 1-ct2 : 0.f);
)
#endif /* BR_SHARP */
BR_SEP BR_SHADER(
        BR_VEC h = BR_NORM(tu*(st*c) + tv*(st*sn) + n*sqrt(ct2));
        float voh = dot(wo,h);
        if (!(voh > 0)) return BR_VEC{0.f, 0.f, 0.f};
        return BR_NORM(h*(2*voh) - wo);
    }
    float r = sqrt(v);
    return BR_NORM(tu*(r*c) + tv*(r*sn) + n*sqrt(1-v > 0 ? 1-v : 0.f));
)
#ifdef BR_SHARP
BR_SEP BR_SHADER(
}
// Direct light of rectangle lights on Principled hits (render.rs rect_mis): one area sample and one
// spec-only GGX VNDF sample (Heitz 2018) of the bounce pair, power-heuristic weighted. VNDF density of wi:
// G1(wo) D(h) / (4 nv) = D / (2 (nv + sqrt(a2 + (1-a2) nv^2))), 0 where VNDF never samples.
BR_FN float principledVndfPdf(float a2, BR_VEC n, BR_VEC wo, BR_VEC wi) {
    float co = dot(n,wo);
    BR_VEC hv = wo + wi;
    float l2 = dot(hv,hv);
    if (!(co > 0) || !(l2 > 1e-20f)) return 0.f;
    BR_VEC h = hv*(1/sqrt(l2));
    float ch = dot(n,h), voh = dot(wo,h);
    if (!(ch > 0) || !(voh > 0)) return 0.f;
    BR_VEC xh = cross(n,h);
    return .5f*principledD(a2, ch, dot(xh,xh))/(co + sqrt(a2 + (1-a2)*co*co));
}
// VNDF sample for uniforms (u, v) in the frame tu, tv, n: u the azimuth, v the squared radius on the
// projected disk. wi may lie below n; 0 when wo is below n or h faces away from wo.
BR_FN BR_VEC principledSampleVndf(float a2, BR_VEC n, BR_VEC tu, BR_VEC tv, BR_VEC wo, float u, float v) {
    float a = sqrt(a2), vx = a*dot(wo,tu), vy = a*dot(wo,tv), vz = dot(wo,n);
    if (!(vz > 0)) return BR_VEC{0.f, 0.f, 0.f};
    float il = 1/sqrt(vx*vx + vy*vy + vz*vz);
    vx *= il; vy *= il; vz *= il;
    float l2 = vx*vx + vy*vy, t1x = 1, t1y = 0;
    if (l2 > 0) {
        float k = 1/sqrt(l2);
        t1x = -vy*k;
        t1y = vx*k;
    }
    float r = sqrt(v), phi = 6.28318530718f*u, p1 = r*cos(phi), s = .5f*(1 + vz);
    float q = 1 - p1*p1, p2 = (1-s)*sqrt(q > 0 ? q : 0.f) + s*(r*sin(phi));
    float w = 1 - p1*p1 - p2*p2;
    w = sqrt(w > 0 ? w : 0.f);
    float hx = p1*t1x - p2*vz*t1y + w*vx, hy = p1*t1y + p2*vz*t1x + w*vy;
    float hz = p2*(vx*t1y - vy*t1x) + w*vz;
    BR_VEC h = BR_NORM(tu*(a*hx) + tv*(a*hy) + n*(hz > 0 ? hz : 0.f));
    float voh = dot(wo,h);
    if (!(voh > 0)) return BR_VEC{0.f, 0.f, 0.f};
    return BR_NORM(h*(2*voh) - wo);
}
// Whether the VNDF strategy joins the area sample of a rectangle (centre c relative to the hit, full-width
// axes ax, ay, unit back) at view cosine co, decided per hit and light, never per sample. With d a lower
// bound of the distance to any light point, every area sample has density r^2/(A cos) >= d^2/A. Where that
// is at least the VNDF peak 1/(2 pi a2 (co + sqrt(a2 + (1-a2) co^2))) at h = n, the light density dominates
// over the whole light, light sampling alone stays bounded and MIS would give VNDF at most half the weight.
BR_FN bool principledRectMis(float a2, float co, BR_VEC c, BR_VEC ax, BR_VEC ay, BR_VEC back, float shape = 1) {
    BR_VEC nrm = cross(ax,ay);
    // SCRATCH: shape 2 is an ellipse of area pi/4 |ax x ay|; the distance bound holds (inside the rectangle).
    float area = sqrt(dot(nrm,nrm))*(shape == 2 ? .785398163f : 1.f);
    if (!(co > 0) || !(area > 0)) return false;
    float d = sqrt(dot(c,c)) - .5f*(sqrt(dot(ax,ax)) + sqrt(dot(ay,ay))), dp = dot(back,c);
    dp = dp < 0 ? 0 - dp : dp;
    d = d > dp ? d : dp;
    return !(d > 0 && area <= d*d*(6.28318530718f*a2*(co + sqrt(a2 + (1-a2)*co*co))));
}
// Distance along unit wi from the hit to the front of that rectangle, 0 for a miss.
BR_FN float principledRectHit(BR_VEC c, BR_VEC ax, BR_VEC ay, BR_VEC back, BR_VEC wi, float shape = 1) {
    float dn = dot(wi,back);
    if (!(dn > 0)) return 0.f;
    float t = dot(c,back)/dn;
    BR_VEC nrm = cross(ax,ay), q = wi*t - c;
    float nn = dot(nrm,nrm);
    if (!(t > 0) || !(t < 3.0e38f) || !(nn > 0)) return 0.f;
    float x = dot(cross(q,ay),nrm)/nn, y = dot(cross(ax,q),nrm)/nn;
    if (shape == 2) return x*x + y*y <= .25f ? t : 0.f;
    return x >= -.5f && x <= .5f && y >= -.5f && y <= .5f ? t : 0.f;
)
#endif /* BR_SHARP */
BR_SEP BR_SHADER(
}
)
