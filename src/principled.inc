// Principled BSDF, metallic-roughness subset, shared by cuda_trace.cuh and
// trace.metal.inc. Single-scatter isotropic GGX with exact separable Smith G1
// and Schlick Fresnel on F0 = mix(.04, base, metallic), plus a Lambert lobe
// (1-metallic)*base*(1-Fd)/pi whose Fd = .04+.96*(1-VdotH)^5 does not depend
// on metallic. alpha = max(.01, roughness^2) and a2 = alpha^2. n is the shading
// normal, wo points back toward the viewer and wi toward the light or bounce.
// Directions are sampled from the mixture p(spec) = .5+.5*metallic: specular
// draws a GGX NDF half vector, diffuse a cosine-weighted direction.
BR_SHADER(
struct Principled { BR_VEC f; float pdf; };
// Smith G1(c)/c, finite at c = 0, so f never divides by n.wo or n.wi.
BR_FN float principledG(float a2, float c) {
    return 2/(c + sqrt(a2 + (1-a2)*c*c));
}
BR_FN float principledD(float a2, float c) {
    float k = c*c*(a2-1) + 1;
    return a2/(3.14159265f*k*k);
}
// f (without the cosine) and the mixture pdf of wi. pdf 0 marks an invalid wi.
BR_FN Principled principledEval(BR_VEC base, float metallic, float a2, BR_VEC n, BR_VEC wo, BR_VEC wi) {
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
    float fd = .04f + .96f*s5;
    BR_VEC f0 = BR_VEC{.04f, .04f, .04f}*(1-metallic) + base*metallic;
    BR_VEC F = f0 + (BR_VEC{1.f, 1.f, 1.f} - f0)*s5;
    r.f = base*((1-metallic)*(1-fd)*.318309886f);
    float ps = .5f + .5f*metallic;
    r.pdf = (1-ps)*ci*.318309886f;
    if (ch > 0 && voh > 0) {
        float D = principledD(a2, ch);
        r.f = r.f + F*(.25f*D*principledG(a2, co)*principledG(a2, ci));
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
        float ct2 = (1-v)/(1 + (a2-1)*v), st = sqrt(1-ct2 > 0 ? 1-ct2 : 0.f);
        BR_VEC h = BR_NORM(tu*(st*c) + tv*(st*sn) + n*sqrt(ct2));
        float voh = dot(wo,h);
        if (!(voh > 0)) return BR_VEC{0.f, 0.f, 0.f};
        return BR_NORM(h*(2*voh) - wo);
    }
    float r = sqrt(v);
    return BR_NORM(tu*(r*c) + tv*(r*sn) + n*sqrt(1-v > 0 ? 1-v : 0.f));
}
)
