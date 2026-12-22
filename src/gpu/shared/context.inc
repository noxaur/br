// Device counterpart of context.rs. Differential directions match bump.inc.
BR_SHADER(
BR_FN float shader_fresnel(float cosine, float eta) {
    float c = lower(fabs(cosine),1.f);
    float g2 = eta*eta - 1 + c*c;
    if (g2 <= 0) return 1;
    float g = sqrt(g2), a = (g-c)/(g+c), b = (c*(g+c)-1)/(c*(g-c)+1);
    return .5f*a*a*(1+b*b);
}
BR_FN float shader_facing(float cosine, float blend) {
    float b = lower(higher(blend,0),.99999f);
    return 1 - safe_pow(lower(fabs(cosine),1.f), b < .5f ? 2*b : .5f/(1-b));
}
struct ShaderPath {
    int depth, diffuse, glossy, transmission, transparent;
    float distance;
    bool fromDiffuse, transmitted, shadow, sampled, singular, volume;
    int portals;
    float2 window;
};
struct ShaderContext {
    BR_VEC normal, geometric, incoming, tangent, bitangent, dpdx, dpdy;
    float2 duvdx, duvdy, bary, dbdx, dbdy;
    BR_VEC sourceA, sourceB, sourceC;
    float queryMin;
    bool backfacing, background;
    ShaderPath path;
};
BR_FN ShaderContext shaderContext(BR_FRAME tri, BR_FRAME corners, int index, float2 hit, BR_VEC d,
                                 float dp, ShaderPath path) {
    ShaderContext ctx = {};
    ctx.path = path;
    ctx.bary = hit;
    ctx.sourceA=BR_GET(tri[0]); ctx.sourceB=BR_GET(tri[1]); ctx.sourceC=BR_GET(tri[2]);
    ctx.incoming = d * -1.f;
    BR_VEC g = hitNormal(tri,d);
    ctx.backfacing = dot(g,d) > 0;
    ctx.geometric = ctx.backfacing ? g * -1.f : g;
    ctx.normal = ctx.geometric;
    int smoothIndex = BR_BITS(tri[3].w);
    if (smoothIndex > 0) {
        auto ns = corners + 3 * (smoothIndex - 1);
        BR_VEC n = BR_GET(ns[0])*(1-hit.x-hit.y) + BR_GET(ns[1])*hit.x + BR_GET(ns[2])*hit.y;
        if (dot(n,n) > 1e-12f) ctx.normal = BR_NORM(n) * (dot(n,ctx.geometric) < 0 ? -1.f : 1.f);
    }
    BR_VEC e1 = BR_GET(tri[1]) - BR_GET(tri[0]), e2 = BR_GET(tri[2]) - BR_GET(tri[0]);
    if (tri[1].w>=2.f) {
        ctx.normal = ribbonNormal(curveAxis(e1,tri[1].w,tri[2].z,hit.x),d,hit.x,hit.y);
        e2 = ribbonSide(e1,d)*(tri[2].x*(1-hit.x)+tri[2].y*hit.x);
    }
    float du = 0, dv = 0, eu = 0, ev = 0;
    if (index) {
        auto m = corners + 3 * (index - 1);
        du = m[1].x-m[0].x; dv = m[1].y-m[0].y;
        eu = m[2].x-m[0].x; ev = m[2].y-m[0].y;
    }
    float det = du*ev-dv*eu, sign = det < 0 ? -1.f : 1.f;
    BR_VEC axis = det == 0 ? e1 : (e1*ev - e2*dv)*sign;
    axis = axis - ctx.normal * dot(axis, ctx.normal);
    if (dot(axis,axis) > 0) ctx.tangent = BR_NORM(axis);
    ctx.bitangent = cross(ctx.normal, ctx.tangent)*sign;
    BR_VEC x = bumpAxis(ctx.geometric);
    ctx.dpdx = x*dp;
    ctx.dpdy = cross(ctx.geometric,x)*dp;
    BR_VEC dual = g * safe_div(1.f, dot(g,cross(e1,e2)));
    BR_VEC u = cross(e2,dual), v = cross(dual,e1);
    ctx.dbdx = {dot(ctx.dpdx,u), dot(ctx.dpdx,v)};
    ctx.dbdy = {dot(ctx.dpdy,u), dot(ctx.dpdy,v)};
    ctx.duvdx = {ctx.dbdx.x*du+ctx.dbdx.y*eu, ctx.dbdx.x*dv+ctx.dbdx.y*ev};
    ctx.duvdy = {ctx.dbdy.x*du+ctx.dbdy.y*eu, ctx.dbdy.x*dv+ctx.dbdy.y*ev};
    return ctx;
}
BR_FN float shaderContextValue(ShaderContext ctx, int field, int lane, BR_FRAME corners, int index) {
    ShaderPath path = ctx.path;
    BR_VEC value = {};
    bool surface=path.depth>0 && !path.shadow && !path.sampled && !path.volume;
    switch (field) {
        case 0: value = ctx.normal; break;
        case 1: value = ctx.geometric; break;
        case 2: value = ctx.incoming; break;
        case 3: value = ctx.tangent; break;
        case 4: value = ctx.bitangent; break;
        case 5: value = ctx.normal * (2*dot(ctx.normal, ctx.incoming)) - ctx.incoming; break;
        case 6: return path.distance;
        case 7: return path.depth + int(ctx.background);
        case 8: return path.diffuse;
        case 9: return path.glossy;
        case 10: return path.transmission;
        case 11: return path.transparent;
        case 12: return path.depth == 0 && !path.shadow && !path.sampled && !path.volume;
        case 13: return path.shadow;
        case 14: return ctx.backfacing;
        case 15: return surface && path.fromDiffuse;
        case 16: return surface && !path.fromDiffuse;
        case 17: return surface && path.transmitted;
        case 18: return surface && !path.transmitted;
        case 21: return path.singular && !path.sampled;
        case 22: return path.volume && !path.sampled && !path.shadow;
        case 23: return path.portals;
        case 25: return lane==0 ? path.window.x : lane==1 ? path.window.y : 0.f;
        case 24: {
            BR_VEC x=ctx.dpdx-ctx.incoming*dot(ctx.incoming,ctx.dpdx);
            BR_VEC y=ctx.dpdy-ctx.incoming*dot(ctx.incoming,ctx.dpdy);
            return (sqrt(dot(x,x))+sqrt(dot(y,y)))*0.5f;
        }
        case 26: {
            // Real spherical harmonic basis through degree three, in object space.
            if(!index) return 0;
            auto uv=corners+3*(index-1);
            if(uv[0].w<7) return 0;
            auto m=uv+3;
            BR_VEC d=ctx.incoming*(-1.f);
            BR_VEC q={dot(BR_GET(m[0]),d),dot(BR_GET(m[1]),d),dot(BR_GET(m[2]),d)};
            if(!(dot(q,q)>0)) return 0;
            q=BR_NORM(q);
            float x=q.x,y=q.y,z=q.z;
            value=BR_VEC{.5f,.5f,.5f};
            value=value+BR_GET(m[3])*(0.282094792f);
            value=value+BR_GET(m[4])*(-0.488602512f*y);
            value=value+BR_GET(m[5])*(0.488602512f*z);
            value=value+BR_GET(m[6])*(-0.488602512f*x);
            value=value+BR_GET(m[7])*(1.092548431f*x*y);
            value=value+BR_GET(m[8])*(-1.092548431f*y*z);
            value=value+BR_GET(m[9])*(0.315391565f*(3.0f*z*z-1.0f));
            value=value+BR_GET(m[10])*(-1.092548431f*x*z);
            value=value+BR_GET(m[11])*(0.546274215f*(x*x-y*y));
            value=value+BR_GET(m[12])*(-0.590043589f*y*(3.0f*x*x-y*y));
            value=value+BR_GET(m[13])*(2.890611442f*y*x*z);
            value=value+BR_GET(m[14])*(-0.457045799f*y*(5.0f*z*z-1.0f));
            value=value+BR_GET(m[15])*(0.373176332f*z*(5.0f*z*z-3.0f));
            value=value+BR_GET(m[16])*(-0.457045799f*x*(5.0f*z*z-1.0f));
            value=value+BR_GET(m[17])*(1.445305721f*z*(x*x-y*y));
            value=value+BR_GET(m[18])*(-0.5900435899f*x*(x*x-3.0f*y*y));
            break;
        }
        case 19:
        case 20: {
            if (!index) return 0;
            auto uv = corners + 3 * (index - 1);
            if (lane/3 >= int(uv[0].w)) return 0;
            auto m = uv + 3 * (1 + lane/3);
            float u = ctx.bary.x, v = ctx.bary.y;
            if (field == 20) return m[0].w*(1-u-v) + m[1].w*u + m[2].w*v;
            value = BR_GET(m[0])*(1-u-v) + BR_GET(m[1])*u + BR_GET(m[2])*v;
            lane %= 3;
            break;
        }
    }
    return lane == 0 ? value.x : lane == 1 ? value.y : value.z;
}
)
