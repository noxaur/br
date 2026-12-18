// See GlassFilter in render.rs. Density for Filter Glossy follows the
// original closure weights, separate from br's estimator and emitter MIS.
BR_SHADER(
struct GlassFilter {
    BR_VEC n, view, tint;
    float alpha, ior, eta, transmission;
    bool principled, allowReflect, allowRefract;
    BR_VEC tangent, film;
    float aspect;
};
BR_FN float dispersedIndex(float ior,float inverseAbbe,int channel) {
    float wave=channel==0 ? .610f : channel==1 ? .545f : .450f;
    float shift=(1/(wave*wave)-1/(.5876f*.5876f))/(1/(.4861f*.4861f)-1/(.6563f*.6563f));
    float n=ior+(ior-1)*shift*inverseAbbe;
    return n<1e-5f ? 1e-5f : n;
}
BR_FN BR_VEC filmFresnel(float c,BR_VEC film) {
    return iridescence(c,film,BR_VEC{1,1,1}*film.z);
}
BR_FN float filmMean(BR_VEC f) {return (f.x+f.y+f.z)/3;}
BR_FN BR_VEC filmWeight(float c,BR_VEC film,bool reflected) {
    BR_VEC f=filmFresnel(c,film);
    BR_VEC w=reflected ? f : BR_VEC{1,1,1}-f;
    float mean=filmMean(w);
    return w*(mean>1e-12f ? 1/mean : 0.f);
}
// See GlassEnergy in glass.rs. The compensated tint applies to both
// light evaluation and sampled paths, including singular refraction.
BR_FN float glassChannel(float c, float fresnel, float avg, float missing) {
    float f = c*fresnel;
    return c*(1 + missing*f*avg/(1-f*(1-avg)));
}
BR_FN BR_VEC glassCompensate(GlassFilter g, BR_FRAME material, bool enter) {
    int offset = int(material[2].z);
    if (!offset) return g.tint;
    BR_FRAME table = material + offset;
    float mu = dot(g.n,g.view);
    float y = 31*sqrt(mu > 1 ? 1.f : (mu > 0 ? mu : 0.f));
    int j = y >= 31 ? 30 : int(y);
    float v = y-j;
    float a = enter ? table[j+1].x : table[j+1].y;
    float b = enter ? table[j+2].x : table[j+2].y;
    float e = a*(1-v) + b*v, missing = (1-e)/e;
    float avg = enter ? table[0].x : table[0].y;
    float f = g.allowRefract ? 1.f : (enter ? table[0].z : table[0].w);
    return BR_VEC{glassChannel(g.tint.x,f,avg,missing),
                  glassChannel(g.tint.y,f,avg,missing),
                  glassChannel(g.tint.z,f,avg,missing)};
}
BR_FN float glassFresnel(float c, float eta) {
    float t2 = eta*eta + c*c - 1;
    if (t2 <= 0) return 1;
    float t = sqrt(t2), p = eta*eta*c;
    float a = (c-t)/(c+t), b = (p-t)/(p+t);
    return .5f*(a*a+b*b);
}
BR_FN float glassLambda(GlassFilter g, float c,BR_VEC w) {
    float tan2 = g.aspect>0 && g.aspect!=1 ? principledEllipse(g.n,w,g.tangent,1/g.aspect)/(c*c) : 1/(c*c)-1;
    return .5f*(sqrt(1 + g.alpha*g.alpha*tan2)-1);
}
BR_FN BR_VEC glassStretch(GlassFilter g,BR_VEC w) {
    if(g.aspect>0 && g.aspect!=1) {
        BR_VEC b=cross(g.n,g.tangent);
        return g.tangent*(g.alpha/g.aspect*dot(w,g.tangent))+b*(g.alpha*g.aspect*dot(w,b))+g.n*dot(w,g.n);
    }
    return w*g.alpha+g.n*((1-g.alpha)*dot(g.n,w));
}
BR_FN BR_VEC glassWeights(GlassFilter g) {
    float nv = dot(g.n,g.view);
    float t = g.transmission, tint = (g.tint.x+g.tint.y+g.tint.z)/3;
    float fv = g.allowReflect ? glassFresnel(nv,g.ior) : 0.f, fg = glassFresnel(nv,g.eta);
    float wd = (1-t)*(1-fv)*dot(g.tint,g.tint)/3, wr = (1-t)*fv;
    float wt = g.principled ? t*(fg+(1-fg)*tint) : t;
    float total = wd+wr+wt;
    return BR_VEC{wd,wr,wt}*(total > 0 ? 1/total : 0.f);
}
BR_FN Principled glassEvalVisible(GlassFilter g, BR_VEC l, int hidden) {
    Principled e = {};
    float nv = dot(g.n,g.view), nl = dot(g.n,l);
    if (nv <= 0 || nl == 0) return e;
    float t = g.transmission, tint = (g.tint.x+g.tint.y+g.tint.z)/3;
    BR_VEC weights = glassWeights(g);
    float lambert = nl > 0 ? nl*.318309886f : 0.f;
    e.pdf = weights.x*lambert;
    float fv = g.allowReflect ? glassFresnel(nv,g.ior) : 0.f;
    if (!(hidden&4)) e.f = g.tint*g.tint*((1-t)*(1-fv)*lambert);
    if (g.alpha == 0 || (nl > 0 && !g.allowReflect) || (nl < 0 && !g.allowRefract)) return e;
    BR_VEC h = g.view + l*(nl < 0 ? g.eta : 1.f);
    float h2 = dot(h,h);
    if (h2 <= 1e-20f) return e;
    h = BR_NORM(h);
    float vh = fabs(dot(g.view,h)), nh = dot(g.n,h);
    float f = glassFresnel(vh,g.eta), den = f+(1-f)*tint;
    float pr = g.principled && den > 0 ? f/den : f;
    BR_VEC color = g.principled ? BR_VEC{1.f,1.f,1.f} : g.tint;
    // Mask the direct evaluation only. Glass remains eligible if either
    // glossy or transmission is enabled. The opaque specular needs glossy.
    float glass = (hidden&3) == 3 ? 0.f : t;
    float spec = hidden & 1 ? 0.f : (1-t)*glassFresnel(vh,g.ior);
    BR_VEC value = nl < 0 ? g.tint*(glass*(1-f)) : color*(glass*f+spec);
    if(g.film.x>0) {
        BR_VEC film=filmFresnel(vh,g.film);
        value=nl<0 ? g.tint*(BR_VEC{1,1,1}-film)*glass : color*film*glass;
    }
    float prob = nl < 0 ? weights.z*(1-pr) : weights.y+weights.z*pr;
    float jac = nl < 0 ? g.eta*g.eta*vh*fabs(dot(l,h))/h2 : .25f;
    float common = jac*coatD(g.alpha*g.alpha,g.n,h,nh)/nv;
    if(g.aspect>0 && g.aspect!=1) {
        float den=principledEllipse(g.n,h,g.tangent,g.aspect)+g.alpha*g.alpha*nh*nh;
        common=jac*g.alpha*g.alpha/(3.14159265f*nv*den*den);
    }
    float mask = 1+glassLambda(g,nv,g.view);
    e.f = e.f + value*(common/(mask+glassLambda(g,nl,l)));
    e.pdf += prob*common/mask;
    return e;
}
BR_FN Principled glassEval(GlassFilter g, BR_VEC l) {
    return glassEvalVisible(g,l,0);
}
struct GlassSample { BR_VEC l; bool reflect, diffuse, valid; float singularPdf; };
BR_FN GlassSample glassSample(GlassFilter g, float pick, float u, float v, float choice) {
    GlassSample s = {};
    float nv = dot(g.n,g.view);
    if (!(nv > 0)) return s;
    BR_VEC weights = glassWeights(g);
    if (pick < weights.x) {
        s.l = directionAbout(g.n,sqrt(1-v),u);
        s.reflect = s.diffuse = s.valid = true;
        return s;
    }
    bool opaque = pick < weights.x+weights.y;
    BR_VEC view = BR_NORM(glassStretch(g,g.view));
    float z = 1-v*(1+dot(view,g.n));
    BR_VEC w = directionAbout(g.n,z,u)+view;
    BR_VEC h = BR_NORM(glassStretch(g,w));
    float vh = dot(h,g.view), eta = opaque ? g.ior : g.eta;
    float f = glassFresnel(vh,eta);
    float tint = g.principled ? (g.tint.x+g.tint.y+g.tint.z)/3 : 1.f;
    s.reflect = opaque || choice*(f+(1-f)*tint) < f;
    s.l = s.reflect ? BR_NORM(h*(2*vh)-g.view)
                    : BR_NORM(h*(vh-sqrt(eta*eta+vh*vh-1))-g.view);
    float nl = dot(g.n,s.l);
    if ((nl>0) != s.reflect || nl==0) return s;
    s.valid = true;
    // Near index matching Cycles samples the microfacet but makes
    // refraction singular (see GlassFilter::sample in render.rs).
    if (!g.principled && !s.reflect && fabs(eta-1)<1e-4f) s.singularPdf = (1-f)*1e6f;
    return s;
}
BR_FN Principled glassSampleEval(GlassFilter g, GlassSample s) {
    if (s.singularPdf == 0) return glassEval(g,s.l);
    Principled e = {};
    e.pdf = s.singularPdf;
    e.f = g.tint*e.pdf;
    return e;
}
)
