// See GlassFilter in render.rs. Density for Filter Glossy follows the
// original closure weights, separate from br's estimator and emitter MIS.
BR_SHADER(
struct GlassFilter {
    BR_VEC n, view, tint;
    float alpha, ior, eta, transmission;
    bool principled, allowReflect, allowRefract;
    BR_VEC tangent, film;
    float aspect;
    bool refractionOnly, beckmann;
    float baseIor;
    int sheet; // +1 reflection, -1 transmission, zero ordinary glass
};
// Clamp each axis before computing the geometric mean, as in Cycles.
BR_FN float glassWidth(GlassFilter g, float alpha, float floorAlpha) {
    if (!(g.aspect>0) || g.aspect==1) return g.alpha;
    float x=alpha/g.aspect, y=alpha*g.aspect;
    x=x<floorAlpha ? floorAlpha : x>1 ? 1 : x;
    y=y<floorAlpha ? floorAlpha : y>1 ? 1 : y;
    return sqrt(x*y);
}
// See spectrum::sample. The observer and illuminant interpolate separately.
BR_FN float dispersiveFresnel(float f,float eta,float base) {
    if(base==0) return f;
    float a=(eta-1)/(eta+1), b=(base-1)/(base+1);
    float t=(f-a*a)/(1-a*a);
    t=t<0 ? 0 : t>1 ? 1 : t;
    return b*b*(1-t)+t;
}
struct SpectralDraw { float wave; BR_VEC rgb; };
BR_FN SpectralDraw spectralDraw(BR_FRAME data,int count,float u,bool principled) {
    if(!principled) {
        int i=int(u*3);
        return SpectralDraw{i==0 ? .610f : i==1 ? .545f : .450f,
                            BR_VEC{i==0 ? 3.f:0.f,i==1 ? 3.f:0.f,i>=2 ? 3.f:0.f}};
    }
    BR_FRAME table=data+BR_BITS(data[0].w)+2*count;
    float q=.97076333f*u+.021659159f;
    float pdf=21.713484f*q*(1-q)*.4f/.97076333f;
    float wave=.55548679f-log(1.f/q-1.f)/21.713484f;
    wave=wave<.38f ? .38f : wave>.78f ? .78f : wave;
    float pos=(wave-.38f)*200.f;
    int i=pos>=80.f ? 79 : int(pos);
    float f=pos-i;
    BR_VEC xyz=BR_GET(table[i])*(1-f)+BR_GET(table[i+1])*f;
    float power=table[i].w*(1-f)+table[i+1].w*f;
    BR_VEC rgb=BR_VEC{dot(xyz,BR_VEC{3.24097f,-1.537383f,-.498611f}),
                      dot(xyz,BR_VEC{-.969244f,1.875968f,.041555f}),
                      dot(xyz,BR_VEC{.05563f,-.203977f,1.056972f})};
    return SpectralDraw{wave,rgb*(power*.0378552824f/pdf)};
}
BR_FN float dispersedIndex(float ior,float inverseAbbe,float wave) {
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
// See sample_sheet in render.rs. Select one of two GGX lobes before both
// direct lighting and continuation so the MIS densities stay conditional.
struct SheetEvent { BR_VEC tint; float alpha; bool mirror; };
BR_FN float sheetChannel(float a, float f, float g) {
    float ag=a*g, den=1-ag*ag;
    return den>0 ? a*(1-f)*(1-g)/den : 0.f;
}
struct SheetTerms { BR_VEC r,t; };
BR_FN SheetTerms sheetTerms(float c,BR_VEC base,BR_VEC spec,BR_VEC film) {
    BR_VEC one={1,1,1}, r=one, t={};
    c=c>1 ? 1.f : c;
    float eta=film.z, u2=1-(1-c*c)/(eta*eta);
    if(u2>0) {
        float u=sqrt(u2);
        BR_VEC a={pow(base.x,1/u),pow(base.y,1/u),pow(base.z,1/u)};
        BR_VEC f,g;
        if(film.x>0) {
            f=filmFresnel(c,film);
            g=filmFresnel(u,BR_VEC{film.x,film.y/eta,1/eta});
        } else {
            float q=(eta-1)/(eta+1), f0=q*q;
            float h=(glassFresnel(c,eta)-f0)/(1-f0);
            f=spec*(f0*(1-h))+one*h;
            g=f;
        }
        t=BR_VEC{sheetChannel(a.x,f.x,g.x),sheetChannel(a.y,f.y,g.y),sheetChannel(a.z,f.z,g.z)};
        r=f+t*g*a;
    }
    return SheetTerms{r,t};
}
BR_FN float sheetAlpha(float alpha,float eta) {
    alpha*=3.4f*(eta-1)*(eta-.5f)*(eta-.5f)/(eta*eta*eta);
    return alpha>1 ? 1.f : alpha>0 && alpha*alpha>2e-10f ? alpha : 0.f;
}
BR_FN SheetEvent sampleSheet(BR_FRAME lut,float c,BR_VEC base,BR_VEC spec,BR_VEC film,float alpha,float pick,bool secondary) {
    SheetTerms terms=sheetTerms(c,base,spec,film);
    BR_VEC one={1,1,1}, r=terms.r, t=terms.t;
    float width=sheetAlpha(alpha,film.z);
    if(secondary && width==0) t=BR_VEC{};
    float sum=filmMean(r+t);
    float pr=sum>0 ? filmMean(r)/sum : 0.f;
    SheetEvent ev={};
    ev.mirror=pick<pr;
    if(ev.mirror) ev.tint=r*(1/pr);
    else {
        ev.tint=t*(pr<1 ? 1/(1-pr) : 0.f);
        alpha=width;
        spec=one;
    }
    if(alpha*alpha>2e-10f) {
        ev.alpha=alpha;
        // Undo the conductor's 1/21 Schlick average for a constant lobe.
        ev.tint=ev.tint*principledEnergy(lut,(spec*21-one)*.05f,sqrt(alpha),c,true).conductor;
    }
    return ev;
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
    float fv = g.allowReflect ? glassFresnel(nv,g.ior) : 0.f, fg = dispersiveFresnel(glassFresnel(nv,g.eta),g.eta,g.baseIor);
    float wd = (1-t)*(1-fv)*dot(g.tint,g.tint)/3, wr = (1-t)*fv;
    float wt = g.principled ? t*(fg+(1-fg)*tint) : t;
    float total = wd+wr+wt;
    return BR_VEC{wd,wr,wt}*(total > 0 ? 1/total : 0.f);
}
BR_FN Principled glassEvalVisible(GlassFilter g, BR_VEC l, int hidden) {
    Principled e = {};
    float nv = dot(g.n,g.view), nl = dot(g.n,l);
    if (nv <= 0 || nl == 0) return e;
    if(g.refractionOnly) {
        if(nl>=0 || (hidden&2) || !g.allowRefract) return e;
        BR_VEC h=g.view+l*g.eta;
        float h2=dot(h,h);
        if(h2<1e-20f) return e;
        h=h*((dot(g.n,h)<0 ? -1.f : 1.f)/sqrt(h2));
        float nh=dot(g.n,h),vh=dot(g.view,h),lh=dot(l,h);
        if(nh<=0 || vh<=0 || lh>=0) return e;
        float a2=g.alpha*g.alpha, c2=nh*nh;
        float D=g.beckmann ? exp((1-1/c2)/a2)*.318309886f/(a2*c2*c2) : isotropicGGX(a2,g.n,h,nh);
        float jac=-g.eta*g.eta*lh/h2;
        float G=g.beckmann ? 1/(1+beckmannLambda(nv,g.alpha)+beckmannLambda(-nl,g.alpha))
                           : 1/(1+glassLambda(g,nv,g.view)+glassLambda(g,nl,l));
        e.f=g.tint*(D*jac*vh*G/nv);
        e.pdf=D*nh*jac;
        return e;
    }
    if(g.sheet!=0) {
        bool mirror=g.sheet>0;
        if((nl>0)!=mirror || (mirror ? !g.allowReflect || (hidden&1) : !g.allowRefract || (hidden&2))) return e;
        if(!mirror) l=l-g.n*(2*nl);
        BR_VEC h=BR_NORM(g.view+l);
        float common=.25f*isotropicGGX(g.alpha*g.alpha,g.n,h,dot(g.n,h))/nv;
        float mask=1+glassLambda(g,nv,g.view);
        e.f=g.tint*(common/(mask+glassLambda(g,nl,l)));
        e.pdf=common/mask;
        return e;
    }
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
    float f = dispersiveFresnel(glassFresnel(vh,g.eta),g.eta,g.baseIor), den = f+(1-f)*tint;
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
    float common = jac*isotropicGGX(g.alpha*g.alpha,g.n,h,nh)/nv;
    if(g.aspect>0 && g.aspect!=1) {
        float den=principledEllipse(g.n,h,g.tangent,g.aspect)+g.alpha*g.alpha*nh*nh;
        common=jac*g.alpha*g.alpha/(3.14159265f*nv*den*den);
    }
    float mask = 1+glassLambda(g,nv,g.view);
    if(g.beckmann && nh>0) {
        float a2=g.alpha*g.alpha, c2=nh*nh;
        float s2=dot(cross(g.n,h),cross(g.n,h)), av=g.alpha, al=g.alpha;
        if(g.aspect>0 && g.aspect!=1) {
            s2=principledEllipse(g.n,h,g.tangent,g.aspect);
            av=sqrt(a2*principledEllipse(g.n,g.view,g.tangent,1/g.aspect)/(1-nv*nv+1e-7f));
            al=sqrt(a2*principledEllipse(g.n,l,g.tangent,1/g.aspect)/(1-nl*nl+1e-7f));
        }
        float D=exp(-s2/(a2*c2))*.318309886f/(a2*c2*c2);
        e.f=e.f+value*(jac*D/(nv*(1+beckmannLambda(nv,av)+beckmannLambda(fabs(nl),al))));
    } else e.f = e.f + value*(common/(mask+glassLambda(g,nl,l)));
    e.pdf += prob*common/mask;
    return e;
}
BR_FN Principled glassEval(GlassFilter g, BR_VEC l) {
    return glassEvalVisible(g,l,0);
}
struct GlassSample { BR_VEC l; bool reflect, diffuse, valid; float singularPdf; };
BR_FN GlassSample glassSample(GlassFilter g, float pick, float u, float v, float choice, bool cycles) {
    GlassSample s = {};
    float nv = dot(g.n,g.view);
    if (!(nv > 0)) return s;
    if(g.refractionOnly) {
        float rem=1-u>1e-12f ? 1-u : 1e-12f;
        float z=1/sqrt(1+g.alpha*g.alpha*(g.beckmann ? -log(rem) : u/rem));
        BR_VEC h=directionAbout(g.n,z,v);
        float vh=dot(g.view,h), k=g.eta*g.eta+vh*vh-1;
        if(k<=0 || vh<=0) return s;
        s.l=(h*(vh-sqrt(k))-g.view)*(1/g.eta);
        s.valid=dot(g.n,s.l)<0;
        return s;
    }
    BR_VEC weights = g.sheet!=0 ? BR_VEC{0,1,0} : glassWeights(g);
    if (pick < weights.x) {
        s.l = directionAbout(g.n,sqrt(1-v),u);
        s.reflect = s.diffuse = s.valid = true;
        return s;
    }
    bool opaque = pick < weights.x+weights.y;
    BR_VEC view = BR_NORM(glassStretch(g,g.view));
    float z = 1-v*(1+dot(view,g.n));
    BR_VEC w;
    if(cycles) {
        BR_VEC axis=g.aspect>0 && g.aspect!=1 ? g.tangent : cyclesTangent(g.n);
        w=cyclesVisible(g.n,view,axis,u,v);
    } else w=directionAbout(g.n,z,u)+view;
    BR_VEC h = BR_NORM(glassStretch(g,w));
    float vh = dot(h,g.view), eta = opaque ? g.ior : g.eta;
    float f = dispersiveFresnel(glassFresnel(vh,eta),eta,g.baseIor);
    float tint = g.principled ? (g.tint.x+g.tint.y+g.tint.z)/3 : 1.f;
    s.reflect = opaque || choice*(f+(1-f)*tint) < f;
    s.l = s.reflect ? BR_NORM(h*(2*vh)-g.view)
                    : BR_NORM(h*(vh-sqrt(eta*eta+vh*vh-1))-g.view);
    float nl = dot(g.n,s.l);
    if ((nl>0) != s.reflect || nl==0) return s;
    s.valid = true;
    if(g.sheet<0) {
        s.reflect=false;
        s.l=s.l-g.n*(2*nl);
        return s;
    }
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
