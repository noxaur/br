// Shared scalar shader. Metal embeds the same functions as source text.
BR_SHADER(
BR_FN unsigned noiseStep(unsigned x, unsigned y, int shift) {
    return (x ^ y) - ((y << shift) | (y >> (32-shift)));
}

// Jenkins lookup3 finalizer on the integer lattice, as in Cycles.
BR_FN float gradient3(int i, int j, int k, float x, float y, float z) {
    const unsigned seed = 0xdeadbeefu + 25u;
    unsigned a = seed + unsigned(i), b = seed + unsigned(j), c = seed + unsigned(k);
    c = noiseStep(c,b,14);
    a = noiseStep(a,c,11);
    b = noiseStep(b,a,25);
    c = noiseStep(c,b,16);
    a = noiseStep(a,c,4);
    b = noiseStep(b,a,14);
    unsigned h = noiseStep(c,b,24) & 15u;
    float u = h < 8 ? x : y;
    float v = h < 4 ? y : (h == 12 || h == 14 ? x : z);
    return (h & 1 ? -u : u) + (h & 2 ? -v : v);
}

BR_FN float fade3(float t) {
    return t*t*t*(t*(t*6-15)+10);
}

BR_FN float noiseCoord(float x) {
    return fmod(x,100000.f) + (fabs(x) >= 1000000.f ? .5f : 0.f);
}

BR_FN float perlin3(float x, float y, float z) {
    x = noiseCoord(x);
    y = noiseCoord(y);
    z = noiseCoord(z);
    int i = int(floor(x)), j = int(floor(y)), k = int(floor(z));
    x -= i;
    y -= j;
    z -= k;
    float u = fade3(x), v = fade3(y), w = fade3(z);
    float sum = 0;
    for (int dz=0; dz<2; ++dz)
        for (int dy=0; dy<2; ++dy)
            for (int dx=0; dx<2; ++dx)
                sum += (dx ? u : 1-u)*(dy ? v : 1-v)*(dz ? w : 1-w) *
                       gradient3(i+dx,j+dy,k+dz,x-dx,y-dy,z-dz);
    return .982f*sum;
}

// Twice the normalized fBM factor minus one, weighted by the Mix factor.
BR_FN float overlayAmount(float x, float y, float z, float factor, int detail, float rough) {
    float sum = 0, weight = 0, amp = 1;
    for (int i=0; i<=detail; ++i) {
        sum += amp*perlin3(x,y,z);
        weight += amp;
        amp *= rough;
        x *= 2;
        y *= 2;
        z *= 2;
    }
    return factor*sum/weight;
}

BR_FN float overlayChannel(float c, float amount) {
    return c + amount*(c < .5f ? c : 1-c);
}
)
