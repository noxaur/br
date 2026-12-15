// Shared scalar parts of the Screen base color (textures.h Screen). Metal embeds
// the same functions as source text. The ray queries live in each backend.
BR_SHADER(
// Float Map Range, linear, as Cycles evaluates it. Loaders reject fromMin == fromMax.
BR_FN float screenMapRange(float x, float fromMin, float fromMax, float toMin, float toMax, float clampResult) {
    float r = toMin + (x - fromMin) / (fromMax - fromMin) * (toMax - toMin);
    if (clampResult != 0) {
        float lo = toMin < toMax ? toMin : toMax, hi = toMin < toMax ? toMax : toMin;
        r = r < lo ? lo : r > hi ? hi : r;
    }
    return r;
}

// Two-stop linear ColorRamp channel, constant outside the stops. Loaders require p0 < p1.
BR_FN float screenRamp(float v, float p0, float c0, float p1, float c1) {
    if (v <= p0) return c0;
    if (v >= p1) return c1;
    return c0 + (v - p0) / (p1 - p0) * (c1 - c0);
}

// Legacy MixRGB Screen without clamp: 1 - (1 - fac + fac*(1 - b)) * (1 - a).
BR_FN float screenChannel(float a, float b, float factor) {
    return 1 - ((1 - factor) + factor * (1 - b)) * (1 - a);
}
)
