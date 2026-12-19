// Cycles spot_attenuation (scene.rs Light::spot). The light record holds the
// object axes divided by their squared lengths in [2], [3] and [4] (local X, Y
// and -Z), the cone cosine in [1].w and the smoothing factor in [2].w. ray
// leaves the light. A smoothstep of the unscaled local cosine, no extra cosine.
BR_SHADER(
BR_FN float spotAttenuation(BR_FRAME light, BR_VEC ray) {
    float x = dot(ray, BR_GET(light[2])), y = dot(ray, BR_GET(light[3])), z = dot(ray, BR_GET(light[4]));
    float cone = light[1].w > 2.f ? light[1].w - 4.f : light[1].w;  // +4 marks camera visibility
    float t = (z / sqrt(x*x + y*y + z*z) - cone) * light[2].w;
    if (!(t > 0.f)) return 0.f;
    if (t >= 1.f) return 1.f;
    return (3.f - 2.f*t)*t*t;
}
)
