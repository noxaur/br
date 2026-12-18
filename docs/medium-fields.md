# Media and light linking

- Use closed, outward-wound boundaries. Test each lens origin for occupancy. A single camera-inside flag fails when a lens straddles glass.
- Relative IOR assumes strictly nested constant dielectrics. Intersecting shells need separate evidence.
- Sparse density indexes X fastest. Missing entries are zero. Interval averages can hide layer order in overlapping fields. Animated multi-grid VDB remains open.
- `radius R` is a disk facing each receiver, Blender's Soft Falloff. `radius R sphere` is a uniformly emitting sphere.
  Receivers inside a sphere see its radiance from every direction. A disk there lost the linked-light corpus scene.
- Point and spot lights in media also draw a distance centered on each light, balanced against the
  transmittance draw. Distance sampling alone left the inverse-square peak as noise. Grouped light selection keeps the old estimator.
- `object N nodiffuse`, `noglossy` and `notransmission` let rays of that type pass, by the scatter that produced the ray.
  A transmitted ray also sees objects visible to transmission. Mesh emitters hidden this way are still light sampled.
- Receiver masks filter analytic light contributions. Shadow blocker membership is a separate question. Isolate them before attributing a linking error.

See the [medium checks](../tests/medium_fields.py) and [open cases](../REQUESTS.md).
