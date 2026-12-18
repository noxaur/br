# Camera and film

Use the saved aspect ratio and [sensor shift](camera-shift.md). Camera and object motion share [shutter samples](geometry.md#sampled-shutters).

```sh
./br cpu --pass depth scenes/room.br build/depth.pfm 320 240 16 4 37
./br metal --transparent --multilayer scenes/room.br build/room.exr 320 240 16 4 37
```

`clip_start N` starts camera rays on the near plane, as Cycles does. Closer geometry is invisible to them.
The orthographic corpus scene failed only on the floor edge that Clip Start cuts. Far clipping is not exported.

Transparent RGB is premultiplied. PFM rows start at the bottom. Compare linear HDR before exposure, denoising or display transforms.
Use fixed samples for parity. Adaptive stopping can miss rare bright paths.

Add `sampler cycles_5_3_box` to a scene to match Cycles 5.3 background Automatic draws for Box jitter, circular defocus, Lambert bounces, GGX glass, sphere light cones and two unclamped point lights in scene order.
Surface roulette starts after one guaranteed scatter unless `roulette N` is set. Keep the original total with `--sample-range START TOTAL`. Remove `pixel_jitter` first. Other path decisions, grouped lights, general light trees and non-Box filters remain independent.
Run `python3 tests/cycles_sampling.py build/br` for live sample-subset checks.

## Optional film dependencies

`BR_FILM_PYTHON` selects the bridge interpreter (default `python3`).

- `--view agx` requires NumPy, PyOpenColorIO and an `OCIO` config with scene_linear and AgX on sRGB. Blender looks and view gamma require separate checks.
- `--oidn` requires Open Image Denoise 2 and its CPU plugin. Set `BR_OIDN_LIBRARY` if needed. `--denoise` uses a separate bilateral filter.

On macOS the bridge also searches Blender 5.3's app bundle. Verify with `python3 tests/production_film.py build/br --external`.
