# Participating media replay ledger

At seed 237, **17 unique Blender inputs recovered on both CPU and Metal**, including 11 marked volume-only at baseline. The two existing clean passes stayed green. Of 36 comparable inputs, 19 now pass, 12 retain exporter warnings and five exceed the image limit without warnings. Five additional files lack an active camera. The counts use scene IDs, so a row passing twice counts once.

The cached combined 844-input report and the fresh baseline at `101ae17` both yielded 26 volume-only rows when including `blender/reports/volume_phase_mix_background_mis_161678`. I kept the 25 other cases and this report, all 16 OpenVDB inputs (two also marked volume-only), and world_volume. No scenes were dropped because of poor results.

## Replay

Pinned Blender 5.3.0 build `02f0899d78e3` rendered the reference once per input. Both revisions use the same linear reference, frame, camera and resolution. The table uses the corpus comparison of linear RGB PFM images at size 16. A pass requires no exporter warnings and RMSE at or below `0.02 + 0.20 × reference RMS`. Small images and low sample counts make this a diagnostic slice. The results only describe these inputs. CUDA shares the transport source but was unavailable here.

Use the ID from any row at each revision. For example, run the following through the local compute queue.

```sh
python3 tools/corpus.py run blender/openvdb/openvdb_overlap \
  --backend cpu --backend metal --size 16 --spp 16 --seed 237 --depth 9 \
  --timeout 135 --mutation none --max-mib 64 --reference-seed 237 --reference-spp 32
```

The generated controls in [medium_fields.py](../tests/medium_fields.py) use the public exporter, ingestion and renderer. To replay, run `python3 tests/medium_fields.py build/br --seed 89053` or substitute `build/br-metal`. Failures preserve scene files and a replay command. The animated sequence uses a translated, rotated grid, object and world distance conventions, density, color, temperature, and a disjoint unused channel. With constant emission added, the CPU sequence initially missed the first frame at 0.02899. Filling inactive gaps inside the referenced bounds brought its RMSE to 0.01448 and the second frame to 0.01808 against a 0.025 limit.

## Residuals and uncertainty at the original revision

See the [follow-up controls](#follow-up-controls-for-volume-lighting) for the smoke receiver fix, grid surfaces and spatial phase inputs.

- The largest clean export errors are zero-extinction channels, fitted Mie, Rayleigh, shadow-path shading and OpenVDB smoke. Mie worsened on both backends at the primary seed. The warning-bearing implicit volume also worsened on Metal, as did both light visibility variants by less than 0.001. No baseline pass was lost.
- Warnings include unclosed meshes, missing smoke.vdb, surfaces on grid bounds, spatial diameter, Ray Depth, Window coordinates and unsupported world graphs. For example, all 507 volume placements export in volume_instance, but its world still falls back. The row remains a warning.
- The additional seeds keep the same Cycles reference. Rayleigh crosses the threshold between seeds. OpenVDB smoke retains a positive mean bias of roughly 0.020 to 0.021 across both devices and all three draws. The Mie residual persists with large variation. An earlier Metal smoke_sim_offset run reached 0.77005 before the transport revisions. The final runs below stayed under 0.035 on Metal, while CPU reached 0.12695. These draws cannot isolate reference noise, estimator variance or bias. They provide no confidence interval.
- The [field representation](medium-fields.md) approximates nonlinear graphs on a bounded lattice and uses trilinear filtering even on the tricubic input. Passing an image limit does not establish exact filtering or general phase parity.

### Additional br seeds, linear RGB RMSE

| Input | CPU 7531, 16 spp | Metal 7531, 16 spp | CPU 89053, 64 spp | Metal 89053, 64 spp |
| --- | ---: | ---: | ---: | ---: |
| smoke_sim_offset | 0.03320 | 0.03368 | 0.12695 | 0.02974 |
| openvdb_smoke | 0.03912 | 0.03816 | 0.03824 | 0.03768 |
| openvdb_overlap | 0.01744 | 0.01686 | 0.01278 | 0.01153 |
| volume_scatter_rayleigh | 1.17748 | 1.74791 | 1.22089 | 1.16624 |
| world_volume | 0.02434 | 0.02757 | 0.02082 | 0.02020 |
| smoke_color | 0.04949 | 0.05607 | 0.04694 | 0.04736 |
| volume_scatter_mie | 2.44128 | 4.36454 | 2.30454 | 3.97137 |

## Paired results at seed 237, linear RGB RMSE

| Input | Before | CPU before | CPU after | Metal before | Metal after | Limit | CPU / Metal |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| blender/volume/volume_zero_extinction_channel | volume-only | 33.90466 | 22.50762 | 34.56003 | 19.09308 | 6.96052 | over / over |
| blender/volume/volume_instance | volume-only | 0.91835 | 0.76810 | 0.91921 | 0.76846 | 0.03975 | warning / warning |
| blender/instancing/instance_types | volume-only | 0.04039 | 0.03796 | 0.04128 | 0.03904 | 0.05525 | warning / warning |
| blender/openvdb/fire | unsupported | — | — | — | — | — | no camera |
| blender/volume/camera_in_volume_camera_and_volume | volume-only | 0.01664 | 0.00333 | 0.01646 | 0.00328 | 0.02743 | pass / pass |
| blender/openvdb/openvdb_bounds | omission | 0.21683 | 0.09514 | 0.21683 | 0.09513 | 0.07155 | warning / warning |
| blender/volume/camera_in_volume_camera_only | volume-only | 0.01155 | 0.00466 | 0.01146 | 0.00484 | 0.02942 | pass / pass |
| blender/openvdb/openvdb_interpolation | pass | 0.01661 | 0.00394 | 0.01663 | 0.00426 | 0.02381 | pass / pass |
| blender/texture/gradient | volume-only | 0.13665 | 0.03051 | 0.13722 | 0.03423 | 0.09778 | pass / pass |
| blender/openvdb/openvdb_overlap | fail | 0.05140 | 0.01730 | 0.05233 | 0.01537 | 0.03469 | pass / pass |
| blender/volume/implicit_volume | volume-only | 0.11226 | 0.10910 | 0.11365 | 0.23534 | 0.04104 | warning / warning |
| blender/openvdb/openvdb_slice | pass | 0.01661 | 0.00394 | 0.01663 | 0.00426 | 0.02381 | pass / pass |
| blender/openvdb/openvdb_smoke | fail | 0.04816 | 0.03867 | 0.04431 | 0.03911 | 0.03468 | over / over |
| blender/volume/overlapping_octrees | volume-only | 0.07849 | 0.00397 | 0.07849 | 0.00376 | 0.03570 | warning / warning |
| blender/openvdb/openvdb_texture_coordinate_generated | volume-only | 0.29649 | 0.05851 | 0.29649 | 0.05245 | 0.07930 | pass / pass |
| blender/volume/principled_absorption | volume-only | 0.03921 | 0.01712 | 0.03917 | 0.01824 | 0.04044 | pass / pass |
| blender/image_mipmap/image_mipmap_volume | volume-only | 0.03942 | 0.01314 | 0.03942 | 0.01367 | 0.02788 | pass / pass |
| blender/openvdb/openvdb_velocity_grid_name | omission | 0.27619 | 0.03088 | 0.27619 | 0.03108 | 0.07721 | pass / pass |
| blender/light_linking/light_link_surface_in_volume | volume-only | 0.12086 | 0.02244 | 0.12103 | 0.02208 | 0.08472 | pass / pass |
| blender/openvdb/openvdb_voxel_close_up | omission | 0.02913 | 0.00760 | 0.02894 | 0.00735 | 0.02975 | pass / pass |
| blender/light/light_ray_visibility | volume-only | 0.96031 | 0.95935 | 0.95824 | 0.95901 | 0.34380 | warning / warning |
| blender/openvdb/principled_blackbody | unsupported | — | — | — | — | — | no camera |
| blender/integrator/light_path_is_shadow_ray | volume-only | 0.26887 | 0.20369 | 0.27194 | 0.20240 | 0.14413 | over / over |
| blender/light/light_ray_visibility_light_tree | volume-only | 0.95174 | 0.95077 | 0.95051 | 0.95121 | 0.34397 | warning / warning |
| blender/openvdb/principled_smoke | unsupported | — | — | — | — | — | no camera |
| blender/openvdb/smoke | unsupported | — | — | — | — | — | no camera |
| blender/volume/volume_light_path | volume-only | 0.03055 | 0.01282 | 0.03055 | 0.01267 | 0.03545 | warning / warning |
| blender/openvdb/smoke_color | volume-only | 0.41629 | 0.05229 | 0.41562 | 0.05373 | 0.10726 | pass / pass |
| blender/openvdb/smoke_fire | unsupported | — | — | — | — | — | no camera |
| blender/openvdb/smoke_sim_offset | fail | 0.44408 | 0.03026 | 0.45193 | 0.03428 | 0.20105 | pass / pass |
| blender/openvdb/volume_tricubic_interpolation | omission | 0.10163 | 0.03068 | 0.10876 | 0.03103 | 0.04321 | pass / pass |
| blender/volume/volume_scatter_draine | volume-only | 6.47044 | 1.70701 | 6.47044 | 2.24588 | 1.31565 | warning / warning |
| blender/denoise/denoise_volume | volume-only | 0.02300 | 0.00745 | 0.02312 | 0.00730 | 0.02784 | pass / pass |
| blender/volume/volume_scatter_mie | volume-only | 2.32143 | 2.44447 | 2.32143 | 2.37180 | 0.50101 | over / over |
| blender/volume/volume_scatter_mie_small_particles | volume-only | 2.79379 | 2.79217 | 2.79379 | 2.66260 | 0.57970 | warning / warning |
| blender/volume/volume_scatter_rayleigh | volume-only | 50.84497 | 1.40975 | 50.84650 | 1.43247 | 1.39436 | over / over |
| blender/volume/volume_step_offset | volume-only | 0.17726 | 0.02962 | 0.17726 | 0.02863 | 0.05545 | pass / pass |
| blender/volume/volume_two_shaders | volume-only | 0.06179 | 0.00389 | 0.06197 | 0.00377 | 0.03460 | pass / pass |
| blender/volume/world_volume | omission | 0.16013 | 0.02616 | 0.16859 | 0.02590 | 0.04971 | pass / pass |
| blender/reports/volume_phase_mix_background_mis_161678 | volume-only | 2.75736 | 1.05748 | 2.75736 | 1.05723 | 0.10860 | warning / warning |
| blender/shader/texture_coordinate_window | volume-only | 1.02490 | 1.02490 | 1.02508 | 1.02508 | 0.24671 | warning / warning |

## Held-out Blender files

These six additional inputs were selected after implementation and measured separately. Replay with seed 9307 for both renderers and Cycles, keeping the other settings above. All five passing controls stayed within the limit on each backend. The scene with overlapping anisotropic phases still misses it. None of these results enter the recovery tally.

| Input | CPU before | CPU after | Metal before | Metal after | Limit |
| --- | ---: | ---: | ---: | ---: | ---: |
| blender/volume/camera_in_volume_nested | 0.00640 | 0.00588 | 0.00693 | 0.00604 | 0.02913 |
| blender/volume/volume_deep_stack | 0.00014 | 0.00014 | 0.00014 | 0.00014 | 0.03261 |
| blender/reports/volume_overlap_emission_46108 | 0.00079 | 0.00079 | 0.00062 | 0.00062 | 0.03336 |
| blender/volume/volume_transparent_shadow | 0.03840 | 0.03840 | 0.04205 | 0.04205 | 0.05485 |
| blender/volume/overlapping_different_anisotropy | 2.01268 | 1.98913 | 3.56845 | 3.23803 | 0.78008 |
| blender/volume/principled_bsdf_interior | 0.00974 | 0.00974 | 0.01033 | 0.01033 | 0.03649 |

## Integration with programmable shading

The tables above compare the media changes at `0ea20df` with `101ae17`, before integrating the programmable shading domains from `aa9b03b`. After integration, six inputs were exported again and compared to the same seed 237 references. OpenVDB overlap, smoke color, volume step offset and world volume passed on both backends. Two previously warning-bearing inputs now export without the linked-world warning. Both still exceed their image limits and remain outside the recovery count.

| Input | CPU RMSE | Metal RMSE | Limit |
| --- | ---: | ---: | ---: |
| blender/reports/volume_phase_mix_background_mis_161678 | 0.21210 | 0.21736 | 0.10860 |
| blender/volume/volume_scatter_draine | 1.70612 | 2.24594 | 1.31565 |

## Follow-up controls for volume lighting

The smoke floor uses a UV checker whose two linear values are 0.00902 and 0.06839. A phase ray reaching that floor used its fallback albedo of 0.8. Evaluating the bound color at the hit removed the excess light. These paired CPU controls kept the original radius-one point lamp and linear grid interpolation. Blender 5.3.0 `02f0899d78e3` used 128 samples and seed 237. The renderer used 64 samples and seed 89053 at 16 × 16, depth 9. This is a separate draw from the original ledger.

| Control | Bias before | Bias after receiver fix | RMSE before | RMSE after receiver fix |
| --- | ---: | ---: | ---: | ---: |
| Original | +0.02065 | −0.00030 | 0.03651 | 0.00677 |
| Floor hidden | −0.00040 | −0.00040 | 0.00706 | 0.00706 |
| Lamp hidden | +0.00104 | −0.00007 | 0.00272 | 0.00103 |
| Zero extra volume bounces | −0.00022 | −0.00022 | 0.00491 | 0.00491 |

With the receiver fix, Metal measured −0.000525 bias and 0.006861 RMSE. The final CPU re-export including grid clipping measured −0.000449 bias and 0.006734 RMSE. Both passed the 0.034791 limit.

To replay, supply the pinned corpus file beside its `smoke.vdb` sidecar. The optional smoke comparison retains the corpus image limit.

```sh
python3 tests/medium_fields.py build/br --seed 89053 --smoke build/corpus/cache/blender/openvdb/openvdb_smoke.blend
python3 tests/noise_density.py build/br
python3 tests/volume_emission_blender/check.py build/br
```

At seed 4853 the procedural fog comparison uses the same 65³ lattice for all three Noise scales. Increasing scale from 1.7 to 16 and 64 gave CPU linear RMSE of 0.000267, 0.000571 and 0.000699. The last two errors are 1.865% and 2.284% of reference RMS, with signed mean errors of +0.0000235 and +0.0000366. These errors include sampling noise and integration differences. They do not isolate interpolation loss.

The finite disk point light and finite cone Sun at seed 43 exercise 0, 1 and 6 additional volume bounces. At 4096 samples CPU RMSE was 0.000111, 0.000220 and 0.000401 for the disk, and 0.000082, 0.000217 and 0.000501 for the Sun. All six maximum per-channel mean errors were below 0.000033.

At seed 89053 the generated CPU comparisons gave RMSE 0.001045 for spatial Mie diameter, 0.000309 for Fournier–Forand backscatter, 0.002321 for a clipped grid surface with independent transforms, and 0.004554 for linked emission with blackbody. Changing density, temperature and color together gave 0.014477 and 0.017648 for the two sequence frames. The second frame also passed the per-pixel capture and replay comparisons.

For the glossy return control only reflected rays see the white world. Raising the glossy limit from zero to one and two gave mean red 0, 0.21206 and 0.22988 for smooth metal and 0, 0.20918 and 0.22692 at roughness 0.24. A second return requires scattering in the intervening medium. The subpixel panel test compares constant radiance against a bound graph and a legacy squared image at limits 0, 1 and 4.

The pinned `openvdb_bounds` export produced four media and 384 triangles. At 16 × 16, 256 samples, depth 9 and seeds 237 (Cycles) and 89053 (CPU), the signed bias was −0.000262 and linear RMSE was 0.002401 against the 0.071485 corpus limit.

On Metal, the grouped and exhaustive nine-light controls in `tests/media.py` both passed the analytic quadrant checks at seeds 37 through 40. A singleton point light gave matching per-pixel results with either selection mode at every seed.

At seed 7519 the CPU passed all 67 CLI checks and 11 live comparisons. The clipped surface with different grid transforms gave RMSE 0.002451. A mirrored grid with two disconnected groups of occupied leaves, a clipped density between them and ray marching enabled gave 0.001570. The white world remains visible in the gap.
