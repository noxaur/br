# Mixed-scene evidence · 17 December 2026

[Baseline](mixed-baseline.json) versus Blender 5.3.0. Linear RGB RMSE at 32×32, depth 5, 256 spp (fog 1,024).
Seed 7919 was held out. These results apply to the measured builds.

| Scene | Seed | Before CPU | Current CPU | Current Metal |
| --- | ---: | ---: | ---: | ---: |
| Deforming emitter and moving camera through absorption | 3989 | 0.0462274 | 0.0038985 | 0.0036733 |
| Same shutter | 7919 | 0.0464936 | 0.0033133 | 0.0034791 |
| Coated metallic sphere behind absorbing torus, finite point source | 3989 | 0.1779641 | 0.0023918 | 0.0021454 |
| Same ring | 7919 | 0.1778112 | 0.0026376 | 0.0024825 |
| Backlit curved wax shell, disk source | 3989 | 0.1497689 | 0.0062814 | 0.0066275 |
| Same wax | 7919 | 0.1494902 | 0.0064304 | 0.0063036 |
| Scattering fog lit via an off-camera wall, Sun hidden from volume | 3989 | 0.0495279 | 0.0023029 | 0.0023107 |
| Same bounce | 7919 | 0.0495802 | 0.0022508 | 0.0022438 |

```sh
python3 tests/mixed_parity.py build/br --seed 3989 --folder build/mixed-3989
python3 tests/mixed_parity.py build/br-metal --seed 3989 --folder build/mixed-3989 --reuse
python3 tests/mixed_parity.py build/br --seed 7919 --folder build/mixed-7919
python3 tests/mixed_parity.py build/br-metal --seed 7919 --folder build/mixed-7919 --reuse
python3 tests/mixed_parity.py build/br --blender none
```

CUDA used frozen fixtures. Two cold timeouts cleared on repeat. Outer cancellation discarded the last stage, so the cause remains unconfirmed.
