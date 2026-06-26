# Effect of inhibitory connection radius r_IE on soliton emergence

Network: 200x100, r_EE = 9, single source stimulation at center.
Measurement: number of steps for the soliton to cover the full surface.

| r_IE | Delta_r = r_EE - r_IE | Steps | Regime |
|------|----------------------|-------|--------|
| 1    | 8                    | ~56   | learning-limited; indistinguishable from r_EI=2 due to discrete grid resolution |
| 2    | 7                    | ~56   | learning-limited; ~10 stimulations needed for a complete ring to reach the lateral boundary |
| 3    | 6                    | ~70   | learning-limited |
| 4    | 5                    | ~103  | learning-limited |
| 5    | 4                    | ~151  | learning-limited (reference configuration) |
| 6    | 3                    | ~241  | learning-limited |
| 7    | 2                    | ~429  | learning-limited |
| 8    | 1                    | ~820  | learning-limited |
| 9    | 0                    | -  | no solitons |

## Notes

- For IE 1 to 3 there are fibrillations after some solitons.
- For IE 9 there is one step ring then nothing less.
