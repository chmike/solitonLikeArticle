# Effect of inhibitory connection radius r_EI on soliton emergence

Network: 200x100, r_EE = 9, single source stimulation at center.
Measurement: number of steps for the soliton to cover the full surface.

| r_EI | Delta_r = r_EE - r_EI | Steps | Regime |
|------|----------------------|-------|--------|
| 1    | 8                    | ~75   | learning-limited; indistinguishable from r_EI=2 due to discrete grid resolution |
| 2    | 7                    | ~76   | learning-limited; ~10 stimulations needed for a complete ring to reach the lateral boundary |
| 3    | 6                    | ~83   | learning-limited |
| 4    | 5                    | ~103  | learning-limited |
| 5    | 4                    | ~151  | learning-limited (reference configuration) |
| 6    | 3                    | ~206  | learning-limited |
| 7    | 2                    | ~262  | learning-limited |
| 8    | 1                    | ~387  | learning-limited |
| 9    | 0                    | ~695  | learning-limited |
| 10   | -1                   | >2500 | learning-limited, soliton narrower |
| 11   | -2                   | - | incomplete — soliton does not cover full surface even at 10k steps |

## Notes

- For r_EI = 1, the result is indistinguishable from r_EI = 2 due to the
  discrete grid resolution combined with the stimulation periodicity (7 steps)
  and radius (3). No meaningful differentiation is possible at this scale.
- For r_EI = 2, the ~75 steps correspond to ~10 stimulation periods, which
  is the time needed for a complete soliton ring to reach the lateral boundary.
  This is learning-limited like all other values.
- For r_EI = 10, the soliton is narrower than in the reference configuration.
- For r_EI = 11, the soliton becomes dotted at a certain distance from the
  source and fails to propagate beyond ~50% of the network width even at 10k steps.
  This marks the boundary of the soliton existence regime.
- All measurements are visual approximations. Precise measurement would
  require kymograph analysis.
