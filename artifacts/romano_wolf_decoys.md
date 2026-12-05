# Slice 16: Romano-Wolf with 20 near-null decoys (300 seeds per cell, phi 0.1, 2 bps)

| returns | bars | FWER with decoys | s.e. | decoy false rate | mirror false rate | FWER without decoys | true rules without / with decoys | power ratio | median smallest decoy p |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| normal | 1260 | 0.010 | 0.006 | 0.007 | 0.003 | 0.003 | 0.88 / 0.86 | 0.981 | 0.976 |
| normal | 2520 | 0.003 | 0.003 | 0.003 | 0.000 | 0.000 | 2.50 / 2.46 | 0.984 | 0.974 |
| GARCH-t | 1260 | 0.010 | 0.006 | 0.007 | 0.003 | 0.003 | 0.56 / 0.54 | 0.976 | 0.947 |
| GARCH-t | 2520 | 0.013 | 0.007 | 0.010 | 0.003 | 0.003 | 1.37 / 1.31 | 0.951 | 0.974 |

Calls: H1 True, H2 True; RW in run_selection_diagnostics: ON
