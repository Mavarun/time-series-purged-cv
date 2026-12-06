# Slice 17: Romano-Wolf with 20 partly-correlated near-null decoys (300 seeds per cell, phi 0.1, 2 bps)

| returns | bars | rho | FWER with decoys | s.e. | decoy false rate | mirror false rate | FWER without decoys | true rules without / with decoys | power ratio | median smallest decoy p |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| normal | 1260 | 0.5 | 0.003 | 0.003 | 0.003 | 0.000 | 0.000 | 0.88 / 0.69 | 0.785 | 0.954 |
| normal | 1260 | 0.9 | 0.013 | 0.007 | 0.013 | 0.000 | 0.000 | 0.88 / 0.77 | 0.868 | 0.944 |
| normal | 2520 | 0.5 | 0.003 | 0.003 | 0.003 | 0.000 | 0.003 | 2.42 / 2.09 | 0.861 | 0.968 |
| normal | 2520 | 0.9 | 0.013 | 0.007 | 0.013 | 0.000 | 0.003 | 2.42 / 2.18 | 0.898 | 0.965 |
| GARCH-t | 1260 | 0.5 | 0.003 | 0.003 | 0.003 | 0.000 | 0.000 | 0.60 / 0.46 | 0.768 | 0.936 |
| GARCH-t | 1260 | 0.9 | 0.013 | 0.007 | 0.013 | 0.000 | 0.000 | 0.60 / 0.50 | 0.834 | 0.944 |
| GARCH-t | 2520 | 0.5 | 0.003 | 0.003 | 0.003 | 0.000 | 0.007 | 1.44 / 1.21 | 0.840 | 0.974 |
| GARCH-t | 2520 | 0.9 | 0.013 | 0.007 | 0.010 | 0.003 | 0.007 | 1.44 / 1.29 | 0.898 | 0.968 |

Calls: H1 True, H2 False; RW in run_selection_diagnostics: ON
