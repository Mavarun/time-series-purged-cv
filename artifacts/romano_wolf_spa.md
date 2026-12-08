# Slice 18: SPA_c trimming before the Romano-Wolf stepdown (300 seeds per cell, B 500, 2 bps)

| returns | bars | arm | FWER plain | FWER trimmed | s.e. | mean true plain | mean true trimmed | trials trimmed | decoys trimmed |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| normal | 1260 | phi 0.1, no decoys | 0.003 | 0.003 | 0.003 | 0.84 | 0.96 | 6.89 | 0.00 |
| normal | 1260 | phi 0.1, decoys rho 0.5 | 0.010 | 0.010 | 0.006 | 0.66 | 0.72 | 7.86 | 0.96 |
| normal | 1260 | phi 0.1, decoys rho 0.9 | 0.010 | 0.013 | 0.007 | 0.74 | 0.81 | 7.88 | 0.99 |
| normal | 1260 | phi 0 (all null) | 0.020 | 0.027 | 0.009 | 0.00 | 0.00 | 1.81 | 0.00 |
| normal | 2520 | phi 0.1, no decoys | 0.000 | 0.000 | 0.000 | 2.39 | 2.66 | 9.36 | 0.00 |
| normal | 2520 | phi 0.1, decoys rho 0.5 | 0.010 | 0.010 | 0.006 | 2.04 | 2.23 | 10.45 | 1.09 |
| normal | 2520 | phi 0.1, decoys rho 0.9 | 0.007 | 0.007 | 0.005 | 2.13 | 2.32 | 10.32 | 0.95 |
| normal | 2520 | phi 0 (all null) | 0.010 | 0.013 | 0.007 | 0.00 | 0.00 | 2.20 | 0.00 |
| GARCH-t | 1260 | phi 0.1, no decoys | 0.007 | 0.007 | 0.005 | 0.62 | 0.74 | 6.13 | 0.00 |
| GARCH-t | 1260 | phi 0.1, decoys rho 0.5 | 0.007 | 0.013 | 0.007 | 0.45 | 0.54 | 7.09 | 0.95 |
| GARCH-t | 1260 | phi 0.1, decoys rho 0.9 | 0.023 | 0.027 | 0.009 | 0.51 | 0.61 | 7.11 | 0.97 |
| GARCH-t | 1260 | phi 0 (all null) | 0.030 | 0.033 | 0.010 | 0.00 | 0.00 | 2.04 | 0.00 |
| GARCH-t | 2520 | phi 0.1, no decoys | 0.000 | 0.000 | 0.000 | 1.47 | 1.68 | 8.41 | 0.00 |
| GARCH-t | 2520 | phi 0.1, decoys rho 0.5 | 0.010 | 0.010 | 0.006 | 1.19 | 1.31 | 9.40 | 0.98 |
| GARCH-t | 2520 | phi 0.1, decoys rho 0.9 | 0.010 | 0.013 | 0.007 | 1.27 | 1.41 | 9.47 | 1.05 |
| GARCH-t | 2520 | phi 0 (all null) | 0.023 | 0.030 | 0.010 | 0.00 | 0.00 | 2.32 | 0.00 |

Power ratio vs plain RW without decoys (H2 uses the trimmed column):

| returns | bars | rho | plain with decoys | trimmed with decoys |
| :--- | ---: | ---: | ---: | ---: |
| normal | 1260 | 0.5 | 0.787 | 0.854 |
| normal | 1260 | 0.9 | 0.874 | 0.957 |
| normal | 2520 | 0.5 | 0.855 | 0.933 |
| normal | 2520 | 0.9 | 0.891 | 0.973 |
| GARCH-t | 1260 | 0.5 | 0.726 | 0.871 |
| GARCH-t | 1260 | 0.9 | 0.817 | 0.989 |
| GARCH-t | 2520 | 0.5 | 0.811 | 0.891 |
| GARCH-t | 2520 | 0.9 | 0.864 | 0.961 |

Calls: H1 True, H2 True; spa_trim in run_selection_diagnostics: ON
