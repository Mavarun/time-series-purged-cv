# Slice 18: SPA-style trimming for the Romano-Wolf stepdown (300 seeds per cell, 2 bps)

## Decoy cells (phi 0.1, 40 rules + 20 partial decoys)

| returns | bars | rho | SPA FWER | s.e. | rc FWER | true rules: rc no decoys / rc decoys / SPA decoys | rc ratio | SPA ratio | mirrors trimmed | decoys trimmed |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| normal | 1260 | 0.5 | 0.010 | 0.006 | 0.010 | 0.84 / 0.66 / 0.71 | 0.787 | 0.846 | 6.5 | 0.88 |
| normal | 1260 | 0.9 | 0.013 | 0.007 | 0.010 | 0.84 / 0.74 / 0.80 | 0.874 | 0.949 | 6.5 | 0.88 |
| normal | 2520 | 0.5 | 0.010 | 0.006 | 0.010 | 2.39 / 2.04 / 2.22 | 0.855 | 0.929 | 9.0 | 0.98 |
| normal | 2520 | 0.9 | 0.007 | 0.005 | 0.007 | 2.39 / 2.13 / 2.31 | 0.891 | 0.966 | 9.0 | 0.86 |
| GARCH-t | 1260 | 0.5 | 0.013 | 0.007 | 0.007 | 0.62 / 0.45 / 0.53 | 0.726 | 0.855 | 5.9 | 0.89 |
| GARCH-t | 1260 | 0.9 | 0.027 | 0.009 | 0.023 | 0.62 / 0.51 / 0.60 | 0.817 | 0.973 | 5.9 | 0.91 |
| GARCH-t | 2520 | 0.5 | 0.010 | 0.006 | 0.010 | 1.47 / 1.19 / 1.29 | 0.811 | 0.882 | 8.1 | 0.88 |
| GARCH-t | 2520 | 0.9 | 0.013 | 0.007 | 0.010 | 1.47 / 1.27 / 1.40 | 0.864 | 0.952 | 8.1 | 0.93 |

## Null cells (phi 0, 40 rules)

| returns | bars | SPA FWER | s.e. | rc FWER | mean trimmed |
| :--- | ---: | ---: | ---: | ---: | ---: |
| normal | 1260 | 0.027 | 0.009 | 0.020 | 1.92 |
| normal | 2520 | 0.013 | 0.007 | 0.010 | 2.34 |
| GARCH-t | 1260 | 0.033 | 0.010 | 0.030 | 2.24 |
| GARCH-t | 2520 | 0.030 | 0.010 | 0.023 | 2.51 |

## OOS, no decoys (phi 0.1; seeds where rc rejects; annualised net Sharpe, 2 bps)

| returns | bars | seeds | rc book | SPA book | diff s.e. |
| :--- | ---: | ---: | ---: | ---: | ---: |
| normal | 1260 | 108 | 0.881 | 0.874 | 0.010 |
| normal | 2520 | 221 | 1.003 | 1.009 | 0.003 |
| GARCH-t | 1260 | 89 | 0.658 | 0.661 | 0.009 |
| GARCH-t | 2520 | 154 | 0.776 | 0.786 | 0.005 |

Calls: H1 True, H2 True, H3 True (4/4 OOS cells); SPA in run_selection_diagnostics: ON
