# Slice 15: Romano-Wolf stepdown vs reality check (300 seeds per cell, 2 bps)

| returns | bars | phi | RW FWER | RC false rate | RW mean rejected | RW mean true | RC power | OOS seeds | OOS Sharpe RW book | OOS Sharpe RC best | diff s.e. |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| normal | 1260 | 0.0 | 0.020 | 0.020 | 0.02 | 0.00 | 0.000 | 6 | -0.143 | -0.143 | 0.000 |
| normal | 2520 | 0.0 | 0.017 | 0.017 | 0.02 | 0.00 | 0.000 | 5 | -0.051 | -0.060 | 0.009 |
| GARCH-t | 1260 | 0.0 | 0.053 | 0.053 | 0.07 | 0.00 | 0.000 | 16 | -0.257 | -0.272 | 0.026 |
| GARCH-t | 2520 | 0.0 | 0.023 | 0.023 | 0.06 | 0.00 | 0.000 | 7 | -0.158 | -0.189 | 0.040 |
| normal | 1260 | 0.1 | 0.000 | 0.000 | 0.87 | 0.87 | 0.383 | 115 | 0.881 | 0.829 | 0.020 |
| normal | 2520 | 0.1 | 0.000 | 0.000 | 2.48 | 2.48 | 0.733 | 220 | 1.016 | 0.972 | 0.014 |
| GARCH-t | 1260 | 0.1 | 0.007 | 0.007 | 0.59 | 0.58 | 0.233 | 72 | 0.786 | 0.725 | 0.028 |
| GARCH-t | 2520 | 0.1 | 0.003 | 0.003 | 1.40 | 1.39 | 0.543 | 164 | 0.783 | 0.733 | 0.013 |

True-edge rules at phi 0.1 (net Sharpe > 0 on 200k bars): normal 20, GARCH-t 20

Calls: H1 True, H2 True (4/4), H3 True (4/4), ship: True
