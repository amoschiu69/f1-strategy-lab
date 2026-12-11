# Synthetic race: strategy summary

- Clean racing laps modelled: 993 (20 drivers)
- Model fit: R² 0.945, residual SD 0.246s
- Held-out stint MAE: **0.284s** (baseline 1.112s)
- Fuel + track evolution: -0.054s per lap
- Estimated pit loss: 22.5s

## Degradation by compound
| Compound   |   OffsetVsMedium_s |   LinearDeg_s_per_lap |   QuadDeg_s_per_lap2 |   Loss_after_15_laps_s |
|:-----------|-------------------:|----------------------:|---------------------:|-----------------------:|
| HARD       |             0.3729 |                0.0363 |               0.0002 |                 0.5994 |
| MEDIUM     |             0      |                0.0487 |               0.0009 |                 0.9326 |
| SOFT       |            -0.6773 |                0.1019 |               0.0007 |                 1.6804 |

## Strategy simulation (5,000 races, SC probability 0.012/lap)
|             |   mean_time |   delta_mean |   delta_p10 |   delta_p90 |   p_beats_ref |   win_rate |
|:------------|------------:|-------------:|------------:|------------:|--------------:|-----------:|
| M-S-S 21/39 |     5150.89 |         0    |        0    |        0    |          0    |       0.06 |
| S-M-S 18/39 |     5150.9  |         0    |        0    |        0    |          0.07 |       0.76 |
| S-S-M 18/36 |     5150.93 |         0.03 |       -0    |        0    |          0.16 |       0.11 |
| H-S-S 23/40 |     5153.56 |         2.67 |        1.81 |        3.55 |          0.03 |       0.03 |
| S-H-S 17/40 |     5153.57 |         2.67 |        1.71 |        3.66 |          0.05 |       0.01 |
| S-S-H 17/34 |     5153.57 |         2.68 |        1.48 |        3.87 |          0.08 |       0.02 |
| M-M-S 20/40 |     5154.26 |         3.37 |        2.69 |        4.06 |          0.02 |       0    |
| M-S-M 20/37 |     5154.3  |         3.4  |        2.65 |        4.1  |          0.03 |       0    |

**Model-preferred strategy:** `M-S-S 21/39`

## Strategies actually used
| Compound   |   drivers |
|:-----------|----------:|
| M-H        |         7 |
| S-H        |         4 |
| S-M-M      |         3 |
| H-M        |         3 |
| S-M-S      |         3 |
