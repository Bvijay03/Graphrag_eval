# `gemma4:12b` Pre-Outcome Blind Matcher Gate — **PASS**

- Labels (`n=60`), SHA256: `b6b7791a73e1ba3a4496e83c0d48149ac1ecb2afd0852e3a2cb81d782e801f17`
- Agreement with frozen `v2`: **`57/60`** (`0.950`, threshold `>= 54/60`)
- Stratum bias detected (`p < 0.05`): **False** (`fhr_p=1.0000`, `prec_p=1.0000`)

| scope | n | TP | FP | FN | TN | agree | precision (95% CI) | FHR (95% CI) | miss rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | ---: |
| `overall` | 60 | 30 | 0 | 3 | 27 | 57/60 | 1.000 [0.886, 1.000] | 0.000 [0.000, 0.125] | 0.091 |
| `within` | 30 | 15 | 0 | 2 | 13 | 28/30 | 1.000 [0.796, 1.000] | 0.000 [0.000, 0.228] | 0.118 |
| `cut` | 30 | 15 | 0 | 1 | 14 | 29/30 | 1.000 [0.796, 1.000] | 0.000 [0.000, 0.215] | 0.062 |