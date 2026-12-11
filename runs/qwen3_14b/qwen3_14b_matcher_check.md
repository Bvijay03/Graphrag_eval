# `qwen3:14b` Pre-Outcome Blind Matcher Check (Frozen `v2`)

- Labels (`n=60`), SHA256: `37a9e3cbc94dc593ab2dc71e1b71abc0012a0ebcc4bbb83257f12687b930fc24`

| scope | n | TP | FP | FN | TN | precision (95% CI) | FHR (95% CI) | miss rate |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- | ---: |
| `overall` | 60 | 29 | 1 | 0 | 30 | 0.967 [0.833, 0.994] | 0.032 [0.006, 0.162] | 0.000 |
| `within` | 30 | 14 | 1 | 0 | 15 | 0.933 [0.702, 0.988] | 0.062 [0.011, 0.283] | 0.000 |
| `cut` | 30 | 15 | 0 | 0 | 15 | 1.000 [0.796, 1.000] | 0.000 [0.000, 0.204] | 0.000 |

- `cut − within` precision diff: `+0.067` [-0.144, +0.298] (Fisher `p = 1.0000`)
- `cut − within` FHR diff: `-0.062` [-0.283, +0.148] (Fisher `p = 1.0000`)
- Stratum matcher bias detected (`p < 0.05`): **False**