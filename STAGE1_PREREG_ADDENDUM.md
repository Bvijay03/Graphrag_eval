# Stage 1 Pre-Registration Addendum (2026-12-11)

**Purpose:** Record a one-line evaluation bug in frozen `stage1_grouping.py` (`evaluate_stage1_labels()`), document exact artifact hashes and timestamps, and preserve `STAGE1_PREREG.md` (`2c624bc0...`), `stage1_grouping.py` (`04486c29...`), and `stage1_prereg_freeze.json` (`1632ecc8...`) untouched as committed in `d296563`.

---

## 1. Frozen-Code Evaluation Bug & Corrected Snippet

`label_sheet.validate_labels()` returns `{id: {"id": ..., "fact_text": ..., "context": ..., "label": str}}`, but frozen `stage1_grouping.py` (`evaluate_stage1_labels()`, line 451) compared the entire row dictionary to `"kept"` (`lb == "kept"`) instead of `lb["label"] == "kept"`, producing `tp = 0, fn = 0`.

**Corrected evaluation snippet used for the cross-format gate (`task-1687.log`, `2026-12-11 06:57:43 +05:30`):**

```python
rows = [(meta[i], labels[i]["label"]) for i in meta if meta[i]["arm"] == arm]
tp = sum(1 for m, lb in rows if m["v2_kept"] and lb == "kept")
fp = sum(1 for m, lb in rows if m["v2_kept"] and lb != "kept")
fn = sum(1 for m, lb in rows if (not m["v2_kept"]) and lb == "kept")
tn = sum(1 for m, lb in rows if (not m["v2_kept"]) and lb != "kept")
```

---

## 2. Artifact Hashes & Verified Execution Timeline

- **`stage1_labels_labeled.csv` SHA256:** `bbd93a66514daf28ea0ee558e31be08748f42fb723a43b843f472d6cdf8da31f` (`180/180` valid labels)
- **`stage1_split.json` SHA256:** `260ae1c360d1cc26ee550a046076febd3a694d6eb3e19bbb0b835ba90376dc24`

Observed filesystem timestamps (local IST `+05:30`):
1. `2026-12-10 12:37:07` — Git commit `d296563`: `STAGE1_PREREG.md`, `stage1_grouping.py`, `stage1_prereg_freeze.json`
2. `2026-12-10 12:37:31` — Git commit `3241869`: `stage1_prereg_commit.json`
3. `2026-12-11 01:18:16` — `stage1_split.json` generated on Kaggle
4. `2026-12-11 06:43:00` — `stage1_bundle.zip` downloaded locally (`has_summary: False`)
5. `2026-12-11 06:55:41` — `stage1_labels_labeled.csv` completed blind (`180/180` valid rows)
6. `2026-12-11 06:57:20` — Initial buggy evaluation (`stage1_label_eval.json`, `tp=0`)
7. `2026-12-11 06:57:43` — Corrected pre-outcome decision test (`task-1687.log`: `max_anchor` FHR `6/35 = 0.171` vs `{default, min_anchor}` `14/72 = 0.194`, `diff = -0.023 [-0.162, +0.150]`, `Fisher p = 1.0`, `raw_v2` confirmed as primary)
8. `2026-12-11 07:00:32` — `stage1_summary.md` & `stage1_results.json` generated (2m 49s after the corrected gate)

*(Note: `git log` currently contains only the two pre-run commits `d296563` and `3241869`; filesystem and task-log timestamps establish the post-run gate-before-outcomes sequence.)*
