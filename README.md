# Semantic Change Detection on Sentinel-2

A two-stage U-Net pipeline that turns a co-registered Sentinel-2 L2A pair into one
`uint8` semantic-change raster: **Stage 1** (Siamese U-Net) localises change between T1
and T2; **Stage 2** (semantic U-Net) labels T2 with 11 WorldCover classes; **Stage 3**
composes them with no learning. Fixed bands `[B2, B3, B4, B8]`, 10 m, 256×256 tiles.

### Satamrai, Shamshabad, Hyderabad, India (17.2801°N, 78.4299°E)

![Satamrai, Shamshabad, Hyderabad AOI review — T1, T2, composed state](assets/satamrai_shamshabad_hyderabad_review.png)

Satamrai (Sathamrai) village, Shamshabad/Rajendranagar area, Ranga Reddy district,
Telangana; Sentinel-2 tile `44QKE`, T1 2020-03-29 → T2 2024-03-23, 512×512 at 10 m
(5.12 km window). Panels left → right: T1 RGB | T2 RGB | composed `state` map, with
the colour legend embedded at right (`0` unchanged, `12` ambiguous, `255` nodata,
`1`–`11` changed → class; see [Class legend](#class-legend)).

| **Key results — Satamrai AOI** | |
|---|---|
| Changed pixels | **12.24%** of valid AOI (v1: 6.71%) |
| Confident changed area | **314.2 ha** (v1: 174.8 ha) |
| Ambiguous / changed | 2.05% |
| Top changed classes | `bare_sparse` 88%, `built_up` 5%, `cropland` 3%, `grassland` 2% |
| Config | Stage-1 9-model OOF ensemble + TTA (`tau1=0.30`), Stage-2 `s2`, `cmin=0.5` |
| Ground-truth status | Qualitative visual audit only (no external ground truth for this AOI) |

## Model architecture

```mermaid
flowchart TB
    subgraph INPUT["Input - co-registered Sentinel-2 L2A pair"]
        T1["T1 - earlier date<br/>B2 B3 B4 B8 - 10 m - uint16 DN"]
        T2["T2 - later date<br/>B2 B3 B4 B8 - 10 m - uint16 DN"]
    end

    subgraph STAGE1["Stage 1 - Siamese U-Net - binary change (OSCD)"]
        N1["normalise with stats1<br/>reflectance -> clip -> z-score"]
        U1["shared encoder 32-64-128-256 - bottleneck 512<br/>concat(fA, fB) at every level - decoder -> 1 logit"]
        B1["tiled 256x256 - stride 128<br/>Hann-weighted sigmoid blending"]
        P1["P1 - change probability per pixel"]
        M1["mask = P1 >= tau1"]
    end

    subgraph STAGE2["Stage 2 - Semantic U-Net - 11 classes (WorldCover + S2)"]
        N2["normalise with stats2<br/>reflectance -> clip -> z-score"]
        U2["encoder 32-64-128-256 - bottleneck 512<br/>skip decoder -> 11 logits"]
        B2["tiled 256x256 - stride 128<br/>Hann-weighted softmax blending"]
        C2["C2 = argmax class 0..10<br/>M2 = max softmax confidence"]
    end

    COMP["Stage 3 - composition - no learning"]
    OUT["uint8 state raster<br/>0 unchanged - 1..11 changed to class - 12 ambiguous - 255 nodata"]

    T1 --> N1
    T2 --> N1
    N1 --> U1 --> B1 --> P1 --> M1
    T2 --> N2 --> U2 --> B2 --> C2
    M1 --> COMP
    C2 --> COMP
    COMP --> OUT
```

Both models run through `tiled_probability_map` (256 window, stride 128, reflection
padding to a multiple of 16, Hann weights with a 1e-3 floor, accumulated-weight
normalisation). Preprocessing per module: `DN / 10000 → 0.1/99.9 percentile clip →
(x − μ)/σ`, with stats computed on that module's training split and stored in its
checkpoint manifest. Stage-1 head is 1 logit/pixel (sigmoid); Stage-2 head is 11
logits/pixel (softmax).

**Stage 3 — composition at pixel `(x, y)`** (codes are WorldCover index + 1):

| `mask` (`P1 ≥ tau1`) | Stage-2 T2 confidence `M2` | State code | Meaning |
|---|---|---|---|
| 0 | — | 0 | unchanged |
| 1 | ≥ `cmin` (0.5) | `C2 + 1` ∈ 1..11 | changed → class `C2` |
| 1 | < `cmin` | 12 | ambiguous |
| nodata (all four bands 0 in T1 or T2) | — | 255 | nodata |

The state raster uses the T2 class; `compose_pair_maps` also runs Stage 2 on T1 to
produce a predicted **from** class map for `from → to` transitions. Both `from` and `to`
are model predictions, not ground truth, and never change `state.tif`.

## Models and training

| Stage | Model | Components | Params |
|---|---|---|---|
| 1 | Siamese U-Net (input pair `[4,256,256]`) | shared encoder widths 32→64→128→256 (`2×(Conv3×3+BN+ReLU)`, `MaxPool2`); bottleneck `MaxPool2 → Dropout2d(0.15) → 256→512`; `concat(fA, fB)` at all 4 skips + bottleneck; decoder 256→128→64→32 (bilinear ×2 + fused skip + conv block); 1-logit head | 9.81 M |
| 2 | Semantic U-Net (input T2 `[4,256,256]`) | encoder 32→64→128→256; bottleneck `MaxPool2 → Dropout2d(0.1) → 256→512`; skip decoder 256→128→64→32; 11-logit head (base-64 config available) | 7.85 M |
| 3 | Composition | deterministic pixelwise rules above, no learning | — |

### Training datasets and epochs

| Stage | Dataset & splits | Epochs / patience | Loss | Optimizer & schedule | Batch / crops / augmentation | Selection, seeds |
|---|---|---|---|---|---|---|
| 1 | **OSCD**: 24 cities, official split 14 train / 10 test; 3-fold city-grouped CV (`sorted(regions)[f::3]`); masks `cm.png` 0/255 → `{0,1}`; per-fold stats and `pos_weight` from train cities only | **200** pipeline override (config default 80) / **30** override (15) | `0.5·BCEWithLogits(pos_weight=min(neg/pos,10)) + 0.5·(1−soft Dice)` | AdamW lr 3e-4, wd 1e-3; linear warmup 3 epochs → cosine to 1e-6; grad clip 1.0; fp16 AMP | batch 8 pairs; 1,024 random 256×256 crops/epoch; 50% change-positive (changed fraction > 0.5%); dihedral applied identically to T1/T2/mask | val IoU; 3 seeds |
| 2 | **ESA WorldCover 2020 v100 + Sentinel-2 L2A**: MGRS tiles `32ULV`, `32ULU`; 3,020 patches (2,105 train / 458 val / 457 test) split spatially into 0.05° blocks; 11 classes; windows > 5% cloud/nodata/ignore dropped; 8/11 classes present (snow, mangroves, moss/lichen 0 px; shrubland 356 px) | **150** override (config default 60) / **30** override (15) | `0.3·CE(class weights, ignore_index=255) + 0.7·(1−macro soft Dice over present classes)`; weights = median-frequency balance clipped `[0.1,10]` | AdamW lr 3e-4, wd 1e-4; linear warmup 1 epoch → cosine to 1e-6; grad clip 1.0; fp16 AMP | batch 16; dihedral | val mIoU; 3 seeds |

- **Checkpoints/reports:** each run writes `runs/<module>/<run_id>/` with
  `ckpt_best.pt`, `manifest.json` (config, seed, bands, stats, split hash, epoch,
  metric), `history.jsonl`, `curves.png`, `report.{json,md}` and plots;
  `scripts/aggregate_runs.py` writes `runs/aggregate/{epoch_metrics.csv,run_summary.csv,summary.json,summary.md}`
  + `stage{1,2}_training_curves.png`. Frozen best copies are in `runs/<stage>/best/`
  with `selection.json` (validation metric only, test not used).
- **Pipeline:** `scripts/run_gpu_pipeline.py --all` runs Stage-2 seeds (concurrency 3),
  Stage-1 folds × seeds, reports, aggregation, best selection, AOI inference,
  `aoi_report.py`, external eval and output bundle; logs are under `runs/_pipeline/`,
  and completed runs (`done.json`) are skipped on restart.

## Model evaluations

**Evaluation summary (boxed).**

| **Evaluation** | **Key metrics** |
|---|---|
| Stage 2 in-domain test (3 seeds) | mIoU **0.524 ± 0.004**; support mIoU **0.788 ± 0.001**; pixel accuracy **0.916 ± 0.0004** |
| Stage 1 OOF (3-fold × 3-seed ensemble + TTA, `tau1=0.30`) | F1 **0.3894**; IoU **0.2418**; AP **0.2976** |
| Stage 1 OSCD official test (10 cities, evaluated once) | F1 **0.5936**; IoU **0.4221**; precision **0.6324**; recall **0.5592**; AP **0.6359**; F1 city-bootstrap 95% CI `[0.434, 0.725]`; baseline `f0_s2` @ 0.5: F1 **0.4261** / IoU **0.2707** |
| Stage 2 external DW300 extended (3 seeds) | patch mIoU **0.2658 ± 0.0081** / pixel acc 0.5349; tiled mIoU **0.2676 ± 0.0091** / pixel acc **0.5387 ± 0.0068**; tiled mIoU scene-bootstrap 95% CI `[0.229, 0.302]` |
| DW300 mapping sensitivity (seed 2, tiled) | 9-class remap 0.2631 / acc 0.5377; exclude shrubland/snow **0.3579** / acc 0.6257; ignore flooded/shrub 0.3453 / acc 0.6317 |
| DW300 confidence coverage / selective accuracy (seed 2, tiled) | `cmin` 0.5 → 97.2% / 54.7%; 0.7 → 84.8% / 58.3%; 0.9 → 66.6% / 65.4%; 0.99 → 40.0% / 81.7% |

### Stage 1 change detector improvement (OOF ensemble + TTA)

The single fold-0 epoch-6 baseline (`f0_s2`) was weak (test F1 0.4261 / IoU 0.2707).
OOF protocol pools all 14 OSCD train cities; each city is predicted only by the 3 seeds
of the fold that held it out; `tau1` is selected on OOF max-F1 and the official 10-city
test is evaluated once. Ensemble + TTA averages the 3-fold × 3-seed probability maps and
8 dihedral TTA transforms.

| Config | tau | OOF F1 / IoU | OOF AP | Test F1 / IoU | Test AP |
|---|---|---|---|---|---|
| frozen single `f0_s2` @ 0.5 | 0.50 | — | — | 0.4261 / 0.2707 | — |
| **3-fold × 3-seed ensemble + TTA** | **0.30** | **0.3894 / 0.2418** | 0.2976 | **0.5936 / 0.4221** | 0.6359 |

- OOF F1 city-bootstrap 95% CI `[0.267, 0.474]`; test `[0.434, 0.725]` (1000
  scene/city cluster resamples). Per-city metrics:
  `runs/stage1/ensemble_eval/{report.md,per_city_oof.csv,per_city_test.csv}`.
- **Retraining arms** (seed 0 × 3 folds, OOF-only, TTA; `runs/experiments/summary.{md,json}`):
  baseline 0.3476 / 0.2104; A regularisation (lr 1e-4, wd 1e-2, dropout 0.25) 0.3485 /
  0.2110 neutral; B augmentation (jitter 0.15 + Gaussian noise 0.05) 0.3678 / 0.2253 best
  seed-0; C loss/recall (Dice 0.7 + pos_weight cap 20) 0.3558 / 0.2164 minor. Full
  9-model B ensemble did **not** beat the original (OOF 0.3811 vs 0.3894; test 0.5812 vs
  0.5936), so final Stage 1 stays the **original 9-model ensemble + TTA at `tau1=0.30`**
  (`configs/inference.yaml`).

### External ground-truth evaluation

Two external, never-trained-on checks complement in-domain val/test and the no-GT AOI
audit:

| Model | Dataset & ground truth | Notes / output |
|---|---|---|
| Stage 2 | **Dynamic World 300** (`fatmur/dynamicworld-300`, CC-BY-4.0), test split: 49 expert-labelled 510×510 S2 L2A scenes → 196 256×256 patches; 9 Dynamic World classes remapped to WorldCover (`water→water`, `trees→tree_cover`, `grass→grassland`, `flooded_vegetation→herbaceous_wetland`, `crops→cropland`, `shrub_and_scrub→shrubland`, `built→built_up`, `bare→bare_sparse`, `snow_and_ice→snow_ice`); ignore nodata/cloud/SCL-bad | Bands 0,1,2,6 = `B02,B03,B04,B08` from 9-band COG; GeoTIFF scale/offset → training DN; checkpoint stats; `runs/eval/dynamicworld300/{report.json,report.md,per_class_iou.png,confusion.png}` |
| Stage 1 | **OSCD official test split** (10 cities never used for training/folds), binary masks 0/1 | `runs/eval/oscd_test/{report.json,report.md,sweep_test.png,confusion_test.png}` |

**Extended DW300 evaluation** (`runs/eval/dynamicworld300_extended/`; deployment-parity
tiled inference, all 3 seeds, scene uncertainty, mapping sensitivity):

| mode (mean ± std, 3 seeds) | mIoU (present) | mIoU (support ≥0.5%) | pixel accuracy |
|---|---|---|---|
| patch (2×2 crops) | 0.2658 ± 0.0081 | 0.2658 ± 0.0081 | 0.5349 ± 0.0051 |
| tiled (full-scene 256/128) | 0.2676 ± 0.0091 | 0.2676 ± 0.0091 | 0.5387 ± 0.0068 |

- Tiled mIoU scene-bootstrap 95% CI `[0.229, 0.302]`; pixel accuracy `[0.455, 0.619]`.
  Per-seed tiled mIoU: s0 0.2781, s1 0.2615, s2 0.2631. `mIoU_support_0.5pct == mIoU`
  because all 9 present DW300 classes exceed 0.5% support.
- Mapping sensitivity (seed 2, tiled): 9-class 0.2631 / 0.5377;
  `exclude_shrubland_snow` 0.3579 / 0.6257; `ignore_flooded_and_shrub` 0.3453 / 0.6317 —
  shrubland and snow are never predicted (absent from training).
- Confidence coverage / selective accuracy at `cmin` (seed 2, tiled): 0.5 → 97.2% / 54.7%;
  0.7 → 84.8% / 58.3%; 0.9 → 66.6% / 65.4%; 0.99 → 40.0% / 81.7%.
- Data fetched by `scripts/fetch_dynamicworld300.py` (~153 MB, 456 files; manifest with
  commit SHA/checksums in `data/eval_dynamicworld300/fetch_manifest.json`). Caveats: the
  9-class remap is close but not identical to WorldCover; both external datasets are
  independent of training/selection; Stage 2 is weak on external shrubland/snow/grass/
  bare/built/wetland and rare in-domain classes; AOI/Stage-3 outputs have no external GT.

## Class legend

| Output code | Index | WorldCover code | Class |
|---|---|---|---|
| 1 | 0 | 10 | Tree cover |
| 2 | 1 | 20 | Shrubland |
| 3 | 2 | 30 | Grassland |
| 4 | 3 | 40 | Cropland |
| 5 | 4 | 50 | Built-up |
| 6 | 5 | 60 | Bare / sparse vegetation |
| 7 | 6 | 70 | Snow and ice |
| 8 | 7 | 80 | Permanent water bodies |
| 9 | 8 | 90 | Herbaceous wetland |
| 10 | 9 | 95 | Mangroves |
| 11 | 10 | 100 | Moss and lichen |
| — | 255 | 0 / other | Ignore |

## Real-world AOI outputs

Each `data/real_world_aoi/<aoi>/` directory contains:

| File(s) | Content |
|---|---|
| `state.tif`; `stage1_change_prob.tif`; `stage1_change_mask.tif` | `uint8` composed state (0 unchanged, 1..11 changed→class, 12 ambiguous, 255 nodata); `float32` Stage-1 change probability; `uint8` 0/1 mask at `tau1` (255 nodata) |
| `stage2_t2_class_prob.tif`; `stage2_t2_class.tif`; `stage2_t2_confidence.tif` | 11-band T2 softmax (`to`); predicted `to` class (1..11, 255 nodata); max softmax confidence |
| `stage2_t1_class_prob.tif`; `stage2_t1_class.tif`; `stage2_t1_confidence.tif` | 11-band T1 softmax (predicted `from`); predicted `from` class; max softmax confidence |
| `changed_pixels.csv.gz` | one row per confident changed pixel: row, col, state, from/to code+name, to_confidence, change_prob, area_ha |
| `summary.json`; `outputs_manifest.json` | counts/areas, class stats, 11×11 `from→to` matrix + top transitions, quantiles, provenance; file SHA-256/shapes/dtypes/bands/CRS/nodata |
| `review.png`; `T1_rgb.png`; `T2_rgb.png` | visual audit previews (`--no-extra-outputs` writes only `state.tif`, review, summary, manifest) |

Probabilities use `-1.0` at nodata. `from` = Stage-2 argmax on T1 and `to` = Stage-2
argmax on T2 (model predictions, not ground truth). **v1 → v2 comparison** (same original
7 AOIs, Stage-2 `s2`; v1 single `f0_s2` @ `tau1=0.50`, v2 ensemble+TTA @ `tau1=0.30`;
v1 preserved in `data/real_world_aoi_v1/`):

| AOI | v1 changed | v1 confident ha | v2 changed | v2 confident ha |
|---|---|---|---|---|
| in_32ULV | 1.06% | 27.8 | 1.70% | 43.4 |
| in_32ULU | 0.06% | 1.45 | 0.51% | 13.3 |
| out_bordeaux | 3.39% | 88.1 | 2.42% | 62.0 |
| out_grenoble | 0.69% | 18.1 | 1.05% | 27.3 |
| out_orleans | 1.71% | 42.7 | 1.56% | 37.9 |
| out_amsterdam | 0.30% | 7.8 | 0.84% | 21.6 |
| out_hyderabad (Satamrai) | 6.71% | 174.8 | 12.24% | 314.2 |

v2 recovers more change (especially `in_32ULU` and Satamrai) as expected from higher
Stage-1 recall; Bordeaux's water→cropland/bare artifact drops out of top transitions.
`in_32ULU` v2 additions are mostly grassland/cropland same-season changes and should be
checked visually; AOI outputs remain qualitative (no GT).

**Supplemental Hyderabad add-on AOIs (1024×1024, same v2 config)** — not part of the
v1/v2 7-AOI comparison or `outputs_bundle_v2.tar.gz`; zero nodata, <1.4% ambiguous among
Stage-1 change, outputs under `data/real_world_aoi/<aoi>/` (shared `report.md`/`summary.csv`
not regenerated for add-ons):

| AOI | early → late | changed | confident ha | top changed classes | top transitions |
|---|---|---|---|---|---|
| `in_sunnam_cheruvu` | 2023-10-25 → 2026-12-13 | 5.69% | 591.0 | bare_sparse 55.1%, built_up 41.3% | bare_sparse→built_up 12,417; bare_sparse→bare_sparse 11,805; tree_cover→bare_sparse 10,356 |
| `in_kokapet_neopolis` | 2023-02-02 → 2026-02-21 | 9.51% | 987.0 | bare_sparse 67.4%, built_up 30.4% | bare_sparse→bare_sparse 50,253; bare_sparse→built_up 23,694; grassland→bare_sparse 4,870 |
| `in_tukkuguda_raviryal` | 2023-02-02 → 2026-02-21 | 10.27% | 1062.0 | bare_sparse 81.7%, built_up 10.4% | bare_sparse→bare_sparse 55,404; cropland→bare_sparse 11,417; grassland→bare_sparse 10,328 |
| `in_uppal_nalla_cheruvu` | 2023-10-25 → 2026-12-13 | 2.59% | 268.1 | bare_sparse 55.4%, built_up 38.5% | bare_sparse→bare_sparse 6,001; bare_sparse→built_up 5,579; built_up→built_up 3,174 |

**Lake-polygon validation.** `scripts/extract_aoi_polygon.py` rasterises a polygon on
the AOI grid and sets outside pixels to nodata. For Uppal Nalla Cheruvu (OSM way 28268709,
2,025 px = 20.25 ha; `in_uppal_nalla_cheruvu/lake_polygon/`): spectral water (NDWI>0)
6.1% (T1 2023-10-25) → 68.7% (T2 2026-12-13); full-window model water 22.5% (over-called,
IoU 0.27) → 75.9% (IoU 0.84); model bare_sparse 20.2% → 24.1%. Stage 1 flags 192 px
(9.5% of polygon, 1.9 ha) of the ~12.7 ha water-level increase (53 px changed→water,
136 px changed→bare_sparse, rest unchanged). The polygon-only crop is biased to water
(T2 98.5%, T1 34.7%) due to nodata padding — use the full-window run for accuracy. In
`in_sunnam_cheruvu`, the Dec-2026 lake surface is green/turbid and Stage 2 labels it
100% `bare_sparse` / 0 water — a known Stage-2 class-transfer limitation, not a pipeline
error.

## Web viewer & AI assistant

The static viewer lives in `web/` (React + Vite) and ships with the architecture
page (`/architecture.html`). It shows 11 AOIs — **Tukkuguda–Raviryal is the default** —
with before/after imagery, change mask, class-change table and a text-only AI
assistant panel. The assistant backend for deployment is the free Cloudflare
Worker + KV service in `worker/` (same API as the Python FastAPI reference in
`src/ai_assistant/`).

### How the assistant works

1. **Deterministic precompute** (`src/ai_assistant/precompute/` → `src/ai_assistant/aoi.json`):
   per-AOI facts, class tables, transitions, confidence stats and caveats.
2. **Context assembly** (`src/ai_assistant/chain/input.py`):
   - `PROJECT DETAILS` — static model, dataset, training and evaluation facts, identical for every AOI;
   - `AOI DETAILS` — the active place, dates, coordinates and change numbers.
3. **AI prompt cache + medium-paced streaming**
   - The cache is a JSON file (`.cache/ai_prompt_cache.json`, `AI_CACHE_DIR`; gitignored) called the **AI prompt cache** in docs.
   - **Only the three suggestion-chip prompts are cached**, and only when a chip is clicked:
     - `summary` — "Summarize the changes" (per AOI, key `version:aoiId:summary`);
     - `class_changes` — "Biggest class changes" (per AOI, key `version:aoiId:class_changes`);
     - `project` — "Explain the project" (one shared entry, key `version:project`, because the general project explanation is the same for every image).
   - For `summary` and `class_changes`, the first request per AOI is generated once by the LLM, validated for place/coords/timeframe, then stored in the AI prompt cache and replayed from browser session memory afterwards. The `project` entry is generated once and reused for every image. Replays make **no additional LLM call** — this is the AI cost/latency optimization behind the cache.
   - **Every typed prompt** in the composer — including `hi` or the exact text of a suggestion chip — always goes to `POST /api/chat` and streams from the LLM.
   - Cached replays and live replies use the same client-side medium pace: typing dots first, then word-sized chunks with a steady delay (~0.5 s initial delay, ~40 ms per word, slightly longer pauses on punctuation).
   - The frontend never mentions caches, cost or internal mechanics in user-visible copy.
   - If the API is not configured or unreachable, the chat shows "Live assistant isn't connected yet." — there are no static canned replies.
4. **Model fallback chain** (`src/ai_assistant/chain/final_call.py`):
   - Primary: `DeepSeek-Flash`; Fallback: `MiniMax-M3.1-Flash` (both via MiniMax OpenAI-compatible API `https://api.minimax.io/v1`; verified against `/v1/models`).
   - If the primary fails with an HTTP error, timeout, connection error or empty/reasoning-only content, the same request is retried with the fallback model. Streaming falls back only when no content deltas were emitted. Suggestion and chat endpoints share this chain.
5. **API endpoints** (`src/ai_assistant/server.py` and `worker/src/index.ts`): `GET /api/health`, `GET /api/suggestion/{aoi_id}/{kind}` (`kind` = `summary`, `class_changes`, `project`), `POST /api/chat` (SSE `delta`/`done`/`error` events).
6. **Cloudflare Worker** (`worker/`): TypeScript port with a KV-backed AI prompt cache (`AI_PROMPT_CACHE`). Prompts, manifest version and per-AOI fact sheets are generated from the Python source via `python worker/scripts/sync_data.py` (CI checks drift). See [`worker/README.md`](./worker/README.md).

### Environment

`.env` is gitignored; copy `.env.example` for local runs. Never commit `.env` or API keys.

| Variable | Purpose |
|---|---|
| `AI_BASE_URL` | OpenAI-compatible root (default `https://api.minimax.io/v1`) |
| `AI_API_KEY` | Server-side MiniMax API key (required) |
| `AI_MODEL` | Primary model (`DeepSeek-Flash`) |
| `AI_FALLBACK_MODEL` | Fallback model (`MiniMax-M3.1-Flash`) |
| `AI_FALLBACK_BASE_URL` / `AI_FALLBACK_API_KEY` | Optional fallback provider overrides (default same as primary) |
| `AI_MAX_TOKENS` | Output cap (default 600; reasoning models need room) |
| `AI_CACHE_DIR` | AI prompt cache directory (default `.cache/`, file `ai_prompt_cache.json`) |
| `ALLOWED_ORIGINS` | Comma-separated CORS origins, e.g. `https://<user>.github.io` for deployment |
| `VITE_CHAT_API_URL` | Frontend build-time API URL (`web/.env.local` locally; GitHub Actions repository Variable for Pages) |

### Local run

```bash
# Option A — Cloudflare Worker locally (http://127.0.0.1:8787)
cd worker && npm install && cp .dev.vars.example .dev.vars  # add AI_API_KEY
npx wrangler dev

# Option B — Python FastAPI reference (http://127.0.0.1:8000)
pip install -e ".[dev,assistant]"
uvicorn ai_assistant.server:app --host 127.0.0.1 --port 8000

# frontend (http://127.0.0.1:5173) with web/.env.local -> VITE_CHAT_API_URL=http://127.0.0.1:8787
cd web && npm install && npm run dev
```

### Deployment

- **Viewer (GitHub Pages):** `.github/workflows/deploy-pages.yml` builds `web/` and deploys `web/dist` (Vite `base: './'`). Set repository **Settings → Pages → Source** to **GitHub Actions** and add a repository **Variable** `VITE_CHAT_API_URL` pointing to the hosted API URL. `VITE_CHAT_API_URL` is public/non-secret and is the only env the static build needs.
- **API (Cloudflare Worker + KV, free tier):** deploy `worker/` with Wrangler:
  ```bash
  cd worker && npm install
  npx wrangler login
  npx wrangler kv namespace create AI_PROMPT_CACHE   # paste id into worker/wrangler.toml
  npx wrangler secret put AI_API_KEY                 # MiniMax key stored in Cloudflare
  npx wrangler deploy
  ```
  Set `VITE_CHAT_API_URL` to `https://scd-ai-assistant.<subdomain>.workers.dev` and re-run the Pages workflow. `worker/wrangler.toml` holds non-secret vars (`AI_BASE_URL`, `AI_MODEL`, `AI_FALLBACK_MODEL`, `ALLOWED_ORIGINS`); `AI_API_KEY` lives only in Cloudflare Worker secrets. Free limits: 100k requests/day, 10 ms CPU/request (LLM/network wait excluded), KV 100k reads + 1k writes/day; the cache writes ~23 keys per manifest version. See [`worker/README.md`](./worker/README.md).
- **API (alternative host):** the Python FastAPI service can still be hosted from the included `Dockerfile` / `render.yaml` (Render free sleeps after 15 min idle and has ephemeral disk). Set `AI_BASE_URL`, `AI_API_KEY`, `AI_MODEL`, `AI_FALLBACK_MODEL` and `ALLOWED_ORIGINS` (include `https://riishi-01.github.io`) on that host. **Never add `AI_API_KEY` to the Pages workflow/frontend build** — Vite embeds `VITE_*` values into public JS.
- **CI:** `.github/workflows/ci.yml` runs `pytest -q` (including worker generated-data drift check), `npm run build` for `web/`, and typecheck/tests/dry-run for `worker/`.
- Frontend user-visible copy intentionally avoids caching/cost/precomputed terminology.

Detailed assistant documentation: [`src/ai_assistant/README.md`](./src/ai_assistant/README.md).

## Running the project

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,eval]"               # eval extra = huggingface_hub + pyarrow
pytest                                     # unit tests, no data or GPU needed

# data
python scripts/fetch_oscd.py && python scripts/inspect_oscd.py
python scripts/fetch_worldcover.py && python scripts/ingest_worldcover.py
python scripts/compute_norm_stats.py && python scripts/validate_data.py
python scripts/fetch_dynamicworld300.py --out data/eval_dynamicworld300

# one-shot GPU pipeline (Stage 2 + Stage 1 training, reports, aggregate, AOI, eval, bundle)
nohup bash -c 'export PATH=/venv/main/bin:$PATH; python scripts/run_gpu_pipeline.py --all' \
  > runs/_pipeline/launcher.log 2>&1 &
# defaults: concurrency 3, stage2 150 epochs, stage1 200 epochs, patience 30, workers 4

# individual training (`--device auto` picks cuda, mps or cpu)
python scripts/train_stage2.py --config configs/stage2_worldcover.yaml --run-dir runs/stage2/s0 --seed 0 --epochs 150 --early-stop-patience 30 --device auto
python scripts/train_stage1.py --config configs/stage1_oscd.yaml --fold 0 --run-dir runs/stage1/f0_s0 --seed 0 --epochs 200 --early-stop-patience 30 --device auto
python scripts/aggregate_runs.py --runs-dir runs
python scripts/train_stage2.py --overfit --max-steps 100 --lr 1e-3 --run-dir runs/stage2/overfit --device auto

# evaluation / reports / inference
python scripts/evaluate_stage2.py --checkpoint runs/stage2/s0/ckpt_best.pt --split test --device auto
python scripts/evaluate_stage1.py --checkpoint runs/stage1/f0_s0/ckpt_best.pt --split test --device auto
python scripts/make_report.py --checkpoint runs/stage2/s0/ckpt_best.pt --device auto
python scripts/run_inference.py --config configs/inference.yaml --t1 T1.tif --t2 T2.tif --out state.tif
python scripts/collect_outputs.py --runs-dir runs --aoi-root data/real_world_aoi --out outputs_bundle.tar.gz

# Stage-1 OOF ensemble/TTA evaluation + OOF-only retraining experiments
python scripts/evaluate_stage1_ensemble.py --runs-dir runs/stage1 --out-dir runs/stage1/ensemble_eval --device cuda
python scripts/run_stage1_experiments.py --out-root runs/experiments --device cuda

# AOI inference (11 AOIs in configs/aoi_validation.json: 7 original 512 + 4 Hyderabad 1024)
python scripts/fetch_aoi_pair.py
python scripts/fetch_aoi_pair.py --check --names in_sunnam_cheruvu   # read-only SCL gate
python scripts/run_inference.py --config configs/inference.yaml \
  --t1 data/real_world_aoi/out_hyderabad/T1.tif --t2 data/real_world_aoi/out_hyderabad/T2.tif \
  --scl1 data/real_world_aoi/out_hyderabad/SCL1.tif --scl2 data/real_world_aoi/out_hyderabad/SCL2.tif \
  --out data/real_world_aoi/out_hyderabad/state.tif \
  --review-out data/real_world_aoi/out_hyderabad/review.png \
  --summary-out data/real_world_aoi/out_hyderabad/summary.json
python scripts/extract_aoi_polygon.py --aoi-dir data/real_world_aoi/in_uppal_nalla_cheruvu \
  --polygon-file data/real_world_aoi/in_uppal_nalla_cheruvu/lake_polygon.geojson
python scripts/aoi_report.py

# external ground-truth evaluation with frozen best checkpoints
python scripts/evaluate_dynamicworld300.py --config configs/external_eval.yaml \
  --checkpoint runs/stage2/best/ckpt_best.pt --out-dir runs/eval/dynamicworld300 --device cuda
python scripts/evaluate_dynamicworld300_extended.py --config configs/external_eval.yaml \
  --checkpoints runs/stage2/s0/ckpt_best.pt runs/stage2/s1/ckpt_best.pt runs/stage2/s2/ckpt_best.pt \
  --out-dir runs/eval/dynamicworld300_extended --device cuda
python scripts/make_report.py --checkpoint runs/stage1/best/ckpt_best.pt \
  --splits test --out-dir runs/eval/oscd_test --device cuda
```

`run_inference.py` expects four-band `[B2, B3, B4, B8]` GeoTIFFs with the same CRS,
transform and shape. `configs/inference.yaml` lists the Stage-1 ensemble checkpoints,
`tta`, and `tau1` (0.30); Stage 2 uses `runs/stage2/best/ckpt_best.pt`, `cmin=0.5`.

## Repository layout

```
assets/             README preview figure (satamrai_shamshabad_hyderabad_review.png)
configs/            stage1_oscd.yaml · stage2_worldcover.yaml · inference.yaml ·
                    aoi_validation.json · external_eval.yaml
scripts/            fetch_oscd · inspect_oscd · fetch_worldcover · ingest_worldcover ·
                    compute_norm_stats · validate_data · train_stage1 · train_stage2 ·
                    evaluate_stage1 · evaluate_stage2 · make_report · aggregate_runs ·
                    run_gpu_pipeline · collect_outputs · run_inference · fetch_aoi_pair ·
                    extract_aoi_polygon · aoi_report · fetch_dynamicworld300 ·
                    evaluate_dynamicworld300 · evaluate_dynamicworld300_extended ·
                    evaluate_stage1_ensemble · run_stage1_experiments
src/scd/
  contracts.py      band order, output codes, tile/downsample constants
  config.py         YAML → validated Config dataclass
  logging_utils.py  console + per-run file logging
  seed.py           deterministic seeding
  aggregate.py      per-epoch CSV, run summaries, curves, validation-only checkpoint selection
  eval_external.py  Dynamic World 300 band/label/SCL helpers + patch dataset
  stage1_ensemble.py Stage-1 member/ensemble probability maps + dihedral TTA helpers
  data/             preprocessing, augmentation, tiling, OSCD and WorldCover datasets,
                    parallel range downloader, AOI helpers (SCL mask, RGB preview)
  models/           U-Net blocks, UNet, SiameseUNet, build_model factory
  losses.py         BCE + Dice, CE + Dice
  metrics.py        confusion matrix, IoU, F1, precision/recall, pixel accuracy
  training/         engine.py (loop, AMP, schedule, early stop), checkpoint.py, monitor.py
  report.py         checkpoint evaluation, report.json/md, plots
  evaluate.py       stage evaluation, tiled probability maps, threshold sweep
  inference.py      composition, ensemble-prob override, model-output/summary writers, GeoTIFF writers
web/                React + Vite viewer, architecture page and chat panel
worker/             Cloudflare Worker + KV assistant backend (same API as FastAPI)
src/ai_assistant/   deterministic AOI precompute, prompt chain, AI prompt cache,
                    DeepSeek -> MiniMax fallback client and FastAPI server
tests/              99 unit tests
```

Design notes and decision records live in `docs/plan/` (not tracked in git).

## Hardware, runtime, and cost

| Item | Detail |
|---|---|
| GPU | **NVIDIA GeForce RTX 4090 (24 GB)**, CUDA |
| Logged one-shot pipeline runtime | **1 h 22 min 11 s** (2026-12-19 06:59:32 → 08:21:43 UTC): training 4,860.6 s (~81 min), reports 17.9 s, aggregation 0.3 s, AOI inference 16.1 s, bundle 36.8 s (`runs/_pipeline/pipeline.log`) |
| Total GPU cost | ≈ **$3** across training, Stage-1 retraining experiments A/B/C, and external evaluations |
