# Semantic Change Detection on Sentinel-2

A two-stage U-Net pipeline that turns a co-registered Sentinel-2 L2A image pair into one
`uint8` change raster. **Stage 1** (Siamese U-Net) decides *which pixels changed* between
an earlier date T1 and a later date T2. **Stage 2** (semantic U-Net) assigns an
11-class land-cover label to T2. **Stage 3** is a deterministic composition rule (no
learning) that writes a state code per pixel: unchanged, changed → class, ambiguous, or
nodata. The two models are trained independently on different datasets and frozen before
composition.

## Problem

Sentinel-2 L2A delivers 10 m imagery. This project uses four bands in a fixed order,
`[B2, B3, B4, B8]` (blue, green, red, NIR). Given two images on the same grid — an
earlier date T1 and a later date T2 — a binary change mask says *where* something
changed, but not *what* the land cover is now.

Three related tasks produce different outputs:

| Task | Output | Answers |
|---|---|---|
| Object detection | bounding boxes / instance masks | where objects (e.g. buildings) are |
| Conventional change detection | binary mask per pixel | whether a pixel changed between T1 and T2 |
| Semantic segmentation | class label per pixel | which land-cover class each pixel is |

This project combines the last two: a pixel-level change map (Stage 1) and a single-date
semantic class map (Stage 2) are composed into one raster in which every changed pixel
carries the land-cover class of the later date.

## Reading the output: 10 May 2024 → 10 May 2025

Take T1 from 10 May 2024 and T2 from 10 May 2025 — two co-registered Sentinel-2 L2A
rasters with the same CRS, affine transform and shape `H×W`, bands `[B2, B3, B4, B8]`,
10 m, `uint16` DN.

**Preprocessing (per module, from its own checkpoint).**
`DN → reflectance (DN / 10000) → clip to the 0.1/99.9 per-band percentiles → (x − μ)/σ`.
Stage 1's `(μ₁, σ₁)` normalise the pair; Stage 2's `(μ₂, σ₂)` normalise T2. Each set of
stats is computed on its own training split only and stored in the checkpoint manifest.

**Stage 1 — change mask.** The pair `(T1, T2)` is processed in 256×256 windows at
stride 128 (reflection-padded to a multiple of 16; the final window is shifted in-bounds
to cover the edge; overlapping windows are combined by Hann-weighted blending). In each
window the shared encoder is applied to T1 and to T2; at every encoder level the two
feature maps are concatenated `concat(fA, fB)`; the decoder outputs one logit per pixel;
sigmoid gives the probability; blending gives `P1[H, W]`. Then `mask = P1 ≥ τ1`
(`τ1` is set in `configs/inference.yaml`).

**Stage 2 — class map of T2.** The same 256/128 window grid is run over the full T2
(Stage 2 never receives the change mask). Each window produces 11 logits; softmax over
the 11 classes; Hann-weighted blending of the probabilities gives
`C2 = argmax` (class index 0..10) and `M2 = max softmax` (confidence) at every pixel.

**Stage 3 — composition at pixel (x, y).** The output raster is `uint8`; the value at
`(x, y)` is written by `compose()`:

| `mask(x,y)` | `M2(x,y)` | Value | Meaning |
|---|---|---|---|
| 0 | — | 0 | unchanged |
| 1 | ≥ `cmin` (0.5) | `C2 + 1` ∈ 1..11 | changed → class `C2` |
| 1 | < `cmin` | 12 | ambiguous |
| nodata — all four bands are 0 in T1 or T2 | — | 255 | nodata |

Class codes are the WorldCover index + 1: index 4 is `built_up` → output code 5.

**Example.** A building appears at pixel `(x, y)` between the two dates.

- Stage 1 gives `P1(x, y) = 0.88 ≥ τ1`, so `mask(x, y) = 1`.
- Stage 2 on the 2025 image predicts `built_up` (index 4) at `(x, y)` with max softmax
  `M2(x, y) = 0.93`.
- Composition writes **5** at `(x, y)`: a changed pixel whose land cover on 10 May 2025 is
  built-up. The building is the connected set of pixels carrying code 5 in the raster —
  the pipeline emits no bounding boxes or object instances.

If the same spot was built-up on both dates, Stage 1 gives `P1 < τ1` and the pixel is 0
regardless of what Stage 2 predicts. If Stage 1 flags a change but Stage 2 is unsure
(`M2 < 0.5`), the pixel is 12 (ambiguous), not a class.

**Which date carries the class map.** Stage 2 is a single-date segmenter. The composed
state raster uses its T2 prediction: it states "changed → built-up" (code 5), not the
pre-change class. `compose_pair_maps` additionally runs the same frozen Stage 2 on T1 to
produce a predicted **from** class map (and 11-class T1 probabilities/confidence), so
the saved AOI outputs can report per-pixel `from → to` transitions and an 11×11 matrix.
The pre-change class is a model prediction, not ground truth, and never changes the
composed `state.tif`.

## System architecture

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

## Models

### Stage 1 — Siamese U-Net (binary change)

| Component | Detail |
|---|---|
| Input | pair `(T1, T2)`, each `[4, 256, 256]` float32, normalised |
| Shared encoder | widths 32 → 64 → 128 → 256; each block `2×(Conv3×3 + BN + ReLU)`, `MaxPool2` between stages |
| Bottleneck | `MaxPool2` → `Dropout2d(0.15)` → conv block 256 → 512 |
| Fusion | concat `[fA; fB]` at every level: four skip features (2·w channels each) and the bottleneck (1024) |
| Decoder | 4 stages: bilinear upsample ×2 → concat fused skip → conv block; widths 256 → 128 → 64 → 32 |
| Head | `Conv1×1` → 1 logit per pixel (no sigmoid in the model) |
| Parameters | 9.81 M |

Training (`configs/stage1_oscd.yaml`, config default 80 epochs / patience 15; the GPU pipeline overrides to 200 epochs / patience 30 via `--epochs` / `--early-stop-patience`, stored in each manifest): loss `0.5·BCEWithLogits(pos_weight = min(neg/pos, 10)) + 0.5·(1 − soft Dice)`, where `pos_weight` is computed from the fold's training masks; AdamW lr 3e-4, weight decay 1e-3; linear warmup 3 epochs → cosine to 1e-6 over the epoch horizon; batch 8 pairs (16 image passes), 1,024 random 256×256 crops per epoch, 50% change-positive (changed-pixel fraction > 0.5%); dihedral augmentation applied identically to T1, T2 and the mask; gradient clipping 1.0; fp16 AMP + GradScaler; early stopping on validation IoU; 3 seeds.

### Stage 2 — Semantic U-Net (11 classes)

| Component | Detail |
|---|---|
| Input | single date T2, `[4, 256, 256]` float32, normalised |
| Encoder | widths 32 → 64 → 128 → 256; `2×(Conv3×3 + BN + ReLU)`, `MaxPool2` between stages |
| Bottleneck | `MaxPool2` → `Dropout2d(0.1)` → conv block 256 → 512 |
| Decoder | 4 stages: bilinear upsample ×2 → concat skip → conv block; widths 256 → 128 → 64 → 32 |
| Head | `Conv1×1` → 11 logits per pixel (no softmax in the model) |
| Parameters | 7.85 M |

The default config uses base 32 (`encoder_widths: [32, 64, 128, 256]`); base 64
(`[64, 128, 256, 512]`) is available in the same config file.

Training (`configs/stage2_worldcover.yaml`, config default 60 epochs / patience 15; the GPU pipeline overrides to 150 epochs / patience 30 via `--epochs` / `--early-stop-patience`, stored in each manifest): loss `0.3·CE(class weights, ignore_index=255) + 0.7·(1 − macro soft Dice over classes present)`; class weights are the median-frequency balance clipped to `[0.1, 10]`; AdamW lr 3e-4, weight decay 1e-4; linear warmup 1 epoch → cosine to 1e-6 over the epoch horizon; batch 16; dihedral augmentation; gradient clipping 1.0; fp16 AMP + GradScaler; early stopping on validation mIoU; 3 seeds.

### Stage 3 — Composition (no learning)

`src/scd/inference.py` implements the pixelwise rule in the table above. Both models run
through `tiled_probability_map`: windows 256×256, stride 128, reflection padding to a
multiple of 16, `hann2d` weights with a 1e-3 floor, accumulated-weight normalisation.
Stage 1 probabilities are sigmoid outputs; Stage 2 probabilities are softmax over the 11
classes. `run_inference.py` writes the state raster as a `uint8` GeoTIFF using the source
profile (CRS, transform, shape) with nodata 255.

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

## Datasets and preprocessing

**Stage 1 — OSCD.** 24 cities, official split 14 train / 10 test. Each city is a pair of
rectified scenes (`imgs_1_rect`, `imgs_2_rect`) with one TIFF per band; the loader reads
`B02`, `B03`, `B04`, `B08`. The mask (`cm.png`, 0/255) is converted to `{0, 1}` — 255 is
change, there is no ignore class. Scene sizes vary by city (about 340×360 to 1180×1070).
`fetch_oscd.py` downloads the three archives with SHA-256 verification; `inspect_oscd.py`
prints per-city shape, DN range and change fraction. Validation is city-grouped:
`city_folds(regions, 3)` holds out `sorted(regions)[f::3]`; normalisation stats and
`pos_weight` for a fold are computed from that fold's training cities only.

**Stage 2 — ESA WorldCover 2020 v100 + Sentinel-2 L2A.** AOI: MGRS tiles `32ULV` and
`32ULU`. `fetch_worldcover.py` picks the lowest-`eo:cloud_cover` summer 2020 granule per
tile from the public `sentinel-cogs` bucket (`B02`, `B03`, `B04`, `B08`, `SCL`) plus the
covering WorldCover tiles. Large files are downloaded with the resumable parallel
HTTP-range downloader in `src/scd/data/download.py` (`--connections`, default 12), since
the remote download link throttles a single long-lived stream. `ingest_worldcover.py` reprojects WorldCover to the S2 grid
(nearest), maps codes 10..100 → 0..10 and 0/other → 255, drops windows with more than 5%
cloud/nodata/ignore pixels, and stores 256×256 `.npz` patches (`image` uint16
`[4, 256, 256]`, `label` uint8 `[256, 256]`) with a manifest: 3,020 patches —
2,105 train / 458 validation / 457 test — split spatially into 0.05° geographic blocks
so overlapping areas stay in one split. `compute_norm_stats.py` writes the train-only
clip bounds and `(μ, σ)`. Eight of the 11 classes occur in this AOI (snow/ice, mangroves
and moss/lichen have zero pixels; shrubland has 356 pixels).

**Shared preprocessing.** Reflectance is `DN / 10000` for both datasets (offset 0).
Per-band 0.1/99.9 percentile clip bounds and `(μ, σ)` are computed per module on its own
training split and stored in the checkpoint manifest; training and inference apply the
same transform (`apply_normalisation`).

## Training and evaluation

- **Stage 1 evaluation.** Full-scene tiled inference (256 window, stride 128, Hann-blended
  sigmoid probabilities); threshold swept over 0.1–0.9 on the held-out-city scenes;
  precision, recall, F1, IoU and a 2×2 confusion matrix are reported at 0.5 and at the
  best-F1 threshold (`evaluate_stage1.py`).
- **Stage 2 evaluation.** Per-class IoU, mIoU over classes present in the split, mIoU
  over classes with ≥ 0.5% of labelled pixels, per-class support and pixel accuracy
  (`evaluate_stage2.py --split val|test`).
- **Checkpoints.** `runs/<module>/<run_id>/ckpt_best.pt` holds model and optimizer state
  plus a `manifest.json` with config, seed, band order, normalisation stats, label map,
  split hash, epoch and metric (`src/scd/training/checkpoint.py`). The loop in
  `src/scd/training/engine.py` handles AMP, warmup + cosine schedule, gradient clipping,
  early stopping and best-checkpoint selection.
- **Monitoring and reports.** Every epoch appends to `history.jsonl` (train loss, lr,
  epoch seconds and all validation metrics — Stage 2: mIoU, support mIoU, pixel accuracy,
  per-class IoU/support, confusion matrix; Stage 1: F1/IoU/precision/recall at 0.5 and at
  the best sweep threshold) and rewrites `curves.png` in the run directory.
  `scripts/make_report.py --checkpoint <ckpt>` writes `report.json`, `report.md`,
  per-class IoU and confusion-matrix plots (Stage 2) or the threshold-sweep plot
  (Stage 1). `scripts/aggregate_runs.py` writes `runs/aggregate/epoch_metrics.csv`
  (one row per run per epoch), `run_summary.csv`, `summary.json`, `summary.md` (mean ± std
  over seeds/folds, per-class IoU) and aggregate `stage{1,2}_training_curves.png` plots.
  `scripts/collect_outputs.py` bundles checkpoints, manifests, logs, history, plots,
  reports, aggregate tables and AOI outputs into `outputs_bundle.tar.gz` with a SHA-256
  sidecar and `runs_summary.csv`.

  **Automated GPU pipeline.** `scripts/run_gpu_pipeline.py --all` runs the full chain
  detached (`nohup`): Stage 2 seeds in parallel (`--concurrency 3`), Stage 1 folds × seeds
  in parallel, `make_report` on every run, aggregation, validation-only checkpoint
  selection (best Stage-2 val mIoU; best Stage-1 val IoU copied to `runs/<stage>/best/`
  with `selection.json`), AOI inference, `aoi_report.py`, external ground-truth
  evaluation and the output bundle. Completed training runs with `done.json` are skipped
  on restart; logs are under `runs/_pipeline/`.

## Stage 1 — change detector improvement (OOF ensemble + TTA, retraining experiments)

The single fold-0 epoch-6 checkpoint chosen by fold validation was weak (official test
F1 0.4261 / IoU 0.2707) and showed early-peak overfitting on its 9 training cities, so
Stage 1 was improved without touching the test split:

- **OOF protocol.** Pool all 14 OSCD train cities; each city is predicted only by the
  3 seed models of the fold that held it out. `tau1` is selected on OOF (max F1); the
  official 10-city test is evaluated once for the selected config.
- **Ensemble + TTA.** Average the 3-fold × 3-seed probability maps and 8 dihedral TTA
  transforms (each transformed map inverted then averaged).

| Config | tau | OOF F1 / IoU | OOF AP | Test F1 / IoU | Test AP |
|---|---|---|---|---|---|
| frozen single `f0_s2` @ 0.5 | 0.50 | — | — | 0.4261 / 0.2707 | — |
| **3-fold × 3-seed ensemble + TTA** | **0.30** | **0.3894 / 0.2418** | 0.2976 | **0.5936 / 0.4221** | 0.6359 |

- OOF city-bootstrap 95% CI (F1) `[0.267, 0.474]`; test `[0.434, 0.725]` (scene/city
  cluster bootstrap, 1000 resamples). Per-city F1/IoU/precision/recall are in
  `runs/stage1/ensemble_eval/{report.md, per_city_oof.csv, per_city_test.csv}`.

**Retraining experiments (why + result).** Because the baseline peaked at epochs 6–17
and then degraded, three single-variable changes were run (seed 0 × 3 folds, OOF-only
selection), in `runs/experiments/summary.{md,json}`:

| Arm | change | OOF F1 / IoU (TTA) | verdict |
|---|---|---|---|
| baseline seed-0 + TTA | — | 0.3476 / 0.2104 | — |
| A regularisation | lr 1e-4, wd 1e-2, dropout 0.25 | 0.3485 / 0.2110 | neutral |
| B augmentation | radiometric jitter 0.15 + Gaussian noise 0.05 | 0.3678 / 0.2253 | best seed-0 |
| C loss/recall | Dice 0.7 + pos_weight cap 20 | 0.3558 / 0.2164 | minor |

Augmentation improved seed 0 alone, but the full 9-model augmentation ensemble did **not**
beat the original 9-model ensemble (OOF 0.3811 vs 0.3894; test 0.5812 vs 0.5936).
Therefore the final Stage-1 model is the **original 3-fold × 3-seed ensemble + TTA at
`tau1 = 0.30`** (see `configs/inference.yaml`).

## Independent ground-truth evaluation

**Evaluation summary (boxed).**

| **Evaluation** | **Key metrics** |
|---|---|
| Stage 2 in-domain test (3 seeds) | mIoU **0.524 ± 0.004**; support mIoU **0.788 ± 0.001**; pixel accuracy **0.916 ± 0.0004** |
| Stage 1 OOF (3-fold × 3-seed ensemble + TTA, `tau1=0.30`) | F1 **0.3894**; IoU **0.2418**; AP **0.2976** |
| Stage 1 OSCD official test (10 cities, evaluated once) | F1 **0.5936**; IoU **0.4221**; precision **0.6324**; recall **0.5592**; AP **0.6359**; F1 city-bootstrap 95% CI `[0.434, 0.725]`; baseline `f0_s2` @ 0.5: F1 **0.4261** / IoU **0.2707** |
| Stage 2 external DW300 extended (3 seeds) | patch mIoU **0.2658 ± 0.0081** / pixel acc 0.5349; tiled mIoU **0.2676 ± 0.0091** / pixel acc **0.5387 ± 0.0068**; tiled mIoU scene-bootstrap 95% CI `[0.229, 0.302]` |
| DW300 mapping sensitivity (seed 2, tiled) | 9-class remap 0.2631 / acc 0.5377; exclude shrubland/snow **0.3579** / acc 0.6257; ignore flooded/shrub 0.3453 / acc 0.6317 |
| DW300 confidence coverage / selective accuracy (seed 2, tiled) | `cmin` 0.5 → 97.2% / 54.7%; 0.7 → 84.8% / 58.3%; 0.9 → 66.6% / 65.4%; 0.99 → 40.0% / 81.7% |

Two external, never-trained-on ground-truth checks complement the in-domain val/test
splits and the no-GT AOI audit:

| Model | Dataset | Ground truth | Output |
|---|---|---|---|
| Stage 2 | **Dynamic World 300** (`fatmur/dynamicworld-300`, CC-BY-4.0), test split: 49 expert-labelled 510×510 S2 L2A scenes → 196 256×256 patches | 9 expert Dynamic World classes remapped to WorldCover (`water→water`, `trees→tree_cover`, `grass→grassland`, `flooded_vegetation→herbaceous_wetland`, `crops→cropland`, `shrub_and_scrub→shrubland`, `built→built_up`, `bare→bare_sparse`, `snow_and_ice→snow_ice`); mangroves/moss absent; ignore nodata/cloud/SCL-bad | `runs/eval/dynamicworld300/{report.json,report.md,per_class_iou.png,confusion.png}` |
| Stage 1 | **OSCD official test split** (10 cities never used for training/folds) | binary change masks 0/1 | `runs/eval/oscd_test/{report.json,report.md,sweep_test.png,confusion_test.png}` |

Stage 2 uses raw bands 0,1,2,6 = `B02,B03,B04,B08` from the 9-band COG, converts the
GeoTIFF scale/offset to training DN convention, and normalises with the checkpoint
manifest stats. The test split is downloaded with `scripts/fetch_dynamicworld300.py`
(≈153 MB, 456 files) and recorded with commit SHA/checksums in
`data/eval_dynamicworld300/fetch_manifest.json`. `scripts/evaluate_dynamicworld300.py`
runs the forward pass; `scripts/run_gpu_pipeline.py` includes an `eval` phase that runs
both external checks after freezing the best checkpoints. External-eval outputs are
included in `runs/eval/` and the bundle. Caveats: the remapped 9-class scheme is close
but not identical to WorldCover, and both external datasets are independent of model
training/selection.

**Extended DW300 evaluation** (`scripts/evaluate_dynamicworld300_extended.py`,
`runs/eval/dynamicworld300_extended/`) adds deployment-parity tiled inference, all 3
seeds, scene-level uncertainty and mapping sensitivity:

| mode (mean ± std, 3 seeds) | mIoU (present) | mIoU (support ≥0.5%) | pixel accuracy |
|---|---|---|---|
| patch (2×2 crops) | 0.2658 ± 0.0081 | 0.2658 ± 0.0081 | 0.5349 ± 0.0051 |
| tiled (full-scene 256/128) | 0.2676 ± 0.0091 | 0.2676 ± 0.0091 | 0.5387 ± 0.0068 |

- Tiled mIoU scene-bootstrap 95% CI (mean across seeds): `[0.229, 0.302]`; pixel accuracy
  `[0.455, 0.619]`. Per-seed tiled mIoU: s0 0.2781, s1 0.2615, s2 0.2631.
- Mapping sensitivity (seed 2, tiled): 9-class remap mIoU 0.2631 / acc 0.5377;
  `exclude_shrubland_snow` 0.3579 / 0.6257; `ignore_flooded_and_shrub` 0.3453 / 0.6317
  — shrubland and snow are never predicted (absent from training).
- Confidence coverage / selective accuracy at `cmin` (seed 2, tiled): 0.5 → 97.2% coverage
  / 54.7% correct; 0.7 → 84.8% / 58.3%; 0.9 → 66.6% / 65.4%; 0.99 → 40.0% / 81.7%.
- Per-scene CSV, per-class bootstrap CIs and a visual-audit montage are in
  `runs/eval/dynamicworld300_extended/`.

## Real-world AOI output schema

Each `data/real_world_aoi/<aoi>/` directory contains the composed state plus all
per-pixel model outputs for AI-agent summaries:

| File | Content |
|---|---|
| `state.tif` | `uint8` composed state: 0 unchanged, 1..11 changed→class, 12 ambiguous, 255 nodata |
| `stage1_change_prob.tif` | `float32` Stage-1 sigmoid change probability |
| `stage1_change_mask.tif` | `uint8` 0/1 at `tau1`, 255 nodata |
| `stage2_t2_class_prob.tif` | `float32` 11 bands: T2 softmax, band k = class code k (`to`) |
| `stage2_t2_class.tif` / `stage2_t2_confidence.tif` | predicted **to** class (1..11, 255 nodata) and max softmax |
| `stage2_t1_class_prob.tif` | `float32` 11 bands: T1 softmax (predicted **from**) |
| `stage2_t1_class.tif` / `stage2_t1_confidence.tif` | predicted **from** class and max softmax |
| `changed_pixels.csv.gz` | one row per confident changed pixel: row, col, state, from/to code+name, to_confidence, change_prob, area_ha |
| `summary.json` | counts, areas (ha), class stats (to/from), 11×11 from→to transition matrix + ranked top transitions, confidence/change-probability quantiles, Stage-1 stats, provenance (checkpoints, thresholds, dates) |
| `outputs_manifest.json` | file SHA-256 hashes, shapes, dtypes, band descriptions, CRS, nodata, provenance |
| `review.png`, `T1_rgb.png`, `T2_rgb.png` | visual audit previews |

`from` is the Stage-2 argmax on T1 and `to` is the Stage-2 argmax on T2 (both model
predictions, not ground truth). Probabilities are stored with `-1.0` at nodata pixels.
`--no-extra-outputs` on `run_inference.py` writes only `state.tif`, review, summary and
manifest.

### Example AOI — Satamrai, Shamshabad, Hyderabad, India

![Satamrai, Shamshabad, Hyderabad AOI review — T1, T2, composed state](assets/satamrai_shamshabad_hyderabad_review.png)

**Figure.** Sentinel-2 tile `44QKE`, T1 2020-03-29 → T2 2024-03-23, 512×512 at 10 m
(5.12 km window), centred at **17.2801°N, 78.4299°E** in **Satamrai (Sathamrai)
village, Shamshabad/Rajendranagar area, Ranga Reddy district, Telangana**, southern
Hyderabad. Panels left → right: T1 RGB | T2 RGB | composed `state` map, with the colour
legend embedded at right (`0` unchanged, `12` ambiguous, `255` nodata, `1`–`11` changed →
class; see [Class legend](#class-legend)).

| **Key results — Satamrai AOI** | |
|---|---|
| Changed pixels | **12.24%** of valid AOI (v1: 6.71%) |
| Confident changed area | **314.2 ha** (v1: 174.8 ha) |
| Ambiguous / changed | 2.05% |
| Top changed classes | `bare_sparse` 88%, `built_up` 5%, `cropland` 3%, `grassland` 2% |
| Config | Stage-1 9-model OOF ensemble + TTA (`tau1=0.30`), Stage-2 `s2`, `cmin=0.5` |
| Ground-truth status | Qualitative visual audit only (no external ground truth for this AOI) |

**AOI v1 → v2 comparison (same original 7 AOIs, same Stage-2 `s2`).** v1 used the single
`f0_s2` checkpoint at `tau1=0.50`; v2 uses the OOF-selected 9-model ensemble + TTA at
`tau1=0.30`. The v1 outputs are preserved at `data/real_world_aoi_v1/` (and in the v1
bundle). Four additional 1024×1024 Hyderabad AOIs were added after v2 (see below).

| AOI | v1 changed | v1 confident ha | v2 changed | v2 confident ha |
|---|---|---|---|---|
| in_32ULV | 1.06% | 27.8 | 1.70% | 43.4 |
| in_32ULU | 0.06% | 1.45 | 0.51% | 13.3 |
| out_bordeaux | 3.39% | 88.1 | 2.42% | 62.0 |
| out_grenoble | 0.69% | 18.1 | 1.05% | 27.3 |
| out_orleans | 1.71% | 42.7 | 1.56% | 37.9 |
| out_amsterdam | 0.30% | 7.8 | 0.84% | 21.6 |
| out_hyderabad | 6.71% | 174.8 | 12.24% | 314.2 |

v2 recovers noticeably more change (especially `in_32ULU` and Hyderabad) as expected
from higher Stage-1 recall; Bordeaux's water→cropland/bare artifact drops out of the top
transitions. `in_32ULU` v2 additions are mostly grassland/cropland same-season changes
and should be checked visually; AOI outputs remain qualitative (no ground truth).

**Hyderabad add-on AOIs (1024×1024, same v2 config).** Four 1024×1024 windows
(10.24 km side; `size: 1024` per AOI) on tile `44QKE` were added to
`configs/aoi_validation.json`; every pair passed the read-only SCL gate
(`fetch_aoi_pair.py --check`) with 0.0000 bad-SCL pixels in-window. They were inferred
with the same v2 config (Stage-1 9-model OOF ensemble + TTA, `tau1=0.30`, Stage-2 `s2`,
`cmin=0.5`) and are not part of the v1/v2 7-AOI comparison or `outputs_bundle_v2.tar.gz`.

| AOI | early → late | changed | confident ha | top changed classes | top transitions |
|---|---|---|---|---|---|
| `in_sunnam_cheruvu` | 2023-10-25 → 2026-12-13 | 5.69% | 591.0 | bare_sparse 55.1%, built_up 41.3% | bare_sparse→built_up 12,417; bare_sparse→bare_sparse 11,805; tree_cover→bare_sparse 10,356 |
| `in_kokapet_neopolis` | 2023-02-02 → 2026-02-21 | 9.51% | 987.0 | bare_sparse 67.4%, built_up 30.4% | bare_sparse→bare_sparse 50,253; bare_sparse→built_up 23,694; grassland→bare_sparse 4,870 |
| `in_tukkuguda_raviryal` | 2023-02-02 → 2026-02-21 | 10.27% | 1062.0 | bare_sparse 81.7%, built_up 10.4% | bare_sparse→bare_sparse 55,404; cropland→bare_sparse 11,417; grassland→bare_sparse 10,328 |
| `in_uppal_nalla_cheruvu` | 2023-10-25 → 2026-12-13 | 2.59% | 268.1 | bare_sparse 55.4%, built_up 38.5% | bare_sparse→bare_sparse 6,001; bare_sparse→built_up 5,579; built_up→built_up 3,174 |

All four have zero nodata and <1.4% ambiguous pixels among Stage-1 change; outputs
are under `data/real_world_aoi/<aoi>/`. The shared `data/real_world_aoi/report.md` and
`summary.csv` were not regenerated for this add-on.

**Lake-polygon-only inference.** `scripts/extract_aoi_polygon.py` rasterises a lake
polygon on the AOI grid and writes a 256×256 crop with everything outside the polygon
set to nodata, which can be passed to `run_inference.py`. For Uppal Nalla Cheruvu
(OSM way 28268709, 2,025 px = 20.25 ha = 50 acres; `in_uppal_nalla_cheruvu/lake_polygon/`):

| Lake polygon (full-window model vs spectral reference) | T1 2023-10-25 | T2 2026-12-13 |
|---|---|---|
| Spectral water fraction (NDWI>0) | 6.1% | 68.7% (75.3% B8<1000) |
| Model water (%) | 22.5% (over-called; IoU 0.27) | 75.9% (IoU 0.84 vs NDWI>0) |
| Model bare_sparse (%) | 20.2% (vs 4.3% dry/bare; IoU 0.08) | 24.1% (vs 19.1% dry/bare; IoU 0.51) |
| Stage-1 changed (prob ≥0.30) | — | 192 px (9.5% of polygon, 1.9 ha) |

The after-date water call is good in the full-window run, but the before-date
over-calls water/bare and Stage 1 misses most of the ~12.7 ha water-level increase
(composed state: 53 px changed→water, 136 px changed→bare_sparse, rest unchanged).
The polygon-only crop is biased toward water (T2 98.5%, T1 34.7%) because of the
nodata padding; use the full-window run for lake accuracy checks. A separate
`in_sunnam_cheruvu` exact-lake check showed the Dec-2026 surface spectrally
green/turbid, so Stage 2 labels it 100% `bare_sparse` with 0 water pixels — a known
Stage-2 class-transfer limitation, not a pipeline error.

## Running the project

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,eval]"               # eval extra = huggingface_hub + pyarrow
pytest                                    # 84 unit tests, no data or GPU needed
```

```bash
# data (fetch_worldcover uses parallel resumable range downloads)
python scripts/fetch_oscd.py
python scripts/inspect_oscd.py
python scripts/fetch_worldcover.py
python scripts/ingest_worldcover.py
python scripts/compute_norm_stats.py
python scripts/fetch_aoi_pair.py
python scripts/validate_data.py

# external ground-truth evaluation data (Dynamic World 300 test split, ~153 MB)
python scripts/fetch_dynamicworld300.py --out data/eval_dynamicworld300

# one-shot automated GPU pipeline (parallel training, reports, aggregate, AOI, eval, bundle)
nohup bash -c 'export PATH=/venv/main/bin:$PATH; python scripts/run_gpu_pipeline.py --all' \
  > runs/_pipeline/launcher.log 2>&1 &
# defaults: concurrency 3, stage2 150 epochs, stage1 200 epochs, patience 30, workers 4

# individual commands (`--device auto` picks cuda, mps or cpu)
python scripts/train_stage2.py --config configs/stage2_worldcover.yaml --run-dir runs/stage2/s0 --seed 0 --epochs 150 --early-stop-patience 30 --device auto
python scripts/train_stage1.py --config configs/stage1_oscd.yaml --fold 0 --run-dir runs/stage1/f0_s0 --seed 0 --epochs 200 --early-stop-patience 30 --device auto
python scripts/aggregate_runs.py --runs-dir runs
# overfit-one-batch gate:
python scripts/train_stage2.py --overfit --max-steps 100 --lr 1e-3 --run-dir runs/stage2/overfit --device auto

# evaluation / reports / inference
python scripts/evaluate_stage2.py --checkpoint runs/stage2/s0/ckpt_best.pt --split test --device auto
python scripts/evaluate_stage1.py --checkpoint runs/stage1/f0_s0/ckpt_best.pt --split test --device auto
python scripts/make_report.py --checkpoint runs/stage2/s0/ckpt_best.pt --device auto
python scripts/run_inference.py --config configs/inference.yaml --t1 T1.tif --t2 T2.tif --out state.tif
python scripts/collect_outputs.py --runs-dir runs --aoi-root data/real_world_aoi --out outputs_bundle.tar.gz

# Stage-1 OOF ensemble/TTA evaluation + targeted retraining experiments (OOF-only arms)
python scripts/evaluate_stage1_ensemble.py --runs-dir runs/stage1 --out-dir runs/stage1/ensemble_eval --device cuda
python scripts/run_stage1_experiments.py --out-root runs/experiments --device cuda

# real-world AOI validation (11 AOIs in configs/aoi_validation.json; outputs under data/real_world_aoi/)
# 7 original 512x512 AOIs + 4 Hyderabad 1024x1024 AOIs; window size is per-AOI (`size`)
python scripts/fetch_aoi_pair.py
# read-only pre-download SCL gate (no writes; exits non-zero if the window has cloud/bad SCL)
python scripts/fetch_aoi_pair.py --check --names in_sunnam_cheruvu
python scripts/fetch_aoi_pair.py --check --tile 44QKE --lon 78.4032963 --lat 17.4522927 --size 1024 \
  --early-date 2023-10-25 --early-granule S2B_44QKE_20231025_0_L2A \
  --late-date 2026-12-13 --late-granule S2C_44QKE_20261213_0_L2A
python scripts/run_inference.py --config configs/inference.yaml \
  --t1 data/real_world_aoi/out_hyderabad/T1.tif --t2 data/real_world_aoi/out_hyderabad/T2.tif \
  --scl1 data/real_world_aoi/out_hyderabad/SCL1.tif --scl2 data/real_world_aoi/out_hyderabad/SCL2.tif \
  --out data/real_world_aoi/out_hyderabad/state.tif \
  --review-out data/real_world_aoi/out_hyderabad/review.png \
  --summary-out data/real_world_aoi/out_hyderabad/summary.json
# lake-polygon-only crop (outside polygon -> nodata) then the same inference command on it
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
tests/              84 unit tests
```

Design notes and decision records live in `docs/plan/` (not tracked in git).

## Hardware, runtime, and cost

| Item | Detail |
|---|---|
| GPU | **NVIDIA GeForce RTX 4090 (24 GB)**, CUDA |
| Logged one-shot pipeline runtime | **1 h 22 min 11 s** (2026-12-19 06:59:32 → 08:21:43 UTC): training 4,860.6 s (~81 min), reports 17.9 s, aggregation 0.3 s, AOI inference 16.1 s, bundle 36.8 s (`runs/_pipeline/pipeline.log`) |
| Total GPU cost | ≈ **$3** across training, Stage-1 retraining experiments A/B/C, and external evaluations |
