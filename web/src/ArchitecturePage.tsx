import { useEffect, useState } from 'react';
import { UNetDiagram } from './components/UNetDiagram';

const REPO_URL = 'https://github.com/Riishi-01/semantic-change-detection';

const SECTIONS = [
  { id: 'models', index: '01', label: 'Models' },
  { id: 'datasets', index: '02', label: 'Datasets' },
  { id: 'training', index: '03', label: 'Training' },
  { id: 'results', index: '04', label: 'Results' },
  { id: 'design', index: '05', label: 'Design choices' },
  { id: 'repo', index: '06', label: 'Repo & quickstart' },
] as const;

const META = [
  'Sentinel-2 L2A · 10 m',
  'Bands B2 B3 B4 B8',
  '256×256 tiles',
  '17.66 M params total',
  '1 RTX 4090 · 1 h 22 min',
] as const;

const STAGES = [
  {
    id: '01',
    tone: 'peach',
    label: 'Stage 1 · Change mask',
    title: 'Change detection',
    model: '(Siamese U-Net)',
    summary:
      'Shared encoder on T1 and T2, fused at every scale. Predicts where change happened between the two dates.',
    specs: [
      ['Input', 'T1 + T2 · 4×256×256'],
      ['Output', '1 change logit (sigmoid)'],
      ['Size', '9.81 M params'],
      ['Tiling', '256×256 window · stride 128 · Hann blend'],
      ['At inference', '9-model OOF ensemble + TTA · τ1 = 0.30'],
    ],
  },
  {
    id: '02',
    tone: 'blue',
    label: 'Stage 2 · Semantic classes',
    title: 'Segmentation',
    model: '(Semantic U-Net)',
    summary:
      'Plain skip-connected U-Net over T2. Segments land cover for each pixel and never sees the Stage-1 mask.',
    specs: [
      ['Input', 'T2 · 4×256×256'],
      ['Output', '11 class logits (softmax)'],
      ['Size', '7.85 M params'],
      ['Tiling', '256×256 window · stride 128 · Hann blend'],
      ['At inference', 'Frozen seed-2 checkpoint (s2) · cmin = 0.5'],
    ],
  },
  {
    id: '03',
    tone: 'lime',
    label: 'Stage 3 · Compose rules',
    title: 'Composition',
    model: '(deterministic rules)',
    summary:
      'Pixelwise rules combine the change mask with the T2 class map into one uint8 state raster.',
    specs: [
      ['Input', 'Stage 1 mask + Stage 2 class map'],
      ['Output', 'uint8 state raster'],
      ['Size', '0 params · no learning'],
      ['Codes', '0 unchanged · 1–11 changed→class · 12 ambiguous · 255 nodata'],
    ],
  },
] as const;

const COMPOSE_RULES = [
  ['0', '—', '0', 'Unchanged'],
  ['1', '≥ 0.5', '1–11', 'Changed → class (WorldCover index + 1)'],
  ['1', '< 0.5', '12', 'Ambiguous — change flagged, class uncertain'],
  ['nodata', '—', '255', 'Nodata'],
] as const;

const UNET_CARDS = [
  {
    variant: 'siamese' as const,
    tone: 'peach',
    stage: 'Stage 1',
    title: 'Siamese U-Net',
    params: '9.81 M params',
    note: 'Same encoder weights run on T1 and T2; features are concatenated at every skip and the bottleneck.',
    flow: '4×256×256 → 32×256×256 → 64×128×128 → 128×64×64 → 256×32×32 → 512×16×16 → decoder → 1×256×256',
  },
  {
    variant: 'semantic' as const,
    tone: 'blue',
    stage: 'Stage 2',
    title: 'Semantic U-Net',
    params: '7.85 M params',
    note: 'Single encoder over T2 with skip-connected decoder; output has one channel per WorldCover class.',
    flow: '4×256×256 → 32×256×256 → 64×128×128 → 128×64×64 → 256×32×32 → 512×16×16 → decoder → 11×256×256',
  },
];

const DATASETS = [
  {
    name: 'OSCD',
    role: 'Stage 1 · change detection',
    source: '24 cities; official 14 train / 10 test; 3-fold city-grouped CV',
    detail: 'Binary 0/255 change masks; 256×256 random crops, 50% change-positive.',
  },
  {
    name: 'WorldCover 2020 + Sentinel-2 L2A',
    role: 'Stage 2 · segmentation',
    source: 'Tiles 32ULV, 32ULU; 3,020 patches split 2,105 / 458 / 457 by 0.05° blocks',
    detail:
      '11 classes, 8 present in training — snow, mangroves and moss absent; shrubland only 356 px.',
  },
  {
    name: 'Dynamic World 300',
    role: 'Stage 2 · external check',
    source: '49 expert-labelled scenes → 196 patches; 9 classes remapped to WorldCover',
    detail: 'Never used for training or selection. The remap is close but approximate.',
  },
] as const;

const TRAINING_ROWS = [
  ['Epochs', '200 (pipeline override; config default 80)', '150 (override; config default 60)'],
  ['Early stopping', 'patience 30; best epoch 6–55 across 9 runs', 'patience 30; best epoch 128–134 across 3 seeds'],
  ['Batch / sampling', '8 pairs; 1,024 random 256×256 crops/epoch; 50% change-positive', '16 patches; dihedral augmentation'],
  ['Loss', '0.5 BCE (pos_weight cap 10) + 0.5 soft Dice', '0.3 CE (class weights) + 0.7 macro soft Dice'],
  ['Optimizer', 'AdamW lr 3e-4, wd 1e-3; 3-epoch warmup → cosine; fp16', 'AdamW lr 3e-4, wd 1e-4; 1-epoch warmup → cosine; fp16'],
  ['Runs', '3 folds × 3 seeds = 9 checkpoints → ensemble + 8× TTA', '3 seeds; frozen best checkpoint = s2'],
] as const;

const METRICS = [
  {
    tone: 'peach',
    label: 'Stage 1 · OSCD test',
    headline: 'F1 0.5936',
    sub: 'IoU 0.4221 · AP 0.6359',
    note: '9-model ensemble + TTA at τ1 = 0.30. Single-checkpoint baseline: F1 0.4261.',
  },
  {
    tone: 'peach',
    label: 'Stage 1 · OOF (14 train cities)',
    headline: 'F1 0.3894',
    sub: 'IoU 0.2418 · AP 0.2976',
    note: 'Each city held out from its fold; threshold chosen on OOF only.',
  },
  {
    tone: 'blue',
    label: 'Stage 2 · In-domain test',
    headline: 'mIoU 0.524',
    sub: '± 0.004 · support mIoU 0.788 · pixel acc 0.916',
    note: 'Mean ± std across 3 seeds. Strong classes: tree cover 0.93, cropland 0.84, grassland 0.75, water 0.75.',
  },
  {
    tone: 'blue',
    label: 'Stage 2 · External DW300',
    headline: 'mIoU 0.2676',
    sub: '± 0.0091 · pixel acc 0.539',
    note: 'Tiled inference, 3 seeds. The gap shows the domain shift; bare sparse and wetland remain weak.',
  },
] as const;

const DESIGN_CHOICES = [
  {
    title: 'One job per module',
    text: 'Stage 1 localises change, Stage 2 labels land cover, Stage 3 applies fixed rules. Stage 2 never sees the mask, so change errors and class errors stay separate.',
  },
  {
    title: 'Easy to debug',
    text: 'Every stage writes its own GeoTIFF (stage1_change_prob.tif, stage2_t2_class_prob.tif, state.tif). Every run saves manifest.json, history.jsonl, curves.png and report.{json,md}, so you can inspect mask vs classes directly.',
  },
  {
    title: 'Lower on-demand resources',
    text: 'Four bands at 10 m only; 256×256 tiles with window 256 / stride 128 and Hann-blended probabilities. The compact models (9.81 M + 7.85 M) run one stage at a time, and AOI summaries are prepared ahead of time so the viewer and assistant stay light and call the LLM only when asked.',
  },
  {
    title: 'Swappable & reproducible',
    text: 'Each stage is config-driven with its own normalization stats and frozen checkpoint. Retraining Stage 1 does not touch Stage 2. Checkpoints are selected on validation only; test splits are evaluated once.',
  },
] as const;

const WHY_UNET = [
  {
    index: '01',
    title: 'Low inference cost',
    text: 'Compact conv blocks — 9.81 M and 7.85 M parameters — with no heavy backbone. Each stage runs independently, so tiled inference stays fast and light.',
  },
  {
    index: '02',
    title: 'Size-agnostic inputs',
    text: 'Fully convolutional with no fixed resolution: the same weights accept any spatial window. Four pooling levels divide height and width by 2⁴ = 16, so both dimensions must be a multiple of 16.',
  },
  {
    index: '03',
    title: '2ⁿ rule → we tile',
    text: 'Because of the 2ⁿ divisibility rule, images are cut into 256×256 tiles (256 = 2⁸, a multiple of 16) at stride 128; edges are reflection-padded to a multiple of 16. Overlapping predictions are blended with Hann weights to remove seams.',
  },
] as const;

const REPO_TREE = `src/scd/
  models/        U-Net blocks, UNet, SiameseUNet
  data/          OSCD + WorldCover datasets, tiling, augmentation
  training/      loop, AMP, schedule, early stop
  evaluate.py    metrics, tiled probability maps
  inference.py   compose + GeoTIFF writers
configs/         stage1_oscd.yaml · stage2_worldcover.yaml · inference.yaml
scripts/         fetch · train · evaluate · run_inference · run_gpu_pipeline
tests/           unit tests — no data or GPU needed
web/             viewer + architecture page (React + Vite)
src/ai_assistant/  AOI precompute + FastAPI streaming chat API`;

const QUICKSTART = `pip install -e ".[dev,eval]"
pytest

# train one stage or run everything
python scripts/train_stage2.py --config configs/stage2_worldcover.yaml --epochs 150
python scripts/train_stage1.py --config configs/stage1_oscd.yaml --fold 0 --epochs 200
python scripts/run_gpu_pipeline.py --all

# paired inference: T1.tif + T2.tif -> state.tif
python scripts/run_inference.py --config configs/inference.yaml \\
  --t1 T1.tif --t2 T2.tif --out state.tif`;

export default function ArchitecturePage() {
  const [active, setActive] = useState<string>('models');

  useEffect(() => {
    const elements = SECTIONS.map((section) =>
      document.getElementById(section.id),
    ).filter((el): el is HTMLElement => el !== null);
    if (elements.length === 0) return;

    const observer = new IntersectionObserver(
      (entries) => {
        const visible = entries
          .filter((entry) => entry.isIntersecting)
          .sort(
            (a, b) => a.boundingClientRect.top - b.boundingClientRect.top,
          );
        if (visible[0]?.target.id) setActive(visible[0].target.id);
      },
      { rootMargin: '-100px 0px -62% 0px', threshold: 0 },
    );
    elements.forEach((el) => observer.observe(el));
    return () => observer.disconnect();
  }, []);

  return (
    <div className="architecture-page">
      <header className="arch-island">
        <div className="brand">
          <span className="brand-mark">SC</span>
          <h1 className="brand-name">Semantic change detection</h1>
          <span className="arch-island-tag">Architecture</span>
        </div>
        <nav className="island-links" aria-label="Project links">
          <a className="header-link island-link" href="./index.html">
            <span>Viewer</span>
            <span aria-hidden="true">↗</span>
          </a>
          <a
            className="header-link island-link"
            href={REPO_URL}
            target="_blank"
            rel="noreferrer noopener"
          >
            <span>GitHub</span>
            <span aria-hidden="true">↗</span>
          </a>
        </nav>
      </header>

      <main className="arch-main">
        <section className="arch-hero" id="overview">
          <p className="eyebrow">
            <span className="eyebrow-line" />
            Project architecture
          </p>
          <h2>
            Change detection and
            <br />
            <span>segmentation model.</span>
          </h2>
          <p className="arch-lede">
            Two U-Nets and deterministic rules turn a co-registered Sentinel-2 L2A
            pair into one uint8 semantic-change map. Stage 1 detects what changed,
            Stage 2 segments the land cover, and Stage 3 combines them with fixed
            rules.
          </p>
          <div className="arch-meta" aria-label="Project facts">
            {META.map((item, index) => (
              <span
                key={item}
                className={`arch-meta-chip${index === 3 ? ' dark' : ''}`}
              >
                {item}
              </span>
            ))}
          </div>
        </section>

        <div className="arch-layout">
          <aside className="arch-rail" aria-label="Page contents">
            <div className="arch-rail-inner">
              <span className="arch-rail-title">Contents</span>
              <nav>
                {SECTIONS.map((section) => (
                  <a
                    key={section.id}
                    href={`#${section.id}`}
                    className={`arch-rail-link${active === section.id ? ' is-active' : ''}`}
                  >
                    <span className="arch-rail-index">{section.index}</span>
                    <span>{section.label}</span>
                  </a>
                ))}
              </nav>
            </div>
          </aside>

          <div className="arch-content">
            <nav className="arch-mobile-nav" aria-label="Page contents">
              {SECTIONS.map((section) => (
                <a
                  key={section.id}
                  href={`#${section.id}`}
                  className={`arch-mobile-link${active === section.id ? ' is-active' : ''}`}
                >
                  {section.label}
                </a>
              ))}
            </nav>

            {/* 01 — Models */}
            <section className="arch-section" id="models">
              <header className="arch-section-head">
                <span className="arch-section-index">01</span>
                <div>
                  <h2>Models &amp; pipeline</h2>
                  <p>
                    A change detection model, a segmentation model, and fixed
                    composition rules. Both networks take four 10 m bands on
                    256×256 tiles.
                  </p>
                </div>
              </header>

              <div className="arch-stages">
                {STAGES.map((stage) => (
                  <article key={stage.id} className={`arch-card ${stage.tone}`}>
                    <div className="arch-card-top">
                      <span className="arch-card-index">{stage.id}</span>
                      <span className="arch-card-label">{stage.label}</span>
                    </div>
                    <h3>
                      {stage.title}
                      <span className="arch-card-model">{stage.model}</span>
                    </h3>
                    <p className="arch-card-summary">{stage.summary}</p>
                    <dl className="arch-card-specs">
                      {stage.specs.map(([label, value]) => (
                        <div key={label}>
                          <dt>{label}</dt>
                          <dd>{value}</dd>
                        </div>
                      ))}
                    </dl>
                  </article>
                ))}
              </div>

              <div className="arch-subhead">
                <h3>Inside the U-Nets</h3>
                <p>
                  Both networks share the same 4-level shape. Numbers in each box are
                  channels and feature-map size (height²); total size is 17.66 M
                  parameters.
                </p>
              </div>

              <div className="unet-grid">
                {UNET_CARDS.map((card) => (
                  <article key={card.variant} className="unet-card">
                    <header className="unet-card-head">
                      <div className="unet-card-title">
                        <span className={`unet-dot ${card.tone}`} aria-hidden="true" />
                        <span className="unet-card-stage">{card.stage}</span>
                        <h4>{card.title}</h4>
                      </div>
                      <span className="unet-card-params">{card.params}</span>
                    </header>
                    <div className="unet-canvas">
                      <UNetDiagram variant={card.variant} />
                    </div>
                    <p className="unet-card-note">{card.note}</p>
                    <p className="unet-card-flow">{card.flow}</p>
                  </article>
                ))}
              </div>

              <div className="arch-subhead">
                <h3>Why U-Net?</h3>
                <p>
                  Small, fully convolutional, and tiled so any image size passes
                  through cleanly.
                </p>
              </div>

              <div className="arch-why">
                {WHY_UNET.map((item) => (
                  <article key={item.index} className="arch-why-item">
                    <span className="arch-why-index">{item.index}</span>
                    <h4>{item.title}</h4>
                    <p>{item.text}</p>
                  </article>
                ))}
              </div>

              <div className="arch-table-block">
                <h4 className="arch-table-title">Stage 3 — composition rules</h4>
                <div className="arch-table-wrap">
                  <table className="arch-table">
                    <thead>
                      <tr>
                        <th>Mask (P1 ≥ τ1)</th>
                        <th>T2 confidence (M2)</th>
                        <th>State code</th>
                        <th>Meaning</th>
                      </tr>
                    </thead>
                    <tbody>
                      {COMPOSE_RULES.map((row) => (
                        <tr key={row[2]}>
                          {row.map((cell, i) => (
                            <td key={i}>{cell}</td>
                          ))}
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            </section>

            {/* 02 — Datasets */}
            <section className="arch-section" id="datasets">
              <header className="arch-section-head">
                <span className="arch-section-index">02</span>
                <div>
                  <h2>Datasets</h2>
                  <p>
                    Two labelled sources for training, one external set for an honest
                    check.
                  </p>
                </div>
              </header>

              <div className="arch-table-wrap">
                <table className="arch-table arch-table-datasets">
                  <thead>
                    <tr>
                      <th>Dataset</th>
                      <th>Used for</th>
                      <th>Source &amp; split</th>
                      <th>What to know</th>
                    </tr>
                  </thead>
                  <tbody>
                    {DATASETS.map((dataset) => (
                      <tr key={dataset.name}>
                        <td>
                          <strong>{dataset.name}</strong>
                        </td>
                        <td>{dataset.role}</td>
                        <td>{dataset.source}</td>
                        <td>{dataset.detail}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>

              <ul className="arch-notes">
                <li>
                  <strong>Why two training sets</strong> — OSCD provides binary change
                  supervision, while WorldCover provides dense 11-class labels on
                  Sentinel-2 tiles. Each stage trains on the labels it actually has.
                </li>
                <li>
                  <strong>Split discipline</strong> — Stage-1 folds are grouped by city;
                  Stage-2 patches are split into 0.05° spatial blocks. Official test
                  splits and external data are never used for training or threshold
                  selection.
                </li>
                <li>
                  <strong>Known limits</strong> — only 8 of 11 WorldCover classes appear
                  in the training patches, so absent classes score zero and rare ones
                  stay weak. DW300 is a 9-class remap, so its score reflects transfer,
                  not in-domain accuracy.
                </li>
              </ul>
            </section>

            {/* 03 — Training */}
            <section className="arch-section" id="training">
              <header className="arch-section-head">
                <span className="arch-section-index">03</span>
                <div>
                  <h2>Training &amp; epochs</h2>
                  <p>
                    Short schedules on one GPU. Checkpoints are picked by validation
                    metric only.
                  </p>
                </div>
              </header>

              <div className="arch-table-wrap">
                <table className="arch-table arch-table-training">
                  <thead>
                    <tr>
                      <th>Setting</th>
                      <th>Stage 1 · Siamese U-Net</th>
                      <th>Stage 2 · Semantic U-Net</th>
                    </tr>
                  </thead>
                  <tbody>
                    {TRAINING_ROWS.map(([setting, stage1, stage2]) => (
                      <tr key={setting}>
                        <td>
                          <strong>{setting}</strong>
                        </td>
                        <td>{stage1}</td>
                        <td>{stage2}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>

              <div className="arch-note-bar">
                <span className="arch-note-dot" aria-hidden="true" />
                <span>
                  One-shot pipeline: <strong>1 h 22 min</strong> on one RTX 4090 (24 GB),
                  about <strong>$3</strong> of GPU cost including Stage-1 experiments and
                  external evaluations.
                </span>
              </div>
            </section>

            {/* 04 — Results */}
            <section className="arch-section" id="results">
              <header className="arch-section-head">
                <span className="arch-section-index">04</span>
                <div>
                  <h2>Results</h2>
                  <p>
                    Headline numbers from in-domain tests and one external check.
                  </p>
                </div>
              </header>

              <div className="arch-metrics">
                {METRICS.map((metric) => (
                  <article key={metric.label} className="arch-metric">
                    <span className="arch-metric-label">
                      <i className={`unet-dot ${metric.tone}`} aria-hidden="true" />
                      {metric.label}
                    </span>
                    <strong>{metric.headline}</strong>
                    <span className="arch-metric-sub">{metric.sub}</span>
                    <p>{metric.note}</p>
                  </article>
                ))}
              </div>

              <p className="arch-fineprint">
                All outputs are model-based predictions, not ground truth. AOI reviews
                are qualitative; weak in-domain classes (bare sparse 0.11, herbaceous
                wetland 0.14) should be checked visually.
              </p>
            </section>

            {/* 05 — Design choices */}
            <section className="arch-section" id="design">
              <header className="arch-section-head">
                <span className="arch-section-index">05</span>
                <div>
                  <h2>Design choices</h2>
                  <p>Why the pipeline is split into modules instead of one big model.</p>
                </div>
              </header>

              <p className="arch-callout">
                One end-to-end network would need coupled labels for both tasks, more
                memory, and harder failure analysis. Splitting the work lets each model
                train on the labels it has — and you can see exactly which stage is
                wrong.
              </p>

              <div className="arch-choices">
                {DESIGN_CHOICES.map((choice) => (
                  <article key={choice.title} className="arch-choice">
                    <h3>{choice.title}</h3>
                    <p>{choice.text}</p>
                  </article>
                ))}
              </div>
            </section>

            {/* 06 — Repo */}
            <section className="arch-section" id="repo">
              <header className="arch-section-head">
                <span className="arch-section-index">06</span>
                <div>
                  <h2>Repo &amp; quickstart</h2>
                  <p>
                    Where everything lives and the commands to run it. Full tables and
                    reports are in the README.
                  </p>
                </div>
              </header>

              <div className="arch-repo-grid">
                <div className="arch-code-block">
                  <span className="arch-code-title">Repository map</span>
                  <pre>
                    <code>{REPO_TREE}</code>
                  </pre>
                </div>
                <div className="arch-code-block">
                  <span className="arch-code-title">Quickstart</span>
                  <pre>
                    <code>{QUICKSTART}</code>
                  </pre>
                </div>
              </div>
            </section>

            <footer className="arch-footer">
              <span>Semantic change detection · two-stage Sentinel-2 pipeline</span>
              <div className="arch-footer-links">
                <a href="./index.html">AOI viewer ↗</a>
                <a href={REPO_URL} target="_blank" rel="noreferrer noopener">
                  Full README on GitHub ↗
                </a>
              </div>
            </footer>
          </div>
        </div>
      </main>
    </div>
  );
}
