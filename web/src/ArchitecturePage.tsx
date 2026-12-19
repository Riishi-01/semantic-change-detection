const STAGES = [
  {
    id: '01',
    tone: 'peach',
    label: 'Stage 1 · Change',
    title: 'Siamese U-Net',
    summary:
      'Compares the earlier and later image with a shared encoder and predicts where change happened.',
    points: [
      'Input: pair (T1, T2) · bands B2, B3, B4, B8 · 10 m',
      'Concat shared features at every encoder level',
      'Tiled 256×256 / stride 128 with Hann-blended sigmoid probabilities',
      '9-model OOF ensemble + TTA, τ1 = 0.30',
    ],
  },
  {
    id: '02',
    tone: 'blue',
    label: 'Stage 2 · Classes',
    title: 'Semantic U-Net',
    summary:
      'Labels the later image with 11 WorldCover classes using a skip-connected U-Net.',
    points: [
      'Input: T2 only — the semantic model never sees the change mask',
      '11-class softmax with Hann-weighted probability blending',
      'Frozen seed-2 checkpoint (s2), confidence cutoff cmin = 0.5',
      '3,020 WorldCover patches; 150 training epochs',
    ],
  },
  {
    id: '03',
    tone: 'lime',
    label: 'Stage 3 · Compose',
    title: 'Deterministic rules',
    summary:
      'Combines the change mask with the T2 class map into a single uint8 state raster.',
    points: [
      '0 = unchanged',
      '1–11 = changed → class (WorldCover index + 1)',
      '12 = ambiguous (below cmin)',
      '255 = nodata',
    ],
  },
] as const;

const FACTS = [
  { label: 'Bands / resolution', value: '[B2, B3, B4, B8] · 10 m' },
  { label: 'Stage 1 test', value: 'F1 0.5936 · IoU 0.4221' },
  { label: 'Stage 2 in-domain test', value: 'mIoU 0.524 ± 0.004' },
  { label: 'External DW300', value: 'tiled mIoU 0.2676 ± 0.0091' },
] as const;

export default function ArchitecturePage() {
  return (
    <div className="architecture-page">
      <header className="site-header">
        <div className="brand">
          <span className="brand-mark">SC</span>
          <h1 className="brand-name">Semantic change detection</h1>
        </div>
        <a className="header-link" href="./index.html">
          <span aria-hidden="true">←</span>
          AI Assistant
        </a>
      </header>

      <main className="architecture-main">
        <section className="architecture-hero">
          <p className="eyebrow">
            <span className="eyebrow-line" />
            Project architecture
          </p>
          <h2>
            Two frozen models.
            <br />
            <span>One composed raster.</span>
          </h2>
          <p className="architecture-lede">
            A co-registered Sentinel-2 L2A pair becomes a single semantic-change map:
            Stage 1 finds change, Stage 2 names the land cover, and Stage 3 composes
            them with fixed rules.
          </p>
        </section>

        <section className="arch-flow" aria-label="Pipeline stages">
          <div className="arch-input-strip">
            <span className="arch-strip-label">Input</span>
            <span className="arch-chip">T1 · earlier image</span>
            <span className="arch-chip">T2 · later image</span>
            <span className="arch-strip-note">same CRS, transform, shape · 10 m</span>
          </div>

          <div className="arch-stages">
            {STAGES.map((stage) => (
              <article key={stage.id} className={`arch-card ${stage.tone}`}>
                <div className="arch-card-top">
                  <span className="arch-card-index">{stage.id}</span>
                  <span className="arch-card-label">{stage.label}</span>
                </div>
                <h3>{stage.title}</h3>
                <p className="arch-card-summary">{stage.summary}</p>
                <ul>
                  {stage.points.map((point) => (
                    <li key={point}>{point}</li>
                  ))}
                </ul>
              </article>
            ))}
          </div>

          <div className="arch-output-strip">
            <span className="arch-strip-label">Output</span>
            <span className="arch-chip dark">uint8 state raster</span>
            <span className="arch-strip-note">
              unchanged · changed → class · ambiguous · nodata
            </span>
          </div>
        </section>

        <section className="arch-facts" aria-label="Key facts">
          {FACTS.map((fact) => (
            <div key={fact.label} className="arch-fact">
              <span>{fact.label}</span>
              <strong>{fact.value}</strong>
            </div>
          ))}
        </section>
      </main>
    </div>
  );
}
