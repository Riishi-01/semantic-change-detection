type Variant = 'siamese' | 'semantic';

const BOX_W = 52;
const BOX_H = 34;
const XS = [54, 114, 174, 234, 294, 354, 414, 474, 534];
const YS = [48, 92, 136, 180, 224, 180, 136, 92, 48];
const CHANNELS = [32, 64, 128, 256, 512, 256, 128, 64, 32];
const SIZES = [256, 128, 64, 32, 16, 32, 64, 128, 256];
const SKIPS: Array<[number, number]> = [
  [0, 8],
  [1, 7],
  [2, 6],
  [3, 5],
];

const centerX = (index: number) => XS[index] + BOX_W / 2;

function nodeKind(index: number): 'enc' | 'bot' | 'dec' {
  if (index < 4) return 'enc';
  if (index === 4) return 'bot';
  return 'dec';
}

export function UNetDiagram({ variant }: { variant: Variant }) {
  const markerId = `unet-arrow-${variant}`;
  const label =
    variant === 'siamese'
      ? 'Stage 1 Siamese U-Net diagram: shared encoder over T1 and T2, concatenated skips, decoder, one logit output.'
      : 'Stage 2 Semantic U-Net diagram: single encoder over T2, skip connections, decoder, eleven class logits.';

  return (
    <svg
      className="unet-svg"
      viewBox="0 0 620 286"
      role="img"
      aria-label={label}
    >
      <defs>
        <marker
          id={markerId}
          viewBox="0 0 8 8"
          refX="6.5"
          refY="4"
          markerWidth="5"
          markerHeight="5"
          orient="auto-start-reverse"
        >
          <path d="M1 1.5 L6.5 4 L1 6.5 Z" className="unet-arrowhead" />
        </marker>
      </defs>

      {/* Skip connections (encoder level -> matching decoder level) */}
      {SKIPS.map(([from, to]) => {
        const x1 = centerX(from);
        const y1 = YS[from];
        const x2 = centerX(to);
        const y2 = YS[to];
        return (
          <path
            key={`skip-${from}`}
            d={`M ${x1} ${y1} C ${x1} ${y1 - 42}, ${x2} ${y2 - 42}, ${x2} ${y2}`}
            className="unet-skip"
            markerEnd={`url(#${markerId})`}
          />
        );
      })}

      {/* Sequential links */}
      {Array.from({ length: 8 }, (_, i) => (
        <line
          key={`link-${i}`}
          x1={XS[i] + BOX_W}
          y1={YS[i] + BOX_H / 2}
          x2={XS[i + 1]}
          y2={YS[i + 1] + BOX_H / 2}
          className="unet-link"
          markerEnd={`url(#${markerId})`}
        />
      ))}

      {/* Inputs */}
      {variant === 'siamese' ? (
        <>
          <g className="unet-input">
            <rect x={4} y={36} width={38} height={20} rx={10} />
            <text x={23} y={49.5} textAnchor="middle">T1</text>
          </g>
          <g className="unet-input">
            <rect x={4} y={60} width={38} height={20} rx={10} />
            <text x={23} y={73.5} textAnchor="middle">T2</text>
          </g>
          <path d="M 42 46 C 48 46, 48 56, 54 56" className="unet-link" markerEnd={`url(#${markerId})`} />
          <path d="M 42 70 C 48 70, 48 70, 54 70" className="unet-link" markerEnd={`url(#${markerId})`} />
        </>
      ) : (
        <>
          <g className="unet-input">
            <rect x={4} y={54} width={38} height={22} rx={11} />
            <text x={23} y={68.5} textAnchor="middle">T2</text>
          </g>
          <line x1={42} y1={65} x2={54} y2={65} className="unet-link" markerEnd={`url(#${markerId})`} />
        </>
      )}

      {/* Encoder / bottleneck / decoder nodes */}
      {XS.map((x, i) => {
        const kind = nodeKind(i);
        return (
          <g
            key={`node-${i}`}
            className={`unet-box ${kind}${kind === 'dec' ? ` ${variant}` : ''}`}
          >
            <rect x={x} y={YS[i]} width={BOX_W} height={BOX_H} rx={8} />
            <text x={centerX(i)} y={YS[i] + 14.5} textAnchor="middle" className="unet-ch">
              {CHANNELS[i]}
            </text>
            <text x={centerX(i)} y={YS[i] + 26} textAnchor="middle" className="unet-size">
              {SIZES[i]}²
            </text>
          </g>
        );
      })}

      {/* Output head label */}
      <text x={centerX(8)} y={96} textAnchor="middle" className="unet-head">
        {variant === 'siamese' ? '1 logit' : '11 logits'}
      </text>

      {/* Stage labels */}
      <text x={centerX(1)} y={276} textAnchor="middle" className="unet-caption">
        encoder
      </text>
      <text x={centerX(4)} y={276} textAnchor="middle" className="unet-caption">
        bottleneck
      </text>
      <text x={centerX(7)} y={276} textAnchor="middle" className="unet-caption">
        decoder
      </text>
    </svg>
  );
}
