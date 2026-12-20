interface MaskControlProps {
  enabled: boolean;
  onToggle: () => void;
}

export function MaskControl({ enabled, onToggle }: MaskControlProps) {
  return (
    <div className={`mask-control${enabled ? ' is-on' : ''}`}>
      <span className="mask-control-label">SCD Mask</span>
      <button
        type="button"
        role="switch"
        aria-checked={enabled}
        aria-label="Toggle semantic change detection mask"
        title={enabled ? 'Hide SCD mask' : 'Show SCD mask'}
        className={`mask-switch${enabled ? ' is-on' : ''}`}
        onClick={onToggle}
      >
        <span className="mask-switch-knob" aria-hidden="true" />
      </button>
    </div>
  );
}
