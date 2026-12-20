interface MaskToggleProps {
  enabled: boolean;
  onToggle: () => void;
}

export function MaskToggle({ enabled, onToggle }: MaskToggleProps) {
  return (
    <span className="mask-toggle" title={enabled ? 'Hide change mask' : 'Show change mask'}>
      <span className="mask-toggle-label">Mask</span>
      <button
        type="button"
        role="switch"
        aria-checked={enabled}
        aria-label="Toggle change mask on the After image"
        title={enabled ? 'Hide change mask' : 'Show change mask'}
        className={`mask-toggle-switch${enabled ? ' is-on' : ''}`}
        onClick={onToggle}
      >
        <span className="mask-toggle-knob" aria-hidden="true" />
      </button>
    </span>
  );
}
