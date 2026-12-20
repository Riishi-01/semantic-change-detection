interface MaskSliderProps {
  value: number;
  onChange: (value: number) => void;
}

export function MaskSlider({ value, onChange }: MaskSliderProps) {
  return (
    <label className="mask-slider" title="Change mask opacity on the After image">
      <span className="mask-slider-label">Mask</span>
      <input
        type="range"
        min={0}
        max={100}
        step={1}
        value={value}
        onChange={(event) => onChange(Number(event.target.value))}
        aria-label="Change mask opacity on the After image"
      />
      <span className="mask-slider-value">{value}%</span>
    </label>
  );
}
