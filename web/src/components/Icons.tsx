import type { SVGProps } from 'react';

type IconProps = SVGProps<SVGSVGElement>;

function Svg({ children, ...props }: IconProps) {
  return (
    <svg
      width={18}
      height={18}
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth={1.8}
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
      focusable="false"
      {...props}
    >
      {children}
    </svg>
  );
}

export function SparkleIcon(props: IconProps) {
  return (
    <Svg {...props} stroke="none">
      <path
        d="M12 2.8c.92 5.5 2.78 7.36 8.28 8.28-5.5.92-7.36 2.78-8.28 8.28-.92-5.5-2.78-7.36-8.28-8.28C9.22 10.16 11.08 8.3 12 2.8Z"
        fill="currentColor"
      />
      <path
        d="M19 15.4c.34 2.05 1.04 2.75 3.1 3.1-2.06.34-2.76 1.04-3.1 3.1-.35-2.06-1.05-2.76-3.1-3.1 2.05-.35 2.75-1.05 3.1-3.1Z"
        fill="currentColor"
        opacity={0.55}
      />
    </Svg>
  );
}

export function CloseIcon(props: IconProps) {
  return (
    <Svg {...props}>
      <path d="M6 6l12 12M18 6 6 18" />
    </Svg>
  );
}

export function SendIcon(props: IconProps) {
  return (
    <Svg {...props} strokeWidth={2}>
      <path d="M12 19V5M6 11l6-6 6 6" />
    </Svg>
  );
}

export function StopIcon(props: IconProps) {
  return (
    <Svg {...props} stroke="none">
      <rect x="7" y="7" width="10" height="10" rx="2.2" fill="currentColor" />
    </Svg>
  );
}

export function CopyIcon(props: IconProps) {
  return (
    <Svg {...props} width={14} height={14} strokeWidth={1.7}>
      <rect x="9" y="9" width="11" height="11" rx="2.2" />
      <path d="M5 15V6a2 2 0 0 1 2-2h9" />
    </Svg>
  );
}

export function CheckIcon(props: IconProps) {
  return (
    <Svg {...props} width={14} height={14} strokeWidth={1.9}>
      <path d="M5 12.5l4.3 4.3L19 7.5" />
    </Svg>
  );
}

export function ChevronIcon(props: IconProps) {
  return (
    <Svg {...props} width={15} height={15} strokeWidth={1.9}>
      <path d="M6 9l6 6 6-6" />
    </Svg>
  );
}

export function ArrowLeftIcon(props: IconProps) {
  return (
    <Svg {...props} width={18} height={18} strokeWidth={1.9}>
      <path d="M15 6l-6 6 6 6" />
    </Svg>
  );
}

export function ArrowRightIcon(props: IconProps) {
  return (
    <Svg {...props} width={18} height={18} strokeWidth={1.9}>
      <path d="M9 6l6 6-6 6" />
    </Svg>
  );
}
