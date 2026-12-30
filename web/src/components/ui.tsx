import type { ReactNode } from 'react';

export function BrandMark() {
  return (
    <svg width="26" height="22" viewBox="0 0 26 22" fill="none" aria-hidden="true">
      <rect x="0" y="1" width="18" height="4.2" rx="2.1" fill="#0D5C6D" />
      <rect x="0" y="8.8" width="24" height="4.2" rx="2.1" fill="#0D5C6D" opacity="0.45" />
      <rect x="6" y="8.8" width="8" height="4.2" rx="2.1" fill="#D99A00" />
      <rect x="0" y="16.6" width="13" height="4.2" rx="2.1" fill="#2F7A4C" />
    </svg>
  );
}

type TagTone = 'exploit' | 'explore' | 'cold' | 'ok' | 'bad' | 'warn' | 'neutral';

const TONE_CLASS: Record<TagTone, string> = {
  exploit: 'bg-petrol-light text-petrol-dark',
  explore: 'bg-saffron-light text-saffron-dark',
  cold: 'bg-[#E4E9F2] text-[#3C4C6A]',
  ok: 'bg-moss-light text-moss',
  bad: 'bg-madder-light text-madder',
  warn: 'bg-saffron-light text-saffron-dark',
  neutral: 'bg-panel text-ink2',
};

export function Tag({ tone = 'neutral', children }: { tone?: TagTone; children: ReactNode }) {
  return (
    <span className={`inline-flex items-center gap-1 px-2 py-0.5 rounded-[5px] text-[12px] font-semibold ${TONE_CLASS[tone]}`}>
      {children}
    </span>
  );
}

export function Kpi({
  value,
  unit,
  label,
  detail,
  detailTone = 'ok',
}: {
  value: string;
  unit?: string;
  label: string;
  detail?: string;
  detailTone?: 'ok' | 'warn' | 'bad' | 'muted';
}) {
  const dc =
    detailTone === 'ok'
      ? 'text-moss'
      : detailTone === 'warn'
        ? 'text-saffron-dark'
        : detailTone === 'bad'
          ? 'text-madder'
          : 'text-ink3';
  return (
    <div className="min-w-0">
      <div className="font-serif font-bold text-[38px] lg:text-[42px] leading-none tracking-[-0.025em] tabular text-ink">
        {value}
        {unit && <span className="font-sans font-semibold text-[18px] text-ink2 ml-1">{unit}</span>}
      </div>
      <div className="text-[14px] text-ink2 mt-2">{label}</div>
      {detail && <div className={`text-[12.5px] font-semibold mt-0.5 ${dc}`}>{detail}</div>}
    </div>
  );
}

export function PageHeader({
  title,
  subtitle,
  actions,
}: {
  title: string;
  subtitle: string;
  actions?: ReactNode;
}) {
  return (
    <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-4 pb-6">
      <div>
        <h1 className="font-serif font-bold text-[38px] sm:text-[42px] tracking-[-0.02em] leading-[1.05] text-ink">
          {title}
        </h1>
        <p className="mt-2.5 text-[16px] text-ink2 max-w-2xl leading-[1.48]">{subtitle}</p>
      </div>
      {actions && <div className="flex items-center gap-2.5 shrink-0">{actions}</div>}
    </div>
  );
}

export function Button({
  variant = 'default',
  size = 'md',
  className = '',
  ...props
}: React.ButtonHTMLAttributes<HTMLButtonElement> & {
  variant?: 'default' | 'primary' | 'danger';
  size?: 'sm' | 'md';
}) {
  const base =
    'inline-flex items-center justify-center gap-2 font-semibold transition-colors disabled:opacity-50 disabled:cursor-not-allowed whitespace-nowrap';
  const sz = size === 'sm' ? 'h-8 px-3 text-[13px] rounded-[7px]' : 'h-10 px-4 text-[14px] rounded-[9px]';
  const vr =
    variant === 'primary'
      ? 'bg-petrol text-white border border-petrol hover:bg-petrol-dark'
      : variant === 'danger'
        ? 'bg-paper text-madder border border-[#E6B8B3] hover:bg-madder-light'
        : 'bg-paper text-ink border border-rule hover:bg-panel';
  return <button className={`${base} ${sz} ${vr} ${className}`} {...props} />;
}

export function Toggle({
  checked,
  onChange,
  label,
}: {
  checked: boolean;
  onChange: (v: boolean) => void;
  label: string;
}) {
  return (
    <label className="flex items-center justify-between gap-4 cursor-pointer select-none py-1.5">
      <span className="text-[14.5px] font-medium text-ink">{label}</span>
      <button
        type="button"
        role="switch"
        aria-checked={checked}
        onClick={() => onChange(!checked)}
        className={`relative w-10 h-[22px] rounded-full transition-colors ${checked ? 'bg-petrol' : 'bg-rule'}`}
      >
        <span
          className={`absolute top-[3px] w-4 h-4 rounded-full bg-white shadow-sm transition-transform ${
            checked ? 'left-[21px]' : 'left-[3px]'
          }`}
        />
      </button>
    </label>
  );
}

export function Section({
  title,
  meta,
  children,
  className = '',
}: {
  title: string;
  meta?: string;
  children: ReactNode;
  className?: string;
}) {
  return (
    <section className={`pt-5 border-t border-rule ${className}`}>
      <div className="flex items-baseline justify-between gap-4 mb-3.5">
        <h2 className="font-serif font-bold text-[22px] tracking-[-0.01em] text-ink">{title}</h2>
        {meta && <span className="text-[13px] text-ink3 tabular">{meta}</span>}
      </div>
      {children}
    </section>
  );
}

export function LoadingBlock({ label = 'Loading live telemetry…' }: { label?: string }) {
  return (
    <div className="py-16 flex flex-col items-center justify-center gap-3 text-ink2">
      <div className="w-6 h-6 rounded-full border-2 border-rule border-t-petrol animate-spin" />
      <span className="text-[14px]">{label}</span>
    </div>
  );
}

export function ErrorBanner({ error, onRetry }: { error: string; onRetry?: () => void }) {
  return (
    <div className="p-4 rounded-[10px] border border-[#E6B8B3] bg-madder-light/60 text-madder flex items-center justify-between gap-4">
      <div className="text-[14px]">
        <strong className="font-semibold">API request failed:</strong> {error}
      </div>
      {onRetry && (
        <Button size="sm" variant="danger" onClick={onRetry}>
          Retry
        </Button>
      )}
    </div>
  );
}

export function StatusDot({ tone }: { tone: 'ok' | 'warn' | 'bad' }) {
  const c = tone === 'ok' ? 'bg-moss' : tone === 'warn' ? 'bg-saffron' : 'bg-madder';
  return <span className={`inline-block w-2 h-2 rounded-full ${c} shrink-0`} />;
}
