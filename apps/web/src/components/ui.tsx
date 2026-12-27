/** Shared building blocks: buttons, topic chips, the bottom sheet, notices. */
import { useEffect, useRef, type ButtonHTMLAttributes, type ReactNode } from 'react';

type Variant = 'primary' | 'secondary' | 'ghost' | 'danger';

const VARIANTS: Record<Variant, string> = {
  primary: 'bg-accent text-paper hover:opacity-90 disabled:opacity-40',
  secondary: 'border border-line bg-card text-ink hover:border-muted disabled:opacity-40',
  ghost: 'text-muted hover:text-ink disabled:opacity-40',
  danger: 'border border-danger/40 text-danger hover:bg-danger/10 disabled:opacity-40',
};

export function Button({
  variant = 'primary',
  className = '',
  ...props
}: ButtonHTMLAttributes<HTMLButtonElement> & { variant?: Variant }) {
  return (
    <button
      type="button"
      className={`inline-flex min-h-11 items-center justify-center gap-2 rounded-full px-5 text-sm font-medium transition ${VARIANTS[variant]} ${className}`}
      {...props}
    />
  );
}

export function Chip({
  selected,
  onToggle,
  children,
}: {
  selected: boolean;
  onToggle: () => void;
  children: ReactNode;
}) {
  return (
    <button
      type="button"
      aria-pressed={selected}
      onClick={onToggle}
      className={`min-h-11 rounded-full border px-4 text-sm transition ${
        selected
          ? 'border-accent bg-accent text-paper'
          : 'border-line bg-card text-ink hover:border-muted'
      }`}
    >
      {children}
    </button>
  );
}

/** A modal sheet: slides up from the bottom on phones, centred on wider screens. */
export function Sheet({
  open,
  title,
  onClose,
  children,
}: {
  open: boolean;
  title: string;
  onClose: () => void;
  children: ReactNode;
}) {
  const panel = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (!open) return;
    const before = document.activeElement as HTMLElement | null;
    panel.current?.focus();
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose();
    };
    document.addEventListener('keydown', onKey);
    const overflow = document.body.style.overflow;
    document.body.style.overflow = 'hidden';
    return () => {
      document.removeEventListener('keydown', onKey);
      document.body.style.overflow = overflow;
      before?.focus?.();
    };
  }, [open, onClose]);
  if (!open) return null;
  return (
    <div
      className="fixed inset-0 z-50 flex items-end justify-center bg-black/40 sm:items-center"
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div
        ref={panel}
        role="dialog"
        aria-modal="true"
        aria-label={title}
        tabIndex={-1}
        className="max-h-[88dvh] w-full overflow-y-auto rounded-t-3xl border border-line bg-card text-ink outline-none sm:max-w-lg sm:rounded-3xl"
        style={{ animation: 'sheet-in 220ms ease-out' }}
      >
        <div className="sticky top-0 flex items-center justify-between border-b border-line bg-card px-5 py-2">
          <h2 className="font-serif text-lg">{title}</h2>
          <button
            type="button"
            onClick={onClose}
            className="min-h-11 min-w-11 rounded-full text-muted hover:text-ink"
            aria-label="Close"
          >
            ✕
          </button>
        </div>
        <div className="px-5 pt-4 pb-[max(1.25rem,env(safe-area-inset-bottom))]">{children}</div>
      </div>
    </div>
  );
}

export function Notice({
  tone = 'info',
  children,
}: {
  tone?: 'info' | 'warn';
  children: ReactNode;
}) {
  const cls = tone === 'warn' ? 'bg-warn-soft text-warn' : 'bg-accent-soft text-accent';
  return (
    <p role="status" className={`rounded-2xl px-4 py-3 text-sm ${cls}`}>
      {children}
    </p>
  );
}

export function Spinner({ label = 'Loading' }: { label?: string }) {
  return (
    <div role="status" className="flex items-center justify-center gap-3 py-10 text-sm text-muted">
      <span className="size-4 animate-spin rounded-full border-2 border-line border-t-accent" />
      {label}
    </div>
  );
}

export function PageTitle({ kicker, children }: { kicker?: string; children: ReactNode }) {
  return (
    <header className="mb-6">
      {kicker && (
        <p className="mb-1 text-xs font-medium tracking-widest text-muted uppercase">{kicker}</p>
      )}
      <h1 className="font-serif text-3xl leading-tight text-balance">{children}</h1>
    </header>
  );
}
