/** Shared building blocks: icons, buttons, banners, the segmented switch, overlays, tables. */
import {
  useEffect,
  useId,
  useRef,
  type ButtonHTMLAttributes,
  type KeyboardEvent,
  type ReactNode,
} from 'react';
import { createPortal } from 'react-dom';

// ------------------------------------------------------------------ icons
const ICONS = {
  info: 'M10 9v5M10 6v.5M10 18a8 8 0 1 1 0-16 8 8 0 0 1 0 16Z',
  warn: 'M10 8v4M10 14.2v.6M10 2.5 18.5 17h-17L10 2.5Z',
  fail: 'M7 7l6 6M13 7l-6 6M10 18a8 8 0 1 1 0-16 8 8 0 0 1 0 16Z',
  ok: 'M6.5 10.2 9 12.7l4.6-5.2M10 18a8 8 0 1 1 0-16 8 8 0 0 1 0 16Z',
  check: 'M4 10.5 8.2 15 16 5.5',
  close: 'M4.5 4.5l11 11M15.5 4.5l-11 11',
  refresh: 'M16 10a6 6 0 1 1-1.8-4.3M16.4 2.6v3.6h-3.6',
  sun: 'M10 13.5a3.5 3.5 0 1 0 0-7 3.5 3.5 0 0 0 0 7ZM10 1.5v2M10 16.5v2M1.5 10h2M16.5 10h2M4 4l1.4 1.4M14.6 14.6 16 16M16 4l-1.4 1.4M5.4 14.6 4 16',
  moon: 'M16.5 12.2A7 7 0 0 1 7.8 3.5a7 7 0 1 0 8.7 8.7Z',
} as const;

export function Icon({ name, className = '' }: { name: keyof typeof ICONS; className?: string }) {
  return (
    <svg className={`icon ${className}`} viewBox="0 0 20 20" aria-hidden="true">
      <path d={ICONS[name]} />
    </svg>
  );
}

// ------------------------------------------------------------------ buttons
type Variant = 'primary' | 'quiet' | 'plain' | 'destructive';

export function Button({
  variant = 'primary',
  busy = false,
  className = '',
  disabled,
  ...props
}: ButtonHTMLAttributes<HTMLButtonElement> & { variant?: Variant; busy?: boolean }) {
  return (
    <button
      type="button"
      className={`btn btn--${variant} ${className}`}
      disabled={disabled || busy}
      aria-busy={busy || undefined}
      {...props}
    />
  );
}

/** A two-or-more-option switch: one tab stop, arrow keys move the choice. */
export function Segmented<T extends string>({
  label,
  value,
  options,
  onChange,
}: {
  label: string;
  value: T;
  options: ReadonlyArray<readonly [T, string]>;
  onChange: (v: T) => void;
}) {
  const root = useRef<HTMLDivElement>(null);
  const onKey = (e: KeyboardEvent) => {
    const step = { ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1 }[e.key];
    if (step === undefined) return;
    e.preventDefault();
    const i = options.findIndex(([v]) => v === value);
    const next = (i + step + options.length) % options.length;
    onChange(options[next]![0]);
    root.current?.querySelectorAll('button')[next]?.focus();
  };
  return (
    <div ref={root} className="switch" role="radiogroup" aria-label={label} onKeyDown={onKey}>
      {options.map(([v, text]) => (
        <button
          key={v}
          type="button"
          role="radio"
          aria-checked={v === value}
          tabIndex={v === value ? 0 : -1}
          onClick={() => onChange(v)}
        >
          {text}
        </button>
      ))}
    </div>
  );
}

// ------------------------------------------------------------------ messages
const TONES = {
  info: { icon: 'info', label: null },
  warn: { icon: 'warn', label: 'Warning' },
  error: { icon: 'fail', label: 'Error' },
  ok: { icon: 'ok', label: null },
} as const;

export function Banner({
  tone = 'info',
  children,
}: {
  tone?: keyof typeof TONES;
  children: ReactNode;
}) {
  const t = TONES[tone];
  return (
    <div role={tone === 'error' ? 'alert' : 'status'} className={`banner banner--${tone}`}>
      <Icon name={t.icon} />
      <div>
        {t.label && <span className="banner__label">{t.label}: </span>}
        {children}
      </div>
    </div>
  );
}

export function Status({ kind, children }: { kind: 'ok' | 'warn' | 'fail'; children: ReactNode }) {
  return (
    <span className={`status status--${kind}`}>
      <Icon name={kind} />
      {children}
    </span>
  );
}

export function Toast({
  children,
  onUndo,
  fixed = true,
}: {
  children: ReactNode;
  onUndo?: (() => void) | undefined;
  fixed?: boolean;
}) {
  return (
    <div role="status" className={`toast ${fixed ? '' : 'toast--static'}`}>
      <span>{children}</span>
      {onUndo && (
        <button type="button" onClick={onUndo}>
          Undo
        </button>
      )}
    </div>
  );
}

export function Loading({ label = 'Loading' }: { label?: string }) {
  return (
    <div role="status" className="loading">
      <span className="loading__line" aria-hidden="true" />
      {label}
    </div>
  );
}

// ------------------------------------------------------------------ page furniture
export function PageHead({ title, children }: { title: string; children?: ReactNode }) {
  return (
    <header className="page-head">
      <h1 className="title">{title}</h1>
      {children}
    </header>
  );
}

export function Stat({ label, value, sub }: { label: string; value: string; sub?: string }) {
  return (
    <div className="stat">
      <dt>{label}</dt>
      <dd className="stat__value">{value}</dd>
      {sub && <dd className="stat__sub">{sub}</dd>}
    </div>
  );
}

/** A plain table. The first column is text, the rest are numbers, right-aligned. */
export function Table({ head, rows }: { head: string[]; rows: Array<Array<ReactNode>> }) {
  return (
    <table className="table">
      <thead>
        <tr>
          {head.map((h, i) => (
            <th key={h} scope="col" className={i > 0 ? 'r' : undefined}>
              {h}
            </th>
          ))}
        </tr>
      </thead>
      <tbody>
        {rows.map((r, k) => (
          <tr key={k}>
            {r.map((c, i) => (
              <td key={i} className={i > 0 ? 'num r' : undefined}>
                {c}
              </td>
            ))}
          </tr>
        ))}
      </tbody>
    </table>
  );
}

// ------------------------------------------------------------------ overlays
const FOCUSABLE = 'a[href], button:not(:disabled), input:not(:disabled), [tabindex="0"]';

/**
 * A modal. `panel` is a bottom sheet on phones and a right-side panel on wide screens; `dialog`
 * is a centred box. Focus moves in, stays in, and returns to where it was.
 */
export function Overlay({
  kind,
  open,
  title,
  onClose,
  children,
}: {
  kind: 'panel' | 'dialog';
  open: boolean;
  title: string;
  onClose: () => void;
  children: ReactNode;
}) {
  const sheet = useRef<HTMLDivElement>(null);
  const close = useRef(onClose);
  const id = useId();
  useEffect(() => {
    close.current = onClose;
  });
  useEffect(() => {
    if (!open) return;
    const before = document.activeElement as HTMLElement | null;
    sheet.current?.focus();
    const onKey = (e: globalThis.KeyboardEvent) => {
      if (e.key === 'Escape') close.current();
      if (e.key !== 'Tab' || !sheet.current) return;
      const all = [...sheet.current.querySelectorAll<HTMLElement>(FOCUSABLE)];
      const first = all[0];
      const last = all.at(-1);
      const at = document.activeElement;
      if (e.shiftKey && (at === first || at === sheet.current)) {
        e.preventDefault();
        last?.focus();
      } else if (!e.shiftKey && at === last) {
        e.preventDefault();
        first?.focus();
      }
    };
    document.addEventListener('keydown', onKey);
    const { overflow, paddingRight } = document.body.style;
    const scrollbar = window.innerWidth - document.documentElement.clientWidth;
    document.body.style.overflow = 'hidden';
    if (scrollbar > 0) document.body.style.paddingRight = `${scrollbar}px`;
    return () => {
      document.removeEventListener('keydown', onKey);
      document.body.style.overflow = overflow;
      document.body.style.paddingRight = paddingRight;
      before?.focus?.();
    };
  }, [open]);
  if (!open) return null;
  return createPortal(
    <div
      className={`overlay overlay--${kind}`}
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div
        ref={sheet}
        role="dialog"
        aria-modal="true"
        aria-labelledby={id}
        tabIndex={-1}
        className="sheet"
      >
        {kind === 'panel' ? (
          <>
            <div className="sheet__head">
              <h2 id={id}>{title}</h2>
              <button type="button" className="icon-btn" onClick={onClose} aria-label="Close">
                <Icon name="close" />
              </button>
            </div>
            <div className="sheet__body" tabIndex={0} role="region" aria-labelledby={id}>
              {children}
            </div>
          </>
        ) : (
          <div className="sheet__body stack">
            <h2 id={id} className="dialog-title">
              {title}
            </h2>
            {children}
          </div>
        )}
      </div>
    </div>,
    document.body,
  );
}
