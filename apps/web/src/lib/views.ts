/**
 * View tracking: a card counts as viewed once at least half of it has been on screen for a full
 * second, at most once per (feed request, article).
 */
export const VIEW_RATIO = 0.5;
export const VIEW_MS = 1000;

export interface ViewTarget {
  requestId: string;
  articleId: number;
  position: number;
}

export class ViewTracker {
  private readonly seen = new Set<string>();
  private readonly timers = new Map<Element, ReturnType<typeof setTimeout>>();
  private readonly targets = new Map<Element, ViewTarget>();
  private readonly observer: IntersectionObserver | null;

  constructor(
    private readonly onView: (t: ViewTarget) => void,
    makeObserver: (
      cb: IntersectionObserverCallback,
      opts: IntersectionObserverInit,
    ) => IntersectionObserver | null = (cb, opts) =>
      typeof IntersectionObserver === 'undefined' ? null : new IntersectionObserver(cb, opts),
  ) {
    this.observer = makeObserver((entries) => this.handle(entries), {
      threshold: [0, VIEW_RATIO, 1],
    });
  }

  observe(el: Element, target: ViewTarget): () => void {
    if (this.seen.has(key(target))) return () => {};
    this.targets.set(el, target);
    this.observer?.observe(el);
    return () => this.unobserve(el);
  }

  handle(
    entries: Pick<IntersectionObserverEntry, 'target' | 'intersectionRatio' | 'isIntersecting'>[],
  ): void {
    for (const e of entries) {
      const t = this.targets.get(e.target);
      if (t === undefined) continue;
      const visible = e.isIntersecting && e.intersectionRatio >= VIEW_RATIO;
      const timer = this.timers.get(e.target);
      if (visible && timer === undefined) {
        this.timers.set(
          e.target,
          setTimeout(() => {
            this.timers.delete(e.target);
            const k = key(t);
            if (this.seen.has(k)) return;
            this.seen.add(k);
            this.onView(t);
            this.unobserve(e.target);
          }, VIEW_MS),
        );
      } else if (!visible && timer !== undefined) {
        clearTimeout(timer);
        this.timers.delete(e.target);
      }
    }
  }

  private unobserve(el: Element): void {
    const timer = this.timers.get(el);
    if (timer !== undefined) clearTimeout(timer);
    this.timers.delete(el);
    this.targets.delete(el);
    this.observer?.unobserve(el);
  }

  disconnect(): void {
    for (const t of this.timers.values()) clearTimeout(t);
    this.timers.clear();
    this.targets.clear();
    this.observer?.disconnect();
  }
}

const key = (t: ViewTarget) => `${t.requestId}:${t.articleId}`;
