/**
 * Client event queue. Views, "not interested" and returns are batched and sent every few
 * seconds, and once more with `keepalive` when the page is hidden, so closing the tab does not
 * lose them. Each event carries its own UUID, so a retried batch is stored only once.
 */
import { RETURN_WINDOW_SECONDS, type ClientEvent } from '@winnow/shared';

import { api } from './api.ts';

type Sender = (events: ClientEvent[], keepalive: boolean) => Promise<unknown>;

type NewEvent = Omit<ClientEvent, 'id' | 'clientAt'>;

export interface Click {
  articleId: number;
  requestId: string;
  position: number;
  at: number;
}

export class EventQueue {
  private queue: ClientEvent[] = [];
  private timer: ReturnType<typeof setTimeout> | null = null;
  private lastClick: Click | null = null;
  private readonly held = new Map<
    string,
    { timer: ReturnType<typeof setTimeout>; release: () => void }
  >();
  private stopListening: (() => void) | null = null;

  constructor(
    private readonly send: Sender = (e, k) => api.sendEvents(e, k),
    private readonly flushMs = 4000,
    private readonly maxBatch = 20,
    private readonly now: () => number = Date.now,
  ) {}

  push(event: NewEvent): void {
    this.enqueue(this.stamp(event));
  }

  /**
   * Queues an event the reader can still take back. It joins the queue after `ms`, or at the
   * next flush (page hidden, history reset). `onSent` runs once it can no longer be undone.
   * The returned function drops the event.
   */
  hold(event: NewEvent, ms: number, onSent: () => void = () => {}): () => void {
    const stamped = this.stamp(event);
    const release = () => {
      this.drop(stamped.id);
      this.enqueue(stamped);
      onSent();
    };
    this.held.set(stamped.id, { timer: setTimeout(release, ms), release });
    return () => this.drop(stamped.id);
  }

  private drop(id: string): void {
    clearTimeout(this.held.get(id)?.timer);
    this.held.delete(id);
  }

  private stamp(event: NewEvent): ClientEvent {
    return {
      ...event,
      id: crypto.randomUUID(),
      clientAt: new Date(this.now()).toISOString(),
    } as ClientEvent;
  }

  private enqueue(event: ClientEvent): void {
    this.queue.push(event);
    if (this.queue.length >= this.maxBatch) void this.drain();
    else this.timer ??= setTimeout(() => void this.drain(), this.flushMs);
  }

  /** Sends everything now, including held events. */
  async flush(keepalive = false): Promise<void> {
    for (const h of [...this.held.values()]) h.release();
    await this.drain(keepalive);
  }

  /** Sends the queue. A failed batch goes back to the front of it. */
  private async drain(keepalive = false): Promise<void> {
    if (this.timer !== null) {
      clearTimeout(this.timer);
      this.timer = null;
    }
    while (this.queue.length > 0) {
      const batch = this.queue.splice(0, 100);
      try {
        await this.send(batch, keepalive);
      } catch {
        this.queue.unshift(...batch);
        if (!keepalive) this.timer ??= setTimeout(() => void this.drain(), this.flushMs * 2);
        return;
      }
    }
  }

  /** Remembers a click, so the time away can be sent as a rough reading-time signal. */
  clicked(click: Omit<Click, 'at'>): void {
    this.lastClick = { ...click, at: this.now() };
  }

  /** Called when the page becomes visible again. */
  returned(): void {
    const c = this.lastClick;
    this.lastClick = null;
    if (c === null) return;
    const seconds = (this.now() - c.at) / 1000;
    if (seconds < 1 || seconds > RETURN_WINDOW_SECONDS) return;
    this.push({
      type: 'return',
      articleId: c.articleId,
      requestId: c.requestId,
      position: c.position,
      value: Math.round(seconds),
    });
  }

  /** Wires the queue to page visibility; returns a function that unwires it. */
  listen(doc: Document = document, win: Window = window): () => void {
    const onVisibility = () => {
      if (doc.visibilityState === 'hidden') void this.flush(true);
      else this.returned();
    };
    const onHide = () => void this.flush(true);
    doc.addEventListener('visibilitychange', onVisibility);
    win.addEventListener('pagehide', onHide);
    this.stopListening = () => {
      doc.removeEventListener('visibilitychange', onVisibility);
      win.removeEventListener('pagehide', onHide);
    };
    return this.stopListening;
  }

  get pending(): number {
    return this.queue.length + this.held.size;
  }
}

export const events = new EventQueue();
