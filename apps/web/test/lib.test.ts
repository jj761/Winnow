import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import { EventQueue } from '../src/lib/events.ts';
import { ago } from '../src/lib/format.ts';
import { VIEW_MS, ViewTracker } from '../src/lib/views.ts';

describe('EventQueue', () => {
  beforeEach(() => vi.useFakeTimers());
  afterEach(() => vi.useRealTimers());

  it('batches events and sends them after the flush delay', async () => {
    const send = vi.fn().mockResolvedValue({});
    const q = new EventQueue(send, 1000, 20);
    q.push({ type: 'view', articleId: 1 });
    q.push({ type: 'view', articleId: 2 });
    expect(send).not.toHaveBeenCalled();
    await vi.advanceTimersByTimeAsync(1000);
    expect(send).toHaveBeenCalledTimes(1);
    const [batch] = send.mock.calls[0]!;
    expect(batch.map((e: { articleId: number }) => e.articleId)).toEqual([1, 2]);
    expect(new Set(batch.map((e: { id: string }) => e.id)).size).toBe(2);
    expect(q.pending).toBe(0);
  });

  it('sends at once when the batch is full', async () => {
    const send = vi.fn().mockResolvedValue({});
    const q = new EventQueue(send, 1000, 3);
    for (let i = 0; i < 3; i++) q.push({ type: 'view', articleId: i + 1 });
    await vi.advanceTimersByTimeAsync(0);
    expect(send).toHaveBeenCalledTimes(1);
  });

  it('keeps a failed batch, with the same ids, for the next try', async () => {
    const send = vi.fn().mockRejectedValueOnce(new Error('offline')).mockResolvedValue({});
    const q = new EventQueue(send, 1000, 20);
    q.push({ type: 'view', articleId: 7 });
    await q.flush();
    expect(q.pending).toBe(1);
    await q.flush();
    expect(send).toHaveBeenCalledTimes(2);
    expect(send.mock.calls[1]![0][0].id).toBe(send.mock.calls[0]![0][0].id);
    expect(q.pending).toBe(0);
  });

  it('turns a return within 30 minutes of a click into a return event', () => {
    let now = 1_000_000;
    const q = new EventQueue(vi.fn().mockResolvedValue({}), 1000, 20, () => now);
    q.clicked({ articleId: 5, requestId: crypto.randomUUID(), position: 2 });
    now += 95_000;
    q.returned();
    expect(q.pending).toBe(1);
    q.returned(); // only once per click
    expect(q.pending).toBe(1);
    q.clicked({ articleId: 6, requestId: crypto.randomUUID(), position: 0 });
    now += 31 * 60_000;
    q.returned();
    expect(q.pending).toBe(1);
  });

  it('flushes with keepalive when the page is hidden', async () => {
    const send = vi.fn().mockResolvedValue({});
    const q = new EventQueue(send, 10_000, 20);
    const stop = q.listen();
    q.push({ type: 'view', articleId: 1 });
    Object.defineProperty(document, 'visibilityState', { value: 'hidden', configurable: true });
    document.dispatchEvent(new Event('visibilitychange'));
    await vi.advanceTimersByTimeAsync(0);
    expect(send).toHaveBeenCalledWith(expect.any(Array), true);
    stop();
    Object.defineProperty(document, 'visibilityState', { value: 'visible', configurable: true });
  });
});

describe('ViewTracker', () => {
  beforeEach(() => vi.useFakeTimers());
  afterEach(() => vi.useRealTimers());

  const setup = () => {
    const seen: number[] = [];
    const tracker = new ViewTracker(
      (t) => seen.push(t.articleId),
      () => null,
    );
    const el = document.createElement('div');
    tracker.observe(el, { requestId: 'r', articleId: 9, position: 0 });
    const entry = (ratio: number) => ({
      target: el,
      intersectionRatio: ratio,
      isIntersecting: ratio > 0,
    });
    return { seen, tracker, el, entry };
  };

  it('counts a view after half the card was visible for a second, once', () => {
    const { seen, tracker, el, entry } = setup();
    tracker.handle([entry(0.6)]);
    vi.advanceTimersByTime(VIEW_MS - 1);
    expect(seen).toEqual([]);
    vi.advanceTimersByTime(1);
    expect(seen).toEqual([9]);
    tracker.observe(el, { requestId: 'r', articleId: 9, position: 0 });
    tracker.handle([entry(1)]);
    vi.advanceTimersByTime(VIEW_MS * 2);
    expect(seen).toEqual([9]);
  });

  it('does not count a card scrolled past quickly or barely visible', () => {
    const { seen, tracker, entry } = setup();
    tracker.handle([entry(0.8)]);
    vi.advanceTimersByTime(500);
    tracker.handle([entry(0.2)]);
    vi.advanceTimersByTime(VIEW_MS * 2);
    expect(seen).toEqual([]);
    tracker.handle([entry(0.3)]);
    vi.advanceTimersByTime(VIEW_MS * 2);
    expect(seen).toEqual([]);
  });
});

describe('ago', () => {
  it('formats ages', () => {
    const now = Date.parse('2026-12-27T12:00:00Z');
    expect(ago('2026-12-27T11:59:30Z', now)).toBe('just now');
    expect(ago('2026-12-27T11:15:00Z', now)).toBe('45 min ago');
    expect(ago('2026-12-27T07:00:00Z', now)).toBe('5 h ago');
    expect(ago('2026-12-24T12:00:00Z', now)).toBe('3 d ago');
  });
});
