/** The feed grid, the undo window, the theme choice and the sample transport. */
import { renderHook, act } from '@testing-library/react';
import type { FeedResponse } from '@winnow/shared';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import { EventQueue } from '../src/lib/events.ts';
import { layout, rowsOf } from '../src/lib/river.ts';
import { useTheme } from '../src/lib/theme.ts';
import { sampleFetch } from '../src/sample/server.ts';

describe('river', () => {
  it('fills every row, whatever the page size', () => {
    for (let n = 0; n <= 40; n++) {
      const rows = rowsOf(n);
      expect(rows.reduce((a, b) => a + b, 0)).toBe(n);
      if (n > 1) expect(rows.every((k) => k === 2 || k === 3)).toBe(true);
    }
  });

  it('gives a page one lead with two stories beside it', () => {
    const cells = layout(20, true);
    expect(cells).toHaveLength(20);
    expect(cells.map((c) => c.size).filter((s) => s === 'lead')).toHaveLength(1);
    expect(cells.filter((c) => c.side)).toHaveLength(2);
    expect(layout(20, false).some((c) => c.size === 'lead')).toBe(false);
  });
});

describe('EventQueue.hold', () => {
  beforeEach(() => vi.useFakeTimers());
  afterEach(() => vi.useRealTimers());
  const event = { type: 'not_interested', articleId: 4 } as const;

  it('never sends an event the reader undid', async () => {
    const send = vi.fn().mockResolvedValue({});
    const undo = new EventQueue(send, 1000).hold(event, 10_000);
    await vi.advanceTimersByTimeAsync(9000);
    undo();
    await vi.advanceTimersByTimeAsync(30_000);
    expect(send).not.toHaveBeenCalled();
  });

  it('sends it once when the undo window closes', async () => {
    const send = vi.fn().mockResolvedValue({});
    const onSent = vi.fn();
    new EventQueue(send, 1000).hold(event, 10_000, onSent);
    await vi.advanceTimersByTimeAsync(11_000);
    expect(onSent).toHaveBeenCalledOnce();
    expect(send).toHaveBeenCalledOnce();
  });

  it('sends it early when the page is hidden, so it is not lost', async () => {
    const send = vi.fn().mockResolvedValue({});
    const q = new EventQueue(send, 1000);
    q.hold(event, 10_000);
    await q.flush(true);
    expect(send).toHaveBeenCalledWith([expect.objectContaining(event)], true);
    await vi.advanceTimersByTimeAsync(20_000);
    expect(send).toHaveBeenCalledOnce();
  });
});

describe('useTheme', () => {
  it('starts light, and keeps the choice', () => {
    delete document.documentElement.dataset['theme'];
    const { result } = renderHook(() => useTheme());
    expect(result.current[0]).toBe('light');
    act(() => result.current[1]());
    expect(document.documentElement.dataset['theme']).toBe('dark');
    expect(localStorage.getItem('winnow:theme')).toBe('dark');
    act(() => result.current[1]());
    expect(document.documentElement.dataset['theme']).toBe('light');
  });
});

describe('sample mode', () => {
  it('serves three pages without repeats, each pick explained, then ends', async () => {
    const post = (path: string, body: unknown) =>
      sampleFetch(path, { method: 'POST', body: JSON.stringify(body) });
    await post('/api/session', {});
    await post('/api/onboarding', { topics: ['news', 'travel', 'health'] });
    const seen: number[] = [];
    let pages = 0;
    for (let page = 1; page <= 10; page++) {
      const res = await sampleFetch(`/api/feed?page=${page}&mode=winnow`);
      const feed = (await res.json()) as FeedResponse;
      if (feed.items.length === 0) break;
      pages++;
      seen.push(...feed.items.map((i) => i.articleId));
      const why = await sampleFetch(`/api/explain/${feed.requestId}/${feed.items[0]!.articleId}`);
      expect(why.status).toBe(200);
    }
    expect(pages).toBe(3);
    expect(new Set(seen).size).toBe(seen.length);
  });
});
