import { readFile } from 'node:fs/promises';

import { describe, expect, it } from 'vitest';

import { OUTPUT, render } from '../scripts/gen-recsvc-types.mjs';

describe('recsvc contract', () => {
  it('the generated types match recsvc.openapi.json (run `pnpm gen:types`)', async () => {
    expect(await readFile(OUTPUT, 'utf8')).toBe(await render());
  });
});
