import { defineConfig } from 'vitest/config';

export default defineConfig({
  test: {
    // The suites share one test database and one test Redis, so they run one file at a time.
    fileParallelism: false,
    testTimeout: 20_000,
    hookTimeout: 30_000,
  },
});
