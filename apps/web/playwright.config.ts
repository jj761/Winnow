/**
 * Browser tests at a phone viewport, against the integration stack (docker-compose.test.yml),
 * which global-setup starts with a generated fixture feed. `WINNOW_E2E_URL` points the tests at
 * a stack that is already running instead.
 */
import { defineConfig, devices } from '@playwright/test';

export default defineConfig({
  testDir: './e2e',
  globalSetup: './e2e/global-setup.ts',
  // One shared stack: run the tests one after another.
  workers: 1,
  fullyParallel: false,
  timeout: 60_000,
  expect: { timeout: 15_000 },
  reporter: [['list']],
  use: {
    baseURL: process.env.WINNOW_E2E_URL ?? 'http://localhost:18080',
    trace: 'retain-on-failure',
  },
  projects: [{ name: 'phone', use: { ...devices['Pixel 7'] } }],
});
