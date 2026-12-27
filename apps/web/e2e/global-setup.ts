/**
 * Starts the integration stack with a freshly dated fixture feed and waits until the feed is
 * ingested and indexed. Returns the teardown, which removes the stack unless WINNOW_E2E_KEEP=1.
 */
import { execFileSync } from 'node:child_process';
import { mkdtempSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';

const ROOT = fileURLToPath(new URL('../../../', import.meta.url));
const COMPOSE = ['compose', '-f', 'docker-compose.test.yml'];
const ADMIN = { Authorization: 'Bearer integration-admin-token' };
const FIXTURE_STORIES = 40;

async function waitFor(what: string, probe: () => Promise<boolean>, timeoutMs: number) {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    try {
      if (await probe()) return;
    } catch {
      // not up yet
    }
    await new Promise((r) => setTimeout(r, 2000));
  }
  throw new Error(`timed out waiting for ${what}`);
}

export default async function globalSetup(): Promise<(() => void) | undefined> {
  if (process.env.WINNOW_E2E_URL) return undefined;
  const base = 'http://localhost:18080';
  const feedDir = mkdtempSync(join(tmpdir(), 'winnow-e2e-'));
  const env = { ...process.env, WINNOW_IT_FEED_DIR: feedDir };
  const run = (cmd: string, args: string[]) =>
    execFileSync(cmd, args, { cwd: ROOT, env, stdio: 'inherit' });

  run('uv', ['run', 'python', 'tests/integration/test_stack.py', feedDir]);
  run('docker', [...COMPOSE, 'down', '-v', '--remove-orphans']);
  run('docker', [...COMPOSE, 'up', '-d', '--build']);
  const teardown = () => {
    if (process.env.WINNOW_E2E_KEEP !== '1') run('docker', [...COMPOSE, 'down', '-v']);
  };
  try {
    await waitFor('the web app', async () => (await fetch(`${base}/api/health`)).ok, 300_000);
    await waitFor(
      'the fixture feed to be ingested and indexed',
      async () => {
        const o = await (await fetch(`${base}/api/admin/overview`, { headers: ADMIN })).json();
        const pool = Number(o.ingest?.livePool ?? 0);
        return pool >= 0.9 * FIXTURE_STORIES && Number(o.recsvc?.index ?? 0) >= pool;
      },
      240_000,
    );
  } catch (e) {
    run('docker', [...COMPOSE, 'logs', '--tail', '40']);
    teardown();
    throw e;
  }
  return teardown;
}
