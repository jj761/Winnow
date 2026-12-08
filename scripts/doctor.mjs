#!/usr/bin/env node
// `pnpm run doctor`: checks every prerequisite for building and running Winnow.
// (`pnpm doctor` without `run` is a built-in pnpm command, so the `run` is required.)
// Cross-platform (Windows PowerShell + Linux). Prints a PASS/FAIL table; exits 1 on any FAIL.
import { execSync } from 'node:child_process';
import { statfsSync } from 'node:fs';
import net from 'node:net';
import os from 'node:os';

const results = [];
const record = (name, ok, detail, hint = '') => results.push({ name, ok, detail, hint });

// Commands and arguments below are fixed constants (no user input), so joining them into one
// shell string is safe; a shell is needed on Windows to resolve .cmd/.ps1 shims such as pnpm.
function run(cmd, args) {
  const quoted = args.map((a) => (/[\s{}]/.test(a) ? `"${a}"` : a));
  try {
    const out = execSync([cmd, ...quoted].join(' '), {
      encoding: 'utf8',
      stdio: ['ignore', 'pipe', 'pipe'],
      timeout: 20000,
    });
    return { ok: true, out: out.trim() };
  } catch (err) {
    return { ok: false, out: String(err.stderr || err.message || err).trim() };
  }
}

const firstLine = (s) => s.split(/\r?\n/)[0];
const majorOf = (v) => Number(String(v).replace(/^v/, '').split('.')[0]);

// --- toolchain
const git = run('git', ['--version']);
record('git', git.ok, git.ok ? firstLine(git.out) : 'not found', 'install Git for Windows');

const uv = run('uv', ['--version']);
record('uv', uv.ok, uv.ok ? firstLine(uv.out) : 'not found', 'https://docs.astral.sh/uv/');

const py = run('uv', ['run', '--no-sync', 'python', '--version']);
const pyOk = py.ok && /Python 3\.12\./.test(py.out);
record('python 3.12 (.venv)', pyOk, py.ok ? firstLine(py.out) : 'missing', 'run `uv sync`');

const nodeMajor = majorOf(process.versions.node);
record('node >= 22', nodeMajor >= 22, `v${process.versions.node}`, 'install Node 22+');

const pnpm = run('pnpm', ['--version']);
record('pnpm', pnpm.ok, pnpm.ok ? firstLine(pnpm.out) : 'not found', 'npm i -g pnpm');

// --- docker
const docker = run('docker', ['--version']);
record(
  'docker cli',
  docker.ok,
  docker.ok ? firstLine(docker.out) : 'not found',
  'install Docker Desktop (WSL2 backend); see docs/SETUP.md',
);
if (docker.ok) {
  const daemon = run('docker', ['info', '--format', '{{.ServerVersion}}']);
  record(
    'docker daemon',
    daemon.ok,
    daemon.ok ? `server ${daemon.out}` : 'not running',
    'start Docker Desktop',
  );
  const compose = run('docker', ['compose', 'version', '--short']);
  record(
    'docker compose',
    compose.ok,
    compose.ok ? compose.out : 'missing',
    'update Docker Desktop',
  );
}

// --- machine
const ramGb = os.totalmem() / 1024 ** 3;
record('RAM >= 15 GB', ramGb >= 15, `${ramGb.toFixed(1)} GB`, 'MIND-large prep needs ~10 GB peak');

try {
  const s = statfsSync(process.cwd());
  const freeGb = (s.bavail * s.bsize) / 1024 ** 3;
  record('free disk >= 20 GB', freeGb >= 20, `${freeGb.toFixed(0)} GB free`, 'free up disk space');
} catch (err) {
  record('free disk >= 20 GB', false, `could not stat: ${err.message}`);
}

// --- ports: free, or already held by our own compose stack
const PORTS = { 5432: 'postgres', 6379: 'redis', 8000: 'recsvc', 4000: 'api', 5173: 'web' };
const composePorts = new Set();
if (docker.ok) {
  // `docker compose ps --format json` prints one JSON object per line (newer Compose) or a
  // single JSON array (older Compose); handle both.
  const ps = run('docker', ['compose', 'ps', '--format', 'json']);
  if (ps.ok && ps.out) {
    const text = ps.out.trim();
    const containers = text.startsWith('[')
      ? JSON.parse(text)
      : text.split(/\r?\n/).map((line) => JSON.parse(line));
    for (const c of containers)
      for (const p of c.Publishers ?? []) if (p.PublishedPort) composePorts.add(p.PublishedPort);
  }
}
function portFree(port) {
  return new Promise((resolve) => {
    const srv = net.createServer();
    srv.once('error', () => resolve(false));
    srv.once('listening', () => srv.close(() => resolve(true)));
    srv.listen(port, '127.0.0.1');
  });
}
for (const [port, svc] of Object.entries(PORTS)) {
  const free = await portFree(Number(port));
  const ours = composePorts.has(Number(port));
  record(
    `port ${port} (${svc})`,
    free || ours,
    free ? 'free' : ours ? 'used by winnow compose' : 'IN USE by another program',
    'stop whatever holds this port',
  );
}

// --- report
const width = Math.max(...results.map((r) => r.name.length));
console.log('\nWinnow doctor\n');
for (const r of results) {
  const tag = r.ok ? 'PASS' : 'FAIL';
  const hint = r.ok || !r.hint ? '' : `  -> ${r.hint}`;
  console.log(`  ${tag}  ${r.name.padEnd(width)}  ${r.detail}${hint}`);
}
const failed = results.filter((r) => !r.ok).length;
console.log(`\n  ${failed === 0 ? 'ALL GOOD' : `${failed} problem(s)`}\n`);
process.exit(failed === 0 ? 0 : 1);
