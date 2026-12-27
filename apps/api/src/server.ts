import { createApp } from './app.js';
import { loadConfig } from './config.js';
import { closeDeps, createDeps } from './deps.js';

const config = loadConfig();
const deps = await createDeps(config);
const server = createApp(deps).listen(config.port, () => {
  console.log(`winnow-api listening on :${config.port}`);
});

function shutdown(): void {
  server.close(() => {
    void closeDeps(deps).finally(() => process.exit(0));
  });
}
process.on('SIGINT', shutdown);
process.on('SIGTERM', shutdown);
