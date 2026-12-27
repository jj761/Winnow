/**
 * TypeScript types for recsvc's API, from the OpenAPI document recsvc writes
 * (recsvc.openapi.json). `pnpm gen:types` runs both steps; a test fails when the committed
 * src/recsvc.gen.ts no longer matches the document.
 */
import { readFile, writeFile } from 'node:fs/promises';
import { fileURLToPath } from 'node:url';

import openapiTS, { astToString } from 'openapi-typescript';
import prettier from 'prettier';

export const SCHEMA = fileURLToPath(new URL('../recsvc.openapi.json', import.meta.url));
export const OUTPUT = fileURLToPath(new URL('../src/recsvc.gen.ts', import.meta.url));

const HEADER =
  '/* Generated from recsvc.openapi.json by `pnpm gen:types`. Do not edit by hand. */\n\n';

export async function render() {
  const schema = JSON.parse(await readFile(SCHEMA, 'utf8'));
  const source = HEADER + astToString(await openapiTS(schema));
  const options = (await prettier.resolveConfig(OUTPUT)) ?? {};
  return prettier.format(source, { ...options, parser: 'typescript' });
}

if (process.argv[1] === fileURLToPath(import.meta.url)) {
  await writeFile(OUTPUT, await render());
  console.log(`wrote ${OUTPUT}`);
}
