// Evaluation-only fetch transport. A real provider key is never sent to Node.
import {createRequire} from 'node:module';
import {realpathSync} from 'node:fs';
// OpenClaw's provider transport loads undici.fetch directly, rather than the
// global fetch. Resolve its own dependency before the CLI imports that module.
const require = createRequire(realpathSync(process.argv[1]));
const undici = require('undici');
const originalFetch = undici.fetch;
const loopbackDispatcher = new undici.Agent();
const budgetedFetch = async function(input, init) {
  const request = new undici.Request(input, init);
  const url = new URL(request.url);
  if (url.hostname !== 'api.openai.com' || url.pathname !== '/v1/responses' || request.method !== 'POST') {
    throw new Error('Evaluation transport blocks unbudgeted network requests');
  }
  return originalFetch(process.env.KUMC_EVAL_OPENAI_PROXY, {
    method: 'POST', headers: request.headers,
    body: await request.arrayBuffer(), signal: request.signal, dispatcher: loopbackDispatcher,
  });
};
undici.fetch = budgetedFetch;
globalThis.fetch = budgetedFetch;
