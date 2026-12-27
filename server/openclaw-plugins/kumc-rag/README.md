# KUMC RAG Worker OpenClaw plugin

This required OpenClaw tool plugin exposes only `kumc_rag_query`. It connects
directly to the process-local KUMC RAG worker over its protected Unix socket;
it never starts Python or a cold RAG runtime.

The broker injects the socket path, one-shot capability, timeout, and optional
progress path into the OpenClaw process environment. Those values are read only
inside the plugin. They are never part of the model-facing tool schema, tool
result, progress record, or error message.

The plugin is intentionally built for OpenClaw `2026.7.1-2` and Node.js
24.15 or newer in the Node 24 release line.

## Commands

```bash
npm ci
npm test
npm run plugin:build
npm run plugin:check
npm run plugin:validate
```
