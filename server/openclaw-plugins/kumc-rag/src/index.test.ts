import {
  chmodSync,
  mkdtempSync,
  readFileSync,
  rmSync,
  writeFileSync,
} from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

import { getToolPluginMetadata } from "openclaw/plugin-sdk/tool-plugin";
import { afterEach, describe, expect, it } from "vitest";

import entry, { executeKumcRagQuery } from "./index.js";
import {
  RAG_PROGRESS_DIRECTORY_PREFIX,
  RAG_PROGRESS_FILE_NAME,
  RAG_PROGRESS_PATH_ENV,
} from "./progress.js";
import {
  startFakeWorker,
  type FakeWorker,
  validWorkerPayload,
} from "./testing/fake-worker.js";

const workers: FakeWorker[] = [];
const temporaryDirectories: string[] = [];

afterEach(async () => {
  await Promise.all(workers.splice(0).map(async (worker) => await worker.close()));
  for (const directory of temporaryDirectories.splice(0)) {
    rmSync(directory, { recursive: true, force: true });
  }
});

describe("kumc-rag tool plugin", () => {
  it("declares one required tool with a strict discriminated schema", () => {
    const metadata = getToolPluginMetadata(entry);

    expect(metadata?.id).toBe("kumc-rag");
    expect(metadata?.tools.map((tool) => tool.name)).toEqual([
      "kumc_rag_query",
    ]);
    expect(metadata?.tools[0]?.optional).not.toBe(true);
    const schema = metadata?.tools[0]?.parameters as {
      anyOf?: Array<Record<string, unknown>>;
    };
    expect(schema.anyOf).toHaveLength(2);
    expect(schema.anyOf?.every((branch) => branch.additionalProperties === false)).toBe(
      true,
    );
    expect(
      schema.anyOf?.map((branch) =>
        Object.keys((branch.properties ?? {}) as Record<string, unknown>).sort(),
      ),
    ).toEqual([["mode"], ["directAnswer", "mode", "query"]]);
  });

  it("runs original mode through the socket and publishes direct completion", async () => {
    const worker = await startFakeWorker(() => validWorkerPayload("direct answer"), {
      directAnswerEnabled: true,
    });
    workers.push(worker);
    const progress = progressFile();
    const env = { ...worker.env, ...progress.env };

    const payload = await executeKumcRagQuery({ mode: "original" }, { env });

    expect(payload.answer).toBe("direct answer");
    const records = readFileSync(progress.path, "utf8")
      .trim()
      .split("\n")
      .map((line) => JSON.parse(line));
    expect(records).toEqual([
      { event: "rag_started" },
      {
        event: "rag_completed",
        direct_answer: true,
        payload,
      },
    ]);
    expect(JSON.stringify(records)).not.toContain(worker.capability);
  });

  it("publishes a non-direct completion without copying the worker payload", async () => {
    const worker = await startFakeWorker(() => validWorkerPayload());
    workers.push(worker);
    const progress = progressFile();
    const env = { ...worker.env, ...progress.env };

    await executeKumcRagQuery(
      { mode: "rewritten", query: "standalone query" },
      { env },
    );

    const records = readFileSync(progress.path, "utf8")
      .trim()
      .split("\n")
      .map((line) => JSON.parse(line));
    expect(records).toEqual([
      { event: "rag_started" },
      { event: "rag_completed" },
    ]);
  });
});

function progressFile(): {
  env: Readonly<Record<string, string>>;
  path: string;
} {
  const directory = mkdtempSync(join(tmpdir(), RAG_PROGRESS_DIRECTORY_PREFIX));
  temporaryDirectories.push(directory);
  chmodSync(directory, 0o700);
  const path = join(directory, RAG_PROGRESS_FILE_NAME);
  writeFileSync(path, "", { mode: 0o600 });
  return {
    env: { [RAG_PROGRESS_PATH_ENV]: path },
    path,
  };
}
