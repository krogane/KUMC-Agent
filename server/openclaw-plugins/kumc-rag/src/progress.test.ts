import {
  chmodSync,
  mkdtempSync,
  readFileSync,
  rmSync,
  symlinkSync,
  writeFileSync,
} from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

import { afterEach, describe, expect, it } from "vitest";

import {
  emitRagProgress,
  RAG_PROGRESS_DIRECTORY_PREFIX,
  RAG_PROGRESS_FILE_NAME,
  RAG_PROGRESS_PATH_ENV,
} from "./progress.js";

const temporaryDirectories: string[] = [];

afterEach(() => {
  for (const directory of temporaryDirectories.splice(0)) {
    rmSync(directory, { recursive: true, force: true });
  }
});

describe("RAG progress writer", () => {
  it("appends only the supplied public progress records", () => {
    const { env, path } = progressFile();
    const payload = {
      answer: "answer",
      route: "rag",
      sources: [],
      fast_mode: false,
      metadata: {},
    };

    expect(emitRagProgress({ event: "rag_started" }, env)).toBe(true);
    expect(
      emitRagProgress(
        {
          event: "rag_completed",
          direct_answer: true,
          payload,
        },
        env,
      ),
    ).toBe(true);

    expect(
      readFileSync(path, "utf8")
        .trim()
        .split("\n")
        .map((line) => JSON.parse(line)),
    ).toEqual([
      { event: "rag_started" },
      { event: "rag_completed", direct_answer: true, payload },
    ]);
  });

  it("silently refuses absent, insecure, or symlinked progress paths", () => {
    expect(emitRagProgress({ event: "rag_started" }, {})).toBe(false);

    const insecure = progressFile();
    chmodSync(insecure.path, 0o644);
    expect(emitRagProgress({ event: "rag_started" }, insecure.env)).toBe(false);
    expect(readFileSync(insecure.path, "utf8")).toBe("");

    const directory = mkdtempSync(
      join(tmpdir(), RAG_PROGRESS_DIRECTORY_PREFIX),
    );
    temporaryDirectories.push(directory);
    chmodSync(directory, 0o700);
    const target = join(directory, "target.jsonl");
    const link = join(directory, RAG_PROGRESS_FILE_NAME);
    writeFileSync(target, "", { mode: 0o600 });
    symlinkSync(target, link);
    expect(
      emitRagProgress(
        { event: "rag_started" },
        { [RAG_PROGRESS_PATH_ENV]: link },
      ),
    ).toBe(false);
    expect(readFileSync(target, "utf8")).toBe("");
  });
});

function progressFile(): {
  directory: string;
  env: Readonly<Record<string, string>>;
  path: string;
} {
  const directory = mkdtempSync(join(tmpdir(), RAG_PROGRESS_DIRECTORY_PREFIX));
  temporaryDirectories.push(directory);
  chmodSync(directory, 0o700);
  const path = join(directory, RAG_PROGRESS_FILE_NAME);
  writeFileSync(path, "", { mode: 0o600 });
  return {
    directory,
    env: { [RAG_PROGRESS_PATH_ENV]: path },
    path,
  };
}
