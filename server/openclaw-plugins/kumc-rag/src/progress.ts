import {
  closeSync,
  constants as fsConstants,
  lstatSync,
  openSync,
  realpathSync,
  writeSync,
} from "node:fs";
import { tmpdir } from "node:os";
import { basename, dirname, isAbsolute } from "node:path";

import type { RagToolPayload } from "./protocol.js";

export const RAG_PROGRESS_PATH_ENV = "KUMC_OPENCLAW_RAG_PROGRESS_PATH";
export const RAG_PROGRESS_FILE_NAME = "progress.jsonl";
export const RAG_PROGRESS_DIRECTORY_PREFIX = "kumc-openclaw-rag-progress-";

type Environment = Readonly<Record<string, string | undefined>>;

export type RagProgressRecord =
  | Readonly<{ event: "rag_started" }>
  | Readonly<{
      event: "rag_completed";
      direct_answer?: true;
      payload?: RagToolPayload;
    }>;

export function emitRagProgress(
  record: RagProgressRecord,
  env: Environment = process.env,
): boolean {
  const rawPath = String(env[RAG_PROGRESS_PATH_ENV] ?? "").trim();
  if (!rawPath) {
    return false;
  }
  let descriptor: number | undefined;
  try {
    if (!isAbsolute(rawPath)) {
      return false;
    }
    const tempRoot = realpathSync(tmpdir());
    const parent = realpathSync(dirname(rawPath));
    const file = realpathSync(rawPath);
    const parentStat = lstatSync(parent);
    const fileStat = lstatSync(rawPath);
    if (
      dirname(file) !== parent ||
      dirname(parent) !== tempRoot ||
      !basename(parent).startsWith(RAG_PROGRESS_DIRECTORY_PREFIX) ||
      basename(file) !== RAG_PROGRESS_FILE_NAME ||
      !parentStat.isDirectory() ||
      !fileStat.isFile() ||
      (parentStat.mode & 0o077) !== 0 ||
      (fileStat.mode & 0o177) !== 0
    ) {
      return false;
    }
    const currentUid = process.getuid?.();
    if (
      currentUid !== undefined &&
      (parentStat.uid !== currentUid || fileStat.uid !== currentUid)
    ) {
      return false;
    }
    descriptor = openSync(
      file,
      fsConstants.O_WRONLY | fsConstants.O_APPEND | fsConstants.O_NOFOLLOW,
    );
    writeSync(descriptor, `${JSON.stringify(record)}\n`, undefined, "utf8");
    return true;
  } catch {
    return false;
  } finally {
    if (descriptor !== undefined) {
      closeSync(descriptor);
    }
  }
}
