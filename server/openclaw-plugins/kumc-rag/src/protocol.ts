import { lstatSync, realpathSync } from "node:fs";
import { createConnection } from "node:net";
import { tmpdir } from "node:os";
import { basename, dirname, isAbsolute } from "node:path";

export const RAG_WORKER_SOCKET_ENV = "KUMC_OPENCLAW_RAG_WORKER_SOCKET";
export const RAG_WORKER_CAPABILITY_ENV =
  "KUMC_OPENCLAW_RAG_WORKER_CAPABILITY";
export const RAG_WORKER_TIMEOUT_ENV =
  "KUMC_OPENCLAW_RAG_WORKER_TIMEOUT_SECONDS";
export const RAG_DIRECT_ANSWER_ENABLED_ENV =
  "KUMC_OPENCLAW_RAG_DIRECT_ANSWER_ENABLED";

export const PROTOCOL_VERSION = 1;
export const SOCKET_DIRECTORY_PREFIX = "kumc-rag-worker-";
export const SOCKET_FILE_NAME = "worker.sock";
export const MAX_REQUEST_BYTES = 256 * 1024;
export const MAX_RESPONSE_BYTES = 8 * 1024 * 1024;
export const MAX_QUERY_CHARACTERS = 64 * 1024;

const SAFE_WORKER_ERROR_CODES = new Set([
  "cancelled",
  "empty_query",
  "execution_failed",
  "invalid_capability",
  "invalid_request",
  "missing_capability",
  "original_query_unavailable",
  "prefetch_cancel_timeout",
  "query_too_large",
  "request_timeout",
  "unsupported_version",
  "worker_error",
  "worker_overloaded",
  "worker_stopping",
  "worker_timeout",
]);

const SAFE_ERROR_MESSAGES: Readonly<Record<string, string>> = {
  cancelled: "The RAG worker request was cancelled.",
  empty_query: "The RAG query is empty.",
  execution_failed: "The RAG worker execution failed.",
  insecure_socket_path: "The RAG worker socket permissions are invalid.",
  invalid_capability: "The RAG worker capability is invalid or no longer usable.",
  invalid_message: "The RAG worker response framing is invalid.",
  invalid_request: "The RAG worker rejected the request.",
  invalid_response: "The RAG worker returned an invalid response.",
  invalid_socket_path: "The RAG worker socket path is invalid.",
  message_too_large: "The RAG worker message exceeds its size limit.",
  missing_capability: "The RAG worker capability is missing.",
  original_query_unavailable: "The prefetched original query is unavailable.",
  prefetch_cancel_timeout: "The prefetched RAG request did not stop in time.",
  query_too_large: "The RAG query exceeds its size limit.",
  request_timeout: "The RAG worker execution timed out.",
  unsupported_version: "The RAG worker protocol version is unsupported.",
  worker_environment_incomplete: "The RAG worker environment is incomplete.",
  worker_environment_invalid: "The RAG worker environment is invalid.",
  worker_error: "The RAG worker request failed.",
  worker_overloaded: "The RAG worker is temporarily overloaded.",
  worker_stopping: "The RAG worker is stopping.",
  worker_timeout: "The RAG worker request timed out.",
  worker_unavailable: "The RAG worker is unavailable.",
};

type Environment = Readonly<Record<string, string | undefined>>;

export type KumcRagToolInput =
  | Readonly<{ mode: "original" }>
  | Readonly<{
      mode: "rewritten";
      query: string;
      directAnswer?: boolean;
    }>;

export type RagSource = Readonly<{
  id: string;
  label: string;
  uri: string;
}>;

export type RagToolPayload = Readonly<{
  answer: string;
  route: string;
  sources: RagSource[];
  fast_mode: boolean;
  metadata: Readonly<{ reason?: string }>;
}>;

export type RagWorkerResult = Readonly<{
  payload: RagToolPayload;
  directAnswer: boolean;
}>;

export class RagWorkerPluginError extends Error {
  readonly code: string;

  constructor(code: string) {
    const normalized = Object.hasOwn(SAFE_ERROR_MESSAGES, code)
      ? code
      : "worker_error";
    super(SAFE_ERROR_MESSAGES[normalized]);
    this.name = "RagWorkerPluginError";
    this.code = normalized;
  }
}

export async function requestRagWorker(
  input: KumcRagToolInput,
  options: Readonly<{
    env?: Environment;
    signal?: AbortSignal;
  }> = {},
): Promise<RagWorkerResult> {
  const env = options.env ?? process.env;
  options.signal?.throwIfAborted();

  const socketPath = normalizeEnvironmentValue(env[RAG_WORKER_SOCKET_ENV]);
  const capability = normalizeEnvironmentValue(
    env[RAG_WORKER_CAPABILITY_ENV],
  );
  const rawTimeout = normalizeEnvironmentValue(env[RAG_WORKER_TIMEOUT_ENV]);
  if (!socketPath || !capability || !rawTimeout) {
    throw new RagWorkerPluginError("worker_environment_incomplete");
  }

  const timeoutSeconds = Number(rawTimeout);
  if (!Number.isFinite(timeoutSeconds) || timeoutSeconds < 1) {
    throw new RagWorkerPluginError("worker_environment_invalid");
  }

  validateWorkerSocketPath(socketPath);
  const directAnswerEnabled = isTruthy(env[RAG_DIRECT_ANSWER_ENABLED_ENV]);
  const request = buildWorkerRequest(input, capability, directAnswerEnabled);
  const encoded = Buffer.from(`${JSON.stringify(request)}\n`, "utf8");
  if (encoded.byteLength > MAX_REQUEST_BYTES) {
    throw new RagWorkerPluginError("message_too_large");
  }

  const response = await exchangeMessage({
    socketPath,
    encoded,
    timeoutMilliseconds: Math.ceil(timeoutSeconds * 1_000),
    signal: options.signal,
  });
  return {
    payload: extractPayload(response),
    directAnswer: request.direct_answer === true,
  };
}

function buildWorkerRequest(
  input: KumcRagToolInput,
  capability: string,
  directAnswerEnabled: boolean,
): {
  version: number;
  capability: string;
  query: string;
  direct_answer?: true;
  use_original_query?: true;
} {
  if (input.mode === "original") {
    return {
      version: PROTOCOL_VERSION,
      capability,
      query: "",
      ...(directAnswerEnabled ? { direct_answer: true as const } : {}),
      use_original_query: true,
    };
  }
  if (input.mode !== "rewritten") {
    throw new RagWorkerPluginError("invalid_request");
  }
  const query = String(input.query ?? "").trim();
  if (!query) {
    throw new RagWorkerPluginError("empty_query");
  }
  if (Array.from(query).length > MAX_QUERY_CHARACTERS) {
    throw new RagWorkerPluginError("query_too_large");
  }
  return {
    version: PROTOCOL_VERSION,
    capability,
    query,
    ...(directAnswerEnabled && input.directAnswer === true
      ? { direct_answer: true as const }
      : {}),
  };
}

export function validateWorkerSocketPath(socketPath: string): void {
  if (!isAbsolute(socketPath)) {
    throw new RagWorkerPluginError("invalid_socket_path");
  }
  try {
    const tempRoot = realpathSync(tmpdir());
    const parent = realpathSync(dirname(socketPath));
    const parentStat = lstatSync(parent);
    const socketStat = lstatSync(socketPath);
    if (
      dirname(parent) !== tempRoot ||
      !basename(parent).startsWith(SOCKET_DIRECTORY_PREFIX) ||
      basename(socketPath) !== SOCKET_FILE_NAME
    ) {
      throw new RagWorkerPluginError("invalid_socket_path");
    }
    if (!parentStat.isDirectory() || !socketStat.isSocket()) {
      throw new RagWorkerPluginError("invalid_socket_path");
    }
    if ((parentStat.mode & 0o077) !== 0 || (socketStat.mode & 0o177) !== 0) {
      throw new RagWorkerPluginError("insecure_socket_path");
    }
    const currentUid = process.getuid?.();
    if (
      currentUid !== undefined &&
      (parentStat.uid !== currentUid || socketStat.uid !== currentUid)
    ) {
      throw new RagWorkerPluginError("insecure_socket_path");
    }
  } catch (error) {
    if (error instanceof RagWorkerPluginError) {
      throw error;
    }
    throw new RagWorkerPluginError("invalid_socket_path");
  }
}

async function exchangeMessage(params: Readonly<{
  socketPath: string;
  encoded: Buffer;
  timeoutMilliseconds: number;
  signal?: AbortSignal;
}>): Promise<Record<string, unknown>> {
  if (params.signal?.aborted) {
    throw new RagWorkerPluginError("cancelled");
  }
  return await new Promise<Record<string, unknown>>((resolvePromise, rejectPromise) => {
    const socket = createConnection({ path: params.socketPath });
    let settled = false;
    let response = Buffer.alloc(0);

    const cleanup = (): void => {
      params.signal?.removeEventListener("abort", onAbort);
      socket.setTimeout(0);
    };
    const rejectWith = (code: string): void => {
      if (settled) {
        return;
      }
      settled = true;
      cleanup();
      socket.destroy();
      rejectPromise(new RagWorkerPluginError(code));
    };
    const resolveWith = (value: Record<string, unknown>): void => {
      if (settled) {
        return;
      }
      settled = true;
      cleanup();
      socket.destroy();
      resolvePromise(value);
    };
    const onAbort = (): void => rejectWith("cancelled");

    params.signal?.addEventListener("abort", onAbort, { once: true });
    socket.setTimeout(params.timeoutMilliseconds, () =>
      rejectWith("worker_timeout"),
    );
    socket.once("connect", () => socket.end(params.encoded));
    socket.on("data", (chunk: Buffer) => {
      if (settled) {
        return;
      }
      response = Buffer.concat([response, chunk]);
      if (response.byteLength > MAX_RESPONSE_BYTES) {
        rejectWith("message_too_large");
        return;
      }
      if (response.includes(0x0a)) {
        try {
          resolveWith(parseResponseMessage(response));
        } catch (error) {
          rejectWith(
            error instanceof RagWorkerPluginError ? error.code : "invalid_message",
          );
        }
      }
    });
    socket.once("end", () => {
      if (!settled) {
        rejectWith("invalid_message");
      }
    });
    socket.once("error", () => rejectWith("worker_unavailable"));
  });
}

function parseResponseMessage(buffer: Buffer): Record<string, unknown> {
  const newline = buffer.indexOf(0x0a);
  if (newline < 0) {
    throw new RagWorkerPluginError("invalid_message");
  }
  const remainder = buffer.subarray(newline + 1).toString("utf8");
  if (remainder.trim()) {
    throw new RagWorkerPluginError("invalid_message");
  }
  let decoded: unknown;
  try {
    decoded = JSON.parse(buffer.subarray(0, newline).toString("utf8"));
  } catch {
    throw new RagWorkerPluginError("invalid_message");
  }
  if (!isRecord(decoded)) {
    throw new RagWorkerPluginError("invalid_message");
  }
  return decoded;
}

function extractPayload(response: Record<string, unknown>): RagToolPayload {
  if (response.ok !== true) {
    const workerError = isRecord(response.error) ? response.error.code : undefined;
    const code =
      typeof workerError === "string" && SAFE_WORKER_ERROR_CODES.has(workerError)
        ? workerError
        : "worker_error";
    throw new RagWorkerPluginError(code);
  }
  const payload = response.payload;
  if (!isRecord(payload) || !hasExactKeys(payload, [
    "answer",
    "fast_mode",
    "metadata",
    "route",
    "sources",
  ])) {
    throw new RagWorkerPluginError("invalid_response");
  }
  if (
    typeof payload.answer !== "string" ||
    typeof payload.route !== "string" ||
    typeof payload.fast_mode !== "boolean" ||
    !Array.isArray(payload.sources) ||
    !isRecord(payload.metadata)
  ) {
    throw new RagWorkerPluginError("invalid_response");
  }

  const sources = payload.sources.map((source): RagSource => {
    if (
      !isRecord(source) ||
      !hasExactKeys(source, ["id", "label", "uri"]) ||
      typeof source.id !== "string" ||
      typeof source.label !== "string" ||
      typeof source.uri !== "string"
    ) {
      throw new RagWorkerPluginError("invalid_response");
    }
    return { id: source.id, label: source.label, uri: source.uri };
  });

  if (
    !Object.keys(payload.metadata).every((key) => key === "reason") ||
    (payload.metadata.reason !== undefined &&
      typeof payload.metadata.reason !== "string")
  ) {
    throw new RagWorkerPluginError("invalid_response");
  }
  return {
    answer: payload.answer,
    route: payload.route,
    sources,
    fast_mode: payload.fast_mode,
    metadata:
      typeof payload.metadata.reason === "string"
        ? { reason: payload.metadata.reason }
        : {},
  };
}

function normalizeEnvironmentValue(value: string | undefined): string {
  return String(value ?? "").trim();
}

function isTruthy(value: string | undefined): boolean {
  return new Set(["1", "true", "yes", "on"]).has(
    String(value ?? "").trim().toLowerCase(),
  );
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function hasExactKeys(
  value: Record<string, unknown>,
  expected: readonly string[],
): boolean {
  const actual = Object.keys(value).sort();
  return (
    actual.length === expected.length &&
    [...expected].sort().every((key, index) => actual[index] === key)
  );
}
