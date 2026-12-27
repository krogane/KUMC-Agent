import { once } from "node:events";
import { chmodSync, mkdtempSync, rmSync } from "node:fs";
import { createServer, type Server, type Socket } from "node:net";
import { tmpdir } from "node:os";
import { join } from "node:path";

import {
  RAG_DIRECT_ANSWER_ENABLED_ENV,
  RAG_WORKER_CAPABILITY_ENV,
  RAG_WORKER_SOCKET_ENV,
  RAG_WORKER_TIMEOUT_ENV,
  SOCKET_DIRECTORY_PREFIX,
  SOCKET_FILE_NAME,
} from "../protocol.js";

export type FakeWorkerResponse = Record<string, unknown> | string | undefined;

export type FakeWorker = Readonly<{
  capability: string;
  directory: string;
  env: Readonly<Record<string, string>>;
  requests: Record<string, unknown>[];
  socketPath: string;
  close: () => Promise<void>;
}>;

export async function startFakeWorker(
  handler: (
    request: Record<string, unknown>,
    socket: Socket,
  ) => FakeWorkerResponse | Promise<FakeWorkerResponse>,
  options: Readonly<{
    capability?: string;
    directAnswerEnabled?: boolean;
    timeoutSeconds?: string;
  }> = {},
): Promise<FakeWorker> {
  const directory = mkdtempSync(join(tmpdir(), SOCKET_DIRECTORY_PREFIX));
  chmodSync(directory, 0o700);
  const socketPath = join(directory, SOCKET_FILE_NAME);
  const capability = options.capability ?? "one-shot-test-capability";
  const requests: Record<string, unknown>[] = [];
  const activeSockets = new Set<Socket>();
  const server: Server = createServer({ allowHalfOpen: true }, (socket) => {
    activeSockets.add(socket);
    socket.once("close", () => activeSockets.delete(socket));
    let requestBytes = Buffer.alloc(0);
    socket.on("data", (chunk: Buffer) => {
      requestBytes = Buffer.concat([requestBytes, chunk]);
    });
    socket.once("end", () => {
      const line = requestBytes.toString("utf8").trim();
      const request = JSON.parse(line) as Record<string, unknown>;
      requests.push(request);
      void Promise.resolve(handler(request, socket)).then((response) => {
        if (response === undefined || socket.destroyed) {
          return;
        }
        if (typeof response === "string") {
          socket.end(response);
          return;
        }
        socket.end(`${JSON.stringify(response)}\n`);
      });
    });
  });
  server.listen(socketPath);
  await once(server, "listening");
  chmodSync(socketPath, 0o600);

  const env: Record<string, string> = {
    [RAG_WORKER_SOCKET_ENV]: socketPath,
    [RAG_WORKER_CAPABILITY_ENV]: capability,
    [RAG_WORKER_TIMEOUT_ENV]: options.timeoutSeconds ?? "2",
  };
  if (options.directAnswerEnabled) {
    env[RAG_DIRECT_ANSWER_ENABLED_ENV] = "1";
  }

  return {
    capability,
    directory,
    env,
    requests,
    socketPath,
    async close() {
      for (const socket of activeSockets) {
        socket.destroy();
      }
      if (server.listening) {
        server.close();
        await once(server, "close");
      }
      rmSync(directory, { recursive: true, force: true });
    },
  };
}

export function validWorkerPayload(
  answer = "worker answer",
): Record<string, unknown> {
  return {
    ok: true,
    payload: {
      answer,
      route: "rag",
      sources: [
        {
          id: "source-1",
          label: "Source One",
          uri: "https://example.invalid/source-1",
        },
      ],
      fast_mode: false,
      metadata: { reason: "retrieved" },
    },
    worker: {
      cache_state: "warm",
      snapshot_id: "snapshot-test",
      elapsed_seconds: 0.01,
    },
  };
}
