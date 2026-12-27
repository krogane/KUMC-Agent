import { Type } from "typebox";
import { defineToolPlugin } from "openclaw/plugin-sdk/tool-plugin";

import { emitRagProgress } from "./progress.js";
import {
  MAX_QUERY_CHARACTERS,
  requestRagWorker,
  type KumcRagToolInput,
  type RagToolPayload,
} from "./protocol.js";

type Environment = Readonly<Record<string, string | undefined>>;

export const kumcRagToolParameters = Type.Union([
  Type.Object(
    {
      mode: Type.Literal("original", {
        description: "Use the broker-prefetched original question unchanged.",
      }),
    },
    { additionalProperties: false },
  ),
  Type.Object(
    {
      mode: Type.Literal("rewritten", {
        description: "Replace the prefetch with one self-contained query.",
      }),
      query: Type.String({
        minLength: 1,
        maxLength: MAX_QUERY_CHARACTERS,
        pattern: "\\S",
        description:
          "A self-contained RAG query derived only from the current question and relevant conversation context.",
      }),
      directAnswer: Type.Optional(
        Type.Boolean({
          description:
            "Request direct adoption only when the RAG answer can be returned unchanged.",
        }),
      ),
    },
    { additionalProperties: false },
  ),
]);

export async function executeKumcRagQuery(
  input: KumcRagToolInput,
  options: Readonly<{
    env?: Environment;
    signal?: AbortSignal;
  }> = {},
): Promise<RagToolPayload> {
  const env = options.env ?? process.env;
  options.signal?.throwIfAborted();
  emitRagProgress({ event: "rag_started" }, env);
  const result = await requestRagWorker(input, {
    env,
    signal: options.signal,
  });
  emitRagProgress(
    result.directAnswer
      ? {
          event: "rag_completed",
          direct_answer: true,
          payload: result.payload,
        }
      : { event: "rag_completed" },
    env,
  );
  return result.payload;
}

export default defineToolPlugin({
  id: "kumc-rag",
  name: "KUMC RAG Worker",
  description:
    "Query the broker-owned KUMC RAG worker without exposing its capability to the model.",
  tools: (tool) => [
    tool({
      name: "kumc_rag_query",
      label: "KUMC RAG Query",
      description:
        "Query KUMC circle information through the authorized broker worker. Use original mode when the current question is already self-contained; use rewritten mode once when conversation context is required.",
      parameters: kumcRagToolParameters,
      async execute(input, _config, context) {
        return await executeKumcRagQuery(input, { signal: context.signal });
      },
    }),
  ],
});
