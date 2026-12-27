from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from kumc_agent.domain.models.answer import Answer
from kumc_agent.domain.cancellation import CancellationToken, OperationCancelled
from kumc_agent.domain.models.retrieval import AccessContext
from kumc_agent.domain.models.routing import RoutingDecision
from kumc_agent.features.rag.config import (
    RagConfig,
    RagGenerationSettings,
)
from kumc_agent.features.rag.service import RagService
from kumc_agent.infra.openclaw.client import OpenClawFailure, OpenClawResponse
from kumc_agent.usecases.chat.answer import ChatAnswerUsecase
from kumc_agent.usecases.chat.entry import ChatEntryRequest, ChatEntryUsecase


_TEST_ACCESS = AccessContext.trusted_local(principal="test")


class _HistoryRecordingRouter:
    def __init__(self) -> None:
        self.histories = []

    def route(self, query, *, question_author, history):  # noqa: ANN001, ARG002
        self.histories.append(list(history or []))
        return RoutingDecision(target_model="no_rag")


class _HistoryRecordingGeneration:
    def __init__(self) -> None:
        self.histories = []

    def generate_no_rag(self, *, query, history, **kwargs):  # noqa: ANN001, ANN003
        self.histories.append(list(history or []))
        return Answer(text=f"回答:{query}", route="no_rag")


class _UnexpectedRouter:
    def route(self, query, *, question_author, history):  # noqa: ANN001, ARG002
        raise AssertionError("fast mode must not invoke the routing API")


class _CancellationAwareRouter:
    def route(
        self,
        query,
        *,
        question_author,
        history,
        cancel_token,
    ):  # noqa: ANN001, ARG002
        cancel_token.raise_if_cancelled()
        return RoutingDecision(target_model="no_rag")


class _CancellingGeneration:
    def generate_no_rag(self, *, cancel_token, **kwargs):  # noqa: ANN001, ANN003
        _ = kwargs
        cancel_token.cancel()
        return Answer(text="late answer", route="no_rag")


class _AlwaysFailingOpenClawClient:
    enabled = True

    def run_turn(self, *, query, session_id, user_context):  # noqa: ANN001, ARG002
        return OpenClawResponse(
            ok=False,
            failure=OpenClawFailure(reason="command_not_found"),
        )


def _rag_config() -> RagConfig:
    generation = RagGenerationSettings(
        provider="test",
        temperature=0.0,
        max_output_tokens=128,
        prompt_name="test",
    )
    return RagConfig(
        top_k=1,
        dense_top_k=1,
        sparse_top_k=1,
        sparse_initial_sparse_top_k=1,
        rerank_pool_size=1,
        rrf_k=60,
        dense_rrf_weight=1.0,
        sparse_rrf_weight=1.0,
        mmr_lambda=0.5,
        recency_weight_soft=0.0,
        recency_weight_hard=0.0,
        recency_half_life_days=30.0,
        source_max_count=1,
        recency_mode="off",
        rag_generation=generation,
        no_rag_generation=generation,
        refusal_generation=generation,
        history_enabled=True,
        history_max_turns=3,
        prompt_default_turns=3,
        prompt_additional_turns=3,
    )


class RagHistoryRegressionTests(unittest.TestCase):
    def test_cancelled_answer_is_not_recorded_in_history(self) -> None:
        service = RagService(
            config=_rag_config(),
            router=_CancellationAwareRouter(),  # type: ignore[arg-type]
            retrieval=object(),  # type: ignore[arg-type]
            generation=_CancellingGeneration(),  # type: ignore[arg-type]
            reranker=None,
        )
        token = CancellationToken()

        with self.assertRaises(OperationCancelled):
            service.answer(
                query="中止される質問",
                access_context=_TEST_ACCESS,
                history_scope="guild:1",
                cancel_token=token,
            )

        self.assertEqual(
            service._history_for_prompt(  # noqa: SLF001
                limit=3,
                include_sources=True,
                history_scope="guild:1",
            ),
            [],
        )

    def test_fast_mode_skips_routing_and_uses_fixed_rag_decision(self) -> None:
        generation = _HistoryRecordingGeneration()
        service = RagService(
            config=_rag_config(),
            router=_UnexpectedRouter(),  # type: ignore[arg-type]
            retrieval=object(),  # type: ignore[arg-type]
            generation=generation,  # type: ignore[arg-type]
            reranker=None,
        )
        service._retrieve_chunks = lambda **_: []  # type: ignore[method-assign]  # noqa: SLF001

        answer = service.answer(
            query="住所を教えて",
            access_context=_TEST_ACCESS,
            force_fast_mode=True,
            disable_history=True,
        )

        self.assertIn("回答:住所を教えて", answer.text)
        self.assertEqual(answer.route, "no_rag")
        self.assertEqual(answer.sources, [])
        self.assertEqual(
            answer.metadata["routing_decision"]["target_model"],
            "rag",
        )
        self.assertTrue(answer.metadata["fast_mode"])

    def test_direct_rag_second_turn_receives_first_turn_history(self) -> None:
        router = _HistoryRecordingRouter()
        generation = _HistoryRecordingGeneration()
        service = RagService(
            config=_rag_config(),
            router=router,  # type: ignore[arg-type]
            retrieval=object(),  # type: ignore[arg-type]
            generation=generation,  # type: ignore[arg-type]
            reranker=None,
        )

        first = service.answer(
            query="新歓はいつ？",
            access_context=_TEST_ACCESS,
            history_scope="guild:1",
        )
        second = service.answer(
            query="場所は？",
            access_context=_TEST_ACCESS,
            history_scope="guild:1",
        )
        service.answer(
            query="別件",
            access_context=_TEST_ACCESS,
            history_scope="guild:2",
        )

        expected_history = [("新歓はいつ？", "回答:新歓はいつ？", [])]
        self.assertEqual(first.text, "回答:新歓はいつ？")
        self.assertEqual(second.text, "回答:場所は？")
        self.assertEqual(router.histories[0], [])
        self.assertEqual(router.histories[1], expected_history)
        self.assertEqual(generation.histories[1], expected_history)
        self.assertEqual(router.histories[2], [])

    def test_two_openclaw_failures_preserve_local_rag_history(self) -> None:
        router = _HistoryRecordingRouter()
        generation = _HistoryRecordingGeneration()
        service = RagService(
            config=_rag_config(),
            router=router,  # type: ignore[arg-type]
            retrieval=object(),  # type: ignore[arg-type]
            generation=generation,  # type: ignore[arg-type]
            reranker=None,
        )
        entry = ChatEntryUsecase(
            chat_usecase=ChatAnswerUsecase(rag_service=service),
            openclaw_client=_AlwaysFailingOpenClawClient(),  # type: ignore[arg-type]
        )

        first = entry.execute(
            ChatEntryRequest(
                query="新歓はいつ？",
                access_context=_TEST_ACCESS,
                history_scope="guild:1",
            )
        )
        second = entry.execute(
            ChatEntryRequest(
                query="場所は？",
                access_context=_TEST_ACCESS,
                history_scope="guild:1",
            )
        )

        expected_history = [("新歓はいつ？", "回答:新歓はいつ？", [])]
        self.assertTrue(first.metadata.get("openclaw_fallback"))
        self.assertTrue(second.metadata.get("openclaw_fallback"))
        self.assertEqual(router.histories[0], [])
        self.assertEqual(router.histories[1], expected_history)
        self.assertEqual(generation.histories[1], expected_history)


if __name__ == "__main__":
    unittest.main()
