from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import yaml

from kumc_agent.domain.cancellation import CancellationToken, OperationCancelled
from kumc_agent.infra.llm.openai_responses import OpenAIResponsesLLM, generate_openai_response
from kumc_agent.utils.evaluation_budget import EvaluationBudget, EvaluationHalted, evaluation_budget_scope


class EvaluationBudgetTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)
        self.config = self.base / "budget.yaml"
        self.config.write_text(yaml.safe_dump({"limit_usd": 0.01, "rates": {
            "openai/gpt-6-luna": {"input_usd_per_million": 1, "output_usd_per_million": 1},
        }}))
        self.path = self.base / "ledger.json"
        self.budget = EvaluationBudget(self.config, self.path)

    def test_pending_reservations_share_limit_across_instances_and_threads(self):
        other = EvaluationBudget(self.config, self.path)
        def reserve(budget):
            try:
                budget.reserve("openai", "gpt-6-luna", 6000, 0)
                return True
            except EvaluationHalted:
                return False
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(reserve, [self.budget, other]))
        self.assertEqual(sum(results), 1)
        self.assertEqual(other.summary()["accounted_upper_bound_usd"], 0.006)
        self.assertIn("exceed", other.summary()["stop_reason"])

    def test_usage_releases_only_unused_reservation_and_survives_restart(self):
        reservation = self.budget.reserve("openai", "gpt-6-luna", 5000, 1000)
        reservation.finish(1000, 100)
        reservation.finish(0, 0)
        other = EvaluationBudget(self.config, self.path)
        self.assertAlmostEqual(other.summary()["accounted_upper_bound_usd"], 0.0011)
        self.assertEqual(self.path.stat().st_mode & 0o777, 0o600)

    def test_unknown_usage_keeps_reservation(self):
        self.budget.reserve("openai", "gpt-6-luna", 1000, 500).finish()
        self.assertEqual(self.budget.summary()["accounted_upper_bound_usd"], 0.0015)

    def test_policy_change_cannot_reset_existing_ledger(self):
        self.budget.reserve("openai", "gpt-6-luna", 1000, 0)
        self.config.write_text(self.config.read_text().replace("0.01", "5.0"))
        with self.assertRaises(ValueError):
            EvaluationBudget(self.config, self.path)
        self.assertEqual(json.loads(self.path.read_text())["limit_nano_usd"], 10000000)

    def test_unapproved_model_is_blocked_before_api(self):
        client = MagicMock()
        with evaluation_budget_scope(self.budget), patch(
            "kumc_agent.infra.llm.openai_responses._openai_client", return_value=client
        ):
            with self.assertRaises(EvaluationHalted):
                generate_openai_response(api_key="test", model="gpt-6.1-sol", system_prompt="", user_prompt="q",
                                        max_output_tokens=10, reasoning_effort="low")
        client.with_options.return_value.responses.create.assert_not_called()

    def test_quota_error_cancels_run_instead_of_becoming_a_bad_answer(self):
        client = MagicMock()
        client.with_options.return_value.responses.create.side_effect = RuntimeError("credit_balance_exhausted")
        llm = OpenAIResponsesLLM(api_key="test", model="gpt-6-luna", reasoning_effort="none")
        with evaluation_budget_scope(self.budget), patch(
            "kumc_agent.infra.llm.openai_responses._openai_client", return_value=client
        ):
            for _ in range(2):
                with self.assertRaises(EvaluationHalted):
                    llm.generate(system_prompt="s", user_prompt="q", temperature=0, max_output_tokens=10)
        self.assertEqual(client.with_options.return_value.responses.create.call_count, 1)
        self.assertEqual(client.with_options.call_args.kwargs["max_retries"], 0)
        self.assertEqual(self.budget.summary()["stop_reason"], "provider_credit_exhausted")

    def test_stream_usage_is_accounted_once_including_reasoning_tokens(self):
        response = SimpleNamespace(status="completed", output_text="ok", usage=SimpleNamespace(input_tokens=100, output_tokens=20))
        client = MagicMock()
        client.with_options.return_value.responses.create.return_value = iter([
            SimpleNamespace(type="response.output_text.delta", delta="ok"),
            SimpleNamespace(type="response.completed", response=response),
        ])
        with evaluation_budget_scope(self.budget), patch(
            "kumc_agent.infra.llm.openai_responses._openai_client", return_value=client
        ):
            result = generate_openai_response(api_key="test", model="gpt-6-luna", system_prompt="", user_prompt="q",
                max_output_tokens=100, reasoning_effort="none", text_delta_callback=lambda _: None)
        self.assertEqual(result, "ok")
        self.assertEqual(self.budget.summary()["accounted_upper_bound_usd"], 0.00012)
        self.assertEqual(client.with_options.return_value.responses.create.call_args.kwargs["service_tier"], "default")

    def test_speculative_cancellation_keeps_full_charge_without_stopping_other_work(self):
        token = CancellationToken()
        def events():
            token.cancel()
            yield SimpleNamespace(type="response.output_text.delta", delta="unused")
        client = MagicMock()
        client.with_options.return_value.responses.create.return_value = events()
        with evaluation_budget_scope(self.budget), patch(
            "kumc_agent.infra.llm.openai_responses._openai_client", return_value=client
        ):
            with self.assertRaises(OperationCancelled) as caught:
                generate_openai_response(api_key="test", model="gpt-6-luna", system_prompt="", user_prompt="q",
                    max_output_tokens=100, reasoning_effort="none", cancel_token=token)
        self.assertNotIsInstance(caught.exception, EvaluationHalted)
        self.assertIsNone(self.budget.summary()["stop_reason"])
        call = next(iter(json.loads(self.path.read_text())["calls"].values()))
        self.assertEqual(call["charged_nano_usd"], call["reserved_nano_usd"])
        self.assertEqual(call["state"], "full_reservation_accounted_usage_unavailable")


if __name__ == "__main__":
    unittest.main()
