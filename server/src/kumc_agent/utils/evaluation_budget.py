"""Opt-in, cross-process API spending limit for isolated evaluation runs.

Reservations precede every request; unfinished/failed calls retain their full
reservation. Prices deliberately overestimate billing. No prompts or secrets
are written to the ledger. Production does not activate this guard.
"""
from __future__ import annotations

from contextlib import contextmanager
from decimal import Decimal, ROUND_CEILING
import fcntl
import hashlib
import json
import os
from pathlib import Path
import threading
from uuid import uuid4

import yaml

from kumc_agent.domain.cancellation import OperationCancelled


class EvaluationHalted(OperationCancelled):
    pass


_active: EvaluationBudget | None = None
_active_lock = threading.Lock()


def current_evaluation_budget() -> EvaluationBudget | None:
    # Worker threads must share the same limit, including retrieval prefetch.
    return _active


def text_token_ceiling(value: object) -> int:
    # Text-only requests: one token per UTF-8 byte plus framing overhead.
    return len(json.dumps(value, ensure_ascii=False).encode("utf-8")) + 2048


class EvaluationBudget:
    def __init__(self, config_path: Path, ledger_path: Path):
        self.config = yaml.safe_load(config_path.read_text())
        self.policy_hash = hashlib.sha256(config_path.read_bytes()).hexdigest()
        self.path = ledger_path.resolve()
        self.limit = int(Decimal(str(self.config["limit_usd"])) * 1_000_000_000)
        if self.limit <= 0:
            raise ValueError("Evaluation budget must be positive")
        self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        self._lock = threading.RLock()
        with self._transaction() as state:
            if state["policy_sha256"] != self.policy_hash or state["limit_nano_usd"] != self.limit:
                raise ValueError("Existing budget policy differs; do not reset or replace its ledger")

    @contextmanager
    def _transaction(self):
        with self._lock:
            fd = os.open(str(self.path) + ".lock", os.O_CREAT | os.O_RDWR, 0o600)
            with os.fdopen(fd, "a+") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                state = json.loads(self.path.read_text()) if self.path.exists() else {
                    "version": 1, "policy_sha256": self.policy_hash,
                    "limit_nano_usd": self.limit, "stop_reason": None, "calls": {},
                }
                try:
                    yield state
                finally:
                    temporary = self.path.with_name(self.path.name + "." + uuid4().hex + ".tmp")
                    fd = os.open(temporary, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
                    with os.fdopen(fd, "w") as out:
                        json.dump(state, out, ensure_ascii=False)
                        out.flush()
                        os.fsync(out.fileno())
                    os.replace(temporary, self.path)
                    fcntl.flock(lock, fcntl.LOCK_UN)

    def check(self) -> None:
        with self._transaction() as state:
            if state["stop_reason"]:
                raise EvaluationHalted(state["stop_reason"])

    def stop(self, reason: str) -> None:
        with self._transaction() as state:
            state["stop_reason"] = state["stop_reason"] or reason

    def _price(self, provider: str, model: str, input_tokens: int, output_tokens: int) -> int:
        rates = self.config["rates"].get(provider + "/" + model)
        if rates is None:
            raise EvaluationHalted("unpriced_or_disallowed_model:" + provider + "/" + model)
        if min(input_tokens, output_tokens) < 0:
            raise ValueError("Token counts cannot be negative")
        cost = (Decimal(str(rates["input_usd_per_million"])) * input_tokens
                + Decimal(str(rates["output_usd_per_million"])) * output_tokens) * 1000
        return int(cost.to_integral_value(rounding=ROUND_CEILING))

    def reserve(self, provider: str, model: str, input_tokens: int, output_tokens: int,
                *, extra_usd: str = "0") -> Reservation:
        extra = int((Decimal(extra_usd) * 1_000_000_000).to_integral_value(rounding=ROUND_CEILING))
        if extra < 0:
            raise ValueError("Extra charges cannot be negative")
        try:
            amount = self._price(provider, model, input_tokens, output_tokens) + extra
        except EvaluationHalted as exc:
            self.stop(str(exc))
            raise
        call_id = uuid4().hex
        with self._transaction() as state:
            if state["stop_reason"]:
                raise EvaluationHalted(state["stop_reason"])
            spent = sum(c["charged_nano_usd"] for c in state["calls"].values())
            if spent + amount > self.limit:
                state["stop_reason"] = "budget_reservation_would_exceed_limit"
                raise EvaluationHalted(state["stop_reason"])
            state["calls"][call_id] = {
                "provider": provider, "model": model, "state": "reserved",
                "input_token_ceiling": input_tokens, "output_token_ceiling": output_tokens,
                "reserved_nano_usd": amount, "charged_nano_usd": amount,
                "extra_nano_usd": extra,
            }
        return Reservation(self, call_id)

    def summary(self) -> dict:
        with self._transaction() as state:
            spent = sum(c["charged_nano_usd"] for c in state["calls"].values())
            return {"limit_usd": self.limit / 1e9, "accounted_upper_bound_usd": spent / 1e9,
                    "remaining_usd": max(0, self.limit - spent) / 1e9,
                    "calls": len(state["calls"]), "stop_reason": state["stop_reason"],
                    "ledger": str(self.path), "policy_sha256": self.policy_hash}


class Reservation:
    def __init__(self, budget: EvaluationBudget, call_id: str):
        self.budget, self.call_id = budget, call_id
        self.finished = False

    def finish(self, input_tokens: int | None = None, output_tokens: int | None = None) -> None:
        with self.budget._transaction() as state:
            call = state["calls"][self.call_id]
            if self.finished:
                return
            valid = (isinstance(input_tokens, int) and not isinstance(input_tokens, bool)
                     and isinstance(output_tokens, int) and not isinstance(output_tokens, bool)
                     and min(input_tokens, output_tokens) >= 0)
            if valid:
                amount = self.budget._price(call["provider"], call["model"], input_tokens, output_tokens) + call.get("extra_nano_usd", 0)
                call.update(input_tokens=input_tokens, output_tokens=output_tokens,
                            charged_nano_usd=amount, state="usage_accounted_at_ceiling_rates")
                if amount > call["reserved_nano_usd"]:
                    state["stop_reason"] = "usage_exceeded_reserved_ceiling"
            else:
                call["state"] = "full_reservation_accounted_usage_unavailable"
            self.finished = True
        self.budget.check()

    def fail(self, exc: BaseException) -> None:
        reason = str(exc).lower()
        quota = any(s in reason for s in ("insufficient_quota", "credit_balance_exhausted", "no credits remaining"))
        self.budget.stop("provider_credit_exhausted" if quota else "provider_error:" + type(exc).__name__)
        with self.budget._transaction() as state:
            state["calls"][self.call_id]["state"] = "failed_usage_accounted" if self.finished else "failed_full_reservation_accounted"
        self.finished = True


@contextmanager
def evaluation_budget_scope(budget: EvaluationBudget | None):
    global _active
    with _active_lock:
        if _active is not None:
            raise RuntimeError("Only one evaluation budget may be active in a process")
        _active = budget
    try:
        yield budget
    finally:
        with _active_lock:
            _active = None
