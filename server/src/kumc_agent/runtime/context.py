from __future__ import annotations

from dataclasses import dataclass

from kumc_agent.config.schema import RuntimeConfig
from kumc_agent.infra.openclaw.rag_worker import OpenClawRagWorker
from kumc_agent.usecases.chat.answer import ChatAnswerUsecase
from kumc_agent.usecases.chat.entry import ChatEntryUsecase
from kumc_agent.usecases.chat.route import ChatRouteUsecase
from kumc_agent.usecases.eval.ragas import EvaluateRagasUsecase
from kumc_agent.usecases.indexing.build import BuildIndexUsecase
from kumc_agent.usecases.indexing.rollback import RollbackIndexUsecase
from kumc_agent.usecases.indexing.update import UpdateIndexUsecase
from kumc_agent.usecases.warmup.run import WarmupUsecase


@dataclass(frozen=True)
class RuntimeContext:
    config: RuntimeConfig
    chat_answer: ChatAnswerUsecase
    chat_entry: ChatEntryUsecase
    chat_route: ChatRouteUsecase
    warmup: WarmupUsecase
    build_index: BuildIndexUsecase
    update_index: UpdateIndexUsecase
    rollback_index: RollbackIndexUsecase
    eval_ragas: EvaluateRagasUsecase
    rag_worker: OpenClawRagWorker | None

    def close(self) -> None:
        if self.rag_worker is not None:
            self.rag_worker.stop()
