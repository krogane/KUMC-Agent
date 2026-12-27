from __future__ import annotations

from kumc_agent.domain.models.retrieval import AccessContext
from kumc_agent.runtime.context import RuntimeContext
from kumc_agent.usecases.chat.entry import ChatEntryRequest


def run_repl(context: RuntimeContext) -> None:
    print("Enter a query. Type 'exit' or 'quit' to finish.")
    heavy_prefix = str(
        getattr(getattr(context.config, "heavy", None), "command_prefix", "/heavy")
        or "/heavy"
    ).strip()
    while True:
        try:
            query = input("> ").strip()
        except EOFError:
            print()
            break

        if not query:
            continue
        if query.lower() in {"exit", "quit"}:
            break

        force_heavy_mode = False
        lowered = query.lower()
        lowered_heavy_prefix = heavy_prefix.lower()
        if lowered == lowered_heavy_prefix:
            query = ""
            force_heavy_mode = True
        elif (
            lowered.startswith(lowered_heavy_prefix)
            and len(query) > len(heavy_prefix)
            and query[len(heavy_prefix)].isspace()
        ):
            query = query[len(heavy_prefix) :].strip()
            force_heavy_mode = True

        answer = context.chat_entry.execute(
            ChatEntryRequest(
                query=query,
                access_context=AccessContext.trusted_local(principal="local-repl"),
                force_heavy_mode=force_heavy_mode,
            )
        )
        print(answer.text)
