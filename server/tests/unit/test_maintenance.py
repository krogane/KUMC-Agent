from __future__ import annotations

import asyncio
from datetime import datetime
import json
from pathlib import Path
import sys
import tempfile
import threading
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, Mock, patch
from zoneinfo import ZoneInfo

import pytest

from kumc_agent.runtime.maintenance import MaintenanceGate
from kumc_agent.features.scheduling.auto_index import (
    AutoIndexExecutionResult, AutoIndexSchedule, AutoIndexScheduler,
    FileAutoIndexSchedulerStateStore,
)
from kumc_agent.frontends.discord import app


def test_cancelled_waiter_does_not_hide_thread():
    async def scenario():
        gate = MaintenanceGate()
        gate.activate()
        start, finish = threading.Event(), threading.Event()

        def blocked():
            start.set()
            finish.wait(2)

        t = asyncio.create_task(gate.offload(blocked))
        try:
            assert await asyncio.to_thread(start.wait, 1)
            t.cancel()
            with pytest.raises(asyncio.CancelledError):
                await t
            assert not await gate.drain(0.01)
            assert gate.pending == 1
        finally:
            finish.set()
        assert await gate.drain(1)
        with pytest.raises(RuntimeError):
            gate.activate()
    asyncio.run(scenario())


def test_shutdown_while_waiting_for_activation():
    async def scenario():
        gate = MaintenanceGate()
        pending = asyncio.create_task(gate.wait_for_activation())
        await asyncio.sleep(0)
        assert await gate.drain(1)
        assert not await pending
    asyncio.run(scenario())


def test_cannot_start_child_on_closed_idle_gate():
    gate = MaintenanceGate()
    gate.close()
    with pytest.raises(RuntimeError):
        gate.spawn(asyncio.sleep(0))


@pytest.mark.parametrize("admitted", [False, True])
def test_scheduler_drain_owns_claim_until_mark_finished(admitted, tmp_path):
    class Done(Exception):
        pass

    async def scenario():
        gate = MaintenanceGate()
        gate.activate()
        if not admitted:
            gate.close()
        state = tmp_path / "test.json"
        calls = []

        async def execute():
            calls.append(1)
            assert gate.pending == 1
            gate.close()
            assert not await gate.drain(0.001)
            return AutoIndexExecutionResult.success()

        async def interrupt(seconds):
            raise Done()

        scheduler = AutoIndexScheduler(
            schedule=AutoIndexSchedule(enabled=True, scheduled_time="06:00",
                                       weekdays=(0,), catch_up_window_minutes=360,
                                       retry_initial_delay_seconds=60, retry_max_delay_seconds=900,
                                       retry_backoff_multiplier=2.0),
            state_store=FileAutoIndexSchedulerStateStore(state), execute=execute,
            now=lambda: datetime(2026, 8, 3, 9, tzinfo=ZoneInfo("Asia/Tokyo")),
            sleep=interrupt)
        with pytest.raises(Done):
            await scheduler.run_forever(tick_guard=gate.admit)
        assert await gate.drain(1)
        if admitted:
            assert calls == [1]
            slot, = json.loads(state.read_text())["slots"].values()
            assert slot["status"] == "succeeded"
        else:
            assert calls == [] and not list(tmp_path.iterdir())
    asyncio.run(scenario())


@pytest.mark.parametrize("case", ["chat", "interaction", "warmup_fails", "standby", "late_child"])
def test_real_discord_entry_points_without_discord(case, tmp_path):
    gate = MaintenanceGate()
    events = {}
    context = NS(
        config=NS(app=NS(log_level="INFO", command_prefix="/ai", index_command_prefix="/ai build-index",
                         data_dir=tmp_path), ops=NS(warmup_interval_minutes=0),
                  rag=NS(history=NS(special_channel_names=[])), scheduler=NS(),
                  security=NS(maintenance_command_author_ids=[42]),
                  integrations=NS(discord=NS(bot_token="offline-fixture"))),
        warmup=Mock(), update_index=Mock(), close=Mock())
    context.warmup.execute.return_value = NS(completed=1, skipped=0, failed=int(case == "warmup_fails"))
    context.update_index.execute.return_value = NS(status="skipped", published=False, snapshot_id="test")
    store = Mock()
    author = NS(id=42, bot=False)
    channel = NS(id=123, send=AsyncMock())
    msg = NS(author=author, channel=channel, content="/ai build-index")

    async def delayed_response(*args, **kwargs):
        if case == "late_child":
            gate.close()
            assert gate.pending > 0
            await asyncio.sleep(0)

    response = NS(is_done=lambda: False, send_message=AsyncMock(side_effect=delayed_response))
    interaction = NS(type=1, user=author, response=response, channel=channel,
                     data={"name": "ai", "options": [{"name": "action", "value": "build-index"}]})

    async def script():
        ready = asyncio.create_task(events["on_ready"]())
        await asyncio.sleep(0)
        await events["on_message"](msg)
        await events["on_interaction"](interaction)
        store.validate.assert_not_called()
        channel.send.assert_not_awaited()
        response.send_message.assert_not_awaited()
        context.warmup.execute.assert_not_called()
        if case == "standby":
            gate.close()
            await ready
            store.validate.assert_not_called()
            return
        gate.activate()
        await events["on_message"](msg)
        context.update_index.execute.assert_not_called()
        await ready
        store.validate.assert_called_once()
        if case == "warmup_fails":
            assert not gate.accepting and gate.failed
            await events["on_message"](msg)
            context.update_index.execute.assert_not_called()
            return
        assert gate.ready
        if case == "chat":
            await events["on_message"](msg)
        else:
            await events["on_interaction"](interaction)
        assert gate.pending >= 1
        assert await gate.drain(2)
        context.update_index.execute.assert_called_once()
        await events["on_ready"]()
        await events["on_message"](msg)
        await events["on_interaction"](interaction)
        context.update_index.execute.assert_called_once()
        store.validate.assert_called_once()
        context.warmup.execute.assert_called_once()

    client = NS(user=NS(id=999), event=lambda fn: events.setdefault(fn.__name__, fn),
                run=lambda *args, **kwargs: asyncio.run(script()))
    mock_discord = NS(Intents=NS(default=lambda: NS()), Client=lambda **kw: client,
                      InteractionType=NS(application_command=1))
    with (patch.dict(sys.modules, {"discord": mock_discord}),
          patch.object(app, "build_runtime_context", return_value=context),
          patch.object(app, "FileAutoIndexSchedulerStateStore", return_value=store),
          patch.object(app.AutoIndexSchedule, "from_config",
                       return_value=NS(enabled=False, scheduled_time="", weekdays=(), catch_up_window_minutes=0))):
        app.main(maintenance=gate)
    context.close.assert_called_once()


def test_quiet_startup_still_requires_ownership_and_config():
    fake = NS(base_dir=Path(tempfile.gettempdir()), integrations=NS(discord=NS(bot_token="")))
    with patch.object(app, "assert_kumc_runtime_ownership") as own, patch.object(app, "configure_logging") as log:
        with pytest.raises(RuntimeError):
            app._check_discord_startup(fake, quiet=True)
        fake.integrations.discord.bot_token = "offline-fixture"
        app._check_discord_startup(fake, quiet=True)
        assert own.call_count == 2
        log.assert_not_called()


def test_caught_job_error_does_not_disable_discord():
    async def scenario():
        gate = MaintenanceGate()
        gate.activate()
        gate.mark_ready()

        @gate.ingress
        async def chat():
            return 7

        def cancelled():
            raise app.OperationCancelled("fixture")

        with pytest.raises(app.OperationCancelled):
            await gate.offload(cancelled)
        assert await chat() == 7
        assert await gate.drain(1)
    asyncio.run(scenario())


def test_other_request_cannot_start_during_drain():
    async def scenario():
        gate = MaintenanceGate()
        gate.activate()
        entered, release = asyncio.Event(), asyncio.Event()

        @gate.admit
        async def first():
            entered.set()
            await release.wait()
            await gate.spawn(asyncio.sleep(0))

        task = asyncio.create_task(first())
        await entered.wait()
        gate.close()
        with pytest.raises(RuntimeError):
            gate.spawn(asyncio.sleep(0))
        release.set()
        await task
        assert await gate.drain(1)
    asyncio.run(scenario())


@pytest.mark.parametrize("enabled,error", [(True, True), (True, False), (False, False)])
def test_lost_scheduler_prevents_readiness(enabled, error):
    async def scenario():
        gate = MaintenanceGate()
        gate.activate()
        gate.mark_ready()

        async def loop():
            if error:
                raise RuntimeError("simulated state store failure")

        task = gate.supervise(loop(), enabled=enabled)
        await asyncio.gather(task, return_exceptions=True)
        assert gate.failed == (enabled or error)
        assert gate.accepting == (not enabled and not error)
    asyncio.run(scenario())
