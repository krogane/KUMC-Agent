"""Managed launches use a synthetic index, a fake client and local sockets only."""
from __future__ import annotations

import asyncio
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, Mock, patch

import pytest

from kumc_agent import cli
from kumc_agent.frontends.discord import app, managed
from kumc_agent.runtime import managed as bridge


@pytest.fixture
def control():
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp).resolve() / "c"
        directory.mkdir(mode=0o700)
        yield directory


def arguments(directory, digest="a" * 64, instance="b" * 32):
    return ["--control-dir", str(directory), "--generation", "c" * 32,
            "--revision", "d" * 40, "--manifest", digest, "--instance", instance]


def refused(args):
    with pytest.raises(SystemExit) as exc:
        managed.main(args)
    assert exc.value.code not in (0, None)


def test_invalid_commands_never_fall_back_to_standard_launch(control, capsys):
    args = arguments(control)
    with patch.object(app, "main") as launch:
        refused(args[:-2])
        refused(args + args[-2:])
        refused(args[:-2] + ["--inst", "unused-value"])
        refused(args[:-1] + ["unused-value"])
        link = control.parent / "link"
        link.symlink_to(control)
        refused(arguments(link))
        refused(arguments(control.parent / "missing"))
        control.chmod(0o750)
        refused(args)
        control.chmod(0o700)
        stale = control / "control.sock"
        stale.touch()
        refused(args)
        assert stale.exists()
        launch.assert_not_called()
    assert "unused-value" not in capsys.readouterr().err


def test_lock_and_replay_survive_failed_launch(control):
    first = arguments(control)
    second = arguments(control, instance="e" * 32)

    def failed(*, maintenance):
        with patch.object(app, "main") as concurrent:
            refused(second)
            concurrent.assert_not_called()
        raise RuntimeError("synthetic failure")

    with patch.object(app, "main", side_effect=failed) as launch:
        refused(first)
        launch.assert_called_once()
    with patch.object(app, "main") as launch:
        refused(first)
        launch.assert_not_called()
        managed.main(second)
        gate = launch.call_args.kwargs["maintenance"]
        assert gate.seq == 0 and not gate.ready and not gate.accepting


@pytest.fixture
def service(control, monkeypatch):
    root = control.parent
    index = root / "index"
    release = index / "releases/trial"
    (release / "index").mkdir(parents=True)
    (release / "chunks").mkdir()
    for name in ("documents.jsonl", "chunks/chunks.jsonl"):
        (release / name).write_text("{}\n")
    meta = dict(snapshot_id="trial", schema_version=1, layout=dict(version=1))
    manifest = json.dumps(meta).encode()
    digest = hashlib.sha256(manifest).hexdigest()
    (release / "manifest.json").write_bytes(manifest)
    pointer = dict(snapshot_id="trial", release_path="releases/trial", manifest_sha256=digest)
    (index / "current.json").write_text(json.dumps(pointer))

    config = NS(
        base_dir=root, app=NS(index_dir=index, data_dir=root, log_level="INFO",
                             command_prefix="/ai", index_command_prefix="/ai build-index"),
        ops=NS(warmup_interval_minutes=0), scheduler=NS(),
        security=NS(maintenance_command_author_ids=[42]),
        rag=NS(history=NS(special_channel_names=[])),
        integrations=NS(discord=NS(bot_token="fixture"),
                        openclaw=NS(enabled=False, rag_worker_enabled=False)),
    )
    context = NS(config=config, warmup=Mock(), close=Mock(), rag_worker=None)
    context.warmup.execute.return_value = NS(completed=1, skipped=0, failed=0)
    svc = NS(args=arguments(control, digest), context=context, store=Mock(),
             started=[], jobs=[], events={}, script=AsyncMock(), path=control / "control.sock")

    class Client:
        user = NS(id=1)
        ws = NS(_keep_alive=NS(interval=40, latency=0.1, _last_ack=time.perf_counter(),
                               is_alive=lambda: True))

        def event(self, fn):
            svc.events[fn.__name__] = fn
            return fn

        def is_ready(self):
            return True

        def run(self, token, *, log_handler):
            svc.started.append("standard")
            asyncio.run(svc.script())

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            svc.closed = True

        async def start(self, token):
            svc.started.append("managed")
            await svc.script()

    def build(*, before_initialize):
        before_initialize(config)
        return context

    async def job(**kwargs):
        svc.jobs.append(1)
        await asyncio.Event().wait()

    def launch(*, maintenance):
        svc.gate = maintenance
        real_main(maintenance=maintenance)

    real_main = app.main
    monkeypatch.setattr(app, "main", launch)
    svc.standard = real_main
    discord = NS(Intents=NS(default=lambda: NS()), Client=lambda **kw: Client(),
                 InteractionType=NS(application_command=1))
    monkeypatch.setitem(sys.modules, "discord", discord)
    monkeypatch.setattr(app, "build_runtime_context", build)
    monkeypatch.setattr(app, "assert_kumc_runtime_ownership",
                        Mock(return_value=NS(checked_config_paths=[], checked_cron_paths=[])))
    monkeypatch.setattr(app, "configure_logging", Mock())
    monkeypatch.setattr(app, "default_execution_log_path", Mock())
    monkeypatch.setattr(app, "FileAutoIndexSchedulerStateStore", Mock(return_value=svc.store))
    monkeypatch.setattr(app, "AutoIndexScheduler", Mock(return_value=NS(run_forever=job)))
    schedule = NS(enabled=True, scheduled_time="", weekdays=(), catch_up_window_minutes=0)
    monkeypatch.setattr(app.AutoIndexSchedule, "from_config", Mock(return_value=schedule))
    return svc


def message():
    return NS(author=NS(id=2, bot=False), channel=NS(id=3, send=AsyncMock()),
              content="/ai build-index")


@pytest.mark.parametrize("command", ["app", "cli"])
def test_standard_launch_stays_direct(service, monkeypatch, command):
    async def script():
        await service.events["on_ready"]()
        await asyncio.sleep(0)
        msg = message()
        await service.events["on_message"](msg)
        msg.channel.send.assert_awaited_once()

    service.script = script
    monkeypatch.setattr(app, "main", service.standard)
    monkeypatch.setattr(sys, "argv", ["agent", "discord"])
    (cli.main if command == "cli" else app.main)()
    assert service.started == ["standard"] and service.jobs == [1]
    assert not service.path.exists()
    service.context.close.assert_called_once()


@pytest.mark.parametrize("fault", ["digest", "canary", "ownership"])
def test_refuse_before_client_start(service, fault):
    if fault == "digest":
        service.args[-3] = "0" * 64
    elif fault == "canary":
        path = service.context.config.base_dir / "configs/ops/search_canary.yaml"
        path.parent.mkdir(parents=True)
        path.touch()
    else:
        app.assert_kumc_runtime_ownership.side_effect = RuntimeError
    refused(service.args)
    assert not service.started and not service.path.exists()


@pytest.mark.parametrize("fault", ["disconnect", "warmup", "state", "early_stop", "socket"])
def test_managed_abort(service, fault):
    async def script():
        if fault == "disconnect":
            return
        if fault == "warmup":
            service.context.warmup.execute.side_effect = RuntimeError
        if fault == "state":
            service.store.validate.side_effect = RuntimeError
        await service.events["on_ready"]()
        if fault == "early_stop":
            service.gate._terminate()
        if fault == "socket":
            service.path.chmod(0o660)
        await asyncio.sleep(3)

    service.script = script
    refused(service.args)
    assert service.started == ["managed"] and service.closed and not service.jobs
    assert not service.gate.accepting
    assert service.gate.failed == (fault in ("state", "warmup", "socket"))
    service.context.close.assert_called_once()


async def request(gate, op):
    req = dict(op=op, instance=gate.instance, generation=gate.generation,
               revision=gate.revision, seq=gate.seq + 1)
    reader, writer = await asyncio.open_unix_connection(str(gate.path))
    try:
        writer.write(json.dumps(req).encode() + b"\n")
        return json.loads(await asyncio.wait_for(reader.readline(), 2))
    finally:
        writer.close()
        await writer.wait_closed()


def test_release_drain_and_shutdown(service):
    async def script():
        gate = service.gate
        await service.events["on_ready"]()
        await service.events["on_ready"]()
        service.context.warmup.execute.assert_called_once()
        msg = message()
        await service.events["on_message"](msg)
        assert not service.jobs and not msg.channel.send.await_count
        now = time.monotonic()
        clock = NS(monotonic=lambda: now, perf_counter=time.perf_counter)
        with patch.object(bridge, "time", clock):
            for _ in range(3):
                assert (await request(gate, "observe"))["ingress_closed"]
                now += 10
            with patch.object(gate, "status", side_effect=RuntimeError):
                assert (await request(gate, "observe")) == {"refused": True}
            assert not gate._verified
            for _ in range(3):
                now += 10
                gate.last_turn = now
                assert (await request(gate, "observe"))["jobs_parked"]
            with patch.object(gate, "status", wraps=gate.status) as status:
                assert not (await request(gate, "release"))["ingress_closed"]
                status.assert_called_once()
        await service.events["on_message"](msg)
        assert (await request(gate, "drain"))["drained"]
        await service.events["on_message"](msg)
        msg.channel.send.assert_awaited_once()
        gate._terminate()
        await asyncio.Event().wait()

    service.script = script
    managed.main(service.args)
    assert service.closed and not service.path.exists() and service.jobs == [1]


def test_signal_closes_admission_synchronously(service):
    async def script():
        gate = service.gate
        await service.events["on_ready"]()
        now = time.monotonic()
        gate._verified = [now - 20, now - 10, now]
        assert not (await request(gate, "release"))["ingress_closed"]
        gate._terminate()
        service.admitted_after_stop = gate.accepting
        try:
            await gate.dispatch(dict(op="release", generation=gate.generation, revision=gate.revision,
                                     instance=gate.instance, seq=2))
        except RuntimeError:
            service.refused = True
        await asyncio.Event().wait()

    service.script = script
    refused(service.args)
    assert not service.admitted_after_stop and service.refused and service.gate.seq == 1


def test_lost_ack_never_sends_a_contradictory_refusal(control):
    gate = bridge.ManagedGate(control, "d" * 40, "c" * 32, "b" * 32, "a" * 64)
    writer = Mock()
    writer.drain = AsyncMock(side_effect=ConnectionError)
    answer = {"ingress_closed": False}
    with patch.object(gate, "_request", return_value=answer):
        asyncio.run(gate._handle(Mock(), writer))
    writer.write.assert_called_once()
    assert json.loads(writer.write.call_args.args[0]) == answer
    writer.close.assert_called_once()
