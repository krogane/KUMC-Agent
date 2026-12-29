"""Explicit managed Discord entry point. The standard commands never opt in.

Use a dedicated, persistent, owner-only directory shared by all managed starts
of one service. Each attempt requires a fresh instance ID. A leftover socket
or reused ID requires operator review. No credentials are accepted here.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import fcntl
import os
from pathlib import Path

from kumc_agent.runtime.managed import ManagedGate, require


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        # Do not echo arbitrary argument values.
        self.exit(2, "Invalid managed startup arguments. See --help.\n")


@contextmanager
def exclusive_start(gate: ManagedGate):
    directory = gate.path.parent
    fd = os.open(directory, os.O_RDONLY | os.O_NOFOLLOW | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        gate.check_directory()
        require(os.path.samestat(os.fstat(fd), gate.directory_id))
        require(not os.path.lexists(gate.path))
        # A process crash must not allow replay of the old command sequence.
        mark = os.open(
            "attempt-" + gate.instance,
            os.O_CREAT | os.O_WRONLY | os.O_EXCL | os.O_NOFOLLOW,
            0o400,
            dir_fd=fd,
        )
        try:
            os.fsync(mark)
        finally:
            os.close(mark)
        os.fsync(fd)
        yield
    finally:
        os.close(fd)


def main(argv=None):
    parser = _Parser(description=__doc__, allow_abbrev=False)
    for name, hint in (
        ("control-dir", "absolute path to a dedicated mode 0700 directory"),
        ("revision", "release commit (40 lowercase hex characters)"),
        ("generation", "generation ID (32 lowercase hex characters)"),
        ("instance", "new process ID (32 lowercase hex characters)"),
        ("manifest", "current index manifest SHA-256 (lowercase hex)"),
    ):
        parser.add_argument("--" + name, required=True, action="append", help=hint)
    args = vars(parser.parse_args(argv))
    if any(len(values) != 1 for values in args.values()):
        parser.error("duplicate")
    options = {key: values[0] for key, values in args.items()}
    try:
        gate = ManagedGate(Path(options.pop("control_dir")), **options)
        with exclusive_start(gate):
            from kumc_agent.frontends.discord.app import main as run_discord

            run_discord(maintenance=gate)
    except Exception:
        raise SystemExit("Managed Discord startup or supervision failed.") from None


if __name__ == "__main__":
    main()
