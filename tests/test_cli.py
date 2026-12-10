from __future__ import annotations

import asyncio
import subprocess
from typing import Any

import httpx
import pytest

from prefix_optimizer import cli


def test_cli_parser_defaults_and_overrides() -> None:
    parser = cli.build_parser()
    defaults = parser.parse_args([])
    assert defaults.mode == "test-all"
    assert defaults.model == "Qwen/Qwen3.5-0.8B"
    assert defaults.block_size == 16
    assert defaults.seed == 42
    assert defaults.log_dir is None

    custom = parser.parse_args(
        ["--mode", "proxy", "--block-size", "32", "--seed", "99", "--log-dir", "logs"]
    )
    assert custom.mode == "proxy"
    assert custom.block_size == 32
    assert custom.seed == 99
    assert custom.log_dir == "logs"


def test_run_test_all_flow_forwards_block_size_seed_and_waits_after_kill(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spawned_cmds: list[list[str]] = []
    spawned_envs: list[dict[str, str] | None] = []
    lifecycle_events: list[str] = []

    class _FakeProc:
        def __init__(self, pid: int) -> None:
            self.pid = pid
            self.returncode: int | None = None
            self._wait_calls = 0

        def poll(self) -> int | None:
            return self.returncode

        def terminate(self) -> None:
            lifecycle_events.append(f"terminate:{self.pid}")

        def wait(self, timeout: float | None = None) -> int:
            self._wait_calls += 1
            if self._wait_calls == 1:
                raise subprocess.TimeoutExpired(cmd="fake", timeout=timeout or 5)
            lifecycle_events.append(f"wait_after_kill:{self.pid}")
            self.returncode = 0
            return 0

        def kill(self) -> None:
            lifecycle_events.append(f"kill:{self.pid}")

    def _fake_popen(
        cmd: list[str],
        *,
        env: dict[str, str] | None = None,
        **_kwargs: Any,
    ) -> _FakeProc:
        spawned_cmds.append(cmd)
        spawned_envs.append(env)
        return _FakeProc(pid=100 + len(spawned_cmds))

    async def _fake_wait_for_port(*_args: Any, **_kwargs: Any) -> bool:
        return True

    async def _fake_benchmark_suite(**_kwargs: Any) -> dict[str, Any]:
        return {
            "baseline": [{"ttft": 0.1, "itl": 0.01, "total": 0.2}],
            "optimized": [{"ttft": 0.05, "itl": 0.01, "total": 0.15}],
            "optimized_metrics": {"after": {"prefix_cache_hit_rate": 0.8}},
        }

    class _FakeAsyncClient:
        def __init__(self, **_kwargs: Any) -> None:
            pass

        async def __aenter__(self) -> _FakeAsyncClient:
            return self

        async def __aexit__(self, *_args: Any) -> None:
            return None

        async def post(self, url: str) -> httpx.Response:
            return httpx.Response(200, request=httpx.Request("POST", url))

    monkeypatch.setattr(cli.subprocess, "Popen", _fake_popen)
    monkeypatch.setattr(cli, "wait_for_port", _fake_wait_for_port)
    monkeypatch.setattr(cli, "run_benchmark_suite", _fake_benchmark_suite)
    monkeypatch.setattr(cli.httpx, "AsyncClient", _FakeAsyncClient)
    monkeypatch.setattr(cli, "print_comparison_report", lambda *_args: None)

    args = cli.build_parser().parse_args(
        ["--mode", "test-all", "--num-queries", "2", "--block-size", "32", "--seed", "99"]
    )
    asyncio.run(cli.run_test_all_flow(args))

    assert len(spawned_cmds) == 2
    mock_cmd, proxy_cmd = spawned_cmds
    assert "--block-size" in mock_cmd
    assert mock_cmd[mock_cmd.index("--block-size") + 1] == "32"
    assert "--seed" in mock_cmd
    assert mock_cmd[mock_cmd.index("--seed") + 1] == "99"

    assert "--block-size" in proxy_cmd
    assert proxy_cmd[proxy_cmd.index("--block-size") + 1] == "32"
    assert spawned_envs[1] is not None
    assert spawned_envs[1]["DEFAULT_BLOCK_SIZE"] == "32"

    assert "kill:101" in lifecycle_events
    assert "wait_after_kill:101" in lifecycle_events
    assert lifecycle_events.index("kill:101") < lifecycle_events.index("wait_after_kill:101")


def test_cleanup_temp_dir_retries_on_permission_error(monkeypatch: pytest.MonkeyPatch) -> None:
    attempts = 0

    class _FakeTempDir:
        name = "fake-dir"

        def cleanup(self) -> None:
            nonlocal attempts
            attempts += 1
            if attempts < 3:
                raise PermissionError("locked by exiting child")

    monkeypatch.setattr(cli.time, "sleep", lambda _secs: None)
    cli._cleanup_temp_dir(_FakeTempDir())  # type: ignore[arg-type]
    assert attempts == 3
