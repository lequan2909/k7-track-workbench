"""Đăng nhập lại Colab từ web: link Google từ CLI, chuyển mã vào stdin, chặn khi đang có job."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from thuyet_minh import colab_runner
from thuyet_minh.app import create_app
from thuyet_minh.colab_runner import ColabLogin

URL = "https://accounts.google.com/o/oauth2/auth?client_id=x&state=y"


@pytest.fixture
def fake_colab(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """`colab sessions` giả: in link như CLI thật, đọc mã, đúng mã 'good' thì thoát 0."""
    bin_path = tmp_path / "colab"
    bin_path.write_text(
        f"#!{sys.executable}\n"
        "import sys\n"
        "print('To authorize colab-cli, visit this URL in any browser:', file=sys.stderr)\n"
        f"print('  {URL}', file=sys.stderr, flush=True)\n"
        "code = input('Enter the authorization code: ').strip()\n"
        "sys.exit(0 if code == 'good' else 1)\n"
    )
    bin_path.chmod(0o755)
    monkeypatch.setattr(colab_runner, "find_colab_bin", lambda: str(bin_path))
    return bin_path


def test_login_flow_passes_code(fake_colab: Path) -> None:
    async def run() -> None:
        login = ColabLogin()
        assert await login.start() == URL
        await login.finish("good\n")
        assert login.proc is None

    asyncio.run(run())


def test_login_flow_bad_code_raises(fake_colab: Path) -> None:
    async def run() -> None:
        login = ColabLogin()
        await login.start()
        with pytest.raises(RuntimeError, match="Mã không hợp lệ"):
            await login.finish("bad")
        with pytest.raises(RuntimeError, match="hết hạn"):
            await login.finish("good")  # phiên cũ đã đóng

    asyncio.run(run())


def test_colab_python_reads_shebang(fake_colab: Path) -> None:
    assert colab_runner._colab_python() == sys.executable


def test_login_refused_while_job_running(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    called = []
    monkeypatch.setattr("thuyet_minh.app.colab_logout", lambda: called.append(1))
    app = create_app(root_dir=tmp_path)
    app.state.job_manager._tasks["job1"] = object()
    resp = TestClient(app).post("/api/colab/login")
    assert resp.status_code == 409
    assert not called  # không xóa đăng nhập khi job đang dùng Colab


def test_login_api_end_to_end(fake_colab: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("thuyet_minh.app.colab_logout", lambda: None)
    with TestClient(create_app(root_dir=tmp_path)) as client:
        assert client.post("/api/colab/login").json() == {"url": URL}
        assert client.post("/api/colab/login/code", json={"code": " "}).status_code == 400
        assert client.post("/api/colab/login/code", json={"code": "good"}).json() == {"ok": True}
