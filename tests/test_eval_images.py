"""Exercise Verified image selection and checkout isolation without a Docker daemon."""

import asyncio
import io
import tarfile
import threading
from pathlib import Path
from unittest.mock import Mock, call

import docker
import pytest

from repo_healer.config import ExperimentConfig, Settings
from repo_healer.eval.dataset import EvalCase, load_dataset
from repo_healer.eval.images import (
    ImageMode,
    InstanceSandbox,
    extract_sources,
    fallback_image,
    materialize,
    sandbox_for,
    select_images,
)
from repo_healer.sandbox import LocalSubprocessSandbox


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch):
    fake = Mock()
    monkeypatch.setattr(docker, "from_env", Mock(return_value=fake))
    yield fake
    fake.images.pull.assert_not_called()
    fake.containers.run.assert_not_called()


@pytest.fixture
def case() -> EvalCase:
    return load_dataset("verified", ["pytest-dev__pytest-5631"])[0]


async def test_cancelled_start_also_removes_the_container(client, case, tmp_path):
    entered = threading.Event()
    release = threading.Event()
    container = client.containers.create.return_value

    def starting():
        entered.set()
        release.wait(5)

    container.start.side_effect = starting
    sandbox = InstanceSandbox(tmp_path, case.image, Settings())
    task = asyncio.create_task(sandbox.start())
    assert await asyncio.to_thread(entered.wait, 5)
    task.cancel()
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    container.remove.assert_called_once_with(force=True)
    client.close.assert_called_once()


@pytest.mark.parametrize("mode", ["official", "fallback"])
def test_explicit_mode_checks_only_the_requested_image(
    client: Mock, case: EvalCase, mode: ImageMode
) -> None:
    tag = f"repo-healer-pytest:{case.base_commit[:12]}"
    assert fallback_image(case) == tag
    expected = tag if mode == "fallback" else case.image
    assert select_images([case], mode) == {case.instance_id: expected}
    client.images.get.assert_called_once_with(expected)
    client.close.assert_called_once()

    client.images.get.side_effect = docker.errors.ImageNotFound("missing")
    with pytest.raises(RuntimeError, match="Missing local images") as error:
        select_images([case], mode)
    assert expected in str(error.value)
    assert client.images.get.call_args_list == [call(expected), call(expected)]


def test_auto_prefers_official_per_instance_and_reports_all_missing(client: Mock) -> None:
    first, second = load_dataset("verified")[:2]
    missing = docker.errors.ImageNotFound("missing")
    client.images.get.side_effect = [Mock(), missing, Mock()]
    assert select_images([first, second], "auto") == {
        first.instance_id: first.image,
        second.instance_id: fallback_image(second),
    }
    assert client.images.get.call_args_list == [
        call(first.image),
        call(second.image),
        call(fallback_image(second)),
    ]

    client.images.get.side_effect = missing
    with pytest.raises(RuntimeError, match="no pull attempted") as error:
        select_images([first, second], "auto")
    for case in (first, second):
        assert case.image in str(error.value) and fallback_image(case) in str(error.value)
    client.containers.create.assert_not_called()


def test_docker_failure_is_not_an_image_miss(client: Mock, case: EvalCase) -> None:
    client.images.get.side_effect = docker.errors.DockerException("daemon offline")
    with pytest.raises(RuntimeError, match="Docker unavailable"):
        select_images([case], "auto")
    client.images.get.assert_called_once_with(case.image)
    client.close.assert_called_once()


def _archive(path: str, *, links: bool = False) -> bytes:
    stream = io.BytesIO()
    with tarfile.open(fileobj=stream, mode="w") as tar:
        source = tarfile.TarInfo(path)
        data = b"VALUE = 42\n"
        source.size = len(data)
        tar.addfile(source, io.BytesIO(data))
        if links:
            for name, kind in [("alias", tarfile.SYMTYPE), ("hardlink", tarfile.LNKTYPE)]:
                entry = tarfile.TarInfo(name)
                entry.type = kind
                entry.linkname = path
                tar.addfile(entry)
    return stream.getvalue()


@pytest.mark.parametrize(
    "path", ["../outside.py", "/absolute.py", "C:/escape.py", r"dir\file.py", ".git/config"]
)
def test_extract_rejects_unsafe_paths(tmp_path: Path, path: str) -> None:
    with pytest.raises(ValueError, match="Unsafe benchmark path"):
        extract_sources(_archive(path), tmp_path / "snapshot")
    assert not (tmp_path / "outside.py").exists()


async def test_export_clean_sources_then_mount_private_copy(
    client: Mock, case: EvalCase, tmp_path: Path
) -> None:
    settings = Settings(_env_file=None)
    source = tmp_path / "snapshot"
    export, worker = Mock(), Mock()
    client.containers.create.side_effect = [export, worker]
    export.exec_run.side_effect = [
        (0, f"{case.base_commit}\n".encode()),
        (0, _archive("src/_pytest/__init__.py", links=True)),
        (0, b"version = '5.0'\n"),
    ]
    await materialize(case, source, case.image, settings)
    assert "volumes" not in client.containers.create.call_args.kwargs
    assert export.exec_run.call_args_list[1].kwargs["stderr"] is False
    assert (source / "src/_pytest/__init__.py").read_bytes() == b"VALUE = 42\n"
    assert (source / "src/_pytest/_version.py").read_bytes() == b"version = '5.0'\n"
    assert {item.name for item in source.iterdir()} == {"src"}
    export.remove.assert_called_once_with(force=True)

    cfg = ExperimentConfig(tool_output_max_chars=200)
    sandbox = sandbox_for(source, cfg, image=case.image, settings=settings)
    assert isinstance(sandbox, InstanceSandbox)
    worker.exec_run.return_value = (0, (b"x" * 1000, b""))
    command = "python -m pytest -q"
    async with sandbox:
        result = await sandbox.run_command(command)
    assert result.command == command and result.truncated
    kwargs = client.containers.create.call_args.kwargs
    assert kwargs["volumes"] == {str(source.resolve()): {"bind": "/testbed", "mode": "rw"}}
    assert kwargs["network_mode"] == "none"
    wrapped = worker.exec_run.call_args.args[0][-1]
    assert "conda activate testbed" in wrapped
    assert "PYTHONPATH=/testbed/src:/testbed" in wrapped and command in wrapped
    worker.remove.assert_called_once_with(force=True)


async def test_wrong_commit_stops_before_archive(
    client: Mock, case: EvalCase, tmp_path: Path
) -> None:
    container = client.containers.create.return_value
    container.exec_run.return_value = (0, b"0" * 40)
    source = tmp_path / "snapshot"
    with pytest.raises(RuntimeError, match=case.base_commit):
        await materialize(case, source, case.image, Settings(_env_file=None))
    container.exec_run.assert_called_once()
    assert container.exec_run.call_args.args[0][-2:] == ["rev-parse", "HEAD"]
    assert not list(source.iterdir())
    container.remove.assert_called_once_with(force=True)


async def test_micro_uses_only_local_files_and_subprocesses(client: Mock, tmp_path: Path) -> None:
    case = load_dataset("micro")[0]
    settings = Settings(_env_file=None)
    source = tmp_path / "snapshot"
    await materialize(case, source, "", settings)
    for path, contents in case.files.items():
        assert (source / path).read_bytes() == contents.encode("utf-8")
    sandbox = sandbox_for(source, ExperimentConfig(), image="", settings=settings)
    assert isinstance(sandbox, LocalSubprocessSandbox)
    client.images.get.assert_not_called()
    client.containers.create.assert_not_called()
