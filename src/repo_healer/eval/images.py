"""Only use already installed instance images. Never pull from a worker."""

from __future__ import annotations

import io
import tarfile
from contextlib import closing
from pathlib import Path
from typing import Literal

import docker

from repo_healer.config import ExperimentConfig, Settings
from repo_healer.eval.dataset import EvalCase, safe_relative
from repo_healer.sandbox import DockerSandboxBackend, LocalSubprocessSandbox, SandboxBackend
from repo_healer.sandbox.backend import workspace_io

ImageMode = Literal["auto", "official", "fallback"]


def fallback_image(case: EvalCase) -> str:
    return f"repo-healer-{case.repo.split('/')[1]}:{case.base_commit[:12]}"


def select_images(cases: list[EvalCase], mode: ImageMode) -> dict[str, str]:
    """Fail before opening a paid model session if the requested suite is unavailable."""
    result = {}
    missing = []
    try:
        with closing(docker.from_env(timeout=15)) as client:
            for case in cases:
                names = {
                    "auto": [case.image, fallback_image(case)],
                    "official": [case.image],
                    "fallback": [fallback_image(case)],
                }[mode]
                for name in names:
                    try:
                        client.images.get(name)
                    except docker.errors.ImageNotFound:
                        continue
                    result[case.instance_id] = name
                    break
                else:
                    missing.append(" or ".join(names))
    except docker.errors.DockerException as exc:
        raise RuntimeError(f"Docker unavailable ({type(exc).__name__})") from exc
    if missing:
        raise RuntimeError("Missing local images (no pull attempted):\n" + "\n".join(missing))
    return result


def extract_sources(archive: bytes, target: Path) -> None:
    """Restrict the image-to-host boundary to regular files in the private snapshot."""
    with tarfile.open(fileobj=io.BytesIO(archive), mode="r:") as tar:
        for entry in tar:
            if not entry.isfile():
                continue
            safe_relative(entry.name)
            tar.extract(entry, target, filter="data")


class InstanceSandbox(DockerSandboxBackend):
    """The official conda environment and editable installs live at /testbed."""

    def __init__(self, root: Path, image: str, settings: Settings, *, mount=True, limit=4000):
        super().__init__(
            root,
            image=image,
            workdir="/testbed",
            bind_mount=mount,
            mem_limit=settings.sandbox_memory_limit,
            cpu_quota=settings.sandbox_cpu_quota,
            output_max_chars=limit,
        )

    async def run_command(self, cmd: str, timeout_sec: int = 120, *, truncate: bool = True):
        activate = (
            "if [ -f /opt/miniconda3/etc/profile.d/conda.sh ]; then "
            "source /opt/miniconda3/etc/profile.d/conda.sh && conda activate testbed || exit 127; fi; "
            "export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/testbed/src:/testbed; "
        )
        result = await super().run_command(activate + cmd, timeout_sec, truncate=truncate)
        result.command = cmd
        return result

    def export_base(self, case: EvalCase) -> None:
        # The image-native container is read-only from RepoHealer's perspective.
        # git archive excludes .git, other revisions and unrelated untracked content.
        code, raw = self._container.exec_run(
            ["git", "-c", "safe.directory=/testbed", "rev-parse", "HEAD"], workdir="/testbed"
        )
        if code or raw.decode().strip() != case.base_commit:
            raise RuntimeError(f"Image HEAD does not match {case.base_commit}")
        code, archive = self._container.exec_run(
            ["git", "-c", "safe.directory=/testbed", "archive", "--format=tar", "HEAD"],
            workdir="/testbed",
            stderr=False,
        )
        if code:
            raise RuntimeError("Could not export /testbed at base_commit")
        extract_sources(archive, self.repo_root)
        # setuptools-scm may have generated this module during the image build.
        if case.repo == "pytest-dev/pytest":
            version = self.repo_root / "src/_pytest/_version.py"
            if not version.exists() and version.parent.is_dir():
                code, raw = self._container.exec_run(["cat", "/testbed/src/_pytest/_version.py"])
                if code == 0:
                    version.write_bytes(raw)


async def materialize(case: EvalCase, target: Path, image: str, settings: Settings) -> None:
    target.mkdir(parents=True)
    if case.files:
        for path, source in case.files.items():
            file = target / safe_relative(path)
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_text(source, encoding="utf-8", newline="")
    else:
        async with InstanceSandbox(target, image, settings, mount=False) as sandbox:
            await workspace_io(sandbox.export_base, case)


def sandbox_for(
    path: Path,
    cfg: ExperimentConfig,
    *,
    image: str,
    settings: Settings,
) -> SandboxBackend:
    if image:
        return InstanceSandbox(path, image, settings, limit=cfg.tool_output_max_chars)
    return LocalSubprocessSandbox(path, output_max_chars=cfg.tool_output_max_chars)
