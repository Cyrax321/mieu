"""Google Drive persistence & stdout/stderr log capture for MIEU Colab T4 runs."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


class DriveSyncManager:
    """Syncs outputs, logs, evaluation, configs, and code_snapshot to Drive (never checkpoints/)."""

    def __init__(
        self,
        run_id: str | None = None,
        drive_root_name: str = "MIEU_Drive_Root",
        local_fallback_root: str | Path = "drive_backup",
    ) -> None:
        self.run_id = run_id or datetime.now(timezone.utc).strftime("mieu_%Y%m%d_%H%M%S")
        colab_drive = Path("/content/drive/MyDrive")
        if colab_drive.exists():
            self.base_dir = colab_drive / drive_root_name / self.run_id
            self.is_colab_drive = True
        else:
            self.base_dir = Path(local_fallback_root) / drive_root_name / self.run_id
            self.is_colab_drive = False

        self.logs_dir = Path("logs")
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        self.base_dir.mkdir(parents=True, exist_ok=True)

    def sync_path(self, src: str | Path, dest_subdir: str | None = None) -> Path:
        """Copy a file or directory into MIEU_Drive_Root/<run_id>/<dest_subdir>."""
        src_path = Path(src)
        if not src_path.exists():
            raise FileNotFoundError(f"Cannot sync missing path: {src_path}")

        dest = self.base_dir / (dest_subdir or src_path.name)
        if src_path.is_dir():
            shutil.copytree(
                src_path,
                dest,
                dirs_exist_ok=True,
                ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".pytest_cache"),
            )
        else:
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_path, dest)
        return dest

    def sync_standard_artifacts(self) -> dict[str, str]:
        """Sync outputs, logs, evaluation, configs, and lightweight code_snapshot (no checkpoints)."""
        synced: dict[str, str] = {}
        for folder in ("outputs", "logs", "evaluation", "configs"):
            if Path(folder).exists():
                dest = self.sync_path(folder, folder)
                synced[folder] = str(dest)

        # Lightweight code_snapshot/
        snap_root = self.base_dir / "code_snapshot"
        snap_root.mkdir(parents=True, exist_ok=True)
        for code_dir in ("src/mieu", "training", "deployment", "configs"):
            if Path(code_dir).exists():
                self.sync_path(code_dir, f"code_snapshot/{code_dir}")
        if Path("pyproject.toml").exists():
            self.sync_path("pyproject.toml", "code_snapshot/pyproject.toml")
        synced["code_snapshot"] = str(snap_root)
        return synced

    def run_and_log(self, cmd: list[str], log_name: str) -> int:
        """Run a subprocess, tee stdout/stderr to logs/<log_name>.log, and sync to Drive."""
        log_file = self.logs_dir / f"{log_name}.log"
        env = os.environ.copy()
        env["PYTHONPATH"] = f"src:.{os.pathsep}{env.get('PYTHONPATH', '')}".rstrip(os.pathsep)

        with log_file.open("w", encoding="utf-8") as lf:
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                env=env,
            )
            assert proc.stdout is not None
            for line in proc.stdout:
                sys.stdout.write(line)
                lf.write(line)
            rc = proc.wait()

        self.sync_path(log_file, f"logs/{log_file.name}")
        return rc
