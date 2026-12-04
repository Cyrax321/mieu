"""Google Drive persistence & stdout/stderr log capture for MIEU Colab T4 runs."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


class DriveSyncManager:
    """Syncs checkpoints, outputs, logs, evaluation, experiments, configs, and code_snapshot to Drive."""

    def __init__(
        self,
        run_id: str | None = None,
        drive_root: str | Path | None = None,
        drive_root_name: str = "MIEU_Drive_Root",
        local_fallback_root: str | Path = "drive_backup",
    ) -> None:
        self.run_id = run_id or os.environ.get("RUN_ID") or datetime.now(timezone.utc).strftime("mieu_%Y%m%d_%H%M%S")

        if drive_root:
            self.base_dir = Path(drive_root)
        else:
            colab_drive = Path("/content/drive/MyDrive")
            if colab_drive.exists():
                self.base_dir = colab_drive / drive_root_name / self.run_id
                self.is_colab_drive = True
            else:
                self.base_dir = Path(local_fallback_root) / drive_root_name / self.run_id
                self.is_colab_drive = False

        if drive_root:
            self.is_colab_drive = str(self.base_dir).startswith("/content/drive")

        self.logs_dir = Path("logs")
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        self.base_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _copy_if_changed(src: str | Path, dst: str | Path) -> str:
        """Copy file only if destination is missing, size differs, or source is newer."""
        src_p, dst_p = Path(src), Path(dst)
        if dst_p.exists():
            try:
                s_st, d_st = src_p.stat(), dst_p.stat()
                if s_st.st_size == d_st.st_size and d_st.st_mtime >= s_st.st_mtime:
                    return str(dst_p)
            except OSError:
                pass
        return str(shutil.copy2(src_p, dst_p))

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
                copy_function=self._copy_if_changed,
                ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".pytest_cache"),
            )
        else:
            dest.parent.mkdir(parents=True, exist_ok=True)
            self._copy_if_changed(src_path, dest)
        return dest

    def sync_standard_artifacts(self, include_checkpoints: bool = True) -> dict[str, str]:
        """Sync outputs, logs, evaluation, experiments, configs, checkpoints, and code_snapshot."""
        synced: dict[str, str] = {}

        # Standard artifact directories
        for folder in ("outputs", "logs", "evaluation", "experiments", "configs"):
            if Path(folder).exists():
                dest = self.sync_path(folder, folder)
                synced[folder] = str(dest)

        # Checkpoints (now included by default for Drive backup)
        if include_checkpoints and Path("checkpoints").exists():
            dest = self.sync_path("checkpoints", "checkpoints")
            synced["checkpoints"] = str(dest)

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

    def sync_checkpoints(self, checkpoint_dir: str = "checkpoints") -> str | None:
        """Sync only the checkpoints directory to Drive."""
        if Path(checkpoint_dir).exists():
            dest = self.sync_path(checkpoint_dir, checkpoint_dir)
            return str(dest)
        return None

    def run_and_log(self, cmd: list[str], log_name: str) -> int:
        """Run a subprocess, tee stdout/stderr to logs/<log_name>.log, and sync to Drive."""
        log_file = self.logs_dir / f"{log_name}.log"
        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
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
