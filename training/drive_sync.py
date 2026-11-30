"""Google Drive persistence & stdout/stderr log capture for MIEU Colab T4 runs."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


class DriveSyncManager:
    """Syncs logs, checkpoints, evaluations, and exports to Google Drive (or local fallback)."""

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

