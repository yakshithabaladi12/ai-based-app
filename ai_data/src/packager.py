"""Project file organizer and downloadable ZIP bundle builder."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

from src.config import BASE_DIR

EXPORTS_DIR = BASE_DIR / "exports"

INCLUDED_DIRS = ("src", ".streamlit", ".vscode", "data")
INCLUDED_ROOT_FILES = ("app.py", "train.py", "requirements.txt", "README.md")


def list_project_source_files(include_data: bool = False) -> list[Path]:
    """Return sorted list of clean project files (excluding .venv, caches, exports)."""
    files: list[Path] = []
    for name in INCLUDED_ROOT_FILES:
        p = BASE_DIR / name
        if p.exists() and p.is_file():
            files.append(p)

    dirs = ("src", ".streamlit", ".vscode", "data") if include_data else ("src", ".streamlit", ".vscode")
    for folder in dirs:
        folder_path = BASE_DIR / folder
        if folder_path.exists():
            for item in sorted(folder_path.rglob("*")):
                if item.is_file() and "__pycache__" not in item.parts and not item.name.endswith(".pyc"):
                    files.append(item)

    return files


def build_project_zip_bytes(include_data: bool = True, include_artifacts: bool = False) -> bytes:
    """Create an in-memory ZIP archive of the entire project for instant download."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file_path in list_project_source_files(include_data=include_data):
            arcname = file_path.relative_to(BASE_DIR).as_posix()
            zf.write(file_path, arcname=arcname)

        if include_artifacts:
            art_dir = BASE_DIR / "artifacts"
            if art_dir.exists():
                for item in sorted(art_dir.rglob("*")):
                    if item.is_file() and "__pycache__" not in item.parts:
                        zf.write(item, arcname=item.relative_to(BASE_DIR).as_posix())

    buf.seek(0)
    return buf.getvalue()


def export_download_bundles() -> dict[str, str]:
    """Write ready-to-download ZIP bundles into the exports/ folder."""
    EXPORTS_DIR.mkdir(parents=True, exist_ok=True)

    code_only_path = EXPORTS_DIR / "energy_ai_source_code.zip"
    code_only_path.write_bytes(build_project_zip_bytes(include_data=False, include_artifacts=False))

    full_bundle_path = EXPORTS_DIR / "energy_ai_full_project_with_data_and_models.zip"
    full_bundle_path.write_bytes(build_project_zip_bytes(include_data=True, include_artifacts=True))

    return {
        "source_code_zip": str(code_only_path),
        "full_project_zip": str(full_bundle_path),
    }
