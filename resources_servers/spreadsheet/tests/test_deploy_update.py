import json
import sqlite3
from types import SimpleNamespace

import pytest

from resources_servers.spreadsheet.packaging.deploy_service_update import (
    FILES,
    atomic,
    capacity_overlay,
    digest,
    idle,
    ready,
    validate_overlay,
)
from resources_servers.spreadsheet.service.app import ServiceConfig


def overlay(tmp_path):
    patches, source = tmp_path / "patches", tmp_path / "source"
    patches.mkdir()
    manifest = {"source_commit": "reviewed-commit", "files": {}, "previous": {}}
    for name, relative in FILES.items():
        old = source / relative
        old.parent.mkdir(parents=True, exist_ok=True)
        old.write_text("value = 1\n")
        new = patches / name
        new.write_text("value = 2\n")
        manifest["files"][name], manifest["previous"][name] = digest(new), digest(old)
    (patches / "PATCH.json").write_text(json.dumps(manifest))
    return patches, source


def test_only_pinned_three_file_overlay_is_accepted(tmp_path):
    patches, source = overlay(tmp_path)
    assert validate_overlay(patches, source)["source_commit"] == "reviewed-commit"
    (patches / "workbook.py").write_text("value = 3\n")
    with pytest.raises(ValueError, match="hash differs"):
        validate_overlay(patches, source)


def test_existing_service_edits_are_preserved(tmp_path):
    patches, source = overlay(tmp_path)
    (source / FILES["state.py"]).write_text("operator_edit = True\n")
    with pytest.raises(ValueError, match="hash differs"):
        validate_overlay(patches, source)


def test_overlay_rejects_additional_files(tmp_path):
    patches, source = overlay(tmp_path)
    manifest = json.loads((patches / "PATCH.json").read_text())
    manifest["files"]["unreviewed.py"] = "x"
    (patches / "PATCH.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="Only the three"):
        validate_overlay(patches, source)


@pytest.mark.parametrize(("default", "ceiling"), [(256, "10000"), (4000, "10000"), (4000, "100_000")])
def test_capacity_overlay_changes_only_queue_ceiling(tmp_path, default, ceiling):
    source = tmp_path / FILES["app.py"]
    source.parent.mkdir(parents=True)
    before = (
        "class ServiceConfig:\n"
        "    job_workers: int = Field(default=8, ge=1, le=64)\n"
        f"    max_pending: int = Field(default={default}, ge=1, le={ceiling})\n"
    ).encode()
    source.write_bytes(before)

    files, manifest = capacity_overlay(tmp_path)

    assert files == {"app.py": before.replace(ceiling.encode(), b"100_000")}
    assert manifest["previous"] == {"app.py": digest(source)}
    assert manifest["max_pending_default"] == default
    assert source.read_bytes() == before


def test_capacity_overlay_rejects_unknown_service_shape(tmp_path):
    source = tmp_path / FILES["app.py"]
    source.parent.mkdir(parents=True)
    source.write_text("class ServiceConfig:\n    max_pending = 99\n")
    with pytest.raises(ValueError, match="unfamiliar"):
        capacity_overlay(tmp_path)


@pytest.mark.parametrize("office_limit", [16, 48])
def test_capacity_overlay_supports_48_libreoffice_workers(tmp_path, office_limit):
    app = tmp_path / FILES["app.py"]
    app.parent.mkdir(parents=True)
    app.write_text(
        "class ServiceConfig:\n"
        "    max_pending: int = Field(default=4000, ge=1, le=10000)\n"
        f"    libreoffice_workers: int = Field(default=2, ge=1, le={office_limit})\n"
    )
    engine = app.with_name("engines.py")
    engine.write_text(
        "class LibreOfficePool:\n"
        "    def __init__(self, workers, timeout):\n"
        f"        if not 1 <= workers <= {office_limit} or not 1 <= timeout <= 600:\n"
        "            raise ValueError('worker limit')\n"
    )

    files, manifest = capacity_overlay(tmp_path, libreoffice_workers=48)

    assert b"libreoffice_workers: int = Field(default=2, ge=1, le=48)" in files["app.py"]
    assert b"if not 1 <= workers <= 48 or not 1 <= timeout <= 600:" in files["engines.py"]
    assert manifest["previous"] == {"app.py": digest(app), "engines.py": digest(engine)}


def test_atomic_config_restore_preserves_exact_bytes_and_mode(tmp_path):
    path = tmp_path / "config.json"
    before = b'{"state_root":"unchanged"}\n'
    path.write_bytes(before)
    path.chmod(0o600)
    atomic(path, b'{"state_root":"unchanged","max_pending":4000}\n')
    atomic(path, before)
    assert path.read_bytes() == before
    assert path.stat().st_mode & 0o777 == 0o600


def test_open_sessions_and_pending_jobs_prevent_service_stop(tmp_path):
    (tmp_path / "sessions").mkdir()
    database = tmp_path / "sessions/state.sqlite3"
    with sqlite3.connect(database) as db:
        db.executescript("CREATE TABLE jobs(status TEXT); CREATE TABLE sessions(state TEXT);")
        db.execute("INSERT INTO sessions VALUES ('OPEN')")
    with pytest.raises(ValueError, match="no process was stopped"):
        idle(tmp_path)
    with sqlite3.connect(database) as db:
        db.execute("UPDATE sessions SET state='CLOSED'")
        db.execute("INSERT INTO jobs VALUES ('RUNNING')")
    with pytest.raises(ValueError, match="no process was stopped"):
        idle(tmp_path)
    with sqlite3.connect(database) as db:
        db.execute("UPDATE jobs SET status='DONE'")
    idle(tmp_path)


def test_service_queue_default_is_4000(tmp_path):
    config = ServiceConfig(manifest=tmp_path / "manifest", data_root=tmp_path, state_root=tmp_path,
                           api_key_file=tmp_path / "key")
    assert config.max_pending == 4000


def test_ready_wrong_queue_is_diagnosed_without_waiting_for_timeout(monkeypatch):
    import io
    from contextlib import contextmanager

    @contextmanager
    def response(*args, **kwargs):
        yield io.BytesIO(json.dumps({"status": "ready", "python_isolation": "chroot_uid_seccomp",
                                    "max_pending": 256}).encode())

    monkeypatch.setattr("urllib.request.build_opener", lambda *args: SimpleNamespace(open=response))
    with pytest.raises(ValueError, match="expected queue"):
        ready(SimpleNamespace(poll=lambda: None), 8088, expected_queue=4000)
