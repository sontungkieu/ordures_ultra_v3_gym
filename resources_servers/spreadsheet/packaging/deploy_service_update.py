"""Apply a service overlay or adjust capacity using the live source as the base.

Default is read-only preflight. --apply backs up config/receipt, builds a fresh
source directory, gracefully stops the exact idle PID and restarts it. Failed
readiness restores the old config/source automatically, without SIGKILL. Run
directly on the service node when the Bridge write guard excludes /opt.
"""

import argparse
import hashlib
import json
import os
import re
import select
import shutil
import signal
import socket
import sqlite3
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from contextlib import closing
from pathlib import Path
from uuid import uuid4


MODULE = "resources_servers.spreadsheet.service.app"
SERVICE_SOURCE = Path("resources_servers/spreadsheet/service")
FILES = {name: SERVICE_SOURCE / name for name in ("app.py", "state.py", "workbook.py")}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def emit(event, **values):
    print(json.dumps({"event": event, **values}), flush=True)


def atomic(path, body):
    info = path.stat()
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        stream.write(body)
        stream.flush()
        os.fsync(stream.fileno())
        os.fchmod(stream.fileno(), info.st_mode & 0o777)
        if os.geteuid() == 0:
            os.fchown(stream.fileno(), info.st_uid, info.st_gid)
    temporary.replace(path)


def private_file(path, body):
    with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as stream:
        stream.write(body)
        stream.flush()
        os.fsync(stream.fileno())
    if path.read_bytes() != body:
        raise ValueError("Backup verification failed")


def owned(pid, config):
    if type(pid) is not int or pid <= 1:
        return False
    try:
        args = (Path("/proc") / str(pid) / "cmdline").read_bytes().decode().split("\0")
    except OSError:
        return False
    expected = ["-m", MODULE, "--config", str(config)]
    return any(args[i:i + len(expected)] == expected for i in range(len(args)))


def idle(state):
    database = state / "sessions/state.sqlite3"
    with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True, timeout=5)) as db:
        pending = db.execute("SELECT count(*) FROM jobs WHERE status IN ('QUEUED','RUNNING')").fetchone()[0]
        opened = db.execute("SELECT count(*) FROM sessions WHERE state='OPEN'").fetchone()[0]
    if pending or opened:
        raise ValueError(f"Service has {opened} open sessions and {pending} pending jobs; no process was stopped")


def graceful_stop(pid, config):
    if not owned(pid, config):
        raise ValueError("Service PID identity changed")
    fd = os.pidfd_open(pid)
    try:
        if not owned(pid, config):
            raise ValueError("Service PID identity changed")
        signal.pidfd_send_signal(fd, signal.SIGTERM)
        if not select.select([fd], [], [], 60)[0]:
            raise TimeoutError("Service did not stop gracefully; no SIGKILL was sent")
    finally:
        os.close(fd)


def launch(python, source, config, log):
    env = dict(os.environ, PYTHONPATH=str(source), PYTHONNOUSERSITE="1", PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1",
               SPREADSHEET_STARTUP_DIAGNOSTICS="1")
    env.pop("PYTHONHOME", None)
    with log.open("ab", buffering=0) as stream:
        return subprocess.Popen(
            [python, "-B", "-u", "-m", MODULE, "--config", str(config)],
            cwd=source, env=env, stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
            start_new_session=True,
        )


def ready(process, port, expected_queue=None, timeout=300):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    deadline, progress = time.monotonic() + timeout, 0
    last_health, last_error = None, None
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError("Service exited during startup; inspect its retained log")
        try:
            with opener.open(f"http://127.0.0.1:{port}/health", timeout=3) as response:
                health = json.load(response)
            last_health = {k: health.get(k) for k in ("status", "engine", "python_isolation", "max_pending")}
            if health.get("status") == "ready" and health.get("python_isolation") == "chroot_uid_seccomp":
                if expected_queue is None or health.get("max_pending") == expected_queue:
                    return health
                raise ValueError("Ready API does not advertise the expected queue capacity")
        except (urllib.error.URLError, TimeoutError, ConnectionError) as error:
            last_error = type(error).__name__
        if time.monotonic() >= progress:
            emit("SERVICE_UPDATE_WAITING", pid=process.pid, last_health=last_health, last_error=last_error)
            progress = time.monotonic() + 15
        time.sleep(1)
    raise TimeoutError("Service readiness deadline exceeded")


def preflight_source(python, source, config, file_hashes, capacity):
    """Validate imports and every workbook while the old API is still running.

    This is a read-only child: it does not construct Store, probe the Python
    sandbox, open LibreOffice, change state, or bind an API port.
    """
    code = r'''
import hashlib, json, sys, time
from pathlib import Path
source, config = map(Path, sys.argv[1:3])
file_hashes, capacity = map(json.loads, sys.argv[3:])
sys.path.insert(0, str(source))
started = time.monotonic()
from resources_servers.spreadsheet.service import app, workbook, catalog
for name, expected in file_hashes.items():
    p = source / "resources_servers/spreadsheet/service" / name
    assert hashlib.sha256(p.read_bytes()).hexdigest() == expected
assert Path(app.__file__).resolve() == (source / "resources_servers/spreadsheet/service/app.py").resolve()
values = json.loads(config.read_text())
values.update(capacity)
cfg = app.ServiceConfig.model_validate(values)
print(json.dumps({"event":"SERVICE_IMPORT_PREFLIGHT_OK","seconds":round(time.monotonic()-started,3)}), flush=True)
original_hash = catalog.sha256_file
count = [0]
def progress(path):
    result = original_hash(path)
    count[0] += 1
    if count[0] % 1000 == 0:
        print(json.dumps({"event":"SERVICE_CATALOG_PREFLIGHT_PROGRESS","files":count[0]}), flush=True)
    return result
catalog.sha256_file = progress
tasks = catalog.Catalog(cfg.manifest, cfg.data_root, cfg.allow_unqualified_tasks)
print(json.dumps({"event":"SERVICE_CATALOG_PREFLIGHT_OK","tasks":len(tasks.tasks),
                  "seconds":round(time.monotonic()-started,3),"reader_range_limit":workbook.MAX_ANSWER_RANGES}), flush=True)
'''
    env = dict(os.environ, PYTHONPATH=str(source), PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1")
    env.pop("PYTHONHOME", None)
    subprocess.run([python, "-B", "-u", "-c", code, str(source), str(config),
                    json.dumps(file_hashes), json.dumps(capacity)],
                   cwd=source, env=env, check=True, timeout=900)


def validate_overlay(patches, source):
    manifest = json.loads((patches / "PATCH.json").read_text())
    if set(manifest["files"]) != set(FILES) or set(manifest["previous"]) != set(FILES):
        raise ValueError("Only the three reviewed service files may be replaced")
    for name, relative in FILES.items():
        candidate, previous = patches / name, source / relative
        if candidate.is_symlink() or previous.is_symlink():
            raise ValueError("Service source must be regular independent files")
        if digest(candidate) != manifest["files"][name] or digest(previous) != manifest["previous"][name]:
            raise ValueError("Service source hash differs from the reviewed overlay")
        compile(candidate.read_bytes(), str(candidate), "exec")
    return manifest


def capacity_overlay(source, libreoffice_workers=None):
    path = source / FILES["app.py"]
    if path.is_symlink() or not path.is_file():
        raise ValueError("Expected a regular service app.py")
    original = path.read_bytes()
    field = rb"(?m)^    max_pending: int = Field\(default=([0-9][0-9_]*), ge=1, le=(10000|100_000)\)\r?$"
    matches = list(re.finditer(field, original))
    if len(matches) != 1:
        raise ValueError("Active source has an unfamiliar max_pending field")
    match = matches[0]
    start, end = match.span(2)
    candidate = original[:start] + b"100_000" + original[end:]
    previous = {"app.py": original}
    overlay = {"app.py": candidate}
    if libreoffice_workers is not None and libreoffice_workers > 16:
        engine_path = source / SERVICE_SOURCE / "engines.py"
        if engine_path.is_symlink() or not engine_path.is_file():
            raise ValueError("Expected a regular service engines.py")
        previous["engines.py"] = engine_path.read_bytes()
        overlay["app.py"], config_matches = re.subn(
            rb"(?m)^(    libreoffice_workers: int = Field\(default=[0-9]+, ge=1, le=)(?:16|48)(\)\r?)$",
            rb"\g<1>48\2",
            candidate,
        )
        overlay["engines.py"], engine_matches = re.subn(
            rb"(?m)^(        if not 1 <= workers <= )(?:16|48)( or not 1 <= timeout <= 600:\r?)$",
            rb"\g<1>48\2",
            previous["engines.py"],
        )
        if config_matches != 1 or engine_matches != 1:
            raise ValueError("Active source has an unfamiliar LibreOffice pool limit")
    for name, content in overlay.items():
        compile(content, str(source / SERVICE_SOURCE / name), "exec")
    return overlay, {
        "files": {name: hashlib.sha256(content).hexdigest() for name, content in overlay.items()},
        "previous": {name: hashlib.sha256(content).hexdigest() for name, content in previous.items()},
        "max_pending_default": int(match.group(1)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--service-root", type=Path, required=True)
    source_mode = parser.add_mutually_exclusive_group(required=True)
    source_mode.add_argument("--patch-dir", type=Path)
    source_mode.add_argument("--capacity-only", action="store_true")
    parser.add_argument("--max-pending", type=int)
    parser.add_argument("--job-workers", type=int)
    parser.add_argument("--libreoffice-workers", type=int)
    parser.add_argument("--expected-hostname", required=True)
    parser.add_argument("--expected-pid", type=int, required=True)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    if socket.gethostname() != args.expected_hostname:
        parser.error("Wrong service node")
    root = args.service_root.resolve()
    capacity = {
        key: getattr(args, key) for key in ("max_pending", "job_workers", "libreoffice_workers")
        if getattr(args, key) is not None
    }
    if not all(1 <= value <= {"max_pending": 100_000, "job_workers": 64, "libreoffice_workers": 48}[key]
               for key, value in capacity.items()):
        parser.error("Capacity exceeds the supported service limits")
    config, pid_file = root / "private/service.json", root / "service-process.json"
    before, receipt_body = config.read_bytes(), pid_file.read_bytes()
    original, receipt = json.loads(before), json.loads(receipt_body)
    pid = receipt["pid"]
    if pid != args.expected_pid or not owned(pid, config):
        raise ValueError("Require the exact expected live service PID")
    if receipt["config_sha256"] != digest(config) or receipt["manifest_sha256"] != digest(Path(original["manifest"])):
        raise ValueError("Live config/catalog differs from its launch receipt")
    if original.get("python_isolation") != "chroot_uid_seccomp" or original.get("allow_unqualified_tasks", False):
        raise ValueError("Require isolated Python and qualified tasks")
    proc = Path("/proc") / str(pid)
    argv = proc.joinpath("cmdline").read_bytes().decode().split("\0")
    environment = dict(x.split("=", 1) for x in proc.joinpath("environ").read_bytes().decode().split("\0") if "=" in x)
    source = Path(environment["PYTHONPATH"]).resolve()
    if args.capacity_only:
        overlay, manifest = capacity_overlay(source, args.libreoffice_workers)
    else:
        patches = args.patch_dir.resolve()
        manifest = validate_overlay(patches, source)
        overlay = {name: (patches / name).read_bytes() for name in FILES}
    old_queue = original.get("max_pending", manifest.get("max_pending_default", 4000))
    capacity.setdefault("max_pending", old_queue if args.capacity_only else 4000)
    source_commit = manifest.get("source_commit")
    state = Path(original["state_root"])
    idle(state)
    previous_capacity = {
        "max_pending": old_queue,
        "job_workers": original.get("job_workers", 8),
        "libreoffice_workers": original.get("libreoffice_workers", 2),
    }
    emit("SERVICE_UPDATE_PREFLIGHT_OK", pid=pid, source_commit=source_commit,
         previous_capacity=previous_capacity, **capacity)
    if not args.apply:
        return

    update = root / ("update-" + (source_commit or "capacity")[:12] + "-" + uuid4().hex[:8])
    update.mkdir(mode=0o700)
    private_file(update / "service.json.before", before)
    private_file(update / "service-process.json.before", receipt_body)
    new_source = update / "source"
    if any(p.is_symlink() for p in source.rglob("*")):
        raise ValueError("Unexpected symlink in dependency bundle source")
    shutil.copytree(source, new_source, ignore=shutil.ignore_patterns("__pycache__"))
    for name, content in overlay.items():
        target = new_source / SERVICE_SOURCE / name
        if digest(target) != manifest["previous"][name]:
            raise ValueError("Live source changed during preparation")
        target.write_bytes(content)
    # Shared-storage cold reads must not consume the API readiness window or
    # take down the old service before the new source/catalog has been checked.
    preflight_source(argv[0], new_source, config, manifest["files"], capacity)
    changed = dict(original, **capacity)
    new_body = (json.dumps(changed, indent=2) + "\n").encode()
    credentials = {p: digest(p) for p in (Path(original["api_key_file"]), root / "private/gym.private.yaml")}
    record = {"status": "prepared", "source_commit": source_commit, "capacity": capacity,
              "previous_capacity": previous_capacity,
              "source_files": manifest["files"], "previous_files": manifest["previous"], "old_pid": pid,
              "old_source": str(source), "new_source": str(new_source), "config": str(config),
              "state_preserved": str(state), "manifest_sha256": receipt["manifest_sha256"]}

    def save():
        target = update / "deployment.json"
        body = (json.dumps(record, indent=2) + "\n").encode()
        if target.exists():
            atomic(target, body)
        else:
            private_file(target, body)

    save()
    if config.read_bytes() != before or pid_file.read_bytes() != receipt_body:
        raise ValueError("Config or launch receipt changed during preparation")
    idle(state)
    graceful_stop(pid, config)
    record["status"] = "old_service_stopped"
    save()
    process = None
    try:
        atomic(config, new_body)
        process = launch(argv[0], new_source, config, update / "service.log")
        health = ready(process, changed["port"], expected_queue=capacity["max_pending"])
        if any(digest(p) != expected for p, expected in credentials.items()):
            raise ValueError("Service credentials changed during deployment")
        atomic(pid_file, (json.dumps(dict(receipt, pid=process.pid, config_sha256=digest(config),
            source_root=str(new_source), log=str(update / "service.log")), indent=2) + "\n").encode())
        record.update(status="ready", pid=process.pid, health=health, credentials_unchanged=True)
        save()
        emit("SERVICE_UPDATE_READY", **record, receipt=str(update / "deployment.json"))
    except Exception as error:
        record.update(status="rollback_pending", failure_type=type(error).__name__)
        save()
        log = update / "service.log"
        emit("SERVICE_UPDATE_STARTUP_LOG", path=str(log), bytes=log.stat().st_size if log.exists() else 0)
        if process is not None and process.poll() is None:
            graceful_stop(process.pid, config)
        atomic(config, before)
        restored = launch(argv[0], source, config, update / "rollback.log")
        ready(restored, original["port"])
        atomic(pid_file, (json.dumps(dict(receipt, pid=restored.pid, source_root=str(source),
            log=str(update / "rollback.log")), indent=2) + "\n").encode())
        record.update(status="rolled_back", rollback_pid=restored.pid)
        save()
        emit("SERVICE_UPDATE_ROLLED_BACK", receipt=str(update / "deployment.json"), failure_type=type(error).__name__)
        raise


if __name__ == "__main__":
    main()
