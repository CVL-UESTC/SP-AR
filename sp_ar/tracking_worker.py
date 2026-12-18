"""Replay durable experiment journals into an isolated tracking SDK process.

The training process owns the journal and PNGs. This process may block on a
network request, so its caller must impose a shutdown timeout. SDK acceptance
of a row is not a cloud-delivery acknowledgement; journals are never removed.
"""

import argparse
import fcntl
import json
import os
import sys
import threading
import time
import traceback
from contextlib import contextmanager
from pathlib import Path


BUSY_EXIT_CODE = 75


class UploaderBusy(RuntimeError):
    """Another worker already owns this run's upload lock."""


class JournalError(ValueError):
    """The durable input does not satisfy the journal format."""


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with temporary.open("w", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


@contextmanager
def upload_lock(run_dir):
    with (Path(run_dir) / "uploader.lock").open("a+") as stream:
        try:
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise UploaderBusy("Another uploader is active for this run") from exc
        try:
            yield
        finally:
            fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def local_path(run_dir, relative):
    if not isinstance(relative, str) or Path(relative).is_absolute():
        raise JournalError("Journal paths must be relative to the run directory")
    root = Path(run_dir).resolve()
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise JournalError("Journal path escapes the run directory")
    return path


def read_manifest(run_dir):
    with (Path(run_dir) / "manifest.json").open(encoding="utf-8") as stream:
        manifest = json.load(stream)
    if manifest.get("version") != 1:
        raise JournalError("Unsupported tracking manifest version")
    if manifest.get("backend") not in {"swanlab", "wandb"}:
        raise JournalError("Unsupported tracking backend")
    for name in ("run_id", "project", "name", "native_dir"):
        if not isinstance(manifest.get(name), str) or not manifest[name]:
            raise JournalError(f"Manifest requires a non-empty {name}")
    if not Path(manifest["native_dir"]).is_absolute():
        raise JournalError("native_dir must be an absolute path")
    sessions = manifest.get("sessions")
    if not isinstance(sessions, list) or not sessions:
        raise JournalError("Manifest requires at least one session")
    ids = set()
    for session in sessions:
        session_id = session.get("id")
        if not isinstance(session_id, str) or not session_id or session_id in ids:
            raise JournalError("Session ids must be non-empty and unique")
        ids.add(session_id)
        if type(session.get("closed")) is not bool:
            raise JournalError("Session closed must be a boolean")
        if type(session.get("start_step")) is not int or session["start_step"] < 0:
            raise JournalError("Session start_step must be a non-negative integer")
        local_path(run_dir, session.get("events"))
    return manifest


def target_sessions(manifest, session_id=None):
    sessions = manifest["sessions"]
    if session_id is None:
        return sessions
    for index, session in enumerate(sessions):
        if session["id"] == session_id:
            return sessions[: index + 1]
    raise JournalError(f"Unknown target session: {session_id}")


def validate_event(event):
    if not isinstance(event, dict):
        raise JournalError("Each journal event must be an object")
    if type(event.get("step")) is not int or event["step"] < 0:
        raise JournalError("Event step must be a non-negative integer")
    for field in ("values", "images"):
        if not isinstance(event.get(field, {}), dict):
            raise JournalError(f"Event {field} must be an object")
    return event


def _iter_session_events(run_dir, session, *, follow, poll_interval):
    """Yield complete records in step order from one session's journal."""
    path = local_path(run_dir, session["events"])
    previous_step = -1
    with path.open("rb") as stream:
        while True:
            position = stream.tell()
            line = stream.readline()
            if not line.endswith(b"\n"):
                if not follow:
                    return
                # A live append may have written only part of its final line.
                stream.seek(position)
                latest = target_sessions(read_manifest(run_dir), session["id"])[-1]
                if not latest["closed"]:
                    time.sleep(poll_interval)
                    continue
                # Read again after close to catch an append that raced the first read.
                line = stream.readline()
                if not line.endswith(b"\n"):
                    return

            try:
                event = validate_event(json.loads(line))
            except (ValueError, UnicodeError) as exc:
                raise JournalError(f"Invalid journal record at {path.name}:{position}") from exc
            step = event["step"]
            if step < previous_step:
                raise JournalError("Steps must be non-decreasing within a session")
            previous_step = step
            yield event


def iter_events(run_dir, sessions, *, follow=False, poll_interval=0.2):
    """Stream complete records, dropping abandoned steps after a rollback.

    A resumed session's start_step is the restored checkpoint step. Older
    sessions may contribute through that step, but not beyond it. The minimum
    of *all* subsequent boundaries handles multiple successive rollbacks.
    """
    cutoffs = [None] * len(sessions)
    boundary = None
    for index in range(len(sessions) - 1, -1, -1):
        cutoffs[index] = boundary
        start = sessions[index]["start_step"]
        boundary = start if boundary is None else min(boundary, start)
    for index, session in enumerate(sessions):
        cutoff = cutoffs[index]
        follow_session = follow and index == len(sessions) - 1
        for event in _iter_session_events(
            run_dir, session, follow=follow_session, poll_interval=poll_interval
        ):
            if cutoff is None or event["step"] <= cutoff:
                yield event


def merged_rows(events, flush_final=True):
    """Keep only one step in memory and merge all its image/scalar payloads."""
    pending = None
    for event in events:
        step = event["step"]
        if pending is not None and step < pending["step"]:
            raise JournalError("Replay steps decreased after applying resume boundaries")
        if pending is not None and step > pending["step"]:
            yield pending
            pending = None
        if pending is None:
            pending = {"step": step, "values": {}, "images": {}}
        for key, value in event.get("values", {}).items():
            pending["images"].pop(key, None)
            pending["values"][key] = value
        for key, value in event.get("images", {}).items():
            pending["values"].pop(key, None)
            pending["images"][key] = value
    if pending is not None and flush_final:
        yield pending


class SDKBackend:
    """Small public-API-only adapter; instantiated exclusively by the worker."""

    def __init__(self, manifest, mode):
        self.backend = manifest["backend"]
        self.minimum_step = 0
        root = Path(manifest["native_dir"])
        root.mkdir(parents=True, exist_ok=True)
        common = {
            "project": manifest["project"], "name": manifest["name"],
            "id": manifest["run_id"], "mode": mode,
            "config": manifest.get("config", {}),
        }
        if mode == "online":
            common["resume"] = "allow"
        if self.backend == "wandb":
            # Diagnostics from this helper are not training metrics, and offline
            # mode must not send SDK crash reports to a second service.
            os.environ["WANDB_ERROR_REPORTING"] = "false"
            import wandb

            self.sdk = wandb
            settings = wandb.Settings(
                x_disable_stats=True, x_disable_machine_info=True,
                disable_git=True, console="off", save_code=False,
            )
            self.run = wandb.init(
                **common, dir=str(root), entity=manifest.get("namespace"),
                settings=settings,
            )
            self.minimum_step = int(self.run.step) if mode == "online" else 0
            # Public run.dir points to the files/ child, not the sync directory.
            self.native_path = str(Path(self.run.dir).parent)
        else:
            import swanlab

            self.sdk = swanlab
            settings = swanlab.Settings(
                interactive=False,
                core={"skip_store": False},
                terminal={"proxy_type": "none"},
                probe={key: False for key in (
                    "hardware", "runtime", "requirements", "conda",
                    "git", "swanlab", "monitor",
                )},
                integration={"webhook": {"url": ""}},
            )
            self.run = swanlab.init(
                **common, log_dir=str(root), workspace=manifest.get("namespace"),
                settings=settings,
            )
            self.native_path = str(self.run.dir)

    def log(self, row, run_dir):
        if row["step"] < self.minimum_step:
            return False
        values = dict(row["values"])
        for key, relative in row["images"].items():
            path = local_path(run_dir, relative)
            if not path.is_file():
                raise JournalError(f"Journal image is missing: {relative}")
            values[key] = self.sdk.Image(str(path))
        if not values:
            return False
        if self.backend == "wandb":
            # merged_rows has collected every payload for this step.
            self.run.log(values, step=row["step"], commit=True)
        else:
            self.run.log(values, step=row["step"])
        return True

    def finish(self):
        # May block on a network outage. The process supervisor bounds this,
        # never a training thread or an SDK-private monkey-patch.
        self.run.finish()


def run_worker(run_dir, mode="online", session_id=None, follow=False,
               backend_factory=SDKBackend, poll_interval=0.2):
    run_dir = Path(run_dir).resolve()
    if mode not in {"online", "offline"}:
        raise ValueError("Worker mode must be online or offline")
    with upload_lock(run_dir):
        status = {
            "status": "starting", "pid": os.getpid(), "mode": mode,
            "rows_submitted": 0, "cloud_sync_confirmed": False,
        }

        def report(state):
            status.update(status=state, updated_at=time.time())
            atomic_json(run_dir / "status.json", status)

        report("starting")
        try:
            manifest = read_manifest(run_dir)
            sessions = target_sessions(manifest, session_id)
            status.update(backend=manifest["backend"], run_id=manifest["run_id"],
                          session=sessions[-1]["id"])
            backend = backend_factory(manifest, mode)
            status["native_path"] = backend.native_path
            report("running")
            last_report = time.monotonic()
            events = iter_events(run_dir, sessions, follow=follow, poll_interval=poll_interval)
            # A one-shot replay of a still-open session cannot know whether
            # another payload at the last step is about to be appended.
            flush_final = follow or sessions[-1]["closed"]
            for row in merged_rows(events, flush_final=flush_final):
                if backend.log(row, run_dir):
                    status["rows_submitted"] += 1
                    status["last_step_submitted"] = row["step"]
                if time.monotonic() - last_report >= 5:
                    report("running")
                    last_report = time.monotonic()
            # Publish the count before finish, which a supervisor may time out.
            report("running")
            backend.finish()
            status["native_log_completed"] = True
            report("finished")
        except Exception as exc:
            # Credentials and API response bodies do not belong in manifests or
            # status files. The isolated process log carries diagnostic details.
            status["error_type"] = type(exc).__name__
            report("error")
            stop_sdk_children()
            raise
    return 0


def stop_sdk_children():
    """Reap SDK services even when initialization failed before a parent poll."""
    try:
        import psutil
    except ImportError:
        return
    try:
        children = psutil.Process().children(recursive=True)
    except psutil.Error:
        return
    for child in children:
        try:
            child.terminate()
        except psutil.Error:
            pass
    _, remaining = psutil.wait_procs(children, timeout=1)
    for child in remaining:
        try:
            child.kill()
        except psutil.Error:
            pass


def watch_parent(expected_pid, poll_interval=0.2):
    """Stop following an abandoned session, including during a blocked SDK call."""
    while True:
        time.sleep(poll_interval)
        if os.getppid() != expected_pid:
            stop_sdk_children()
            # Do not enter SDK atexit/finish: the network may be unavailable.
            os._exit(143)


def start_parent_watchdog():
    value = os.environ.get("SP_AR_TRACKING_PARENT_PID")
    if value is None:
        return None
    expected_pid = int(value)
    if expected_pid <= 0:
        raise ValueError("SP_AR_TRACKING_PARENT_PID must be positive")
    thread = threading.Thread(target=watch_parent, args=(expected_pid,),
                              name="tracking-parent-watchdog", daemon=True)
    thread.start()
    return thread


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--mode", choices=("online", "offline"), default="online")
    parser.add_argument("--session", dest="session_id")
    parser.add_argument("--follow", action="store_true")
    args = parser.parse_args(argv)
    try:
        start_parent_watchdog()
        return run_worker(**vars(args))
    except UploaderBusy as exc:
        print(str(exc), file=sys.stderr)
        return BUSY_EXIT_CODE
    except Exception:
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    exit_code = main()
    if exit_code not in (0, BUSY_EXIT_CODE):
        # An incompletely initialized SDK can register an atexit handler that
        # retries finish forever. Its child services have already been stopped.
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(exit_code)
    raise SystemExit(exit_code)
