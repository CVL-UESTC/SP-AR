"""Durable experiment logging; platform SDKs run only in tracking_worker.py.

The JSONL journal supplies events for replay. Training checkpoints store the
tracking identity so a resumed run can append to the same journal.
"""

from __future__ import annotations

import atexit
import fcntl
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import threading
import time
import uuid
import warnings
from dataclasses import dataclass

import psutil
from accelerate.tracking import GeneralTracker, on_main_process
from accelerate.utils import broadcast_object_list
from omegaconf import OmegaConf


FINISH_TIMEOUT = 10.0
WORKER_POLL_INTERVAL = 0.1
_WORKER = Path(__file__).with_name("tracking_worker.py")


def _json_value(value):
    if isinstance(value, dict):
        return {str(k): _json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(v) for v in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "detach"):
        value = value.detach().cpu()
    if hasattr(value, "tolist"):
        return _json_value(value.tolist())
    raise TypeError(f"Unsupported tracking value: {type(value).__name__}")


def _safe_config(config):
    raw = OmegaConf.to_container(config, resolve=True) if OmegaConf.is_config(config) else dict(config)

    def redact(value):
        if isinstance(value, dict):
            result = {}
            for key, item in value.items():
                label = str(key).lower().replace("-", "_")
                secret = any(part in label for part in ("api_key", "password", "secret", "credential"))
                secret = secret or label in {"token", "access_token", "auth_token", "refresh_token"}
                result[str(key)] = "[REDACTED]" if secret else redact(item)
            return result
        if isinstance(value, (list, tuple)):
            return [redact(v) for v in value]
        return _json_value(value)

    return redact(raw)


def _atomic_json(path, data):
    path = Path(path)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("w", encoding="utf-8") as stream:
            json.dump(data, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    finally:
        temporary.unlink(missing_ok=True)


def _as_bool(value):
    return str(value).lower() in {"true", "1", "yes"}


def resolve_settings(config, saved=None):
    """CLI has already been merged into config; environment supplies fallbacks."""
    backend = str(config.get("log_backend") or os.environ.get("LOG_BACKEND", "swanlab")).lower()
    if backend not in {"wandb", "swanlab"}:
        raise ValueError("log_backend must be 'swanlab' or 'wandb'")
    mode = os.environ.get(f"{backend.upper()}_MODE", "offline")
    if backend == "wandb" and mode == "dryrun":
        mode = "offline"
    if mode not in {"online", "offline"}:
        raise ValueError(f"{backend} mode must be online or offline, got {mode!r}")
    saved = saved if saved and saved.get("backend") == backend else {}
    legacy_name = config.get("wandb_name") or "debug"
    legacy_project = config.get("wandb_project") or saved.get("project") or "SP-AR"
    if backend == "swanlab":
        name = config.get("swanlab_name") or legacy_name
        project = config.get("swanlab_project") or legacy_project
        namespace = config.get("swanlab_workspace") or os.environ.get("SWANLAB_WORKSPACE")
        root = config.get("swanlab_dir") or os.environ.get("SWANLAB_LOG_DIR", "train-log/swanlab_runs")
    else:
        name, project = legacy_name, legacy_project
        namespace = config.get("wandb_entity") or os.environ.get("WANDB_ENTITY")
        root = config.get("wandb_dir") or os.environ.get("WANDB_DIR", "train-log/wandb_runs")
    # Preserve the existing root/name convention while preventing absolute names
    # from silently discarding the configured root.
    name = str(saved.get("name") or name)
    if Path(name).is_absolute() or ".." in Path(name).parts:
        raise ValueError("Tracking name must be a relative name without '..'")
    return {
        "backend": backend, "mode": mode, "name": name,
        "project": str(project), "namespace": str(namespace) if namespace else None,
        "native_dir": str((Path(root).expanduser() / name).resolve()),
    }


def select_identity(config, saved_tracking=None, full_resume=False):
    saved = saved_tracking or {}
    if not full_resume or not saved.get("run_id") or _as_bool(config.get("tracking_new_run", False)):
        saved = {}
    settings = resolve_settings(config, saved)
    reuse = saved.get("backend") == settings["backend"]
    if reuse and (saved.get("project") != settings["project"] or saved.get("namespace") != settings["namespace"]):
        raise ValueError("Tracking project/workspace/entity changed during resume; set tracking_new_run=True to create a new run")
    run_id = str(saved["run_id"]) if reuse else uuid.uuid4().hex
    log_dir = Path(settings["native_dir"]) / "tracking" / run_id
    if reuse and saved.get("log_dir"):
        old_dir = Path(saved["log_dir"]).expanduser()
        if old_dir.is_dir():
            log_dir = old_dir
        else:
            warnings.warn("Previous local tracking directory is unavailable; retaining run ID in a new local directory. Copy old fragments here before replay to recover their history.")
    identity = {key: settings[key] for key in ("backend", "project", "name", "namespace")}
    identity.update(run_id=run_id, log_dir=str(log_dir.resolve()))
    return identity, settings


@dataclass(frozen=True)
class TrackingImage:
    pixels: object


def tracking_image(pixels):
    """Wrap an already scaled image; unlike some SDKs, never min/max normalize."""
    return TrackingImage(pixels)


def _save_image(pixels, destination):
    import numpy as np
    from PIL import Image

    if isinstance(pixels, Image.Image):
        image = pixels
    else:
        is_tensor = hasattr(pixels, "detach")
        if is_tensor:
            pixels = pixels.detach()
            if pixels.is_floating_point():
                pixels = pixels.float()
            pixels = pixels.cpu().numpy()
        array = np.asarray(pixels)
        if array.ndim == 3 and (is_tensor or (array.shape[0] in (1, 3, 4) and array.shape[-1] not in (1, 3, 4))):
            array = np.moveaxis(array, 0, -1)
        if array.ndim == 3 and array.shape[-1] == 1:
            array = array[..., 0]
        if np.issubdtype(array.dtype, np.floating):
            array = (np.nan_to_num(array).clip(0, 1) * 255).round().astype(np.uint8)
        elif array.dtype != np.uint8:
            array = array.clip(0, 255).astype(np.uint8)
        image = Image.fromarray(array)
    temporary = destination.with_suffix(".tmp")
    try:
        with temporary.open("wb") as stream:
            image.save(stream, format="PNG")
            stream.flush()
            # Media must be durable before any fsynced event can reference it.
            os.fsync(stream.fileno())
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


class _OwnedWorker:
    """Track exact child PID identities, including SDKs which start new sessions."""

    def __init__(self, command, log_path):
        self.identities = {}
        self.owner_token = uuid.uuid4().hex
        env = os.environ.copy()
        for key in ("RANK", "LOCAL_RANK", "WORLD_SIZE", "LOCAL_WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT", "GROUP_RANK"):
            env.pop(key, None)
        env["CUDA_VISIBLE_DEVICES"] = ""
        env["SP_AR_TRACKING_OWNER"] = self.owner_token
        env["SP_AR_TRACKING_PARENT_PID"] = str(os.getpid())
        with open(log_path, "ab", buffering=0) as output:
            self.process = subprocess.Popen(
                command, stdin=subprocess.DEVNULL, stdout=output, stderr=subprocess.STDOUT,
                start_new_session=True, env=env,
            )
        self.capture()

    def capture(self):
        try:
            parent = psutil.Process(self.process.pid)
            if self.process.pid in self.identities and parent.create_time() != self.identities[self.process.pid]:
                return
            for child in [parent, *parent.children(recursive=True)]:
                try:
                    self.identities[child.pid] = child.create_time()
                except psutil.Error:
                    pass
        except psutil.Error:
            pass

    def capture_orphans(self):
        # SDK services can detach and be reparented before a crashed worker is
        # polled. The inherited per-attempt nonce identifies only this task's
        # processes; never match a generic executable name or kill other runs.
        for process in psutil.process_iter(["uids"]):
            try:
                if process.info["uids"].real != os.getuid():
                    continue
                if process.environ().get("SP_AR_TRACKING_OWNER") == self.owner_token:
                    self.identities[process.pid] = process.create_time()
            except (psutil.Error, OSError):
                pass

    def _owned_processes(self):
        result = []
        for pid, created in list(self.identities.items()):
            try:
                process = psutil.Process(pid)
                if process.create_time() == created:
                    result.append(process)
            except psutil.Error:
                pass
        return result

    def stop(self, grace=0.2):
        self.capture()
        self.capture_orphans()
        owned = self._owned_processes()
        for process in owned:
            try:
                process.terminate()
            except psutil.Error:
                pass
        _, alive = psutil.wait_procs(owned, timeout=max(0, grace))
        for process in alive:
            try:
                if process.create_time() == self.identities.get(process.pid):
                    process.kill()
            except psutil.Error:
                pass
        try:
            self.process.wait(timeout=0.2)
        except subprocess.TimeoutExpired:
            pass


class _Supervisor:
    def __init__(self, run_dir, mode, session):
        self.run_dir = Path(run_dir)
        self.command = [sys.executable, str(_WORKER), str(run_dir), "--mode", mode, "--follow", "--session", session]
        self.stop_event = threading.Event()
        self.closing = threading.Event()
        self.worker = None
        self.success = False
        self.thread = threading.Thread(target=self._run, name="tracking-uploader", daemon=True)
        self.thread.start()

    def _run(self):
        backoff = 1.0
        try:
            while not self.stop_event.is_set():
                if self.worker is None:
                    if self.closing.is_set():
                        return
                    try:
                        self.worker = _OwnedWorker(self.command, self.run_dir / "uploader.log")
                    except Exception as error:
                        warnings.warn(f"Tracking uploader could not start: {error}; local journal is intact")
                        if self.stop_event.wait(backoff):
                            return
                        backoff = min(60.0, backoff * 2)
                        continue
                self.worker.capture()
                result = self.worker.process.poll()
                if result is not None:
                    self.worker.stop(grace=0)
                    self.worker = None
                    if self.closing.is_set():
                        self.success = result == 0
                        return
                    if result == 75:
                        warnings.warn("Another uploader owns this run; local logging continues. Replay after it finishes.")
                    else:
                        warnings.warn(f"Tracking uploader exited ({result}); retrying in {backoff:g}s. Local journal is intact.")
                    if self.stop_event.wait(backoff):
                        return
                    backoff = min(60.0, backoff * 2)
                else:
                    self.stop_event.wait(WORKER_POLL_INTERVAL)
        finally:
            if self.worker is not None:
                self.worker.stop(grace=0)

    def finish(self, timeout):
        # The writer has already closed its manifest session. A running worker
        # sees that marker; a failed worker need not restart during shutdown.
        self.closing.set()
        self.thread.join(timeout=max(0, timeout - 0.5))
        self.stop_event.set()
        self.thread.join(timeout=0.5)
        return self.success


class DurableTracker(GeneralTracker):
    name = "durable"
    requires_logging_directory = False
    main_process_only = True

    def __init__(self, config):
        # This constructor is executed on every DDP rank. No IO or processes.
        super().__init__()
        self.config = config
        self.identity = None
        self.settings = None
        self.start_step = 0
        self.stream = None
        self.writer_lock = None
        self.supervisor = None
        self.finished = False
        self.counter = 0

    @property
    def tracker(self):
        return self

    def configure(self, saved_tracking=None, full_resume=False, start_step=0):
        self.identity, self.settings = select_identity(self.config, saved_tracking, full_resume)
        self.start_step = int(start_step)

    @on_main_process
    def start(self):
        if self.stream is not None:
            return
        if self.identity is None:
            self.configure()
        self.run_dir = Path(self.identity["log_dir"])
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.writer_lock = (self.run_dir / "writer.lock").open("a")
        try:
            fcntl.flock(self.writer_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            self.writer_lock.close()
            self.writer_lock = None
            raise RuntimeError("Another training process is writing this tracking run; use tracking_new_run=True") from error
        manifest_path = self.run_dir / "manifest.json"
        if manifest_path.exists():
            self.manifest = json.loads(manifest_path.read_text())
            for field in ("backend", "run_id", "project", "namespace"):
                if self.manifest.get(field) != self.identity.get(field):
                    raise ValueError(f"Tracking manifest {field} does not match checkpoint")
            # writer.lock proves no previous training process is still writing.
            # An interrupted session's tail must no longer wait for appends.
            for session in self.manifest["sessions"]:
                session["closed"] = True
        else:
            self.manifest = {"version": 1, **self.identity, "sessions": []}
        safe_config = _safe_config(self.config)
        self.manifest.update(native_dir=self.settings["native_dir"], name=self.identity["name"], config=safe_config)
        session_id = f"{time.time_ns()}-{uuid.uuid4().hex[:8]}"
        self.session_dir = self.run_dir / "sessions" / session_id
        (self.session_dir / "media").mkdir(parents=True)
        self.session = {"id": session_id, "events": str((self.session_dir / "events.jsonl").relative_to(self.run_dir)),
                        "closed": False, "start_step": self.start_step}
        self.manifest["sessions"].append(self.session)
        _atomic_json(self.session_dir / "config.json", safe_config)
        directory_fd = os.open(self.session_dir.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
        self.stream = (self.session_dir / "events.jsonl").open("a", encoding="utf-8")
        _atomic_json(manifest_path, self.manifest)
        self.supervisor = _Supervisor(self.run_dir, self.settings["mode"], session_id)
        atexit.register(self.finish)
        print(f"[tracking] {self.settings['backend']} ({self.settings['mode']}), run={self.identity['run_id']}, local={self.run_dir}", flush=True)

    @on_main_process
    def log(self, values, step=None, **kwargs):
        if self.stream is None or self.finished:
            raise RuntimeError("Tracking is not active")
        if step is None:
            raise ValueError("Durable training logs require an explicit global step")
        scalars, images = {}, {}
        for key, value in values.items():
            if isinstance(value, TrackingImage):
                destination = self.session_dir / "media" / f"{int(step)}-{self.counter}.png"
                self.counter += 1
                _save_image(value.pixels, destination)
                images[str(key)] = str(destination.relative_to(self.run_dir))
            else:
                scalars[str(key)] = _json_value(value)
        record = {"step": int(step), "values": scalars, "images": images}
        self.stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        self.stream.flush()

    @on_main_process
    def flush(self):
        if self.stream is not None and not self.stream.closed:
            self.stream.flush()
            os.fsync(self.stream.fileno())
            for directory in (self.session_dir / "media", self.session_dir):
                fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
                try:
                    os.fsync(fd)
                finally:
                    os.close(fd)

    @on_main_process
    def finish(self):
        if self.finished or self.stream is None:
            return
        started = time.monotonic()
        self.finished = True
        self.flush()
        self.stream.close()
        self.session["closed"] = True
        _atomic_json(self.run_dir / "manifest.json", self.manifest)
        success = self.supervisor.finish(max(0, FINISH_TIMEOUT - (time.monotonic() - started))) if self.supervisor else False
        if self.writer_lock is not None:
            self.writer_lock.close()
            self.writer_lock = None
        atexit.unregister(self.finish)
        command = f"python runs/sync_tracking.py {shlex.quote(str(self.run_dir))}"
        if not success or self.settings["mode"] == "offline":
            print(f"[tracking] Local logs retained. To upload/replay: {command}", flush=True)


def initialize_tracking(accelerator, tracker, saved_tracking=None, full_resume=False, start_step=0):
    """Select identity on global rank 0 and include it in every rank's state."""
    payload = [None]
    if accelerator.is_main_process:
        try:
            tracker.configure(saved_tracking, full_resume, start_step)
            accelerator.init_trackers(tracker.identity["project"])
            payload[0] = {"identity": tracker.identity}
        except Exception as error:
            payload[0] = {"error": f"{type(error).__name__}: {error}"}
    if accelerator.num_processes > 1:
        broadcast_object_list(payload, from_process=0)
    if "error" in payload[0]:
        raise RuntimeError(payload[0]["error"])
    tracker.identity = payload[0]["identity"]
    return tracker.identity.copy()


def flush_tracking(accelerator):
    if accelerator.is_main_process:
        for tracker in accelerator.trackers:
            if isinstance(tracker, DurableTracker):
                tracker.flush()


def sync_run(run_dir, mode="online", timeout=300):
    """Bounded explicit replay. Exit 0 means SDK finished, not a cloud receipt."""
    run_dir = Path(run_dir).expanduser().resolve()
    if not (run_dir / "manifest.json").is_file():
        raise ValueError(f"No tracking manifest in {run_dir}")
    if mode not in {"online", "offline"} or timeout <= 0:
        raise ValueError("mode must be online/offline and timeout must be positive")
    with (run_dir / "writer.lock").open("a") as writer_lock:
        try:
            fcntl.flock(writer_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("[tracking] This experiment is still training. Replay after training exits; local records retained.")
            return 75
        # Once no writer remains, EOF is final even after a killed trainer.
        # Seal abandoned sessions so their last complete step is replayed.
        manifest = json.loads((run_dir / "manifest.json").read_text())
        for session in manifest.get("sessions", []):
            session["closed"] = True
        _atomic_json(run_dir / "manifest.json", manifest)
        return _sync_closed_run(run_dir, mode, timeout)


def _sync_closed_run(run_dir, mode, timeout):
    command = [sys.executable, str(_WORKER), str(run_dir), "--mode", mode]
    worker = _OwnedWorker(command, run_dir / "uploader.log")
    deadline = time.monotonic() + timeout
    try:
        while time.monotonic() < deadline:
            worker.capture()
            result = worker.process.poll()
            if result is not None:
                if result:
                    print(f"[tracking] Replay exited ({result}); inspect {run_dir / 'uploader.log'}. Local records retained.")
                else:
                    print("[tracking] SDK replay finished. Local records retained; verify the experiment page before considering upload complete.")
                return result
            time.sleep(min(WORKER_POLL_INTERVAL, max(0, deadline - time.monotonic())))
        print(f"[tracking] Replay timed out after {timeout:g}s; local records retained. Retry the same command when connected.")
        return 124
    finally:
        worker.stop(grace=0)
