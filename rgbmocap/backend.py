"""Bridge between ComfyUI and a local RGB MoCap installation.

RGB MoCap (https://github.com/toyxyz/toyxyz_RGBMocap) keeps every AI model in
its own pinned Python runtime. This module never imports those runtimes into
ComfyUI: it launches RGB MoCap's own worker stages as subprocesses, reads their
@@MOCAP@@ progress events and maps them to ComfyUI progress/cancellation.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

PACK_DIR = Path(__file__).resolve().parents[1]
HELPER = Path(__file__).with_name('bridge_helper.py')
CONFIG = PACK_DIR / 'rgbmocap_config.json'
EVENT = '@@MOCAP@@'
BRIDGE = '@@BRIDGE@@'

MOTION_MODELS = ('exmr', 'gvhmr', 'flowhmr')


class RGBMocapError(RuntimeError):
    pass


# --------------------------------------------------------------------------- install discovery

def _candidates(hint: str | None):
    if hint:
        yield Path(hint)
    if os.environ.get('RGBMOCAP_ROOT'):
        yield Path(os.environ['RGBMOCAP_ROOT'])
    try:
        saved = json.loads(CONFIG.read_text(encoding='utf-8')).get('rgbmocap_root')
        if saved:
            yield Path(saved)
    except (OSError, ValueError):
        pass
    # Common layouts: next to the node pack, or inside it.
    real = PACK_DIR.resolve()
    for base in (real, real.parent, PACK_DIR.parent, PACK_DIR.parent.parent):
        yield base / 'toyxyz_RGBMocap'
        yield base / 'RGBMocap'


def is_install(path: Path) -> bool:
    return (path / 'worker_boot.py').is_file() and (path / 'mocap' / 'worker.py').is_file()


def find_root(hint: str | None = None) -> Path:
    tried = []
    for path in _candidates(hint.strip() if hint else None):
        path = path.expanduser()
        tried.append(str(path))
        if is_install(path):
            return path.resolve()
    raise RGBMocapError(
        'RGB MoCap installation not found. Clone https://github.com/toyxyz/toyxyz_RGBMocap, run install.cmd, '
        'then set "rgbmocap_root" in the RGB MoCap Backend node (or the RGBMOCAP_ROOT environment variable). '
        'Tried: ' + '; '.join(dict.fromkeys(tried)))


def save_root(root: Path):
    try:
        CONFIG.write_text(json.dumps({'rgbmocap_root': str(root)}, indent=2), encoding='utf-8')
    except OSError:
        pass


# --------------------------------------------------------------------------- backend

@dataclass
class Backend:
    root: Path
    compute_mode: str = 'auto'          # auto | low_memory
    resource_safety: bool = True
    free_comfy_vram: bool = True
    extra_env: dict = field(default_factory=dict)

    # ---- environment -------------------------------------------------------
    @property
    def shared_python(self) -> Path:
        return self.root / 'runtime' / 'python.exe'

    def check_installed(self):
        if not self.shared_python.is_file():
            raise RGBMocapError(f'RGB MoCap at {self.root} is not installed yet. Run install.cmd in that folder first.')
        if (self.root / '.setup' / 'git-sync.pending').exists():
            raise RGBMocapError('RGB MoCap update was not completed. Run install.cmd in ' + str(self.root))

    def env(self, **overrides) -> dict:
        env = dict(os.environ)
        for key in ('PYTHONHOME', 'PYTHONPATH', 'VIRTUAL_ENV', 'CONDA_PREFIX'):
            env.pop(key, None)
        env.update(
            RGB_MOCAP_MANAGED='1', RGB_MOCAP_DATA=str(self.root), PYTHONDONTWRITEBYTECODE='1',
            HF_HOME=str(self.root / 'cache/huggingface'), TORCH_HOME=str(self.root / 'cache/torch'),
            XDG_CACHE_HOME=str(self.root / 'cache'), PYTHONIOENCODING='utf-8', PYTHONUNBUFFERED='1',
            PYTHONUTF8='1', RGB_MOCAP_COMPUTE_MODE=self.compute_mode,
            RGB_MOCAP_RESOURCE_SAFETY='1' if self.resource_safety else '0')
        env.update({k: str(v) for k, v in self.extra_env.items()})
        env.update({k: str(v) for k, v in overrides.items()})
        return env

    # ---- helper queries (run in the private runtime, quick) ----------------
    def query(self, command: str, *args) -> object:
        self.check_installed()
        cmd = [str(self.shared_python), '-I', '-X', 'utf8', '-B', str(HELPER), str(self.root), command, *map(str, args)]
        proc = subprocess.run(cmd, cwd=str(self.root), env=self.env(), capture_output=True, text=True,
                              encoding='utf-8', errors='replace', creationflags=_NO_WINDOW, timeout=300)
        for line in proc.stdout.splitlines():
            if line.startswith(BRIDGE):
                return json.loads(line[len(BRIDGE):])
        raise RGBMocapError(f'RGB MoCap helper "{command}" failed:\n{(proc.stderr or proc.stdout)[-3000:]}')

    def worker_command(self, stage: str, *args) -> list[str]:
        return self.query('command', stage, *args)

    def models(self, tool: str, stages) -> list[dict]:
        return self.query('models', tool, *stages)

    # ---- run one worker stage ---------------------------------------------
    def run_stage(self, stage: str, args, *, label: str = '', progress=None, env=None, log=None,
                  stage_index=0, stage_count=1) -> list[dict]:
        """Run one RGB MoCap worker stage, returning its parsed events.

        Raises RGBMocapError on failure; supports ComfyUI interruption.
        """
        command = self.worker_command(stage, *args)
        events: list[dict] = []
        tail: list[str] = []
        _log(log, f'[RGBMocap] >>> {label or stage}: {" ".join(command[3:])}')
        proc = subprocess.Popen(command, cwd=str(self.root), env=self.env(**(env or {})),
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, encoding='utf-8',
                                errors='replace', creationflags=_NO_WINDOW, bufsize=1)
        try:
            for raw in proc.stdout:
                _check_interrupt(proc)
                line = raw.rstrip('\r\n')
                if line.startswith(EVENT) or (EVENT in line):
                    try:
                        event = json.loads(line[line.index(EVENT) + len(EVENT):])
                    except ValueError:
                        continue
                    events.append(event)
                    kind = event.get('type')
                    if kind == 'progress' and progress is not None:
                        cur, tot = event.get('current') or 0, event.get('total') or 0
                        frac = (cur / tot) if tot else 0.0
                        progress(stage_index + min(max(frac, 0.0), 1.0), stage_count,
                                 event.get('message') or label or stage)
                    if kind in ('failed', 'blocked', 'complete', 'prepared', 'compute_plan', 'downloaded', 'warning'):
                        _log(log, f'[RGBMocap] {stage}: {kind} {_short(event)}')
                else:
                    tail = (tail + [line])[-60:]
                    if line.strip():
                        _log(log, f'[RGBMocap:{stage}] {line}')
            code = proc.wait()
        except BaseException:
            _kill(proc)
            raise
        failed = next((e for e in events if e.get('type') in ('failed', 'blocked')), None)
        if failed is not None or code != 0:
            if failed and failed.get('type') == 'blocked':
                raise RGBMocapError(f'{label or stage}: required model files are missing: {failed.get("models")}. '
                                    'Use the "RGB MoCap Model Manager" node (auto-download) or import gated files.')
            message = failed.get('message') if failed else ''
            raise RGBMocapError(f'{label or stage} failed (exit {code}). {message}\n' + '\n'.join(tail[-25:]))
        if progress is not None:
            progress(stage_index + 1, stage_count, (label or stage) + ' done')
        return events


# --------------------------------------------------------------------------- utilities

_NO_WINDOW = getattr(subprocess, 'CREATE_NO_WINDOW', 0)


def _short(event: dict) -> str:
    text = json.dumps({k: v for k, v in event.items() if k not in ('type', 'manifest')}, ensure_ascii=False)
    return text if len(text) < 400 else text[:400] + '...'


def _log(log, text):
    if log is not None:
        log(text)
    else:
        print(text, flush=True)


def _kill(proc: subprocess.Popen):
    if proc.poll() is not None:
        return
    try:
        if os.name == 'nt':
            subprocess.run(['taskkill', '/PID', str(proc.pid), '/T', '/F'], capture_output=True,
                           creationflags=_NO_WINDOW)
        else:
            proc.kill()
    except OSError:
        pass
    try:
        proc.wait(timeout=15)
    except subprocess.TimeoutExpired:
        pass


def _check_interrupt(proc):
    try:
        import comfy.model_management as mm
    except ImportError:
        return
    if mm.processing_interrupted():
        _kill(proc)
        mm.throw_exception_if_processing_interrupted()


def free_comfy_vram():
    try:
        import comfy.model_management as mm
        mm.unload_all_models()
        mm.soft_empty_cache()
    except Exception:
        pass


def file_digest(path: Path, chunk=1 << 20) -> str:
    """Fast identity of a video: size + head/tail bytes."""
    h = hashlib.sha256()
    size = path.stat().st_size
    h.update(str(size).encode())
    with path.open('rb') as f:
        h.update(f.read(chunk))
        if size > chunk:
            f.seek(max(size - chunk, 0))
            h.update(f.read(chunk))
    return h.hexdigest()[:16]


def new_request_path(folder: Path, prefix: str) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    return folder / f'{prefix}-{uuid.uuid4().hex}.json'


def atomic_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(value, indent=1), encoding='utf-8')
    os.replace(tmp, path)


def now_stamp():
    return time.strftime('%Y%m%d-%H%M%S')
