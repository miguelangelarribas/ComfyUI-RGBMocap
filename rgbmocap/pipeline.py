"""High level RGB MoCap jobs: reconstruct, export, retarget, model management."""
from __future__ import annotations

import json
import shutil
import uuid
from pathlib import Path

from .backend import Backend, RGBMocapError, atomic_json, file_digest, free_comfy_vram

ALL_MODELS = ('exmr', 'gvhmr', 'flowhmr', 'gemx')
# Files a user must obtain manually (registration / gated access) and import.
MANUAL_KEYS = ('smplx', 'smpl', 'smplh', 'mano_right', 'flow_sam', 'flow_sam_config', 'flow_mhr',
               'exmr_sapiens', 'flow_vggt', 'hand_hamer', 'footmr', 'vitpose_wholebody')


def correction_dict(enabled, preset='normal', mode='flat', foot_lock=True, hand_lock=False, floor=None,
                    pelvis_offset=0.0):
    return dict(enabled=bool(enabled), preset=preset, mode=mode, foot_lock=bool(foot_lock),
                hand_lock=bool(hand_lock), auto_floor=floor is None, floor=float(floor or 0.0),
                pelvis_offset=float(pelvis_offset))


def result_kind(model, options, correction):
    if model == 'gemx':
        return None  # decided by the GEM-X pipeline
    refine = model == 'gvhmr' and options.get('htd_refine', False)
    foot = model == 'gvhmr' and options.get('footmr', False)
    hand = model == 'gvhmr' and options.get('handflow', False)
    return ('corrected_' if correction['enabled'] else '') + ('handflow_' if hand else '') + \
        ('footmr_' if foot else '') + ('refined' if refine else 'initial')


def required_stages(model, options=None, correction=True):
    options = options or {}
    if model == 'gemx':
        return ['gemx_reconstruct']
    base = {'gvhmr': ['track', 'gvhmr'], 'flowhmr': ['track', 'flow_camera', 'flow_features', 'flowhmr'],
            'exmr': ['track', 'exmr_preprocess', 'exmr_features', 'exmr']}[model]
    if model == 'gvhmr':
        if options.get('htd_refine'):
            base += ['pva', 'refine']
        if options.get('footmr'):
            base += ['footmr']
        if options.get('handflow'):
            base += ['handflow']
    if correction:
        base += ['correct']
    base += ['flow_export' if model == 'flowhmr' else 'export']
    return base


def model_report(backend: Backend, model, options=None, correction=True):
    stages = required_stages(model, options, correction)
    if model != 'flowhmr' or options is None or options.get('flow_interval', -1) == -1:
        stages = [s for s in stages if s != 'flow_camera']
    return backend.models(model, stages)


def format_report(model, rows):
    lines = [f'RGB MoCap model files for {model.upper()}:']
    for r in rows:
        state = 'READY  ' if r['ready'] else ('missing (auto)' if r['auto'] else 'MISSING - manual download/registration')
        lines.append(f"  [{state}] {r['name']}  ({r['key']})")
        if not r['ready'] and not r['auto']:
            lines.append(f"        get it from: {r['page']}  -> then import it with the Model Manager node")
    return '\n'.join(lines)


# --------------------------------------------------------------------------- reconstruct

def reconstruct(backend: Backend, video: Path, model: str, out_root: Path, *, start=0.0, end=0.0,
                options=None, correction=None, progress=None, log=None) -> dict:
    options = options or {}
    correction = correction or correction_dict(True)
    video = Path(video).resolve()
    if not video.is_file():
        raise RGBMocapError(f'Video not found: {video}')
    backend.check_installed()
    missing = [r for r in model_report(backend, model, options, correction['enabled']) if not r['ready']]
    if missing:
        raise RGBMocapError(format_report(model, missing) +
                            '\nRun the "RGB MoCap Model Manager" node with action=download_auto first; '
                            'files marked MANUAL need registration on the provider site.')
    if backend.free_comfy_vram:
        free_comfy_vram()
    stem = ''.join(c if c.isalnum() or c in '-_' else '_' for c in video.stem)[:60]
    saved_root = Path(out_root) / f'{stem}_{file_digest(video)}'
    saved_root.parent.mkdir(parents=True, exist_ok=True)
    end_value = float(end) if end and end > start else None

    if model == 'gemx':
        return _reconstruct_gemx(backend, video, saved_root, start, end_value, correction, progress, log)

    kind = result_kind(model, options, correction)
    env = {}
    if model == 'exmr':
        env['RGB_MOCAP_EXMR_OPTIONS'] = json.dumps({'static_camera': bool(options.get('static_camera', True)),
                                                    'smoothing': 'global' if options.get('smoothing', True) else 'none'})
    if model == 'flowhmr':
        env.update(RGB_MOCAP_FLOW_INTERVAL=str(int(options.get('flow_interval', 0))),
                   RGB_MOCAP_FLOW_FAST_SAM='1', RGB_MOCAP_FLOW_BATCH4='1', RGB_MOCAP_FLOW_GPU_CROP='1',
                   RGB_MOCAP_FLOW_HAND_STRIDE4='1', RGB_MOCAP_FLOW_HAMER='1' if options.get('hamer') else '0')
    prepare = ['--video', str(video), '--start', str(float(start)), '--project', str(saved_root),
               '--motion-tool', model, '--result', kind]
    if end_value is not None:
        prepare += ['--end', str(end_value)]
    if correction['enabled']:
        if not correction['auto_floor']:
            prepare += ['--floor', str(correction['floor'])]
        prepare += ['--correction-preset', correction['preset'], '--correction-mode', correction['mode'],
                    '--foot-lock', str(int(correction['foot_lock'])), '--hand-lock', str(int(correction['hand_lock'])),
                    '--pelvis-offset', str(correction['pelvis_offset'])]
    stages = required_stages(model, options, correction['enabled'])
    total = len(stages) + 2
    events = backend.run_stage('prepare', prepare, label='Prepare video', progress=progress, env=env, log=log,
                               stage_index=0, stage_count=total)
    prepared = next((e for e in events if e.get('type') == 'prepared'), None)
    if not prepared:
        raise RGBMocapError('RGB MoCap did not report the prepared project.')
    project = Path(prepared['project'])
    for i, stage in enumerate(stages, start=1):
        args = ['--project', str(project)]
        if stage in ('export', 'flow_export', 'footmr', 'handflow', 'correct'):
            args += ['--result', kind]
        backend.run_stage(stage, args, label=stage, progress=progress, env=env, log=log,
                          stage_index=i, stage_count=total)
    backend.run_stage('rig', ['--project', str(project), '--result', kind], label='Prepare Mixamo bone rig',
                      progress=progress, env=env, log=log, stage_index=total - 1, stage_count=total)
    return _motion(backend, project, kind, model, video)


def _reconstruct_gemx(backend, video, saved_root, start, end, correction, progress, log):
    configured = backend.query('gemx_configured')
    if configured is not True:
        raise RGBMocapError('GEM-X runtime is not set up. Run Setup_GEMX.cmd in the RGB MoCap folder '
                            f'(after reviewing the NVIDIA terms). Details: {configured}')
    if end is None:
        end = start + 60.0
    if end - start > 60.001:
        raise RGBMocapError('GEM-X processes up to 60 seconds. Set end_seconds (or trim the video).')
    options = backend.query('correction_options', json.dumps(
        {k: correction[k] for k in ('auto_floor', 'floor', 'mode', 'foot_lock', 'hand_lock', 'preset', 'pelvis_offset')}))
    folder = backend.root / 'cache' / 'worker_jobs'
    folder.mkdir(parents=True, exist_ok=True)
    request = folder / (uuid.uuid4().hex + '.json')
    atomic_json(request, dict(version=1, root=str(saved_root), video=str(video), start=float(start),
                              end=float(_clip_end(backend, video, end)), correct=bool(correction['enabled']),
                              correction=options))
    try:
        events = backend.run_stage('gemx_reconstruct', ['--request', str(request)], label='GEM-X reconstruct',
                                   progress=progress, log=log)
    finally:
        request.unlink(missing_ok=True)
    ready = next((e for e in events if e.get('type') == 'gemx_ready'), None)
    if not ready:
        raise RGBMocapError('GEM-X did not report a result.')
    return _motion(backend, Path(ready['project']), ready.get('result') or 'initial', 'gemx', video)


def _clip_end(backend, video, end):
    try:
        import av  # PyAV ships with ComfyUI
        with av.open(str(video)) as container:
            duration = float(container.duration or 0) / 1_000_000
        if duration > 0:
            return min(end, duration)
    except Exception:
        pass
    return end


def _motion(backend, project, kind, model, video) -> dict:
    source = backend.query('selected_export', str(project), kind)
    if not source:
        raise RGBMocapError(f'RGB MoCap finished but no exportable motion was published for "{kind}" in {project}.')
    info = dict(project=str(project), kind=kind, model=model, source=str(source), video=str(video),
                name=Path(video).stem)
    try:
        state = json.loads((Path(project) / 'project.json').read_text(encoding='utf-8'))
        info.update(fps=state.get('fps', 30), frames=state.get('frames'))
    except (OSError, ValueError):
        info.update(fps=30)
    return info


# --------------------------------------------------------------------------- source export (FBX / BVH)

def export_source(backend: Backend, motion: dict, target: Path, fmt='fbx', *, prepend_tpose=False,
                  place_at_origin=False, symmetric_rest=False, bvh_profile='generic', fbx_compatibility=False,
                  log=None, progress=None) -> Path:
    project = Path(motion['project'])
    target = Path(target).resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    source = backend.query('selected_export', str(project), motion['kind'])
    if not source:
        raise RGBMocapError('The selected motion is no longer current. Run the reconstruction node again.')
    row = dict(project=str(project), kind=motion['kind'], source=source, target=str(target),
               rig_name=motion.get('name') or 'Person 1', prepend_tpose=bool(prepend_tpose),
               bvh_profile=bvh_profile, place_at_origin=bool(place_at_origin),
               symmetric_rest=bool(symmetric_rest) and motion['model'] != 'gemx',
               origin_group=str(project.resolve()), animate_camera=True, background_refine=False,
               camera_translation_scale=1.0)
    if fmt == 'fbx' and fbx_compatibility:
        row['fbx_compatibility'] = True
    request = project / ('.fbx-export-' + uuid.uuid4().hex + '.json')
    atomic_json(request, [row])
    stage = 'copy_bvh' if fmt == 'bvh' else 'save_fbx'
    try:
        backend.run_stage(stage, ['--project', str(project), '--output', str(request)],
                          label=f'Export {fmt.upper()}', log=log, progress=progress)
    finally:
        request.unlink(missing_ok=True)
        for leftover in target.parent.glob('.' + target.name + '.rgbmocap-*'):
            shutil.rmtree(leftover, ignore_errors=True) if leftover.is_dir() else leftover.unlink(missing_ok=True)
    if not target.is_file():
        raise RGBMocapError(f'Export finished without writing {target}')
    return target


def ensure_bvh(backend: Backend, motion: dict, log=None) -> Path:
    """A plain BVH of the selected motion (cached next to the project), for previews."""
    source = Path(motion['source'])
    if source.suffix.lower() == '.bvh':
        return source
    target = Path(motion['project']) / 'comfyui' / f"{motion['kind']}.bvh"
    if target.is_file() and source.is_file() and target.stat().st_mtime >= source.stat().st_mtime:
        return target
    target.unlink(missing_ok=True)
    return export_source(backend, motion, target, 'bvh', log=log)


# --------------------------------------------------------------------------- character retarget (Mixamo etc.)

def _character_job(backend, job, args_extra=(), log=None, progress=None, label='Character'):
    folder = backend.root / 'cache' / 'comfyui_character_jobs'
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / ('job-' + uuid.uuid4().hex + '.json')
    atomic_json(path, job)
    try:
        backend.run_stage('character', ['--request', str(path), *args_extra], label=label, log=log, progress=progress)
    finally:
        path.unlink(missing_ok=True)
    complete = Path(job['output']) / 'complete.json'
    if not complete.is_file():
        raise RGBMocapError(f'{label} did not complete (see console).')
    return json.loads(complete.read_text(encoding='utf-8'))


def retarget_character(backend: Backend, motion: dict, character: Path, target: Path, *, include_mesh=True,
                       fmt='fbx', characters_root: Path, log=None, progress=None) -> Path:
    character = Path(character).resolve()
    if not character.is_file():
        raise RGBMocapError(f'Character file not found: {character}')
    if character.suffix.lower() == '.fbx':
        with character.open('rb') as f:
            if not f.read(18).startswith(b'Kaydara FBX Binary'):
                raise RGBMocapError(f'{character.name} is an ASCII FBX. Blender (used for retargeting) only reads '
                                    'binary FBX: download it again from Mixamo ("FBX Binary") or re-save it as binary.')
    ident = 'c' + file_digest(character)
    char_dir = Path(characters_root) / ident
    asset = char_dir / 'asset'
    if not (asset / 'import.json').is_file():
        if asset.exists():
            shutil.rmtree(asset, ignore_errors=True)
        char_dir.mkdir(parents=True, exist_ok=True)
        _character_job(backend, dict(mode='import', file=str(character), output=str(asset), id=ident),
                       log=log, progress=progress, label='Import character')
    animation = 'animation-' + uuid.uuid4().hex
    takes = [dict(project=motion['project'], start=0.0)]
    extra = [] if motion['model'] == 'gemx' else ['--project', motion['project']]
    result = _character_job(backend, dict(mode='retarget', output=str(char_dir / animation), asset=str(asset),
                                          id=ident, animation=animation, result=motion['kind'],
                                          source_name=motion.get('name') or 'Person 1', takes=takes),
                            extra, log=log, progress=progress, label='Retarget motion')
    target = Path(target).resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    _character_job(backend, dict(mode='export', output=str(char_dir / ('export-' + uuid.uuid4().hex)),
                                 animation=str(char_dir / animation), takes=result['takes'], files=[str(target)],
                                 source_name=character.stem, format=fmt, include_mesh=bool(include_mesh) and fmt == 'fbx'),
                   log=log, progress=progress, label='Export character')
    if not target.is_file():
        raise RGBMocapError(f'Character export finished without writing {target}')
    return target


# --------------------------------------------------------------------------- model manager

# Official alternative sources for files RGB MoCap fetches from Google Drive
# (Drive quotas often block automated downloads). Imports are SHA-256 verified
# by RGB MoCap itself, so a mismatching file is rejected.
FALLBACK_URLS = {
    'yolo': 'https://github.com/ultralytics/assets/releases/download/v8.1.0/yolov8x.pt',
}


def _fetch(url: str, target: Path, log=None):
    import urllib.request
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.name + '.part')
    request = urllib.request.Request(url, headers={'User-Agent': 'ComfyUI-RGBMocap'})
    with urllib.request.urlopen(request, timeout=60) as response, part.open('wb') as out:
        shutil.copyfileobj(response, out, 1 << 20)
    part.replace(target)
    return target


def download_models(backend: Backend, model: str, options=None, log=None, progress=None):
    rows = model_report(backend, model, options, True)
    todo = [r for r in rows if not r['ready'] and r['auto']]
    done, failed = [], []
    for i, r in enumerate(todo):
        try:
            backend.run_stage('download', ['--model', r['key']], label='Download ' + r['name'], log=log,
                              progress=progress, stage_index=i, stage_count=max(len(todo), 1))
            done.append(r['name'])
        except RGBMocapError as error:
            if r['key'] in FALLBACK_URLS:
                try:
                    staged = backend.root / 'cache' / 'comfyui_downloads' / Path(r['path']).name
                    _fetch(FALLBACK_URLS[r['key']], staged, log)
                    import_model(backend, r['key'], staged, log=log)
                    staged.unlink(missing_ok=True)
                    done.append(r['name'] + ' (official mirror)')
                    continue
                except Exception as fallback_error:  # report both causes
                    error = RGBMocapError(f'{error}; mirror failed: {fallback_error}')
            # Google Drive quotas etc. must not stop the other downloads.
            first = str(error).strip().splitlines()[0][:300]
            failed.append(f"{r['name']} ({r['key']}): {first} -> retry later or download from {r['page']} "
                          'and use import_file')
    return done, failed, model_report(backend, model, options, True)


def import_model(backend: Backend, key: str, file: Path, log=None):
    file = Path(file).resolve()
    if not file.is_file():
        raise RGBMocapError(f'File not found: {file}')
    backend.run_stage('import_model', ['--model', key, '--video', str(file)], label='Import ' + key, log=log)
