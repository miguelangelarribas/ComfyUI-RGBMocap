"""ComfyUI nodes for RGB MoCap (video -> 3D motion -> FBX/BVH/Houdini/Mixamo)."""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import folder_paths

from .rgbmocap import backend as bk
from .rgbmocap import bvh, houdini, pipeline, preview

CATEGORY = 'RGB MoCap'
VIDEO_EXT = ('.mp4', '.mov', '.mkv', '.avi', '.webm', '.m4v', '.mpg', '.mpeg', '.wmv')


def _out_dir(*parts) -> Path:
    path = Path(folder_paths.get_output_directory(), 'rgbmocap', *parts)
    path.mkdir(parents=True, exist_ok=True)
    return path


def _target(prefix: str, ext: str) -> Path:
    prefix = (prefix or 'rgbmocap').replace('\\', '/').strip('/')
    sub, _, stem = prefix.rpartition('/')
    folder = Path(folder_paths.get_output_directory(), sub) if sub else _out_dir()
    folder.mkdir(parents=True, exist_ok=True)
    i = 1
    while True:
        path = folder / f'{stem}_{i:05d}.{ext}'
        if not path.exists():
            return path
        i += 1


class _Progress:
    """Maps worker progress to ComfyUI's progress bar."""

    def __init__(self, steps=1000):
        try:
            from comfy.utils import ProgressBar
            self.bar = ProgressBar(steps)
        except Exception:
            self.bar = None
        self.steps = steps

    def __call__(self, done, total, message=''):
        if self.bar is not None and total:
            self.bar.update_absolute(int(self.steps * min(done / total, 1.0)), self.steps)


def _video_path(video=None, video_path='') -> Path:
    if video_path and str(video_path).strip():
        p = Path(str(video_path).strip().strip('"'))
        if not p.is_absolute():
            candidate = Path(folder_paths.get_annotated_filepath(str(p)))
            p = candidate if candidate.exists() else p
        return p
    if video is not None:
        try:
            source = video.get_stream_source()
            if isinstance(source, str) and os.path.isfile(source):
                return Path(source)
        except Exception:
            pass
        target = Path(folder_paths.get_temp_directory(), 'rgbmocap_input')
        target.mkdir(parents=True, exist_ok=True)
        path = target / f'video_{bk.now_stamp()}.mp4'
        video.save_to(str(path))
        return path
    raise bk.RGBMocapError('Connect a VIDEO (e.g. Load Video) or fill video_path.')


# --------------------------------------------------------------------------- nodes

class RGBMocapBackend:
    @classmethod
    def INPUT_TYPES(cls):
        return {'required': {
            'rgbmocap_root': ('STRING', {'default': '', 'tooltip':
                'Folder of your RGB MoCap installation (git clone of toyxyz_RGBMocap + install.cmd). '
                'Empty = auto-detect / last used / RGBMOCAP_ROOT.'}),
            'compute_mode': (['auto', 'low_memory'], {'default': 'auto'}),
            'resource_safety': ('BOOLEAN', {'default': True, 'tooltip':
                'RGB MoCap low-RAM stopping and VRAM allocator cap.'}),
            'free_comfy_vram': ('BOOLEAN', {'default': True, 'tooltip':
                'Unload ComfyUI models before reconstruction so the mocap workers get the GPU.'}),
        }}

    RETURN_TYPES = ('RGBMOCAP_BACKEND', 'STRING')
    RETURN_NAMES = ('backend', 'status')
    FUNCTION = 'run'
    CATEGORY = CATEGORY

    def run(self, rgbmocap_root, compute_mode, resource_safety, free_comfy_vram):
        root = bk.find_root(rgbmocap_root)
        backend = bk.Backend(root=root, compute_mode=compute_mode, resource_safety=resource_safety,
                             free_comfy_vram=free_comfy_vram)
        backend.check_installed()
        bk.save_root(root)
        ping = backend.query('ping')
        return (backend, f'RGB MoCap ready at {root} (models: {", ".join(ping["tools"])})')


class RGBMocapModelManager:
    @classmethod
    def INPUT_TYPES(cls):
        return {'required': {
            'backend': ('RGBMOCAP_BACKEND',),
            'motion_model': (list(pipeline.ALL_MODELS), {'default': 'exmr'}),
            'action': (['check', 'download_auto', 'import_file'], {'default': 'check'}),
            'import_key': (['none', *pipeline.MANUAL_KEYS], {'default': 'none', 'tooltip':
                'Which model row the file in import_path belongs to (e.g. smplx for SMPLX_NEUTRAL.npz).'}),
            'import_path': ('STRING', {'default': '', 'tooltip': 'Full path to a manually downloaded model file.'}),
        }}

    RETURN_TYPES = ('STRING',)
    RETURN_NAMES = ('report',)
    FUNCTION = 'run'
    CATEGORY = CATEGORY
    OUTPUT_NODE = True

    def run(self, backend, motion_model, action, import_key, import_path):
        notes = []
        if action == 'download_auto':
            done, failed, _ = pipeline.download_models(backend, motion_model, progress=_Progress())
            notes.append('Downloaded: ' + (', '.join(done) if done else 'nothing new'))
            notes += ['FAILED: ' + f for f in failed]
        elif action == 'import_file':
            if import_key == 'none' or not import_path.strip():
                raise bk.RGBMocapError('Choose import_key and import_path.')
            pipeline.import_model(backend, import_key, Path(import_path.strip().strip('"')))
            notes.append(f'Imported {import_key}.')
        rows = pipeline.model_report(backend, motion_model, None, True)
        report = '\n'.join(notes + [pipeline.format_report(motion_model, rows)])
        print(report)
        return {'ui': {'text': [report]}, 'result': (report,)}

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float('nan')


class RGBMocapLoadVideo:
    @classmethod
    def INPUT_TYPES(cls):
        folder = folder_paths.get_input_directory()
        files = sorted(f for f in os.listdir(folder)
                       if os.path.isfile(os.path.join(folder, f)) and f.lower().endswith(VIDEO_EXT))
        return {'required': {'video': (files or [''], {'video_upload': True})}}

    RETURN_TYPES = ('STRING',)
    RETURN_NAMES = ('video_path',)
    FUNCTION = 'run'
    CATEGORY = CATEGORY

    def run(self, video):
        return (folder_paths.get_annotated_filepath(video),)

    @classmethod
    def IS_CHANGED(cls, video):
        path = folder_paths.get_annotated_filepath(video)
        return os.path.getmtime(path) if os.path.exists(path) else ''

    @classmethod
    def VALIDATE_INPUTS(cls, video):
        if not folder_paths.exists_annotated_filepath(video):
            return f'Invalid video file: {video}'
        return True


class RGBMocapVideoToMotion:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            'required': {
                'backend': ('RGBMOCAP_BACKEND',),
                'motion_model': (list(pipeline.ALL_MODELS), {'default': 'exmr', 'tooltip':
                    'exmr: default, fast, good quality, fingers (SMPL-X). gvhmr: robust for unusual poses. '
                    'flowhmr: slowest, best quality. gemx: NVIDIA, public weights, SOMA 77 joints, max 60 s.'}),
                'start_seconds': ('FLOAT', {'default': 0.0, 'min': 0.0, 'max': 36000.0, 'step': 0.01}),
                'end_seconds': ('FLOAT', {'default': 0.0, 'min': 0.0, 'max': 36000.0, 'step': 0.01,
                                          'tooltip': '0 = until the end of the video.'}),
                'motion_correction': ('BOOLEAN', {'default': True, 'tooltip': 'Foot/hand contact correction (reduces sliding).'}),
                'correction_preset': (['normal', 'weak', 'strong'], {'default': 'normal'}),
                'correction_mode': (['flat', 'multi_level'], {'default': 'flat'}),
                'foot_lock': ('BOOLEAN', {'default': True}),
                'hand_lock': ('BOOLEAN', {'default': False}),
                'static_camera': ('BOOLEAN', {'default': True, 'tooltip':
                    'ExMR: static camera vs moving camera (SimpleVO). FlowHMR: static vs moving/auto.'}),
                'exmr_smoothing': ('BOOLEAN', {'default': True}),
                'gvhmr_htd_refine': ('BOOLEAN', {'default': False}),
                'gvhmr_footmr': ('BOOLEAN', {'default': False}),
                'gvhmr_handflow': ('BOOLEAN', {'default': False}),
            },
            'optional': {
                'video': ('VIDEO',),
                'video_path': ('STRING', {'default': '', 'forceInput': False}),
            }}

    RETURN_TYPES = ('RGBMOCAP_MOTION', 'STRING', 'STRING')
    RETURN_NAMES = ('motion', 'source_bvh', 'project_folder')
    FUNCTION = 'run'
    CATEGORY = CATEGORY

    def run(self, backend, motion_model, start_seconds, end_seconds, motion_correction, correction_preset,
            correction_mode, foot_lock, hand_lock, static_camera, exmr_smoothing, gvhmr_htd_refine,
            gvhmr_footmr, gvhmr_handflow, video=None, video_path=''):
        path = _video_path(video, video_path)
        options = dict(static_camera=static_camera, smoothing=exmr_smoothing, htd_refine=gvhmr_htd_refine,
                       footmr=gvhmr_footmr, handflow=gvhmr_handflow, flow_interval=-1 if static_camera else 0)
        correction = pipeline.correction_dict(motion_correction, correction_preset, correction_mode, foot_lock, hand_lock)
        motion = pipeline.reconstruct(backend, path, motion_model, _out_dir('projects'), start=start_seconds,
                                      end=end_seconds, options=options, correction=correction, progress=_Progress())
        motion['bvh'] = str(pipeline.ensure_bvh(backend, motion))
        return (_tag(motion, backend), motion['bvh'], motion['project'])


class RGBMocapExport:
    @classmethod
    def INPUT_TYPES(cls):
        return {'required': {
            'motion': ('RGBMOCAP_MOTION',),
            'format': (['fbx', 'bvh'], {'default': 'fbx'}),
            'filename_prefix': ('STRING', {'default': 'rgbmocap/motion'}),
            'prepend_tpose': ('BOOLEAN', {'default': True, 'tooltip':
                'Insert a T-pose frame before the motion (handy for retargeting in Mixamo/Blender/Houdini).'}),
            'place_at_origin': ('BOOLEAN', {'default': True}),
            'symmetric_rest': ('BOOLEAN', {'default': False}),
            'bvh_profile': (['generic', 'biped'], {'default': 'generic', 'tooltip': 'biped = 3ds Max Biped BVH.'}),
            'mixamo_bone_prefix': ('BOOLEAN', {'default': False, 'tooltip':
                'BVH only: rename joints to mixamorig:Hips, mixamorig:Spine... (skeleton already uses Mixamo names).'}),
            'bvh_centimeters': ('BOOLEAN', {'default': False, 'tooltip': 'BVH only: scale metres to centimetres (Mixamo units).'}),
            'fbx_compatibility': ('BOOLEAN', {'default': True, 'tooltip':
                'FBX only: re-export through RGB MoCap\'s Blender runtime. Required for Houdini and Maya '
                '(the direct writer is only read reliably by Blender).'}),
        }}

    RETURN_TYPES = ('STRING',)
    RETURN_NAMES = ('file_path',)
    FUNCTION = 'run'
    CATEGORY = CATEGORY
    OUTPUT_NODE = True

    def run(self, motion, format, filename_prefix, prepend_tpose, place_at_origin, symmetric_rest, bvh_profile,
            mixamo_bone_prefix, bvh_centimeters, fbx_compatibility=True):
        backend = _backend_for(motion)
        target = _target(filename_prefix, format)
        pipeline.export_source(backend, motion, target, format, prepend_tpose=prepend_tpose,
                               place_at_origin=place_at_origin, symmetric_rest=symmetric_rest,
                               bvh_profile=bvh_profile, fbx_compatibility=fbx_compatibility,
                               progress=_Progress())
        if format == 'bvh' and bvh_centimeters:
            bvh.scale_bvh(target, target, 100.0)
        note = str(target)
        if format == 'bvh' and mixamo_bone_prefix:
            if motion.get('model') == 'gemx':
                note += '\n(mixamo_bone_prefix skipped: GEM-X exports the native SOMA 77-joint skeleton; ' \
                        'use "Retarget to Character" for Mixamo rigs.)'
            else:
                bvh.rename_joints(target, target, 'mixamorig:')
        return {'ui': {'text': [note]}, 'result': (str(target),)}


class RGBMocapRetargetCharacter:
    @classmethod
    def INPUT_TYPES(cls):
        return {'required': {
            'motion': ('RGBMOCAP_MOTION',),
            'character_path': ('STRING', {'default': '', 'tooltip':
                'Mixamo character FBX (downloaded from mixamo.com "T-Pose" / "With Skin"), or VRM / PMX humanoid.'}),
            'filename_prefix': ('STRING', {'default': 'rgbmocap/character'}),
            'include_mesh': ('BOOLEAN', {'default': True}),
        }}

    RETURN_TYPES = ('STRING',)
    RETURN_NAMES = ('fbx_path',)
    FUNCTION = 'run'
    CATEGORY = CATEGORY
    OUTPUT_NODE = True

    def run(self, motion, character_path, filename_prefix, include_mesh):
        backend = _backend_for(motion)
        target = _target(filename_prefix, 'fbx')
        pipeline.retarget_character(backend, motion, Path(character_path.strip().strip('"')), target,
                                    include_mesh=include_mesh, characters_root=_out_dir('characters'),
                                    progress=_Progress())
        return {'ui': {'text': [str(target)]}, 'result': (str(target),)}


class RGBMocapHoudiniExport:
    @classmethod
    def INPUT_TYPES(cls):
        return {'required': {
            'motion': ('RGBMOCAP_MOTION',),
            'folder_prefix': ('STRING', {'default': 'rgbmocap/houdini'}),
            'write_fbx': ('BOOLEAN', {'default': True, 'tooltip': 'FBX for KineFX "FBX Animation Import" / FBX Character Import.'}),
            'write_kinefx_geo': ('BOOLEAN', {'default': True, 'tooltip': 'Per-frame KineFX skeleton .geo sequence (File SOP).'}),
            'write_bvh': ('BOOLEAN', {'default': True}),
            'prepend_tpose': ('BOOLEAN', {'default': False}),
            'place_at_origin': ('BOOLEAN', {'default': True}),
            'start_frame': ('INT', {'default': 1, 'min': -100000, 'max': 100000}),
        }}

    RETURN_TYPES = ('STRING', 'STRING')
    RETURN_NAMES = ('folder', 'houdini_python')
    FUNCTION = 'run'
    CATEGORY = CATEGORY
    OUTPUT_NODE = True

    def run(self, motion, folder_prefix, write_fbx, write_kinefx_geo, write_bvh, prepend_tpose, place_at_origin,
            start_frame):
        backend = _backend_for(motion)
        prefix = (folder_prefix or 'rgbmocap/houdini').replace('\\', '/').strip('/')
        base = Path(folder_paths.get_output_directory(), prefix + '_' + bk.now_stamp())
        base.mkdir(parents=True, exist_ok=True)
        name = ''.join(c if c.isalnum() or c in '-_' else '_' for c in motion.get('name', 'motion'))
        fbx_path = ''
        bar = _Progress()
        if write_fbx:
            fbx_path = str(pipeline.export_source(backend, motion, base / f'{name}.fbx', 'fbx',
                                                  prepend_tpose=prepend_tpose, place_at_origin=place_at_origin,
                                                  fbx_compatibility=True, progress=bar))
        bvh_path = base / f'{name}.bvh'
        pipeline.export_source(backend, motion, bvh_path, 'bvh', prepend_tpose=prepend_tpose,
                               place_at_origin=place_at_origin, progress=bar)
        info = {'last_frame': start_frame, 'first_frame': start_frame, 'fps': motion.get('fps', 30), 'pattern': ''}
        if write_kinefx_geo:
            info = houdini.write_kinefx_sequence(bvh_path, base / 'kinefx', stem=name, start_frame=start_frame)
        else:
            m = bvh.read(bvh_path)
            info.update(last_frame=start_frame + len(m.frames) - 1, fps=m.fps)
        if not write_bvh:
            bvh_path.unlink(missing_ok=True)
        script = houdini.HOUDINI_LOADER.format(fbx=fbx_path.replace('\\', '/'),
                                               geo=str(info.get('pattern', '')).replace('\\', '/'),
                                               fps=round(float(info['fps']), 4), first=info['first_frame'],
                                               last=info['last_frame'])
        (base / 'load_in_houdini.py').write_text(script, encoding='utf-8')
        return {'ui': {'text': [str(base)]}, 'result': (str(base), script)}


class RGBMocapPreview:
    @classmethod
    def INPUT_TYPES(cls):
        return {'required': {
            'motion': ('RGBMOCAP_MOTION',),
            'size': ('INT', {'default': 512, 'min': 128, 'max': 2048, 'step': 32}),
            'frame_step': ('INT', {'default': 1, 'min': 1, 'max': 30}),
            'max_frames': ('INT', {'default': 0, 'min': 0, 'max': 100000, 'tooltip': '0 = all frames'}),
            'follow_root': ('BOOLEAN', {'default': False}),
        }}

    RETURN_TYPES = ('IMAGE', 'FLOAT')
    RETURN_NAMES = ('images', 'fps')
    FUNCTION = 'run'
    CATEGORY = CATEGORY

    def run(self, motion, size, frame_step, max_frames, follow_root):
        import torch
        source = motion.get('bvh') or str(pipeline.ensure_bvh(_backend_for(motion), motion))
        frames, fps = preview.render(source, size=size, max_frames=max_frames, frame_step=frame_step,
                                     follow_root=follow_root)
        return (torch.from_numpy(frames), float(fps))


class RGBMocapLoadMotion:
    """Reopen a previous reconstruction (project folder) without recomputing."""

    @classmethod
    def INPUT_TYPES(cls):
        return {'required': {
            'backend': ('RGBMOCAP_BACKEND',),
            'project_folder': ('STRING', {'default': ''}),
            'result_kind': ('STRING', {'default': 'auto', 'tooltip': 'auto = the result selected at reconstruction.'}),
        }}

    RETURN_TYPES = ('RGBMOCAP_MOTION', 'STRING')
    RETURN_NAMES = ('motion', 'source_bvh')
    FUNCTION = 'run'
    CATEGORY = CATEGORY

    def run(self, backend, project_folder, result_kind):
        project = Path(project_folder.strip().strip('"'))
        state = json.loads((project / 'project.json').read_text(encoding='utf-8'))
        model = state.get('pipeline', {}).get('model', 'gvhmr')
        kind = result_kind if result_kind != 'auto' else state.get('pipeline', {}).get('result', 'initial')
        if model == 'gemx' and result_kind == 'auto':
            kind = 'corrected_initial' if backend.query('selected_export', str(project), 'corrected_initial') else 'initial'
        motion = pipeline._motion(backend, project, kind, model, Path(state.get('source', project / 'input.mp4')))
        motion['name'] = Path(state.get('source', 'motion')).stem
        motion['bvh'] = str(pipeline.ensure_bvh(backend, motion))
        return (_tag(motion, backend), motion['bvh'])


def _backend_for(motion):
    root = bk.find_root(motion.get('rgbmocap_root'))
    return bk.Backend(root=root, compute_mode=motion.get('compute_mode', 'auto'),
                      resource_safety=motion.get('resource_safety', True))


def _tag(motion, backend):
    motion.update(rgbmocap_root=str(backend.root), compute_mode=backend.compute_mode,
                  resource_safety=backend.resource_safety)
    return motion


NODE_CLASS_MAPPINGS = {
    'RGBMocapBackend': RGBMocapBackend,
    'RGBMocapModelManager': RGBMocapModelManager,
    'RGBMocapLoadVideo': RGBMocapLoadVideo,
    'RGBMocapVideoToMotion': RGBMocapVideoToMotion,
    'RGBMocapLoadMotion': RGBMocapLoadMotion,
    'RGBMocapExport': RGBMocapExport,
    'RGBMocapRetargetCharacter': RGBMocapRetargetCharacter,
    'RGBMocapHoudiniExport': RGBMocapHoudiniExport,
    'RGBMocapPreview': RGBMocapPreview,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    'RGBMocapBackend': 'RGB MoCap Backend',
    'RGBMocapModelManager': 'RGB MoCap Model Manager',
    'RGBMocapLoadVideo': 'RGB MoCap Load Video',
    'RGBMocapVideoToMotion': 'RGB MoCap Video → Motion',
    'RGBMocapLoadMotion': 'RGB MoCap Load Motion (project)',
    'RGBMocapExport': 'RGB MoCap Export FBX/BVH',
    'RGBMocapRetargetCharacter': 'RGB MoCap Retarget to Character (Mixamo)',
    'RGBMocapHoudiniExport': 'RGB MoCap Export for Houdini',
    'RGBMocapPreview': 'RGB MoCap Skeleton Preview',
}
