"""Tiny query helper executed INSIDE the RGB MoCap private runtime.

It is launched by the ComfyUI process as:
    <rgbmocap>/runtime/python.exe -I -X utf8 -B bridge_helper.py <rgbmocap_root> <command> [args...]

It only imports RGB MoCap's own modules to answer small questions (which
command runs a stage, which model files are missing, which file is the current
export source). It never runs inference and never modifies projects.
Output: one line prefixed with @@BRIDGE@@ followed by JSON.
"""
import json
import os
import sys
from pathlib import Path


def _models(stages, tool=None):
    from mocap.models import BY_KEY, STAGE_REQUIREMENTS, ready
    keys = []
    for stage in stages:
        effective = 'flow_export' if tool == 'flowhmr' and stage in ('correct', 'export', 'rig', 'mesh') else stage
        for key in STAGE_REQUIREMENTS.get(effective, ()):
            if key not in keys:
                keys.append(key)
    rows = []
    for key in keys:
        model = BY_KEY[key]
        rows.append(dict(key=key, name=model.name, path=str(model.path), ready=bool(ready(model)),
                         page=model.url, auto=bool(model.download_url or model.drive_id)))
    return rows


def main():
    root = Path(sys.argv[1]).resolve()
    command = sys.argv[2]
    args = sys.argv[3:]
    sys.path.insert(0, str(root))
    os.environ.pop('PYTHONHOME', None)
    os.environ.pop('PYTHONPATH', None)
    os.environ.update(RGB_MOCAP_MANAGED='1', RGB_MOCAP_DATA=str(root))
    if command == 'command':
        from mocap.paths import worker_command
        result = worker_command(args[0], *args[1:])
    elif command == 'selected_export':
        from mocap.motion_tools import selected_export
        path = selected_export(Path(args[0]), args[1])
        result = str(path) if path else None
    elif command == 'models':
        tool = args[0]
        stages = args[1:]
        result = _models(stages, tool)
    elif command == 'tool_stages':
        from mocap.motion_tools import MOTION_TOOLS
        tool, refine, footmr, correction, handflow = args[0], *[a == '1' for a in args[1:5]]
        result = list(MOTION_TOOLS[tool].stages(refine, footmr, correction, handflow=handflow))
    elif command == 'correction_options':
        from mocap.correction_settings import correction_options
        result = correction_options(json.loads(args[0]))
    elif command == 'gemx_configured':
        try:
            from mocap.gemx_runtime import configuration
            configuration()
            result = True
        except Exception as error:  # not set up yet
            result = str(error)
    elif command == 'ping':
        from mocap.motion_tools import MOTION_TOOLS
        result = dict(ok=True, root=str(root), tools=sorted(MOTION_TOOLS))
    else:
        raise SystemExit('Unknown bridge command: ' + command)
    print('@@BRIDGE@@' + json.dumps(result), flush=True)


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    main()
