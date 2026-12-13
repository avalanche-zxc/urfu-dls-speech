"""Configure external caches before third-party imports; do not select a GPU."""
from pathlib import Path
import importlib.util
import os
import sys

sys.dont_write_bytecode = True
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
PACKAGED_PATHS = Path(__file__).with_name("package_local_paths.py")
if PACKAGED_PATHS.is_file():
    import package_local_paths as paths

    LOCAL_ROOT = paths.local_root()
    paths.configure_caches("ai", "dls-speech")

    def local_path(category, project):
        return paths.local_path(category, "ai", project)
else:
    subject = Path(__file__).resolve().parents[2]
    spec = importlib.util.spec_from_file_location("_audio_llm_local_paths", subject / ".codex/local_paths.py")
    paths = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(paths)
    paths.configure_cache()
    local_path = paths.local_path
    LOCAL_ROOT = paths.LOCAL_ROOT


def resolve_audio_path(value, base):
    marker = '${URFU_LOCAL_ROOT}/'
    if value.startswith(marker):
        return LOCAL_ROOT / value[len(marker):]
    path = Path(value)
    return path if path.is_absolute() else Path(base) / path
