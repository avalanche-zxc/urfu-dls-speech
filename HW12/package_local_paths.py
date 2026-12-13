"""Standard-library-only resolver for reproducible dependencies outside Google Drive."""
import os
from pathlib import Path
import re
import sys

CATEGORIES = frozenset({'models', 'cache', 'environments', 'datasets'})
WORKSPACE = Path(__file__).resolve().parent.parent


def local_root(*, env=None, home=None, workspace=None):
    env = os.environ if env is None else env
    workspace = WORKSPACE if workspace is None else Path(workspace)
    configured = env.get('URFU_LOCAL_ROOT', '').strip()
    path = Path(os.path.expandvars(configured)).expanduser() if configured else Path(home or Path.home()) / 'master'
    if not path.is_absolute():
        raise ValueError('URFU_LOCAL_ROOT must be an absolute path')
    path = path.resolve()
    protected = [workspace.resolve()]
    protected.extend(p.resolve() for p in workspace.parents if p.name.casefold() in {'my drive', 'google drive', 'мой диск', 'google диск'})
    if any(path == p or path.is_relative_to(p) for p in protected):
        raise ValueError('URFU_LOCAL_ROOT must be outside Google Drive and the study workspace')
    return path


def local_path(category, subject, project=None, *, create=False, env=None):
    if category not in CATEGORIES:
        raise ValueError('Unknown local dependency category')
    parts = [subject] + ([project] if project else [])
    if not all(re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', p or '') and p not in {'.', '..'} for p in parts):
        raise ValueError('Use a separate safe subject/project name; no path traversal')
    root = local_root(env=env)
    result = root.joinpath(category, *parts).resolve()
    if not result.is_relative_to(root):
        raise ValueError('Dependency path escapes URFU_LOCAL_ROOT')
    if create:
        result.mkdir(parents=True, exist_ok=True)
    return result


def configure_caches(subject, project):
    """Call before importing libraries; do not set persistent/global user variables."""
    cache = local_path('cache', subject, project, create=True)
    models = local_path('models', subject, project, create=True)
    datasets = local_path('datasets', subject, project, create=True)
    values = {
        'XDG_CACHE_HOME': cache / 'xdg',
        'PIP_CACHE_DIR': cache / 'pip',
        'IPYTHONDIR': cache / 'ipython',
        'JUPYTER_RUNTIME_DIR': cache / 'jupyter',
        'MPLCONFIGDIR': cache / 'matplotlib',
        'NUMBA_CACHE_DIR': cache / 'numba',
        'HF_HOME': cache / 'huggingface',
        'HF_HUB_CACHE': models / 'huggingface-hub',
        'HF_DATASETS_CACHE': datasets / 'huggingface-cache',
        'TORCH_HOME': models / 'torch',
        'PYTHONPYCACHEPREFIX': cache / 'pycache',
    }
    for name, value in values.items():
        value.mkdir(parents=True, exist_ok=True)
        os.environ[name] = str(value)
    sys.pycache_prefix = str(values['PYTHONPYCACHEPREFIX'])
    return values
