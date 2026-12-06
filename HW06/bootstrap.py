# URFU_LOCAL_DEPENDENCIES
from pathlib import Path as _LocalPath
import sys as _local_sys, os as _local_os
_local_sys.dont_write_bytecode=True
_local_os.environ['PYTHONDONTWRITEBYTECODE']='1'
_local_config=next((p/'.codex' for p in _LocalPath(globals().get('__file__',str(_LocalPath.cwd()/'notebook.py'))).resolve().parents if (p/'.codex/local_paths.py').exists()),None)
if _local_config is not None:
    _local_sys.path.insert(0,str(_local_config))
    from local_paths import dependency,legacy_audit,local_path,configure_cache
    configure_cache()
else:
    def local_path(category,project):
        return _LocalPath(_local_os.environ.get('URFU_LOCAL_ROOT',str(_LocalPath.home()/'master')))/category/'ai'/project
    def dependency(category,project,legacy=None):return local_path(category,project)
    def legacy_audit(name,workspace=None):return local_path('cache' if any(v in name for v in ['ipython','kernels','cache']) else 'environments','legacy-audit-'+name)
    _local_sys.dont_write_bytecode=True
    _local_os.environ['PYTHONDONTWRITEBYTECODE']='1'

from pathlib import Path
import os,sys
HERE=Path(__file__).resolve().parent
ROOT=next((p for p in HERE.parents if (p/'AGENTS.md').exists()),HERE)
os.environ['OMP_NUM_THREADS']='4';os.environ['MKL_NUM_THREADS']='4'
for name in ['series-runtime','speech-runtime','speech2-runtime','pytorch-runtime','pytorch-cuda-runtime']:
    path=legacy_audit(name,ROOT)
    if path.exists():sys.path.insert(0,str(path))
sys.path.insert(0,str((dependency('environments','dls-speech-asr',legacy=next((p/'.codex/runtime/ASR' for p in [HERE,*HERE.parents] if (p/'.codex/runtime/ASR').exists()),HERE/'runtime')))))
import torch
torch.set_num_threads(4)
try:torch.set_num_interop_threads(1)
except RuntimeError:pass
DEVICE=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
if DEVICE.type=='cuda':
    torch.cuda.set_per_process_memory_fraction(.25)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
torch.manual_seed(42)
