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

"""Compare the port's relative attention against actual audited NVIDIA source methods."""
import bootstrap
from bootstrap import HERE
import ast,contextlib,json,math
import torch
from torch import nn
from asr import RelPositionMultiHeadAttention,RelPositionalEmbedding
torch.set_num_threads(1)
source=(dependency('models','dls-speech-asr-nvidia',legacy=next((p/'.codex/materials/DLS Speech/ASR/nvidia' for p in [HERE,*HERE.parents] if (p/'.codex/materials/DLS Speech/ASR/nvidia').exists()),HERE/'nvidia'))/'source/multi_head_attention.py')
tree=ast.parse(source.read_text())
names={'MultiHeadAttention','RelPositionMultiHeadAttention','PositionalEncoding','RelPositionalEncoding'}
classes=[n for n in tree.body if isinstance(n,ast.ClassDef) and n.name in names]
module=ast.Module(body=[ast.ImportFrom(module='__future__',names=[ast.alias(name='annotations')],level=0),*classes],type_ignores=[])
namespace={'torch':torch,'nn':nn,'math':math,'INF_VAL':10000.,'avoid_float16_autocast_context':contextlib.nullcontext}
exec(compile(ast.fix_missing_locations(module),str(source),'exec'),namespace)
checks=[]
for length in [3,11,27]:
    own=RelPositionMultiHeadAttention(4,32).eval()
    ref=namespace['RelPositionMultiHeadAttention'](4,32,0,None,None).eval()
    params={}
    for i,key in enumerate(['q','k','v']):
        params['linear_'+key+'.weight']=own.qkv.weight.chunk(3)[i]
        params['linear_'+key+'.bias']=own.qkv.bias.chunk(3)[i]
    params.update({'linear_out.weight':own.out.weight,'linear_out.bias':own.out.bias,'linear_pos.weight':own.pos.weight,'pos_bias_u':own.u,'pos_bias_v':own.v})
    ref.load_state_dict(params,strict=True)
    x=torch.randn(2,length,32);_,pos=RelPositionalEmbedding(32)(x)
    mask=torch.zeros(2,length,dtype=torch.bool);mask[1,-1]=True
    with torch.no_grad():
        a=own(x,pos,mask);b=ref(x,x,x,mask[:,None,:].expand(-1,length,-1),pos)
    error=(a-b).abs().max().item();assert error<1e-6,error
    checks.append({'length':length,'relative_attention_max_error':error})
report={'status':'PASS','reference':'NVIDIA/NeMo v2.5.0 actual MultiHeadAttention/RelPositionMultiHeadAttention class methods','source_file':str(source),'checks':checks,'boundary':'offline relative attention verified; full NeMo framework output not compared'}
(((HERE/'nvidia-reference-verification.json'))).write_text(json.dumps(report,indent=2),encoding='utf-8')
print(json.dumps(report,indent=2))
