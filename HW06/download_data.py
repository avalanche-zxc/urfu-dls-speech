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

"""Download public, pinned parquet shards. Atomic completion and SHA256 manifests."""
from pathlib import Path
import urllib.request,json,time,hashlib,os,shutil
HERE=Path(__file__).resolve().parent;DATA=local_path('datasets','dls-speech-asr');DATA.mkdir(exist_ok=True)
jobs=[]
for name,repo in [('train100','openslr/librispeech_asr'),('dev','openslr/librispeech_asr'),('test','openslr/librispeech_asr'),('medical','ekacare/eka-medical-asr-evaluation-dataset')]:
    rows=json.loads((HERE/(name+'-files.json')).read_text())
    for i,row in enumerate(rows):
        jobs.append((0 if name=='train100' and i==0 else 1 if name=='medical' else 2 if name in ['dev','test'] else 3,name,repo,row))
manifest=[]
for _,name,repo,row in sorted(jobs,key=lambda x:x[0]):
    path=DATA/name/Path(row['path']).name;path.parent.mkdir(exist_ok=True)
    start=time.monotonic();total=row['size'];url=f'https://huggingface.co/datasets/{repo}/resolve/main/{row["path"]}'
    if shutil.disk_usage(DATA).free<total+2*1024**3:raise RuntimeError('Need shard size plus 2 GiB disk reserve')
    if not path.exists() or path.stat().st_size!=total:
        part=path.with_suffix('.partial');last=0
        # Temporary chunks are restarted; incomplete files never appear as completed shards.
        for attempt in range(4):
            try:
                with urllib.request.urlopen(url,timeout=90) as source,part.open('wb') as dest:
                    while chunk:=source.read(2**20):
                        dest.write(chunk)
                        if time.monotonic()-last>10:
                            last=time.monotonic();n=dest.tell();elapsed=last-start
                            progress={'stage':'download','dataset':name,'shard':path.name,'bytes':n,'total_bytes':total,'seconds':elapsed,'eta_seconds':(total-n)*elapsed/max(1,n)}
                            (HERE/'download-progress.json').write_text(json.dumps(progress,indent=2));print(json.dumps(progress),flush=True)
                assert part.stat().st_size==total,(part.stat().st_size,total)
                os.replace(part,path);break
            except Exception as exc:
                print(json.dumps({'retry':attempt,'error':str(exc),'shard':str(path)}),flush=True)
                if attempt==3:raise
    sha=hashlib.sha256()
    with path.open('rb') as f:
        while block:=f.read(2**20):sha.update(block)
    manifest.append({'dataset':name,'path':str(path),'source_url':url,'bytes':total,'sha256':sha.hexdigest(),'seconds':time.monotonic()-start})
    (((HERE/'data-manifest.json'))).write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print(json.dumps({'complete':name,'shard':path.name,'seconds':time.monotonic()-start}),flush=True)
print('ALL_DOWNLOADS_COMPLETE',flush=True)
