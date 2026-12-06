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

"""Resumable NVIDIA medical and test-clean evaluation, with strict and spoken WER."""
import bootstrap
from bootstrap import HERE,DEVICE
from nvidia_adapter import NvidiaConformer
from medical_decoder import WordScorer,RNNScorer,beam_search
from medical_text import standard,spoken,counts
from asr import RNNLM,RNNPreprocessor,NGramRescorer,greedy_decode_ctc,normalize
from train import atomic_json
import argparse,time,json,io,hashlib,os,msvcrt
import numpy as np
import torch
import pyarrow.parquet as pq
import soundfile as sf

def retry_json(path, payload):
    for attempt in range(6):
        try:
            atomic_json(path, payload)
            return
        except PermissionError:
            if attempt == 5:
                raise
            time.sleep(0.12 * 2 ** attempt)


def save_progress(run, progress, *, final=False):
    retry_json(run/'progress.json', progress)
    # The root-level copy is only for readers of the older progress layout.
    # A Drive lock on that copy must not stop the evaluator.
    if final or progress['utterances_complete'] % 25 == 0:
        try:
            retry_json(HERE/'medical-pipeline-progress.json', progress)
        except PermissionError:
            print('Progress mirror busy; run/progress.json is current', flush=True)

def pending_rows(paths, split, done, limit):
    start = 0
    for path in paths:
        shard = pq.ParquetFile(path)
        for group in range(shard.num_row_groups):
            if limit and start >= limit:
                return
            size = shard.metadata.row_group(group).num_rows
            end = min(start + size, limit) if limit else start + size
            if not all((split, index) in done for index in range(start, end)):
                index = start
                for batch in shard.iter_batches(batch_size=8, row_groups=[group], columns=['audio', 'text']):
                    for row in batch.to_pylist():
                        if index >= end:
                            break
                        if (split, index) not in done:
                            yield index, row
                        index += 1
                    if index >= end:
                        break
            start += size


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--limit',type=int,default=8);parser.add_argument('--device',choices=['cpu','cuda'],default='cuda');parser.add_argument('--beam',type=int,default=8);parser.add_argument('--token-topk',type=int,default=16);parser.add_argument('--legacy-lm',action='store_true');parser.add_argument('--name',default='nvidia-full-spoken');args=parser.parse_args()
    if args.device=='cpu':torch.set_num_threads(1)
    device=torch.device(args.device);run=HERE/'medical-runs'/args.name;run.mkdir(parents=True,exist_ok=True);cache=(dependency('cache','dls-speech-asr-nvidia'));cache.mkdir(exist_ok=True)
    lock=(run/'run.lock').open('a+b');lock.write(b'1');lock.flush();lock.seek(0)
    try:msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    except OSError:raise RuntimeError('Another evaluator owns this run; not launching a duplicate')
    config={'model':'nvidia/stt_en_conformer_ctc_large','revision':json.loads((((HERE/'nvidia-model.json'))).read_text())['sha'],'adapter':'nvidia_adapter.py','beam':args.beam,'token_topk':args.token_topk,'ngram_alpha':.5,'rnn_alpha':.2,'beta':1.,'diagnostic_limit_per_split':args.limit,'device':str(device),'lm':'legacy' if args.legacy_lm else 'spoken','primary_metric':'uppercase, punctuation removed, dosage digits retained','secondary_metric':'symmetric spoken number/unit/contraction normalization; fillers retained','reference_used_in_decoding':False}
    if (run/'config.json').exists() and json.loads((run/'config.json').read_text())!=config:raise RuntimeError('Run configuration changed; use a distinct run name')
    atomic_json(run/'config.json',config)
    model=NvidiaConformer((dependency('models','dls-speech-asr-nvidia',legacy=next((p/'.codex/materials/DLS Speech/ASR/nvidia' for p in [HERE,*HERE.parents] if (p/'.codex/materials/DLS Speech/ASR/nvidia').exists()),HERE/'nvidia')))).to(device).eval()
    saved=torch.load(HERE/('rnn-lm.pt' if args.legacy_lm else 'rnn-lm-spoken.pt'),map_location=device,weights_only=False)
    prep=RNNPreprocessor(saved['train_texts']);lm=RNNLM(prep.vocab_size).to(device);lm.load_state_dict(saved['model']);lm.eval()
    ng=NGramRescorer();ng.train_lm(saved['train_texts']);heldout=set(saved['validation_texts']);train_texts=set(saved['train_texts'])
    results=[];done=set();totals={};started=time.monotonic();base_seconds=0
    results_path=run/'predictions.jsonl'
    if results_path.exists():
        invalid_lines=0
        for line in results_path.read_text(encoding='utf-8').splitlines():
            try:row=json.loads(line)
            except json.JSONDecodeError:invalid_lines+=1;continue
            key = (row['split'], row['index'])
            if key in done:
                raise ValueError(f'Duplicate saved prediction {key}')
            results.append(row);done.add(key)
        if invalid_lines:
            temp=results_path.with_suffix('.repair');temp.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in results),encoding='utf-8');os.replace(temp,results_path)
    def aggregate(row):
        groups=[row['split']+'_all']
        if row['split']=='medical':groups.append('medical_heldout_texts' if row['heldout_text'] else 'medical_LM_training_texts')
        for group in groups:
            for method,pred in row['predictions'].items():
                for label,normalizer in [('standard',standard),('spoken',spoken)]:
                    e,n=counts(row['reference'],pred,normalizer);key=group+'/'+method+'/'+label
                    metric=totals.setdefault(key,{'errors':0,'words':0,'utterances':0});metric['errors']+=e;metric['words']+=n;metric['utterances']+=1;metric['wer']=metric['errors']/max(1,metric['words'])
    for row in results:aggregate(row)
    initial=len(results);expected=2*args.limit if args.limit else 6239
    data_dir = dependency('datasets','dls-speech-asr',legacy=next(
        (p/'.codex/materials/DLS Speech/ASR/data' for p in [HERE,*HERE.parents]
         if (p/'.codex/materials/DLS Speech/ASR/data').exists()), HERE/'data'))
    print(json.dumps({'resume_from': initial, 'expected': expected}), flush=True)
    for split in ['medical','test']:
        for current, row in pending_rows(sorted((data_dir / split).glob('*.parquet')), split, done, args.limit):
            audio=row['audio'];raw=audio['bytes'] if isinstance(audio,dict) else audio;audio_key=hashlib.sha256(raw).hexdigest();key=hashlib.sha256((config['revision']+'adapter-v1-'+audio_key).encode()).hexdigest();file=cache/(key+'.npy')
            chunked=False
            if file.exists():lp=np.load(file);chunked=json.loads(file.with_suffix('.json').read_text()).get('chunked',False)
            else:
                wave,sr=sf.read(io.BytesIO(raw),dtype='float32');assert sr==16000
                try:
                    with torch.inference_mode():lp=model(wave).cpu().numpy()
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache();chunked=True;parts=[]
                    for offset in range(0,len(wave),12*16000):
                        piece=wave[offset:offset+12*16000]
                        if len(piece)<400:piece=np.pad(piece,(0,400-len(piece)))
                        with torch.inference_mode():parts.append(model(piece).cpu().numpy())
                    lp=np.concatenate(parts)
                temp=file.with_suffix('.tmp')
                with temp.open('wb') as f:np.save(f,lp)
                os.replace(temp,file);atomic_json(file.with_suffix('.json'),{'chunked':chunked,'source_audio_sha256':audio_key,'model_revision':config['revision']})
            greedy=model.decode_ids(greedy_decode_ctc(torch.from_numpy(lp),128))
            plain=beam_search(lp,model.vocab,128,beam_size=args.beam,token_topk=args.token_topk,alpha=0,beta=0)
            ng_result=beam_search(lp,model.vocab,128,WordScorer(ng),args.beam,.5,1.,args.token_topk)
            rnn_result=beam_search(lp,model.vocab,128,RNNScorer(lm,prep),args.beam,.2,1.,args.token_topk)
            ref=row['text'];key_text=normalize(ref) if args.legacy_lm else spoken(ref)
            result={'split':split,'index':current,'reference':ref,'predictions':{'greedy':greedy,'beam':plain[0]['text'],'ngram':ng_result[0]['text'],'rnn':rnn_result[0]['text']},'heldout_text':key_text in heldout,'LM_training_text':key_text in train_texts,'chunked':chunked,'logits_key':key}
            aggregate(result);results.append(result)
            with results_path.open('a',encoding='utf-8') as f:f.write(json.dumps(result,ensure_ascii=False)+'\n');f.flush()
            elapsed=time.monotonic()-started;completed=len(results)-initial;eta=(expected-len(results))*elapsed/max(1,completed)
            progress={'stage':'evaluating','config':config,'utterances_complete':len(results),'utterances_expected':expected,'elapsed_this_run_seconds':elapsed,'eta_seconds':eta,'seconds_per_new_utterance':elapsed/max(1,completed),'totals':totals,'peak_cuda_allocated_bytes':torch.cuda.max_memory_allocated() if device.type=='cuda' else 0}
            save_progress(run,progress)
            if completed%4==0:print(json.dumps({'complete':len(results),'expected':expected,'seconds_per_utterance':elapsed/completed,'eta_hours':eta/3600}),flush=True)
            if completed>=50 and eta>24*3600:
                progress['stage']='resource_estimate_exceeds_24_hours';atomic_json(run/'progress.json',progress);raise RuntimeError('Measured remaining runtime exceeds one day; checkpoints preserved for resource review')
    report={'stage':'complete','config':config,'utterances_complete':len(results),'utterances_expected':expected,'elapsed_this_run_seconds':time.monotonic()-started,'totals':totals,'chunked_utterances':sum(x['chunked'] for x in results),'reference_used_in_decoding':False,'official_course_percent':None,'elearn_submitted':False}
    retry_json(run/'metrics.json',report);save_progress(run,report,final=True);print(json.dumps(report,indent=2),flush=True)
if __name__=='__main__':main()
