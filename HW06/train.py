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

"""Resumable own CTC training. Dataset coverage is recorded explicitly, no claimed WER target."""
import bootstrap
from bootstrap import HERE,DEVICE,ROOT
from asr import *
import io,json,time,os,argparse,hashlib,random
from pathlib import Path
import pyarrow.parquet as pq
import soundfile as sf
from torch.utils.data import Dataset,DataLoader

def atomic_json(path,obj):
    temp=path.with_suffix('.tmp');temp.write_text(json.dumps(obj,indent=2,ensure_ascii=False),encoding='utf-8');os.replace(temp,path)

class SpeechDataset(Dataset):
    def __init__(self,split,max_seconds=16,limit=None):
        self.processor=LibriSpeechProcessor();self.rows=[];self.skipped=0;self.split=split
        for path in sorted(((dependency('datasets','dls-speech-asr',legacy=next((p/'.codex/materials/DLS Speech/ASR/data' for p in [HERE,*HERE.parents] if (p/'.codex/materials/DLS Speech/ASR/data').exists()),HERE/'data')))/split).glob('*.parquet')):
            table=pq.read_table(path)
            # Keep compressed FLAC in memory, do not expand hours of waveforms at once.
            for row in table.to_pylist():
                self.rows.append(row)
                if limit and len(self.rows)>=limit:break
            if limit and len(self.rows)>=limit:break
        self.max_seconds=max_seconds
        if not self.rows:raise RuntimeError('No complete shards for '+split)
    def __len__(self):return len(self.rows)
    def __getitem__(self,i):
        row=self.rows[i];audio=row['audio'];wave,sr=sf.read(io.BytesIO(audio['bytes']),dtype='float32')
        if sr!=16000:raise ValueError(sr)
        # Full utterances; no audio cropping while retaining an untrimmed transcript.
        features=self.processor.audio_to_features(wave)
        return features,torch.tensor(self.processor.text_to_indices(row['text'])),row['text']

def collate(rows):
    xs,ys,texts=zip(*rows)
    return nn.utils.rnn.pad_sequence(xs,batch_first=True),nn.utils.rnn.pad_sequence(ys,batch_first=True),torch.tensor([len(x) for x in xs]),torch.tensor([len(y) for y in ys]),texts

@torch.no_grad()
def evaluate(model,dataset,limit=None):
    model.eval();errors=words=0;examples=[];processor=dataset.processor
    for i,(x,y,text) in enumerate(dataset):
        if limit and i>=limit:break
        logits,length=model(x[None].to(DEVICE),torch.tensor([len(x)],device=DEVICE))
        predicted=processor.indices_to_text(greedy_decode_ctc(logits[0,:length[0]]))
        e,w=wer_counts(text,predicted);errors+=e;words+=w
        if len(examples)<5:examples.append({'reference':text,'prediction':predicted})
    return {'utterances':i if limit and i>=limit else len(dataset),'word_errors':errors,'reference_words':words,'wer':errors/max(1,words),'examples':examples}

def train_lm(corpus_normalizer=normalize,output_suffix=''):
    corpus=[]
    for shard in sorted(((dependency('datasets','dls-speech-asr',legacy=next((p/'.codex/materials/DLS Speech/ASR/data' for p in [HERE,*HERE.parents] if (p/'.codex/materials/DLS Speech/ASR/data').exists()),HERE/'data'))/'medical')).glob('*.parquet')):
        corpus.extend(pq.read_table(shard,columns=['text']).column('text').to_pylist())
    if not corpus:raise RuntimeError('Medical text data not yet available')
    # Split unique normalized texts BEFORE creating windows, to avoid duplicate leakage.
    texts=sorted(set(map(corpus_normalizer,corpus)))
    train=[t for t in texts if int(hashlib.sha256(t.encode()).hexdigest()[:8],16)%5!=0]
    val=[t for t in texts if t not in set(train)]
    prep=RNNPreprocessor(train);x,y=prep.prepare_training_data();vx,vy=RNNPreprocessor(val).prepare_training_data()
    lm=RNNLM(prep.vocab_size).to(DEVICE);opt=torch.optim.AdamW(lm.parameters(),lr=3e-4)
    history=[];start=time.monotonic()
    for epoch in range(10):
        lm.train();order=torch.randperm(len(x));loss_sum=tokens=0
        for idx in order.split(32):
            xx=x[idx].to(DEVICE);yy=y[idx].to(DEVICE);opt.zero_grad();logits,_=lm(xx)
            loss=F.cross_entropy(logits.flatten(0,1),yy.flatten(),ignore_index=0);loss.backward();nn.utils.clip_grad_norm_(lm.parameters(),1);opt.step()
            n=(yy!=0).sum().item();loss_sum+=loss.item()*n;tokens+=n
        lm.eval();val_loss=val_tokens=0
        with torch.no_grad():
            for xx,yy in zip(vx.split(32),vy.split(32)):
                xx=xx.to(DEVICE);yy=yy.to(DEVICE);logits,_=lm(xx);n=(yy!=0).sum().item()
                val_loss+=F.cross_entropy(logits.flatten(0,1),yy.flatten(),ignore_index=0).item()*n;val_tokens+=n
        history.append({'epoch':epoch+1,'train_cross_entropy':loss_sum/tokens,'validation_cross_entropy':val_loss/val_tokens,'elapsed_seconds':time.monotonic()-start})
        atomic_json(HERE/('lm-progress'+output_suffix+'.json'),{'stage':'RNN language model','epochs_complete':epoch+1,'epochs_planned':10,'train_unique_texts':len(train),'validation_unique_texts':len(val),'train_windows':len(x),'history':history,'eta_seconds':(time.monotonic()-start)/(epoch+1)*(9-epoch)})
        print(json.dumps(history[-1]),flush=True)
        torch.save({'model':lm.state_dict(),'vocab':prep.vocab,'train_texts':train,'validation_texts':val,'history':history,'normalization':corpus_normalizer.__name__},HERE/('rnn-lm'+output_suffix+'.pt'))
    atomic_json(HERE/('lm-progress'+output_suffix+'.json'),{'stage':'complete','epochs_complete':10,'epochs_planned':10,'train_unique_texts':len(train),'validation_unique_texts':len(val),'train_windows':len(x),'history':history,'seconds':time.monotonic()-start,'peak_gpu_allocated_bytes':torch.cuda.max_memory_allocated() if DEVICE.type=='cuda' else None})

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--mode',choices=['smoke','full','lm','lm-spoken'],default='smoke');parser.add_argument('--epochs',type=int,default=10);parser.add_argument('--batch-size',type=int,default=8);args=parser.parse_args()
    if args.mode=='lm':return train_lm()
    if args.mode=='lm-spoken':
        from medical_text import spoken
        return train_lm(spoken,'-spoken')
    full=args.mode=='full';limit=None if full else 32
    import msvcrt
    run_lock=(HERE/('ctc-full.lock' if full else 'ctc-smoke.lock')).open('a+b')
    run_lock.write(b'1');run_lock.flush();run_lock.seek(0)
    msvcrt.locking(run_lock.fileno(),msvcrt.LK_NBLCK,1)
    atomic_json(HERE/'training-process.json',{'pid':os.getpid(),'mode':args.mode,'started_at':__import__('datetime').datetime.now().astimezone().isoformat()})
    train=SpeechDataset('train100',limit=limit);dev=SpeechDataset('dev',limit=16)
    model=CTCModel(d_model=128,n_layers=3).to(DEVICE);opt=torch.optim.AdamW(model.parameters(),lr=3e-4)
    start=time.monotonic();history=[];epoch0=0;steps=0
    checkpoint=HERE/('ctc-full.pt' if full else 'ctc-smoke.pt')
    if checkpoint.exists():
        saved=torch.load(checkpoint,map_location=DEVICE,weights_only=False);model.load_state_dict(saved['model']);opt.load_state_dict(saved['optimizer']);epoch0=saved['epoch'];steps=saved['steps'];history=saved['history']
    batch_size=args.batch_size if full else 2
    resume_steps=steps
    loader=DataLoader(train,batch_size=batch_size,shuffle=True,num_workers=0,collate_fn=collate)
    loss_fn=CTCLoss(zero_infinity=False);planned=args.epochs if full else 2
    config={'mode':args.mode,'dataset':'LibriSpeech train-clean-100','utterances_loaded':len(train),'shards_loaded':len(list(((dependency('datasets','dls-speech-asr',legacy=next((p/'.codex/materials/DLS Speech/ASR/data' for p in [HERE,*HERE.parents] if (p/'.codex/materials/DLS Speech/ASR/data').exists()),HERE/'data'))/'train100')).glob('*.parquet'))),'shards_expected':14,'epochs_planned':planned,'batch_size':batch_size,'model_width':128,'layers':3,'parameters':sum(p.numel() for p in model.parameters()),'custom_ctc_training':True,'cpu_threads':4,'gpu_memory_fraction':.25,'torch':torch.__version__,'start_epoch':epoch0}
    atomic_json(HERE/('train-config.json' if full else 'smoke-config.json'),config)
    for epoch in range(epoch0,planned):
        model.train();loss_sum=0;epoch_start=time.monotonic()
        for batch,(x,y,il,tl,texts) in enumerate(loader):
            opt.zero_grad();logits,out_len=model(x.to(DEVICE),il.to(DEVICE))
            loss=loss_fn(logits.float().log_softmax(-1).transpose(0,1),y.to(DEVICE),out_len,tl.to(DEVICE))
            if not torch.isfinite(loss):raise RuntimeError('Nonfinite loss; no silent skipping')
            loss.backward();nn.utils.clip_grad_norm_(model.parameters(),5);opt.step();steps+=1;loss_sum+=loss.item()
            if batch%10==0:
                elapsed=time.monotonic()-epoch_start;remaining=(len(loader)-batch-1)*elapsed/(batch+1)
                record={**config,'stage':'training','pid':os.getpid(),'resume_steps':resume_steps,'steps_since_resume':steps-resume_steps,'epoch':epoch+1,'epochs_complete':epoch,'batch_complete':batch+1,'batches_per_epoch':len(loader),'steps':steps,'mean_loss':loss_sum/(batch+1),'elapsed_seconds':time.monotonic()-start,'epoch_eta_seconds':remaining,'run_eta_seconds':remaining+(planned-epoch-1)*elapsed/(batch+1)*len(loader),'peak_gpu_allocated_bytes':torch.cuda.max_memory_allocated() if DEVICE.type=='cuda' else None}
                atomic_json(HERE/('train-progress.json' if full else 'smoke-progress.json'),record);print(json.dumps(record),flush=True)
            if batch%100==0:
                temp=checkpoint.with_suffix('.tmp');torch.save({'model':model.state_dict(),'optimizer':opt.state_dict(),'epoch':epoch,'steps':steps,'history':history,'interrupted_epoch_restart':True},temp);os.replace(temp,checkpoint)
        metric=evaluate(model,dev,16);history.append({'epoch':epoch+1,'loss':loss_sum/len(loader),'dev_16_diagnostic':metric,'epoch_seconds':time.monotonic()-epoch_start})
        temp=checkpoint.with_suffix('.tmp');torch.save({'model':model.state_dict(),'optimizer':opt.state_dict(),'epoch':epoch+1,'steps':steps,'history':history},temp);os.replace(temp,checkpoint)
        atomic_json(HERE/('train-history.json' if full else 'smoke-history.json'),history)
    from datetime import datetime
    progress_path=HERE/('train-progress.json' if full else 'smoke-progress.json')
    progress={**config,'stage':'training_complete_evaluation_pending','epochs_complete':planned,'steps':steps,'elapsed_seconds':time.monotonic()-start,'history':history}
    if full:progress['test_started_at']=datetime.now().astimezone().isoformat()
    atomic_json(progress_path,progress)
    if full:
        test=SpeechDataset('test');metrics=evaluate(model,test)
        atomic_json(HERE/'own-conformer-test.json',metrics)
        if metrics['utterances']!=2620:raise RuntimeError('test-clean evaluation must cover all 2620 utterances')
        progress.update(stage='training_and_test_complete',test_evaluation={
            'split':'test-clean','decoder':'greedy','metrics_file':'own-conformer-test.json',
            'checkpoint_sha256':hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
            'finished_at':datetime.now().astimezone().isoformat(),
            **{k:metrics[k] for k in ('utterances','word_errors','reference_words','wer')},
        })
        atomic_json(progress_path,progress)
if __name__=='__main__':main()
