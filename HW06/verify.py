if __name__ == '__main__':
    import bootstrap
from pathlib import Path
import json,itertools
import torch,numpy as np
from asr import *

def main(device='cpu', *, save=False):
    device = torch.device(device)
    results=[]
    # Unequal labels, empty labels, repeats, truncated input: compare value AND gradients.
    for lengths,labels in [([7,6],[[1,2,3],[2,2]]),([5,4],[[],[1]]),([7,5],[[1,1,2],[2,3,2]])]:
        b=len(labels);s=max(map(len,labels));targets=torch.zeros(b,s,dtype=torch.long)
        for i,row in enumerate(labels):targets[i,:len(row)]=torch.tensor(row)
        tl=torch.tensor(list(map(len,labels)));il=torch.tensor(lengths)
        a=torch.randn(max(lengths),b,4,dtype=torch.float64,requires_grad=True);z=a.detach().clone().requires_grad_(True)
        ours=CTCLoss()(a.log_softmax(-1),targets,il,tl)
        ref=nn.CTCLoss()(z.log_softmax(-1),targets,il,tl)
        ours.backward();ref.backward()
        error=abs(ours.item()-ref.item());grad=(a.grad-z.grad).abs().max().item()
        assert error<1e-9 and grad<1e-9,(error,grad)
        results.append({'labels':labels,'loss':ours.item(),'loss_error':error,'gradient_max_error':grad})
    # Exhaustive CTC path enumeration tests repeated symbols and blank separation.
    lp=torch.randn(4,3).log_softmax(-1);truth=defaultdict(float)
    for path in itertools.product(range(3),repeat=4):
        collapsed=[];prev=None
        for c in path:
            if c and c!=prev:collapsed.append(c)
            prev=c
        truth[tuple(collapsed)]+=math.exp(sum(lp[t,c].item() for t,c in enumerate(path)))
    beams=prefix_beam_search(lp,beam_size=1000)
    error=max(abs(math.exp(score)-truth[pref]) for pref,score in beams)
    assert error<1e-6,error
    model=CTCModel(d_model=64,n_layers=2).to(device)
    x=torch.randn(2,121,80,device=device);length=torch.tensor([121,85],device=device)
    output,lens=model(x,length);assert list(output.shape)==[2,31,len(VOCAB)] and lens.tolist()==[31,22]
    loss=CTCLoss()(output.log_softmax(-1).transpose(0,1),torch.tensor([[1,2,2],[3,4,0]],device=device),lens,torch.tensor([3,2],device=device))
    loss.backward();assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    # A padded batch must not change valid encoder outputs in eval mode.
    model.eval()
    with torch.no_grad():
        single,_=model(x[1:2,:85],length[1:]);batch,_=model(x,length)
    padding_error=(single[:,:21]-batch[1:2,:21]).abs().max().item()
    # Subsampling near the endpoint sees a wider padded grid; last boundary frame excluded.
    assert padding_error<1e-4,padding_error
    lm=NGramRescorer();lm.train_lm(['THE PATIENT HAS FEVER','THE PATIENT HAS COUGH'])
    assert lm.score('THE PATIENT HAS FEVER')>lm.score('XYZZY ABC')
    prep=RNNPreprocessor(['HI','THE PATIENT HAS FEVER']);seq,y=prep.prepare_training_data()
    assert len(seq)==2 and (y==2).sum()==2
    rnn=RNNLM(prep.vocab_size,32,64,1).to(device);logits,_=rnn(seq.to(device));F.cross_entropy(logits.flatten(0,1),y.to(device).flatten(),ignore_index=0).backward()
    assert wer_counts('A B C','A D C E')==(2,3)
    report={'status':'PASS','device':str(device),'torch':torch.__version__,'ctc_cases':results,'exhaustive_beam_max_error':error,'padding_max_error':padding_error,'parameters':sum(p.numel() for p in model.parameters()),'cuda_peak_allocated_bytes':torch.cuda.max_memory_allocated() if device.type=='cuda' else None}
    if save:
        Path(__file__).with_name('verification.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    return report
if __name__=='__main__':print(json.dumps(main(bootstrap.DEVICE,save=True),indent=2))
