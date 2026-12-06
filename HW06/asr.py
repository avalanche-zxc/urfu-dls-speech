"""DLS Speech module 6. Own Conformer/CTC and language model rescoring.

Canonical feature layout: [batch,time,mel]. Padding is masked before convolution.
Use bootstrap.py to load the existing CUDA runtime before importing this module.
"""
import math, re
from collections import Counter, defaultdict
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

VOCAB = ['<blank>'] + list(" 'ABCDEFGHIJKLMNOPQRSTUVWXYZ")
def normalize(text):
    return re.sub(' +', ' ', re.sub("[^ A-Z']", ' ', text.upper())).strip()

class StridingSubsampling(nn.Module):
    def __init__(self, subsampling_factor=4, feat_in=80, feat_out=128, conv_channels=32):
        super().__init__()
        n = int(math.log2(subsampling_factor))
        if 2**n != subsampling_factor: raise ValueError('factor must be a power of two')
        self.n = n
        layers=[]; ch=1; freq=feat_in
        for _ in range(n):
            layers += [nn.Conv2d(ch,conv_channels,3,stride=2,padding=1),nn.SiLU()]
            ch=conv_channels; freq=(freq+1)//2
        self.conv=nn.Sequential(*layers); self.out=nn.Linear(ch*freq,feat_out)
    def calc_output_length(self,lengths):
        for _ in range(self.n): lengths=(lengths+1)//2
        return lengths.long()
    def forward(self,x,lengths):
        x=x.unsqueeze(1);current=lengths
        for layer in self.conv:
            x=layer(x)
            if isinstance(layer,nn.Conv2d):current=(current+1)//2
            mask=torch.arange(x.size(2),device=x.device)[None]>=current[:,None]
            x=x.masked_fill(mask[:,None,:,None],0)
        b,c,t,f=x.shape
        return self.out(x.transpose(1,2).reshape(b,t,c*f)),self.calc_output_length(lengths)

class RelPositionalEmbedding(nn.Module):
    def __init__(self,dim,base=10000):
        super().__init__(); self.dim=dim; self.base=base
    def forward(self,x):
        t=x.size(1); p=torch.arange(t-1,-t,-1,device=x.device).float()
        freq=torch.exp(torch.arange(0,self.dim,2,device=x.device)*(-math.log(self.base)/self.dim))
        phase=p[:,None]*freq; pe=x.new_zeros(2*t-1,self.dim)
        pe[:,0::2]=phase.sin(); pe[:,1::2]=phase[:,:pe[:,1::2].size(1)].cos()
        return x,pe.unsqueeze(0)

class RelPositionMultiHeadAttention(nn.Module):
    def __init__(self,n_head,n_feat):
        super().__init__(); assert n_feat%n_head==0
        self.h=n_head; self.d=n_feat//n_head
        self.qkv=nn.Linear(n_feat,3*n_feat);self.pos=nn.Linear(n_feat,n_feat,bias=False)
        self.u=nn.Parameter(torch.zeros(n_head,self.d));self.v=nn.Parameter(torch.zeros(n_head,self.d))
        self.out=nn.Linear(n_feat,n_feat)
    def forward(self,x,pos_emb,pad_mask=None):
        b,t,d=x.shape
        q,k,v=self.qkv(x).reshape(b,t,3,self.h,self.d).permute(2,0,3,1,4).unbind(0)
        p=self.pos(pos_emb).reshape(1,2*t-1,self.h,self.d).transpose(1,2)
        ac=(q+self.u[None,:,None])@k.transpose(-1,-2)
        bd=(q+self.v[None,:,None])@p.transpose(-1,-2)
        # pe index t-1-(i-j) corresponds exactly to relative position i-j.
        ix=t-1-torch.arange(t,device=x.device)[:,None]+torch.arange(t,device=x.device)[None,:]
        bd=bd.gather(-1,ix[None,None].expand(b,self.h,-1,-1))
        scores=(ac+bd)/math.sqrt(self.d)
        if pad_mask is not None: scores=scores.masked_fill(pad_mask[:,None,None,:],-1e4)
        y=(scores.softmax(-1)@v).transpose(1,2).reshape(b,t,d)
        return self.out(y)

class ConvolutionModule(nn.Module):
    def __init__(self,d_model,kernel_size=31):
        super().__init__(); assert kernel_size%2
        self.pw=nn.Conv1d(d_model,2*d_model,1)
        self.dw=nn.Conv1d(d_model,d_model,kernel_size,padding=kernel_size//2,groups=d_model)
        self.bn=nn.BatchNorm1d(d_model);self.out=nn.Conv1d(d_model,d_model,1)
    def forward(self,x,pad_mask=None):
        x=F.glu(self.pw(x.transpose(1,2)),dim=1)
        if pad_mask is not None:x=x.masked_fill(pad_mask[:,None],0)
        x=self.out(F.silu(self.bn(self.dw(x))))
        if pad_mask is not None:x=x.masked_fill(pad_mask[:,None],0)
        return x.transpose(1,2)

class FeedForwardModule(nn.Sequential):
    def __init__(self,d_model,d_ff):
        super().__init__(nn.Linear(d_model,d_ff),nn.SiLU(),nn.Dropout(.1),nn.Linear(d_ff,d_model),nn.Dropout(.1))

class ConformerBlock(nn.Module):
    def __init__(self,d_model,d_ff,n_heads=4,conv_kernel_size=31):
        super().__init__()
        self.ff1=FeedForwardModule(d_model,d_ff);self.ff2=FeedForwardModule(d_model,d_ff)
        self.att=RelPositionMultiHeadAttention(n_heads,d_model);self.conv=ConvolutionModule(d_model,conv_kernel_size)
        self.norms=nn.ModuleList([nn.LayerNorm(d_model) for _ in range(5)])
    def forward(self,x,pos_emb,att_mask=None,pad_mask=None):
        x=x+.5*self.ff1(self.norms[0](x));x=x+self.att(self.norms[1](x),pos_emb,pad_mask)
        x=x+self.conv(self.norms[2](x),pad_mask);x=x+.5*self.ff2(self.norms[3](x))
        x=self.norms[4](x)
        return x.masked_fill(pad_mask[:,:,None],0) if pad_mask is not None else x

class ConformerEncoder(nn.Module):
    def __init__(self,feat_in=80,d_model=128,n_layers=3,n_heads=4,subsampling_factor=4,ff_expansion_factor=4,conv_kernel_size=31,subsampling_conv_channels=32,**kwargs):
        super().__init__();self.d_model=d_model
        self.pre_encode=StridingSubsampling(subsampling_factor,feat_in,d_model,subsampling_conv_channels)
        self.pos_enc=RelPositionalEmbedding(d_model)
        self.layers=nn.ModuleList([ConformerBlock(d_model,d_model*ff_expansion_factor,n_heads,conv_kernel_size) for _ in range(n_layers)])
    def forward(self,x,length):
        mask=torch.arange(x.size(1),device=x.device)[None]>=length[:,None]
        x=x.masked_fill(mask[:,:,None],0)
        x,length=self.pre_encode(x,length);x,pos=self.pos_enc(x)
        mask=torch.arange(x.size(1),device=x.device)[None]>=length[:,None]
        for layer in self.layers:x=layer(x,pos,pad_mask=mask)
        return x,length

class CTCModel(ConformerEncoder):
    def __init__(self,num_classes=len(VOCAB),**kwargs):
        super().__init__(**kwargs);self.out=nn.Linear(self.d_model,num_classes)
    def forward(self,x,length):
        x,length=super().forward(x,length);return self.out(x),length

class CTCLoss(nn.Module):
    """Log-space forward marginalization. Autograd supplies backward probabilities.

    State vectorization keeps the implementation usable for actual training.
    Mean reduction matches PyTorch: divide each NLL by its own target length.
    """
    def __init__(self,blank=0,reduction='mean',zero_infinity=False):
        super().__init__();self.blank=blank;self.reduction=reduction;self.zero_infinity=zero_infinity
    def forward(self,log_probs,targets,input_lengths,target_lengths):
        t,b,c=log_probs.shape;device=log_probs.device
        il=input_lengths.to(device);tl=target_lengths.to(device);targets=targets.to(device)
        if targets.ndim!=2:raise ValueError('padded [batch,target] labels required')
        s=2*targets.size(1)+1
        labels=torch.full((b,s),self.blank,device=device,dtype=torch.long);labels[:,1::2]=targets
        state=torch.arange(s,device=device)[None]; valid=state<(2*tl+1)[:,None]
        skip=torch.zeros((b,s),device=device,dtype=torch.bool)
        skip[:,2:]=(labels[:,2:]!=labels[:,:-2]) & (labels[:,2:]!=self.blank)
        neg=log_probs.new_full((b,1),-1e30)
        alpha=log_probs.new_full((b,s),-1e30);alpha[:,0]=0
        for frame in range(t):
            one=torch.cat([neg,alpha[:,:-1]],1)
            two=torch.cat([neg.expand(-1,min(2,s)),alpha[:,:max(0,s-2)]],1)
            two=two.masked_fill(~skip,-1e30)
            nxt=torch.logsumexp(torch.stack([alpha,one,two]),0)+log_probs[frame].gather(1,labels)
            nxt=nxt.masked_fill(~valid,-1e30)
            alpha=torch.where((frame<il)[:,None],nxt,alpha)
        last=alpha.gather(1,(2*tl)[:,None]).squeeze(1)
        prev=alpha.gather(1,(2*tl-1).clamp_min(0)[:,None]).squeeze(1).masked_fill(tl==0,-1e30)
        nll=-torch.logaddexp(last,prev)
        repeats=((targets[:,1:]==targets[:,:-1]) & (torch.arange(max(0,targets.size(1)-1),device=device)[None]<(tl-1)[:,None])).sum(1)
        impossible=il<(tl+repeats)
        nll=torch.where(impossible,nll*0 if self.zero_infinity else torch.full_like(nll,float('inf')),nll)
        if self.reduction=='none':return nll
        if self.reduction=='sum':return nll.sum()
        return (nll/tl.clamp_min(1)).mean()

class LibriSpeechProcessor:
    def __init__(self,sample_rate=16000,n_mels=80,n_fft=512,hop_length=160,win_length=400):
        self.sample_rate=sample_rate;self.n_mels=n_mels;self.n_fft=n_fft;self.hop_length=hop_length;self.win_length=win_length
        self.char_to_idx={c:i for i,c in enumerate(VOCAB)};self.idx_to_char=dict(enumerate(VOCAB));self.vocab_size=len(VOCAB);self.blank_id=0
        freq=np.linspace(0,sample_rate/2,n_fft//2+1)
        hz=700*(10**(np.linspace(0,2595*np.log10(1+sample_rate/2/700),n_mels+2)/2595)-1)
        self.mel=torch.tensor(np.maximum(0,np.minimum((freq[None]-hz[:-2,None])/(hz[1:-1,None]-hz[:-2,None]),(hz[2:,None]-freq[None])/(hz[2:,None]-hz[1:-1,None]))),dtype=torch.float32)
    def audio_to_features(self,waveform):
        w=torch.as_tensor(waveform,dtype=torch.float32).flatten()
        spec=torch.stft(w,self.n_fft,self.hop_length,self.win_length,torch.hann_window(self.win_length),return_complex=True).abs().square()
        mel=(self.mel@spec).clamp_min(1e-10).log().T
        return (mel-mel.mean(0))/(mel.std(0,unbiased=False)+1e-5)
    def text_to_indices(self,text):return [self.char_to_idx[c] for c in normalize(text)]
    def indices_to_text(self,indices):return ''.join(self.idx_to_char[int(i)] for i in indices if int(i)!=0)

def greedy_decode_ctc(log_probs,blank_token=0):
    ids=log_probs.argmax(-1).tolist();out=[];last=None
    for i in ids:
        if i!=blank_token and i!=last:out.append(i)
        last=i
    return out

def prefix_beam_search(log_probs,beam_size=10,blank_token=0):
    """Merge CTC paths by label prefix, tracking blank/nonblank endings separately."""
    probs=np.asarray(log_probs.detach().cpu() if isinstance(log_probs,torch.Tensor) else log_probs)
    beam={(): (0.,-np.inf)}
    for row in probs:
        nxt={}
        def add(prefix,pb=-np.inf,pnb=-np.inf):
            a,b=nxt.get(prefix,(-np.inf,-np.inf));nxt[prefix]=(np.logaddexp(a,pb),np.logaddexp(b,pnb))
        for pref,(pb,pnb) in beam.items():
            total=np.logaddexp(pb,pnb);add(pref,pb=total+row[blank_token])
            for c,score in enumerate(row):
                if c==blank_token:continue
                if pref and c==pref[-1]:
                    add(pref,pnb=pnb+score);add(pref+(c,),pnb=pb+score)
                else:add(pref+(c,),pnb=total+score)
        beam=dict(sorted(nxt.items(),key=lambda x:np.logaddexp(*x[1]),reverse=True)[:beam_size])
    return [(pref,float(np.logaddexp(*scores))) for pref,scores in sorted(beam.items(),key=lambda x:np.logaddexp(*x[1]),reverse=True)]

class NGramRescorer:
    def __init__(self,ctc_vocab=VOCAB,ngram_order=3,alpha=.5,beta=1.):
        self.ctc_vocab=ctc_vocab;self.ngram_order=ngram_order;self.alpha=alpha;self.beta=beta
    def tokenize(self,text):return normalize(text).split()
    def train_lm(self,text_corpus):
        self.counts=defaultdict(Counter);self.vocab={'</s>','<unk>'}
        for text in text_corpus:
            words=['<s>']*(self.ngram_order-1)+self.tokenize(text)+['</s>'];self.vocab.update(words)
            for i in range(self.ngram_order-1,len(words)):
                for order in range(self.ngram_order):
                    ctx=tuple(words[i-order:i]);self.counts[ctx][words[i]]+=1
        self.context_totals={ctx:sum(counts.values()) for ctx,counts in self.counts.items()}
        self.lm=True
    def get_ngram_prob(self,context,word):
        word=word if word in self.vocab else '<unk>'
        context=tuple(context[-(self.ngram_order-1):]) if self.ngram_order>1 else ()
        while context and context not in self.counts:context=context[1:]
        counts=self.counts[context];return (counts[word]+1)/(self.context_totals.get(context,0)+len(self.vocab))
    def score(self,text):
        words=['<s>']*(self.ngram_order-1)+self.tokenize(text)+['</s>'];score=0.
        for i in range(self.ngram_order-1,len(words)):score+=math.log(self.get_ngram_prob(words[:i],words[i]))
        return score
    def rescore_beam_search(self,ctc_logits,beam_size=10,blank_token=0):
        out=[]
        for ids,acoustic in prefix_beam_search(ctc_logits,beam_size,blank_token):
            text=''.join(self.ctc_vocab[i] for i in ids)
            out.append((text,acoustic+self.alpha*self.score(text)+self.beta*len(text.split())))
        return sorted(out,key=lambda x:x[1],reverse=True)

class RNNLM(nn.Module):
    def __init__(self,vocab_size=len(VOCAB)+3,embedding_dim=128,hidden_dim=256,num_layers=2,dropout=.2):
        super().__init__();self.num_layers=num_layers;self.hidden_dim=hidden_dim
        self.embedding=nn.Embedding(vocab_size,embedding_dim,padding_idx=0)
        self.rnn=nn.LSTM(embedding_dim,hidden_dim,num_layers,batch_first=True,dropout=dropout if num_layers>1 else 0)
        self.out=nn.Linear(hidden_dim,vocab_size)
    def forward(self,x,hidden=None):
        x,hidden=self.rnn(self.embedding(x),hidden);return self.out(x),hidden
    def init_hidden(self,batch_size,device):
        return tuple(torch.zeros(self.num_layers,batch_size,self.hidden_dim,device=device) for _ in range(2))

class RNNPreprocessor:
    def __init__(self,texts):
        self.texts=list(texts);self.vocab=['<pad>','<SOS>','<EOS>','<UNK>']+VOCAB[1:]
        self.word_to_idx={x:i for i,x in enumerate(self.vocab)};self.vocab_size=len(self.vocab)
    def tokenize(self,text):return [self.word_to_idx.get(c,3) for c in normalize(text)]
    def prepare_training_data(self,sequence_length=40):
        seq=[];targets=[]
        for text in self.texts:
            ids=[1]+self.tokenize(text)+[2]
            for start in range(0,len(ids)-1,sequence_length):
                x=ids[start:start+sequence_length];y=ids[start+1:start+sequence_length+1]
                n=len(y);seq.append(x[:n]+[0]*(sequence_length-n));targets.append(y+[0]*(sequence_length-n))
        return torch.tensor(seq,dtype=torch.long),torch.tensor(targets,dtype=torch.long)

@torch.no_grad()
def rnn_score(text,model,preprocessor):
    ids=[1]+preprocessor.tokenize(text)+[2];device=next(model.parameters()).device
    y=torch.tensor(ids,device=device)[None];out,_=model(y[:,:-1])
    return out.log_softmax(-1).gather(-1,y[:,1:,None]).sum().item()

def rescore_with_lm(ctc_log_probs,rnn_lm,preprocessor,processor,beam_size=10,alpha=.5,beta=1.):
    candidates=[]
    for ids,score in prefix_beam_search(ctc_log_probs,beam_size):
        text=processor.indices_to_text(ids)
        candidates.append((text,score+alpha*rnn_score(text,rnn_lm,preprocessor)+beta*len(text.split())))
    return max(candidates,key=lambda x:x[1])[0]

def wer_counts(reference,hypothesis):
    r=normalize(reference).split();h=normalize(hypothesis).split();prev=list(range(len(h)+1))
    for i,a in enumerate(r,1):
        curr=[i]
        for j,b in enumerate(h,1):curr.append(min(prev[j]+1,curr[-1]+1,prev[j-1]+(a!=b)))
        prev=curr
    return prev[-1],len(r)
