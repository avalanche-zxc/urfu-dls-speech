"""CTC prefix beam with language scores applied DURING search, not just to 5 final strings."""
import math,re
import numpy as np
import torch
from medical_text import spoken

class WordScorer:
    def __init__(self,model):self.model=model;self.cache={(): (['<s>']*(model.ngram_order-1),'',0.,0)}
    def extend(self,prefixes,pieces):
        for prefix in prefixes:
            if prefix in self.cache:continue
            ctx,word,score,n=self.cache[prefix[:-1]];ctx=list(ctx)
            for char in pieces[prefix[-1]]:
                if char==' ':
                    if word:
                        score+=math.log(self.model.get_ngram_prob(ctx,word));ctx.append(word);n+=1;word=''
                else:word+=char
            self.cache[prefix]=(ctx[-(self.model.ngram_order-1):],word,score,n)
    def scores(self,prefix,final=False):
        ctx,word,score,n=self.cache[prefix]
        if final:
            if word:score+=math.log(self.model.get_ngram_prob(ctx,word));ctx=ctx+[word];n+=1
            score+=math.log(self.model.get_ngram_prob(ctx,'</s>'))
        return score,n
    def prune(self,prefixes):self.cache={p:self.cache[p] for p in prefixes}

class RNNScorer:
    def __init__(self,model,processor):
        self.model=model;self.processor=processor;self.device=next(model.parameters()).device
        with torch.inference_mode():out,h=model(torch.tensor([[1]],device=self.device))
        self.cache={(): (h,out[0,-1].log_softmax(-1),0.,'',0)}
    @torch.inference_mode()
    def extend(self,prefixes,pieces):
        groups={}
        for prefix in prefixes:
            if prefix in self.cache:continue
            parent=self.cache[prefix[:-1]];piece=pieces[prefix[-1]]
            if not parent[3]:piece=piece.lstrip()
            ids=[self.processor.word_to_idx.get(c,3) for c in piece]
            if not ids:self.cache[prefix]=parent;continue
            groups.setdefault(len(ids),[]).append((prefix,parent,ids,piece))
        for length,group in groups.items():
            ids=torch.tensor([x[2] for x in group],device=self.device)
            h=tuple(torch.cat([g[1][0][i] for g in group],dim=1) for i in [0,1])
            before=torch.stack([g[1][1] for g in group])
            out,next_h=self.model(ids,h);out=out.log_softmax(-1)
            score=before.gather(1,ids[:,:1]).squeeze(1)
            if length>1:score+=out[:,:-1].gather(-1,ids[:,1:,None]).sum((1,2))
            values=score.cpu().tolist()
            for i,(prefix,parent,_,piece) in enumerate(group):
                text=parent[3]+piece
                self.cache[prefix]=(tuple(x[:,i:i+1].contiguous() for x in next_h),out[i,-1],parent[2]+values[i],text,len(text.split()))
    def scores(self,prefix,final=False):
        h,next_lp,score,text,n=self.cache[prefix]
        if final:score+=float(next_lp[2])
        return score,n
    def prune(self,prefixes):self.cache={p:self.cache[p] for p in prefixes}

def beam_search(log_probs,vocab,blank,scorer=None,beam_size=8,alpha=.5,beta=1.,token_topk=16):
    pieces=[re.sub("[^A-Z' ]",' ',x.replace('▁',' ').upper()) if i not in [0,blank] else '' for i,x in enumerate(vocab)]
    probs=np.asarray(log_probs);beam={(): (0.,-np.inf)}
    for row in probs:
        nxt={}
        top=np.argsort(row)[-token_topk:];top=[int(c) for c in top if int(c)!=blank]
        def add(prefix,pb=-np.inf,pnb=-np.inf):
            a,b=nxt.get(prefix,(-np.inf,-np.inf));nxt[prefix]=(np.logaddexp(a,pb),np.logaddexp(b,pnb))
        for pref,(pb,pnb) in beam.items():
            total=np.logaddexp(pb,pnb);add(pref,pb=total+row[blank])
            for c in top:
                if pref and c==pref[-1]:add(pref,pnb=pnb+row[c]);add(pref+(c,),pnb=pb+row[c])
                else:add(pref+(c,),pnb=total+row[c])
        if scorer:scorer.extend(nxt,pieces)
        def rank(item):
            pref,scores=item;acoustic=np.logaddexp(*scores)
            lm,n=scorer.scores(pref) if scorer else (0,len(''.join(pieces[i] for i in pref).split()))
            return acoustic+alpha*lm+beta*n
        beam=dict(sorted(nxt.items(),key=rank,reverse=True)[:beam_size])
        if scorer:scorer.prune(beam)
    out=[]
    for pref,prob in beam.items():
        text=''.join(pieces[i] for i in pref).strip();lm,n=scorer.scores(pref,True) if scorer else (0,len(text.split()))
        out.append({'ids':list(pref),'text':text,'ctc_score':float(np.logaddexp(*prob)),'lm_score':lm,'score':float(np.logaddexp(*prob)+alpha*lm+beta*n)})
    return sorted(out,key=lambda x:x['score'],reverse=True)
