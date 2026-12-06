"""Inference-only adapter for the assignment's NVIDIA Conformer checkpoint.

Architecture and preprocessing verified against NVIDIA/NeMo v2.5.0 sources in nvidia/source.
All checkpoint tensors must be accounted for. No NeMo dependency or model retraining.
Model attribution/license: https://huggingface.co/nvidia/stt_en_conformer_ctc_large (CC BY 4.0).
This port requires numerical/recognition checks; matching weights alone is not equivalence proof.
"""
from pathlib import Path
import math,re,json
import numpy as np
import torch
from torch import nn
from asr import CTCModel,normalize,greedy_decode_ctc

class NvidiaConformer(nn.Module):
    def __init__(self,folder):
        super().__init__();self.folder=Path(folder)
        state=torch.load(self.folder/'model_weights.ckpt',map_location='cpu',weights_only=True)
        self.model=CTCModel(num_classes=129,feat_in=80,d_model=512,n_layers=18,n_heads=8,subsampling_conv_channels=512)
        self.model.pre_encode.conv[1]=nn.ReLU();self.model.pre_encode.conv[3]=nn.ReLU()
        self.register_buffer('window',state['preprocessor.featurizer.window'])
        self.register_buffer('fb',state['preprocessor.featurizer.fb'])
        mapped={};used={'preprocessor.featurizer.window','preprocessor.featurizer.fb'}
        for key,value in state.items():
            if key in used:continue
            if key.startswith('encoder.pre_encode.'):
                mapped[key.removeprefix('encoder.')]=value;used.add(key);continue
            if key.startswith('decoder.decoder_layers.0.'):
                mapped['out.'+key.rsplit('.',1)[-1]]=value.squeeze(-1) if value.ndim==3 else value;used.add(key);continue
            match=re.match(r'encoder.layers.(\d+)\.(.+)',key)
            if not match:raise ValueError('Unmapped NVIDIA tensor '+key)
            layer,suffix=match.groups();prefix='layers.'+layer+'.'
            if suffix.startswith(('self_attn.linear_q.','self_attn.linear_k.','self_attn.linear_v.')):continue
            replacements={
                'norm_feed_forward1.':'norms.0.','norm_self_att.':'norms.1.','norm_conv.':'norms.2.','norm_feed_forward2.':'norms.3.','norm_out.':'norms.4.',
                'feed_forward1.linear1.':'ff1.0.','feed_forward1.linear2.':'ff1.3.','feed_forward2.linear1.':'ff2.0.','feed_forward2.linear2.':'ff2.3.',
                'conv.pointwise_conv1.':'conv.pw.','conv.depthwise_conv.':'conv.dw.','conv.batch_norm.':'conv.bn.','conv.pointwise_conv2.':'conv.out.',
                'self_attn.pos_bias_u':'att.u','self_attn.pos_bias_v':'att.v','self_attn.linear_pos.':'att.pos.','self_attn.linear_out.':'att.out.'}
            for old,new in replacements.items():
                if suffix.startswith(old):mapped[prefix+new+suffix[len(old):]]=value;used.add(key);break
            else:raise ValueError('Unmapped NVIDIA layer tensor '+key)
        for layer in range(18):
            for param in ['weight','bias']:
                keys=[f'encoder.layers.{layer}.self_attn.linear_{part}.{param}' for part in ['q','k','v']]
                mapped[f'layers.{layer}.att.qkv.{param}']=torch.cat([state[k] for k in keys]);used.update(keys)
        assert set(state)==used,(set(state)-used)
        self.model.load_state_dict(mapped,strict=True)
        self.mapping_report={'source_tensor_count':len(state),'mapped_tensor_count':len(mapped),'unmapped_source_tensors':0,'model_parameters':sum(p.numel() for p in self.model.parameters())}
        import yaml
        config=yaml.safe_load((self.folder/'model_config.yaml').read_text())
        self.vocab=config['decoder']['vocabulary']+['<blank>'];self.blank_id=128
        self.eval()

    def features(self,wave):
        w=torch.as_tensor(wave,dtype=torch.float32,device=self.window.device).flatten()
        length=len(w)//160
        if length<2:raise ValueError('Audio too short for unbiased feature normalization')
        w=torch.cat([w[:1],w[1:]-.97*w[:-1]])
        spec=torch.stft(w,512,160,400,self.window,center=True,pad_mode='constant',return_complex=True).abs().square()
        mel=(self.fb[0]@spec+2**-24).log()
        mean=mel[:,:length].mean(-1,keepdim=True);std=mel[:,:length].std(-1,keepdim=True)+1e-5
        mel=(mel-mean)/std;mel[:,length:]=0
        return mel.T.unsqueeze(0),torch.tensor([length],device=w.device)

    @torch.no_grad()
    def forward(self,wave):
        x,length=self.features(wave);x,length=self.model.pre_encode(x,length)
        x,pos=self.model.pos_enc(x);x=x*math.sqrt(512)
        mask=torch.arange(x.size(1),device=x.device)[None]>=length[:,None]
        for layer in self.model.layers:x=layer(x,pos,pad_mask=mask)
        return self.model.out(x)[0,:length[0]].float().log_softmax(-1)

    def decode_ids(self,ids):
        return normalize(''.join(self.vocab[int(i)] for i in ids if int(i) not in [0,128]).replace('▁',' '))

    @torch.no_grad()
    def transcribe(self,wave):return self.decode_ids(greedy_decode_ctc(self(wave),self.blank_id))
