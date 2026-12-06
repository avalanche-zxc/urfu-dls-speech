import bootstrap
from bootstrap import HERE
from medical_decoder import *
from medical_text import counts,spoken,standard
from asr import prefix_beam_search,RNNLM,RNNPreprocessor,rnn_score,NGramRescorer
import json
torch.set_num_threads(1)
torch.manual_seed(7)
lp=torch.randn(5,4).log_softmax(-1)
ours=beam_search(lp.numpy(),['<unk>','A','B','<blank>'],3,beam_size=1000,token_topk=4,alpha=0,beta=0)
ref=dict(prefix_beam_search(lp,1000,3));error=max(abs(x['ctc_score']-ref[tuple(x['ids'])]) for x in ours);assert error<1e-6,error
prep=RNNPreprocessor(['AB C']);lm=RNNLM(prep.vocab_size,32,64,1).eval();scorer=RNNScorer(lm,prep)
pieces=[' A','B',' C'];scorer.extend([(0,)],pieces);scorer.extend([(0,1)],pieces);scorer.extend([(0,1,2)],pieces)
a=scorer.scores((0,1,2),True)[0];b=rnn_score('AB C',lm,prep);assert abs(a-b)<1e-5,(a,b)
assert standard('500 mg')=='500 MG'
assert spoken('500 mg')=='FIVE HUNDRED M G'
assert counts('500 mg','400 mg')==(1,2)
assert counts('500 mg','five hundred m g',spoken)==(0,4)
report={'status':'PASS','ctc_prefix_max_error':error,'incremental_rnn_score_error':abs(a-b),'dosage_digits_preserved':True,'spoken_number_check':True,'legacy_medical_WER_warning':'Old normalize dropped numeric dosages; old diagnostic metrics are not final medical WER.'}
(HERE/'medical-decoder-verification.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
