
import argparse
import json,os
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from train_endpoint import course_data, course_notebook, load_course_baseline
from endpoint import endpoint_metrics
here=Path(__file__).resolve().parent
parser=argparse.ArgumentParser(description="Compare course LSTM and end-of-file controls")
parser.add_argument("--output-dir", type=Path, default=here)
output=parser.parse_args().output_dir.resolve()
output.mkdir(parents=True, exist_ok=True)
torch.set_num_threads(2)
root=Path(os.environ.get('URFU_LOCAL_ROOT') or Path.home()/'master')/'datasets/ai/dls-speech-eou'
config,dataset,baseline_type,collate=course_data(course_notebook(here))
loader=DataLoader(dataset(str(root/'golos_farfield_test'),config),batch_size=32,collate_fn=collate)
baseline,threshold=load_course_baseline(baseline_type, config.n_mels*config.stride, root/'baseline_model.pt')
lengths,targets,probs,ids=[],[],[],[]
with torch.inference_mode():
    for batch in loader:
        probs.extend(baseline(batch['features']).numpy())
        lengths.extend(batch['labels_lens'])
        targets.extend(batch['eou_targets'])
        ids.extend(batch['hash_ids'])
assert len(ids)==len(set(ids))==1835
lstm=endpoint_metrics(probs,lengths,targets,threshold,config.chunk_size)
lstm.pop('endpoints_ms')
lstm['threshold']=threshold
file_ends=np.asarray(lengths)*config.chunk_size
delta=file_ends-np.asarray(targets)
end_only=dict(mae_ms=float(np.abs(delta).mean()),end_before_target=int(np.sum(delta<0)))
out=dict(examples=len(ids),course_lstm=lstm,end_only=end_only)
(output/'endpoint-test-controls.json').write_text(json.dumps(out,indent=2)+'\n',encoding='utf-8')
print(out,flush=True)

