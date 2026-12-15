"""Direct two-class R(2+1)D training using the existing G01-G03 split."""
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torchvision.models.video import r2plus1d_18, R2Plus1D_18_Weights
from evaluate_highlights import evaluate

BASE = Path('output/game3_experiment')
OUT = Path('output/video_tuning')
FPS = 60000/1001
FOLDERS = ['G01_transfer', 'G02_scan', 'G03_scan']
WEIGHTS = R2Plus1D_18_Weights.KINETICS400_V1
LAYOUT = torch.channels_last_3d


def read(path):
    return json.loads(path.read_text())


def dataset():
    train, val, truth = [], [], {}
    for i, folder in enumerate(FOLDERS, 1):
        game = f'G0{i}'
        spans = read(BASE / f'{game}_split.json')
        truth[game] = dict(source=f'data/20261207-{i}.MP4', events=[
            e for s in spans if s['role']=='val' for e in s['events']])
        def within(start, role):
            return any(s['role']==role and s['start'] <= start/FPS and
                       (start+61)/FPS <= s['end'] for s in spans)
        for e in read(BASE / f'{game}_training.json'):
            assert within(e['frame'],'train')
            train.append((i,e['frame'],int(e['label']=='made')))
        with np.load(Path('output')/folder/'features.npz') as z:
            peaks = z['peaks']
            for p,a in zip(peaks,z['starts'][-len(peaks):],strict=True):
                if within(int(a),'val'):
                    val.append((i,int(a),int(p)))
    assert len(train)==317 and sum(r[2] for r in train)==108
    assert len(val)==103 and sum(len(t['events']) for t in truth.values())==23
    return train,val,truth


def model_for(path):
    torch.manual_seed(42)
    if path:
        if not hashlib.sha256(path.read_bytes()).hexdigest().startswith('91a641e6'):
            raise ValueError('Unexpected Kinetics checkpoint')
        model = r2plus1d_18()
        model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
    else:
        model = r2plus1d_18(weights=WEIGHTS)
    model.fc = nn.Linear(512,2)
    nn.init.zeros_(model.fc.weight)
    nn.init.zeros_(model.fc.bias)
    return model.eval().to(memory_format=LAYOUT)


def video_inputs(rows, folders=None):
    files = [np.memmap(Path('output')/folder/'frames.rgb','uint8','r').reshape(-1,128,128,3)
             for folder in (folders or FOLDERS)]
    transform = WEIGHTS.transforms()
    def batch(ids):
        clips = [files[g-1][a:a+61:4] for g,a,_ in (rows[j] for j in ids)]
        return transform(torch.from_numpy(np.stack(clips)).permute(0,1,4,2,3)).contiguous(memory_format=LAYOUT)
    return batch


@torch.no_grad()
def cache_features(model, rows):
    batch = video_inputs(rows)
    prefix = nn.Sequential(model.stem,model.layer1,model.layer2,model.layer3)
    start = time.time()
    parts,vecs = [],[]
    for i in range(0,len(rows),4):
        x = batch(range(i,min(i+4,len(rows))))
        z = prefix(x)
        parts.append(z)
        vecs.append(model.avgpool(model.layer4(z)).flatten(1))
        if i%60==0:
            print('feature cache',i,len(rows),round(time.time()-start,1),flush=True)
    torch.save(dict(rows=rows,layer3=torch.cat(parts),pooled=torch.cat(vecs)),OUT/'features.pt')
    print('cached',round(time.time()-start,1),flush=True)


def score(name,epoch,logits,val,truth):
    assert torch.isfinite(logits).all()
    probs = logits.softmax(dim=1)[:,1].tolist()
    details = {}
    for game,t in truth.items():
        events = [dict(id=f'{game}_{p}',time=p/FPS,score=prob)
                  for (g,a,p),prob in zip(val,probs,strict=True) if game==f'G0{g}' and prob>.5]
        details[game] = evaluate(t,dict(source=t['source'],events=events))
    tp,fp,fn = (sum(d[k] for d in details.values()) for k in ('tp','fp','fn'))
    row = dict(model=name,epoch=epoch,tp=tp,fp=fp,fn=fn,precision=tp/max(tp+fp,1),
               recall=tp/(tp+fn),f1=2*tp/(2*tp+fp+fn))
    (OUT/f'{name}_{epoch}.json').write_text(json.dumps(dict(summary=row,details=details),indent=2))
    print(row,flush=True)
    return row


def probe(model,features,y):
    # Fit a single affine head with L2 regularization, then fold scaling into fc.
    mean = features.mean(0)
    std = features.std(0,unbiased=False).clamp_min(1e-5)
    x = (features-mean)/std
    head = model.fc
    opt = torch.optim.LBFGS(head.parameters(),max_iter=100,line_search_fn='strong_wolfe')
    def closure():
        opt.zero_grad()
        loss = nn.functional.cross_entropy(head(x),y) + 0.5*head.weight.square().sum()/len(y)
        loss.backward()
        return loss
    opt.step(closure)
    with torch.no_grad():
        raw = head(x)
        head.weight.div_(std)
        head.bias.sub_(head.weight @ mean)
        torch.testing.assert_close(head(features),raw,rtol=1e-4,atol=1e-4)


if __name__ == '__main__':
    from training.finetune import main
    main()
