"""Clean crops and untouched Kinetics weights. Use --prepare 5 then --train 5 for G01–05.
Existing time splits are reused. Missing splits use the original per-game seeds.
"""
import argparse
import csv
from pathlib import Path
import torch

from training import prepare_game5 as fifth
from training import video_tuning as vt
from training import train_augmented as aug
from training.prepare_even import ROOT, FOLDERS, COUNTS, FPS, prepare, split_path


def dataset(n):
    train,val,truth=[],[],{}
    for g in range(1,max(4,n)+1):
        key=f'G0{g}'
        doc=vt.read(ROOT/(key+'.json'))
        if g<=n:
            train+=doc['train']
        val+=doc['val']
        truth[key]=doc['truth']
    assert sum(r[2] for r in train)=={3:108,4:148,5:169}[n]
    assert sum(len(d['events']) for d in truth.values())==(35 if n==5 else 31)
    return train,val,truth


@torch.no_grad()
def pool(net,batch,n):
    net.fc=torch.nn.Identity()
    return torch.cat([net(batch(range(i,min(i+4,n)))) for i in range(0,n,4)])


def run(n,weights):
    folder=ROOT/f'train{n}'
    folder.mkdir(exist_ok=True)
    vt.OUT=folder
    train,val,truth=dataset(n)
    data=train,val,truth
    initial=folder/'initial.pt'
    folders=FOLDERS[:max(4,n)]
    batch=vt.video_inputs(train+val,folders)
    if not initial.exists():
        net=vt.model_for(weights)
        features=pool(net,batch,len(train)+len(val))
        net.fc=torch.nn.Linear(512,2)
        torch.nn.init.zeros_(net.fc.weight)
        torch.nn.init.zeros_(net.fc.bias)
        vt.probe(net,features[:len(train)],torch.tensor([r[2] for r in train]))
        vt.score('linear',2,net.fc(features[len(train):]).detach(),val,truth)
        aug.save(net.state_dict(),initial)
        del net
    baseline=vt.read(folder/'linear_2.json')['summary']
    if not (folder/'summary.json').exists():
        aug.main(folder,4,3,(folder/'resume.pt').exists(),True,data=data,folders=folders,
                 baseline=baseline,initial=initial)
    net=vt.r2plus1d_18(num_classes=2).eval().to(memory_format=vt.LAYOUT)
    net.load_state_dict(torch.load(folder/'pair_1.pt',map_location='cpu',weights_only=True))
    with torch.inference_mode():
        logits=torch.cat([net(batch(range(i,min(i+4,len(train)+len(val)))))
                          for i in range(len(train),len(train)+len(val),4)])
    vt.score('replay',4,logits,val,truth)
    assert vt.read(folder/'replay_4.json')['details']==vt.read(folder/'paired_4.json')['details']


def summary():
    results=[]
    for n in [3,4]:
        for mode in ['linear_2','paired_3','paired_4']:
            r=vt.read(ROOT/f'train{n}'/f'{mode}.json')
            for games in [['G01','G02','G03'],['G04'],list(r['details'])]:
                tp,fp,fn=[sum(r['details'][k][metric] for k in games) for metric in ['tp','fp','fn']]
                results.append(dict(train_games=n,method=mode,validation='+'.join(games),tp=tp,fp=fp,fn=fn,
                                    precision=tp/max(tp+fp,1),recall=tp/(tp+fn),f1=2*tp/(2*tp+fp+fn)))
    with (ROOT/'comparison.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=results[0])
        w.writeheader()
        w.writerows(results)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--weights',type=Path)
    p.add_argument('--prepare',type=int,choices=range(1,6))
    p.add_argument('--train',type=int,choices=[3,4,5])
    args=p.parse_args()
    ROOT.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(6)
    if args.prepare:
        prepare(args.prepare)
        if args.prepare==5:
            fifth.export_splits(ROOT,[split_path(i) for i in range(1,6)])
    elif args.train:
        run(args.train,args.weights)
        if args.train!=5 and all((ROOT/f'train{n}'/'replay_4.json').exists() for n in [3,4]):
            summary()
    else:
        for i in range(1,5):
            prepare(i)
        for n in [3,4]:
            run(n,args.weights)
        summary()
