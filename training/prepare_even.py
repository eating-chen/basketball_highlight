"""Rebuild 10-bit fixed-camera crops at even chroma coordinates, separately from old caches."""
from pathlib import Path
import subprocess
import numpy as np
from training import prepare_game5 as fifth
from training import video_tuning as vt
from basketball.r2_pipeline import motion_curve, find_peaks
from training.event_split import blocks, train_windows
from evaluate_highlights import evaluate

COUNTS=[152956,47656,152954,152958,fifth.COUNT]
FOLDERS=[f'even_crops/G0{i}' for i in (1,2,3)]+['G04_scan',fifth.CACHE.name]


def decode(i):
    source=Path('data/20261130/20261130-1.MP4') if i==4 else Path(f'data/20261207-{i}.MP4')
    path=Path('output')/FOLDERS[i-1]/'frames.rgb'
    roi='824:472' if i==4 else '932:424'
    path.parent.mkdir(exist_ok=True,parents=True)
    if path.exists() and path.stat().st_size==COUNTS[i-1]*49152 and path.stat().st_mtime>=source.stat().st_mtime:
        return
    temp=path.with_suffix('.partial')
    start=temp.stat().st_size//49152 if temp.exists() else 0
    print('starting',i,start,flush=True)
    with temp.open('r+b' if temp.exists() else 'wb') as f:
        f.seek(start*49152)
        if start<COUNTS[i-1]:
            subprocess.run(['ffmpeg','-v','error','-nostdin','-threads','5',
                '-ss',str(max(0,(start-.2)*1001/60000)),'-i',str(source),'-map','0:v:0',
                '-filter_threads','1','-vf',f'crop=128:128:{roi}','-pix_fmt','rgb24',
                '-vsync','0','-f','rawvideo','pipe:1'],stdout=f,check=True)
    if temp.stat().st_size!=COUNTS[i-1]*49152:
        raise ValueError('Invalid decoded frame count')
    temp.replace(path)
    print('completed',i,flush=True)


FOUR=Path('output/game4_paired')
SOURCE=Path('data/20261130/20261130-1.MP4')
ROOT=Path('output/even_training')
FPS=vt.FPS


def write(dest, data):
    import json
    dest.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')


def split_path(g):
    return {4: FOUR, 5: ROOT}.get(g, vt.BASE)/f'G0{g}_split.json'


def prepare(g):
    if g==5:
        fifth.prepare_split(ROOT)
    else:
        decode(g)
        if not split_path(g).exists():
            source=SOURCE if g==4 else Path(f'data/20261207-{g}.MP4')
            truth=vt.read(source.with_name(source.stem+'_made_ranges.json'))
            split_path(g).parent.mkdir(exist_ok=True,parents=True)
            write(split_path(g),blocks(truth['events'],COUNTS[g-1]/FPS,[12,3,8,8][g-1],42+g))
    key=f'G0{g}'
    spans=vt.read(split_path(g))
    roles={role:[e for b in spans if b['role']==role for e in b['events']] for role in ['train','val']}
    source=str({4: SOURCE, 5: fifth.SOURCE}.get(g,f'data/20261207-{g}.MP4'))
    count=COUNTS[g-1]
    raw=np.memmap(Path('output')/FOLDERS[g-1]/'frames.rgb','uint8','r',shape=(count,128,128,3))
    motion=motion_curve(raw)
    def group(i):
        a,b=i/FPS,(i+61)/FPS
        for s in spans:
            if s['start']<=a and b<=s['end']:
                if s['role']=='train' and ((s['start'] and a<s['start']+5) or
                                          (s['end']<count/FPS and b>s['end']-5)):
                    return None
                return s['role']
        return None

    for gate in range(10,0,-1):
        candidates=[(g,max(0,min(count-61,i-30)),i) for i in find_peaks(motion,gate)]
        proposals=[dict(time=p/FPS) for _,a,p in candidates if group(a)=='train']
        r=evaluate(dict(source=source,events=roles['train']),dict(source=source,events=proposals))
        if r['recall']>=.90:
            break
    if g==5:
        test=[row for row in candidates if group(row[1])=='test']
        test_events=[e for b in spans if b['role']=='test' for e in b['events']]
        write(ROOT/'G05_test.json',dict(gate=gate,test=test,truth=dict(source=source,events=test_events)))
    positives=roles['train']
    misses=[]
    if g==2:
        from training.scan_r2plus1d import annotations
        misses=[e for e in annotations()[1] if e['label']=='miss' and
                any(s['role']=='train' and s['start']+5<=e['start'] and e['end']<=s['end']-5 for s in spans)]
    labels=positives+misses
    train=[(g,i,int(j<len(positives))) for j,i in enumerate(train_windows(raw,labels))]
    queries=[]
    for _,a,p in candidates:
        if group(a)=='val':
            queries.append((g,a,p))
        elif group(a)=='train' and all((a+61)/FPS<=e['start']-5 or a/FPS>=e['end']+5 for e in labels):
            train.append((g,a,0))
    assert all(group(a)=='train' for _,a,_ in train)
    assert all(group(a)=='val' for _,a,_ in queries)
    print(key,'gate',gate,'training',len(train),'val',len(queries),flush=True)
    write(ROOT/(key+'.json'),dict(gate=gate,train_coverage=r['recall'],train=train,val=queries,
                                  truth=dict(source=source,events=roles['val'])))


if __name__=='__main__':
    for i in (2,1,3):
        decode(i)
