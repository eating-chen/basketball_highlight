"""Frozen G02 -> G01 trial. From repository root, run after scan_r2plus1d.py."""
import argparse
import csv
import json
import subprocess
import time
from pathlib import Path

import numpy as np

from training import scan_r2plus1d as base
from evaluate_highlights import evaluate

OUT = Path('output/G01_transfer')
SOURCE = Path('data/20261207-1.MP4')
TRUTH = Path('data/20261207-1_made_ranges.json')
COUNT = 152956
BYTES = 128 * 128 * 3
RAW = OUT / 'frames.rgb'


def save(name, data):
    (OUT / name).write_text(json.dumps(data, ensure_ascii=False, indent=2)+'\n')


def prototypes():
    _, labels = base.annotations()
    with np.load(base.ROOT/'features.npz') as train:
        x = train['features'][:len(labels)]
        starts = train['starts'][:len(labels)]
        if len(labels) != 27 or any(not round(e['start']*base.FPS) <= s <= round(e['end']*base.FPS)-61
                                    for e,s in zip(labels,starts,strict=True)):
            raise ValueError('Unexpected G02 training cache. Rerun scan_r2plus1d.py.')
        return {k:x[[e['label']==k for e in labels]].mean(0) for k in ('made','miss')}


def margin(x, means):
    return float(np.sum((x-means['miss'])**2)-np.sum((x-means['made'])**2))


def decode():
    if not RAW.exists():
        subprocess.run(['ffmpeg','-nostdin','-v','error','-n','-threads','10','-i',str(SOURCE),
                        '-map','0:v:0','-filter_threads','1','-vf','crop=128:128:932:424',
                        '-pix_fmt','rgb24','-vsync','0','-f','rawvideo',str(RAW)],check=True)


def infer(weights, wait):
    means = prototypes()
    if not wait:
        decode()
    cache = {}
    previous = 0
    last_progress = time.monotonic()
    while True:
        size = RAW.stat().st_size
        n = size//BYTES
        if size > COUNT*BYTES or RAW.stat().st_mtime < SOURCE.stat().st_mtime:
            raise ValueError('Unexpected G01 cache')
        if size != COUNT*BYTES:
            if not wait or time.monotonic()-last_progress > 240:
                raise ValueError('G01 cache incomplete')
            if n-previous < 30000:
                time.sleep(3)
                continue
        frames = np.memmap(RAW,'uint8','r',shape=(n,128,128,3))
        # Early batches only cache features. Recompute peaks globally at EOF.
        motion = base.motion_curve(frames)
        peaks = base.find_peaks(motion)
        starts = [max(0,min(i-30,n-61)) for i in peaks]
        needed = sorted(set(starts)-cache.keys())
        print(f'{n}/{COUNT} frames, {len(peaks)} motion peaks',flush=True)
        if needed:
            cache.update(zip(needed,base.embed(frames,needed,weights),strict=True))
        if n == COUNT:
            break
        previous = n
        last_progress = time.monotonic()
    np.savez(OUT/'features.npz',peaks=peaks,starts=starts,features=[cache[s] for s in starts],**means)
    events = []
    for i,s in zip(peaks,starts,strict=True):
        t = i/base.FPS
        start = max(0,min(t-8,COUNT/base.FPS-10))
        events.append(dict(id=f'g01_{i}',time=t,start=start,end=start+10,label='candidate',
                           motion=float(motion[i]),margin=margin(cache[s],means)))
    for name,rows in [('motion',events),('r2',[e for e in events if e['margin']>0])]:
        save(name+'.json',dict(source=str(SOURCE.resolve()),events=rows,selection='automatic',
                              highlight_crop=None,protocol='G02 21 made + 6 miss, frozen nearest centroids'))


def report():
    # First access to G01 annotations is after both predictions have been saved.
    truth = base.load(TRUTH)
    if Path(truth['source']).name != SOURCE.name:
        raise ValueError('Wrong evaluation video')
    truth['source'] = str(SOURCE.resolve())
    hits = []
    for name in ['motion','r2']:
        result = evaluate(truth,base.load(OUT/(name+'.json')))
        save(name+'_evaluation.json',result)
        print(name,{k:result[k] for k in ['tp','fp','fn','precision','recall','f1']})
        hits.append({r['truth_id']:r['prediction_time'] for r in result['rows'] if r['status']=='TP'})
    with (OUT/'shots.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w = csv.writer(f)
        w.writerow(['編號','原片區間','動作候選秒數','分類命中秒數','結果'])
        for e in truth['events']:
            i = e['id']
            status = '命中' if i in hits[1] else ('分類漏掉' if i in hits[0] else '無匹配動作')
            w.writerow([i,e['range'],*[round(h[i],3) if i in h else '' for h in hits],status])
    with (OUT/'unmatched.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w = csv.writer(f)
        w.writerow(['候選編號','原片時間','最近標註','距離秒數'])
        for r in result['rows']:
            if r['status']=='FP':
                t = r['prediction_time']
                w.writerow([r['event_id'],f'{int(t//60):02}:{t%60:05.2f}',r['truth_range'],round(r['distance_to_range'],3)])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weights',type=Path)
    parser.add_argument('--wait-for-decoder',action='store_true',help='Consume a growing G01 frames.rgb')
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True,parents=True)
    infer(args.weights,args.wait_for_decoder)
    report()
