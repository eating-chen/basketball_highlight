"""G02 fixed-camera experiment. Run from project root with uv run --extra detection python scan_r2plus1d.py."""
import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
import torch
from torchvision.models.video import R2Plus1D_18_Weights, r2plus1d_18

from evaluate_highlights import evaluate, write_scan_summary
from basketball.r2_pipeline import motion_curve, find_peaks

# Fixed G02 framing and constant frame rate. One sample covers ~1 second.
FPS = 60000 / 1001
FRAME_COUNT = 47656
ROOT = Path('output/G02_scan')
SOURCE = Path('data/20261207-2.MP4')
MISSES = Path('data/20261207-2_confirmed_misses.json')
TRUTH = Path('data/20261207-2_made_ranges.json')


def load(path):
    return json.loads(path.read_text())


def save(name, value):
    (ROOT / name).write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def annotations():
    truth, misses = load(TRUTH), load(MISSES)
    for doc in (truth, misses):
        if Path(doc['source']).name != SOURCE.name:
            raise ValueError('Wrong annotation source')
    truth['source'] = str(SOURCE.resolve())
    labels = [dict(e, label='made') for e in truth['events']]
    for e in misses['events']:
        # Match the reviewed dataset, keeping a buffer before the next make.
        end = min([e['review_end']] + [r['start']-.25 for r in truth['events']
                                        if r['start'] > e['time']])
        labels.append(dict(e, start=e['review_start'], end=end))
    return truth, labels


def decode():
    ROOT.mkdir(parents=True, exist_ok=True)
    raw = ROOT / 'frames.rgb'
    if not raw.exists():
        subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-n', '-threads', '7',
                        '-i', str(SOURCE), '-map', '0:v:0', '-vf', 'crop=128:128:932:424',
                        '-pix_fmt', 'rgb24', '-vsync', '0', '-f', 'rawvideo', str(raw)], check=True)
    if raw.stat().st_size != FRAME_COUNT * 128 * 128 * 3 or raw.stat().st_mtime < SOURCE.stat().st_mtime:
        raise ValueError('Incomplete or stale G02 crop cache. Move frames.rgb aside and retry.')
    return np.memmap(raw, 'uint8', 'r', shape=(FRAME_COUNT, 128, 128, 3))


def windows(motion, labels):
    starts = []
    for e in labels:
        a, b = round(e['start']*FPS), round(e['end']*FPS)
        if not 0 <= a <= b-61 or b > len(motion):
            raise ValueError(e)
        peak = a + motion[a:b].argmax()
        starts.append(int(np.clip(peak-30, a, b-61)))
    return starts


@torch.inference_mode()
def embed(frames, starts, checkpoint):
    torch.set_num_threads(4)
    weights = R2Plus1D_18_Weights.KINETICS400_V1
    if checkpoint:
        if not hashlib.sha256(checkpoint.read_bytes()).hexdigest().startswith('91a641e6'):
            raise ValueError('Expected official R(2+1)D-18 Kinetics-400 weights')
        model = r2plus1d_18()
        model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True))
    else:
        model = r2plus1d_18(weights=weights)
    model.fc = torch.nn.Identity()
    model.eval()
    transform = weights.transforms()
    output = []
    for i in range(0,len(starts),4):
        batch = np.stack([frames[j:j+61:4] for j in starts[i:i+4]])
        x = transform(torch.from_numpy(batch).permute(0,1,4,2,3))
        output.append(torch.nn.functional.normalize(model(x)).numpy())
        if i % 40 == 0:
            print(f'Embedding {i+len(batch)}/{len(starts)}', flush=True)
    return np.concatenate(output)


def classify(t, x, train, labels):
    # Exclude labels within five seconds of the query window, including
    # neighboring attempts connected by gaps <=5 s.
    left, right = t-.51, t+.51
    while True:
        previous = left, right
        for e in labels:
            if e['end'] >= left-5 and e['start'] <= right+5:
                left, right = min(left,e['start']), max(right,e['end'])
        if previous == (left,right):
            break
    distances = {}
    for name in ['made','miss']:
        keep = [i for i,e in enumerate(labels) if e['label']==name and
                (e['end'] < left-5 or e['start'] > right+5)]
        if not keep:
            raise ValueError('Insufficient labels outside excluded time block')
        distances[name] = float(np.sum((train[keep].mean(0)-x)**2))
    return distances['miss'] - distances['made']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weights', type=Path, help='Optional official 91a641e6 checkpoint')
    args = parser.parse_args()
    frames = decode()
    motion = motion_curve(frames)
    peaks = find_peaks(motion)
    print(len(frames), 'frames,', len(peaks), 'motion candidates', flush=True)
    truth, labels = annotations()
    starts = windows(motion,labels) + [max(0,min(i-30,len(frames)-61)) for i in peaks]
    features = embed(frames,starts,args.weights)
    np.savez(ROOT/'features.npz',features=features,starts=starts,peaks=peaks)
    events = []
    for i,x in zip(peaks,features[len(labels):]):
        t = i/FPS
        margin = classify(t,x,features[:len(labels)],labels)
        start = max(0,min(t-8,len(frames)/FPS-10))
        events.append(dict(id=f'r2_{i}',time=t,start=start,end=start+10,label='candidate',
                           motion=float(motion[i]),margin=margin))
    for name, rows in [('motion',events),('r2',[e for e in events if e['margin']>0])]:
        predictions = dict(source=str(SOURCE.resolve()),events=rows,highlight_crop=None,
                           selection='automatic',protocol='G02 local temporal exclusion, no background class')
        save(name+'.json',predictions)
        report = evaluate(truth,predictions)
        save(name+'_evaluation.json',report)
        print(name,{k:report[k] for k in ['tp','fp','fn','precision','recall','f1']},flush=True)

    write_scan_summary(ROOT, TRUTH)


if __name__ == '__main__':
    main()
