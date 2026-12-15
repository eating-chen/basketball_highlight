"""Replay each selected checkpoint against the same five-game dev candidates."""
import argparse
import csv

import torch
from train_even import ROOT, FOLDERS, dataset, vt


@torch.inference_mode()
def replay(n, val, truth, batch):
    folder = ROOT / f'train{n}'
    best = vt.read(folder / 'summary.json')['best']
    model = vt.r2plus1d_18(num_classes=2).eval().to(memory_format=vt.LAYOUT)
    model.load_state_dict(torch.load(folder / 'best.pt', weights_only=True, map_location='cpu'))
    logits = torch.cat([model(batch(range(i, min(i+4, len(val))))) for i in range(0,len(val),4)])
    vt.score(f'train{n}', best['epoch'], logits, val, truth)
    result = vt.read(vt.OUT / f"train{n}_{best['epoch']}.json")
    original = vt.read(folder / f"{best['model']}_{best['epoch']}.json")
    for game, report in original['details'].items():
        assert result['details'][game] == report, game
    return result


def main(baseline_only):
    torch.set_num_threads(6)
    vt.OUT = ROOT / 'five_game_dev'
    vt.OUT.mkdir(exist_ok=True)
    _, val, truth = dataset(5)
    assert len(val)==232
    batch = vt.video_inputs(val, FOLDERS)
    rows=[]
    for n in ([4] if baseline_only else [4,5]):
        result = replay(n, val, truth, batch)
        details = result['details']
        for label, games in [('all', list(details)), ('G01-G04',list(details)[:4]),
                             *((k,[k]) for k in details)]:
            tp,fp,fn = (sum(details[k][field] for k in games) for field in ('tp','fp','fn'))
            rows.append(dict(train_games=n, epoch=result['summary']['epoch'], dev=label,
                             tp=tp,fp=fp,fn=fn,precision=tp/max(1,tp+fp),recall=tp/(tp+fn),
                             f1=2*tp/(2*tp+fp+fn)))
    if not baseline_only:
        with (vt.OUT/'comparison.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline-only',action='store_true')
    main(parser.parse_args().baseline_only)
