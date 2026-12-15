"""Import G05 ranges, preserve prior splits and audit frozen four-game predictions."""
import csv
import json
import re
from pathlib import Path

from training.event_split import blocks
from evaluate_highlights import evaluate

SOURCE = Path('data/20261130/20261130-2.MP4')
CACHE = Path('output/full_game5')
COUNT = 84770
FPS = 60000/1001


def read_ranges(text):
    events = []
    for line in text.splitlines():
        if not line.strip():
            continue
        m = re.fullmatch(r'(\d+)\.\s*(\d+):([0-5]\d)\s*[-–]\s*(\d+):([0-5]\d)', line.strip())
        if not m:
            raise ValueError(line)
        i, a, b, c, d = map(int, m.groups())
        start, end = a*60+b, c*60+d
        previous = events[-1]['end'] if events else 0
        if i != len(events)+1 or not previous <= start < end <= COUNT/FPS:
            raise ValueError(line)
        events.append(dict(id=i, start=start, end=end, range=f'{a:02}:{b:02}–{c:02}:{d:02}'))
    if len(events) != 30:
        raise ValueError('Expected 30 G05 ranges')
    return events


def prepare_split(root):
    events = read_ranges(SOURCE.with_suffix('.txt').read_text())
    spans = blocks(events, COUNT/FPS, 4, 47, test_target=5)
    from basketball.r2_pipeline import crop as prepare_crop
    prepare_crop(SOURCE,CACHE)
    crop = json.loads((CACHE/'crop.json').read_text())
    if (Path(crop['source']).resolve() != SOURCE.resolve() or crop['mtime'] != SOURCE.stat().st_mtime_ns
            or (CACHE/'frames.rgb').stat().st_size != COUNT*128*128*3):
        raise ValueError('Invalid G05 crop cache')
    truth = dict(source=str(SOURCE), events=events, annotation_basis='30 supplied ranges, assumed complete for negative sampling')
    def write(path, obj):
        path.write_text(json.dumps(obj, ensure_ascii=False, indent=2)+'\n')
    write(SOURCE.with_name(SOURCE.stem+'_made_ranges.json'), truth)
    write(root/'G05_split.json', spans)
    if not (CACHE/'scan.json').exists():
        return
    scan = json.loads((CACHE/'scan.json').read_text())
    if any(scan[k] != v for k,v in crop.items()):
        raise ValueError('Prediction cache does not match source')
    report = evaluate(truth, scan)
    write(root/'G05_before_training.json', report)
    print('Frozen G04 model:', {k:report[k] for k in ('tp','fp','fn','precision','recall','f1')})


def export_splits(root, paths):
    with (root/'five_game_splits.csv').open('w',newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['game','source','id','range','split','block_start_s','block_end_s'])
        for path in paths:
            key = path.stem.split('_')[0]
            source = json.loads((root/f'{key}.json').read_text())['truth']['source']
            for span in json.loads(path.read_text()):
                role = 'dev' if span['role']=='val' else span['role']
                for e in span['events']:
                    writer.writerow([key,source,e['id'],e['range'],role,span['start'],span['end']])
