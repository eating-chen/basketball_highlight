#!/usr/bin/env python3
"""Local basketball review and highlight pipeline. Python 3.12+, FFmpeg."""
import argparse, json, os, subprocess, tempfile
from pathlib import Path
from imageio_ffmpeg import get_ffmpeg_exe
ROOT = Path(__file__).resolve().parent
LABELS = ('candidate', 'made', 'miss', 'uncertain')

def ffmpeg(): return os.environ.get('FFMPEG') or get_ffmpeg_exe()

def run(args):
    subprocess.run([ffmpeg(), '-hide_banner', '-loglevel', 'error', '-nostdin', *map(str, args)], check=True)

def save(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n')
    temp.replace(path)

def validate(p):
    if not Path(p['source']).is_file(): raise ValueError('原片不存在：' + p['source'])
    for name in ('rim_crop', 'highlight_crop'):
        c = p[name]
        if len(c) != 4 or any(not isinstance(n, int) for n in c) or min(c[:2]) <= 0 or min(c[2:]) < 0: raise ValueError(name + ' 必須是 [寬, 高, x, y] 的非負整數，寬高大於零')
    ids = set()
    for e in p['events']:
        if e['id'] in ids or e['label'] not in LABELS: raise ValueError('重複 ID 或不合法標籤')
        ids.add(e['id'])
        if not (0 <= e['start'] <= e['time'] < e['end']) or not (10 <= e['end'] - e['start'] <= 15.001): raise ValueError(f"{e['id']} 的時間不合法；片段需為 10–15 秒並包含事件時間")

def crop(c): return 'crop=' + ':'.join(map(str, c))

def clip(p, start, duration, dest, region, audio=True):
    vf = crop(region) + ',fps=30,setsar=1,format=yuv420p,setpts=PTS-STARTPTS'
    args = ['-y', '-ss', start, '-i', p['source'], '-t', duration, '-map', '0:v:0', '-vf', vf]
    args += (['-map', '0:a:0?', '-af', 'aresample=48000,asetpts=PTS-STARTPTS', '-c:a', 'aac', '-b:a', '192k', '-ar', '48000', '-ac', '2'] if audio else ['-an'])
    args += ['-c:v', 'libx264', '-preset', 'fast', '-crf', '19', '-map_metadata', '-1', '-map_chapters', '-1', '-movflags', '+faststart', dest]
    run(args)

def selected(p):
    return sorted((e for e in p['events'] if e['label'] == 'made'), key=lambda e: e['start'])

def review(p, out):
    out.mkdir(parents=True, exist_ok=True)
    for i, e in enumerate(p['events']):
        name = f'event_{i:04d}'
        print(f"檢查素材 {i+1}/{len(p['events'])}: {e['id']}", flush=True)
        clip(p, max(0, e['time'] - 2), 4, out / (name + '_rim.mp4'), p['rim_crop'], False)
        clip(p, e['start'], e['end'] - e['start'], out / (name + '.mp4'), p['highlight_crop'])
        run(['-y', '-ss', max(0, e['time'] - .5), '-i', p['source'], '-vf',
             'fps=20,' + crop(p['rim_crop']) + ',scale=280:280,tile=5x4', '-frames:v', 1, out / (name + '.jpg')])
    data = json.dumps(p, ensure_ascii=False).replace('<', '\\u003c')
    (out / 'index.html').write_text((ROOT / 'review.html').read_text().replace('__PROJECT_JSON__', data))
    print('開啟：', out / 'index.html')

def scan(p, begin, seconds, threshold, gap):
    if begin < 0 or seconds <= 0 or threshold <= 0 or gap <= 0: raise ValueError('掃描參數必須為正數（start 可為零）')
    rate, size = 8, 64 * 64
    cmd = [ffmpeg(), '-v', 'error', '-nostdin', '-ss', str(begin), '-i', p['source'], '-t', str(seconds), '-an',
           '-vf', f'fps={rate},' + crop(p['rim_crop']) + ',scale=64:64,format=gray', '-f', 'rawvideo', '-']
    previous, scores = None, []
    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as proc:
        try:
            for index, frame in enumerate(iter(lambda: proc.stdout.read(size), b'')):
                if len(frame) != size: raise ValueError('解碼得到不完整畫格')
                if previous is not None:
                    score = sum(abs(a-b) for a,b in zip(frame, previous)) / size
                    if score >= threshold: scores.append((score, begin + index / rate))
                previous = frame
                if (index + 1) % (rate * 60) == 0:
                    print(f'已掃描 {(index+1)/rate:.0f} 秒', flush=True)
            if proc.wait(): raise ValueError('影片解碼失敗')
        except BaseException:
            proc.terminate(); proc.wait()
            raise
    times = [e['time'] for e in p['events']]
    chosen = []
    for score, t in sorted(scores, reverse=True):
        if all(abs(t-old) >= gap for old in times):
            times.append(t); chosen.append((t,score))
    for t,score in sorted(chosen):
        eid = f'candidate_{round(t*1000)}'
        p['events'].append(dict(id=eid, time=t, start=max(0,t-8), end=max(0,t-8)+10,
                                label='candidate', motion_score=round(score,3), note='動作候選，尚未確認；時間可手動修正'))
    print(f'新增 {len(chosen)} 個候選；動作分數不是進球機率。')

def render(p, out):
    events = selected(p)
    if not events: raise ValueError('沒有 made 標籤，不會輸出猜測中的進球。')
    if out.exists(): raise ValueError('輸出已存在，請換檔名：' + str(out))
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='basketball_') as temp:
        temp = Path(temp)
        for i,e in enumerate(events):
            print(f'輸出 {i+1}/{len(events)}：{e["id"]}', flush=True)
            clip(p, e['start'], e['end']-e['start'], temp/f'{i}.mp4', p['highlight_crop'])
        (temp/'list.txt').write_text(''.join(f"file '{i}.mp4'\n" for i in range(len(events))))
        run(['-n', '-f', 'concat', '-safe', 1, '-i', temp/'list.txt', '-c', 'copy', '-map_metadata', '-1', '-movflags', '+faststart', out])
    run(['-i', out, '-f', 'null', '-'])
    save(out.with_suffix('.json'), dict(source=p['source'], events=events, nominal_duration=sum(e['end']-e['start'] for e in events)))
    print('完成並通過完整解碼檢查：', out)

def dataset(p, out):
    out.mkdir(parents=True, exist_ok=True)
    manifest = []
    for i,e in enumerate(p['events']):
        if e['label'] not in ('made','miss'): continue
        dest = out / e['label'] / f'event_{i:04d}.mp4'
        dest.parent.mkdir(exist_ok=True)
        start = max(0,e['time']-2)
        clip(p,start,4,dest,p['rim_crop'],False)
        manifest.append(dict(file=str(dest.relative_to(out)), label=e['label'], source=p['source'],
                             session_id=p['session_id'], event_id=e['id'], start=start, duration=4))
    save(out/'manifest.json',manifest)
    print('訓練素材已匯出；請按 session_id 分組切分資料，避免同場影片洩漏到測試集。')

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', type=Path, default=ROOT/'data/current_game.json')
    sub = parser.add_subparsers(dest='command', required=True)
    sub.add_parser('check')
    init = sub.add_parser('init'); init.add_argument('source', type=Path)
    add = sub.add_parser('add'); add.add_argument('time',type=float)
    label = sub.add_parser('label'); label.add_argument('id'); label.add_argument('value', choices=LABELS)
    sc = sub.add_parser('scan'); sc.add_argument('--start',type=float,default=0); sc.add_argument('--seconds',type=float,default=60); sc.add_argument('--threshold',type=float,default=3); sc.add_argument('--gap',type=float,default=3)
    for name in ('review','render','dataset'):
        c=sub.add_parser(name); c.add_argument('--out',type=Path,required=True)
    a=parser.parse_args()
    if a.command=='init':
        if a.project.exists(): raise ValueError('project 已存在，請指定新的 --project 路徑')
        p=dict(source=str(a.source.expanduser().resolve()),session_id=a.source.stem,rim_crop=[140,140,810,450],highlight_crop=[1280,720,320,250],events=[])
        validate(p);save(a.project,p)
        print('已建立。請先調整 JSON 的籃框／精華裁切座標，再開始掃描。');return
    p=json.loads(a.project.read_text());validate(p)
    if a.command=='check': print('FFmpeg:',ffmpeg());print('資料有效；',len(p['events']),'事件，',len(selected(p)),'確認進球')
    elif a.command=='add':
        t=a.time
        p['events'].append(dict(id=f'event_{round(t*1000)}',time=t,start=max(0,t-8),end=max(0,t-8)+10,label='candidate'))
        validate(p);save(a.project,p)
    elif a.command=='label':
        matches=[e for e in p['events'] if e['id']==a.id]
        if not matches: raise ValueError('找不到事件 ID')
        matches[0]['label']=a.value;save(a.project,p)
    elif a.command=='scan': scan(p,a.start,a.seconds,a.threshold,a.gap);validate(p);save(a.project,p)
    else: {'review': review, 'render': render, 'dataset': dataset}[a.command](p, a.out.resolve())

if __name__=='__main__':
    try: main()
    except (ValueError,KeyError,OSError,subprocess.CalledProcessError) as e: raise SystemExit(f'錯誤：{e}')
