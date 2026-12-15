#!/usr/bin/env python3
"""Local basketball review and highlight pipeline. Python 3.12+, FFmpeg."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile

from basketball.editing import (
    ROOT, LABELS, clip, crop, dataset, ffmpeg, render, review, run, save, scan, selected, validate,
)
from basketball.highlight_detection import add_scan_options, scan_yolo


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', type=Path, default=ROOT/'data/current_game.json')
    sub = parser.add_subparsers(dest='command', required=True)
    sub.add_parser('check')
    predict = sub.add_parser('predict', help='YOLO 自動找框，R(2+1)D 判斷進球並剪輯')
    predict.add_argument('source',type=Path)
    predict.add_argument('--model',choices=('4','5'),default='5',help='預設使用五部模型')
    predict.add_argument('--out',type=Path,required=True)
    init = sub.add_parser('init'); init.add_argument('source', type=Path)
    add = sub.add_parser('add'); add.add_argument('time',type=float)
    label = sub.add_parser('label'); label.add_argument('id'); label.add_argument('value', choices=LABELS)
    for name in ('scan', 'auto'):
        sc = sub.add_parser(name)
        sc.add_argument('--start',type=float,default=0)
        sc.add_argument('--seconds',type=float,default=None if name == 'auto' else 60, help='分析長度；auto 省略時處理到影片結尾，scan 預設 60 秒')
        sc.add_argument('--threshold',type=float,default=3); sc.add_argument('--gap',type=float,default=3)
        sc.add_argument('--out', type=Path, required=name == 'auto', help='直接輸出自動挑選的精華 MP4')
        add_scan_options(sc)
        if name == 'auto':
            sc.add_argument('source', type=Path)
            sc.add_argument('--rim-crop', nargs=4, type=int, default=[140,140,810,450], metavar=('W','H','X','Y'))
            sc.add_argument('--highlight-crop', nargs=4, type=int, metavar=('W','H','X','Y'), help='省略時保留完整畫面')
    for name in ('review','render','dataset'):
        c=sub.add_parser(name); c.add_argument('--out',type=Path,required=name!='render')
        if name == 'render':
            c.add_argument('--from-json', type=Path, help='依既有精華 JSON 重剪並編號，不重新偵測')
            c.add_argument('--exclude-highlights', nargs='+', type=int, metavar='N',
                           help='依 --from-json 的片段編號排除，例如 5 7 9。輸出從 1 重新編號')
    a=parser.parse_args()
    if a.command=='predict':
        from basketball.r2_pipeline import crop as prepare_crop, predict as classify
        from basketball.r2_render import manifest
        out=a.out.resolve()
        if out.exists() or out.with_suffix('.json').exists():
            parser.error('輸出已存在，請換檔名')
        with tempfile.TemporaryDirectory(prefix='r2_') as folder:
            prepare_crop(a.source.resolve(),Path(folder))
            result=classify(Path(folder),(a.model,))
            project=manifest(result,a.model)
            render(project,out,events=project['events'])
        return
    if a.command=='render' and a.out is None:
        if not a.from_json:
            parser.error('需要 --out 或 --from-json')
        a.out=a.from_json.with_name(a.from_json.stem+'_reviewed.mp4')
    if a.command in ('scan', 'auto') and a.crop_scale is not None and a.method != 'yolo':
        parser.error('--crop-scale 需要搭配 --method yolo')
    if a.command == 'render' and a.exclude_highlights is not None and a.from_json is None:
        parser.error('--exclude-highlights 需要搭配 --from-json')
    if a.command == 'render' and a.from_json is not None:
        p=json.loads(a.from_json.read_text())
        if 'highlight_crop' not in p: print('舊版 JSON 未保存精華裁切設定，這次使用完整畫面。')
        p.setdefault('highlight_crop', None); p.setdefault('rim_crop', [1,1,0,0])
        validate(p)
        events = p['events']
        if a.exclude_highlights is not None:
            numbers = [e.get('highlight_number') for e in events]
            if any(type(n) is not int or n <= 0 for n in numbers) or len(set(numbers)) != len(numbers):
                raise ValueError('來源 JSON 需要有效且不重複的精華編號，請先重剪成有編號的版本。')
            excluded = set(a.exclude_highlights)
            unknown = excluded.difference(numbers)
            if unknown:
                raise ValueError('找不到精華編號：' + ', '.join(map(str, sorted(unknown))))
            events = [e for e in events if e['highlight_number'] not in excluded]
            if not events:
                raise ValueError('所有片段都被排除了，至少要保留一段。')
        render(p, a.out.resolve(), events=events)
        return
    if a.command=='init':
        if a.project.exists(): raise ValueError('project 已存在，請指定新的 --project 路徑')
        p=dict(source=str(a.source.expanduser().resolve()),session_id=a.source.stem,rim_crop=[140,140,810,450],highlight_crop=[1280,720,320,250],events=[])
        validate(p);save(a.project,p)
        print('已建立。請先調整 JSON 的籃框／精華裁切座標，再開始掃描。');return
    if a.command == 'auto':
        p=dict(source=str(a.source.expanduser().resolve()), session_id=a.source.stem, rim_crop=a.rim_crop, highlight_crop=a.highlight_crop, events=[])
    else: p=json.loads(a.project.read_text())
    validate(p)
    if a.command=='check': print('FFmpeg:',ffmpeg());print('資料有效；',len(p['events']),'事件，',len(selected(p)),'確認進球')
    elif a.command=='add':
        t=a.time
        p['events'].append(dict(id=f'event_{round(t*1000)}',time=t,start=max(0,t-8),end=max(0,t-8)+10,label='candidate'))
        validate(p);save(a.project,p)
    elif a.command=='label':
        matches=[e for e in p['events'] if e['id']==a.id]
        if not matches: raise ValueError('找不到事件 ID')
        matches[0]['label']=a.value;save(a.project,p)
    elif a.command in ('scan', 'auto'):
        if a.out is not None:
            a.out = a.out.resolve()
            if a.out.exists() or a.out.with_suffix('.json').exists(): raise ValueError('輸出影片或 JSON 已存在，請換檔名')
            if a.debug_out is not None and a.out == a.debug_out.resolve(): raise ValueError('--out 與 --debug-out 必須使用不同檔名')
        if a.method == 'hardcode': scan(p,a.start,a.seconds,a.threshold,a.gap)
        else: scan_yolo(p,a)
        validate(p)
        if a.command == 'scan': save(a.project,p)
        if a.out is not None:
            events = [e for e in p['events'] if a.start <= e['time'] and (a.seconds is None or e['time'] < a.start + a.seconds) and
                      (e['label'] == 'made' or (e['label'] == 'candidate' and e.get('detector', 'hardcode') == a.method))]
            render(p, a.out, events=events)
    else: {'review': review, 'render': render, 'dataset': dataset}[a.command](p, a.out.resolve())

if __name__=='__main__':
    try: main()
    except (ValueError,KeyError,OSError,subprocess.CalledProcessError) as e: raise SystemExit(f'錯誤：{e}')
