"""YOLO adapter for the project-based review and highlight pipeline."""
import math
from argparse import Namespace
from pathlib import Path
from basketball.shot_cli import add_detector_arguments, run_video


def add_scan_options(parser):
    parser.add_argument('--method', choices=('hardcode', 'yolo'), default='hardcode',
                        help='hardcode: frame differences; yolo: ball detection + trajectory rules')
    add_detector_arguments(parser, timing=False)
    parser.set_defaults(weights=str(Path(__file__).resolve().parents[1] / 'best.pt'))


def merge_yolo_events(project, result, gap):
    """Keep existing labels, deduplicate events, and keep clips inside the source."""
    duration = result['duration']
    if duration is None or not math.isfinite(duration) or duration < 10:
        raise ValueError('YOLO 匯入需要可讀取片長、且至少 10 秒的原片')
    times = [e['time'] for e in project['events']]
    ids = {e['id'] for e in project['events']}
    events = []
    region = result['crop']
    if region is None:
        raise ValueError('沒有有效的籃框偵測區域，無法匯入候選')
    left, top, right, bottom = region
    for t in sorted(result['times']):
        if not math.isfinite(t) or not 0 <= t < duration:
            raise ValueError('YOLO 回傳的事件時間超出原片範圍')
        eid = f'yolo_{round(t * 1000)}'
        if eid in ids or any(abs(t - old) < gap for old in times):
            continue
        start = min(max(0, t - 8), duration - 10)
        events.append(dict(id=eid, time=t, start=start, end=start + 10,
                           label='candidate', detector='yolo',
                           rim_crop=[right - left, bottom - top, left, top],
                           note='YOLO 球偵測＋軌跡規則：疑似進球，尚未人工確認'))
        times.append(t)
        ids.add(eid)
    project['events'].extend(events)
    print(f'新增 {len(events)} 個 YOLO 疑似進球事件。')
    return events


def scan_yolo(project, options):
    if not math.isfinite(options.gap) or options.gap <= 0:
        raise ValueError('gap 必須為有限正數')
    args = Namespace(**vars(options))
    args.video = project['source']
    # New projects work without an additional manual selection step.
    args.auto_hoop = args.auto_hoop or (args.hoop is None and args.select_hoop is None)
    try:
        from shot_detector import ShotDetector
        result = run_video(args, ShotDetector)
    except ImportError as exc:
        raise ValueError('YOLO 依賴尚未安裝，請執行 uv sync --extra detection，並使用 uv run --extra detection') from exc
    return merge_yolo_events(project, result, args.gap)
