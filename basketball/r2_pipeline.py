"""Shared YOLO localization and R(2+1)D inference for 59.94 fps fixed cameras."""
from pathlib import Path
import json, subprocess
from basketball.r2_render import FPS

def save(file,d):
    tmp=file.with_suffix('.tmp')
    tmp.write_text(json.dumps(d,indent=2)+'\n')
    tmp.replace(file)

def motion_curve(frames):
    import numpy as np
    delta = np.zeros(len(frames))
    for i in range(1, len(frames)-1, 512):
        a = frames[i-1:min(i+513,len(frames)), 52:90, 48:80].astype(np.int16)
        delta[i:i+len(a)-2] = np.abs(a[2:]-a[:-2]).mean((1,2,3))
    return np.convolve(delta, np.ones(5)/5, 'same')


def find_peaks(motion, threshold=10.0):
    # Blind proposal stage. No annotation or YOLO input.
    import numpy as np
    used = np.zeros(len(motion), bool)
    peaks = []
    for i in np.argsort(-motion):
        if motion[i] < threshold:
            break
        if not used[i]:
            peaks.append(int(i))
            used[max(0,i-60):i+61] = True
    return sorted(peaks)


def detect_hoop(source, times):
    import cv2
    from shot_detector import ShotDetector
    cap=cv2.VideoCapture(str(source))
    frames=[]
    try:
        for t in times:
            cap.set(cv2.CAP_PROP_POS_MSEC,t*1000)
            ok,f=cap.read()
            if not ok:
                raise ValueError('Could not read hoop reference frame')
            frames.append(f)
    finally:
        cap.release()
    box=ShotDetector().find_hoop(frames)
    if box is None:
        raise ValueError('No stable hoop')
    return box,frames[0].shape[:2]


def crop(source,dest):
    stream=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0',
        '-show_entries','stream=width,height,avg_frame_rate,nb_frames','-of','json',str(source)]))['streams'][0]
    if stream['avg_frame_rate']!='60000/1001':
        raise ValueError('目前 R(2+1)D 使用 60000/1001 fps 影片')
    count=int(stream['nb_frames'])
    dest.mkdir(parents=True,exist_ok=True)
    raw=dest/'frames.rgb'
    cfg=dest/'crop.json'
    if cfg.exists() and raw.exists():
        meta=json.loads(cfg.read_text())
        if Path(meta['source']).resolve()==source.resolve() and meta['mtime']==source.stat().st_mtime_ns and raw.stat().st_size==meta['frames']*49152:
            return
    for t in [1,10,30,60,120]:
        try:
            box=list(map(int,detect_hoop(source,(t,t+2,t+4))[0]))
            break
        except ValueError as exc:
            if str(exc)!='No stable hoop':
                raise
    else:
        raise ValueError('No stable hoop')

    x,y,r,_=box
    roi=[128,128,round((x+r)/2)-64,y+round((r-x)*.64)-64]
    roi=[a-a%2 for a in roi]
    if not (0<=roi[2]<=stream['width']-128 and 0<=roi[3]<=stream['height']-128):
        raise ValueError('籃框過於接近邊界')
    meta=dict(source=str(source),mtime=source.stat().st_mtime_ns,frames=count,box=box,roi=roi,sample_times=[t,t+2,t+4])
    print(meta,flush=True)
    temp=dest/'partial.rgb'
    same=cfg.exists() and json.loads(cfg.read_text())==meta
    start=temp.stat().st_size//49152 if same and temp.exists() else 0
    save(cfg,meta)
    print('Starting frame',start,flush=True)
    with temp.open('r+b' if temp.exists() else 'wb') as stream:
        stream.seek(start*49152)
        stream.truncate()
        if start<count:
            subprocess.run(['ffmpeg','-nostdin','-v','error','-threads','6',
                '-ss',str(max(0,(start-.2)/FPS)),'-i',str(source),'-map','0:v:0','-filter_threads','1',
                '-vf','crop='+':'.join(map(str,roi))+':exact=1','-pix_fmt','rgb24','-vsync','0','-f','rawvideo','pipe:1'],stdout=stream,check=True)
    assert temp.stat().st_size==count*49152
    temp.replace(raw)
    print('Ready',source,flush=True)

def predict(dest,models=('4','5')):
    import torch, numpy as np
    from torchvision.models.video import r2plus1d_18, R2Plus1D_18_Weights
    g=dest.name
    meta=json.loads((dest/'crop.json').read_text())
    assert Path(meta['source']).stat().st_mtime_ns==meta['mtime']
    raw=np.memmap(dest/'frames.rgb','uint8','r',shape=(meta['frames'],128,128,3))
    torch.set_num_threads(5)
    peaks=find_peaks(motion_curve(raw),8)
    print(g,'candidates',len(peaks),flush=True)
    rows=[dict(frame=p,time=p/FPS) for p in peaks]
    net=r2plus1d_18(num_classes=2).eval().to(memory_format=torch.channels_last_3d)
    tf=R2Plus1D_18_Weights.KINETICS400_V1.transforms()
    weights={}
    for model in models:
        path=Path(f'output/even_training/train{model}/best.pt')
        weights[model]=str(path)
        net.load_state_dict(torch.load(path,weights_only=True,map_location='cpu'))
        with torch.inference_mode():
            for i in range(0,len(rows),4):
                starts=[max(0,min(p-30,len(raw)-61)) for p in peaks[i:i+4]]
                inputs=torch.from_numpy(np.stack([raw[a:a+61:4] for a in starts])).permute(0,1,4,2,3)
                scores=net(tf(inputs).contiguous(memory_format=torch.channels_last_3d)).softmax(1)[:,1].tolist()
                for row,score in zip(rows[i:i+4],scores,strict=True):
                    assert 0<=score<=1
                    row[model]=score
        print(g,model,sum(e[model]>.5 for e in rows),flush=True)
    for e in rows:
        e['models']=''.join(m for m in models if e[m]>.5)
    scan=dict(**meta,weights=weights,gate=8,threshold=.5,candidates=rows)
    save(dest/'scan.json',scan)
    return scan
