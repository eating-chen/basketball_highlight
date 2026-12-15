"""Render both models and disagreement-only reels, sharing identical clips."""
import math, subprocess, tempfile
from pathlib import Path
FPS=60000/1001

fps=FPS/2

def stamp(t):
    ds=round(t*10)
    return f'{ds//600:02}:{(ds//10)%60:02}.{ds%10}'

def plan(scan,mode):
    clips=[]
    for e in scan['candidates']:
        if not (len(e['models'])==1 if mode=='diff' else mode in e['models']):
            continue
        a=max(0,math.floor((e['time']-5)*fps))
        b=min(scan['frames']//2,math.ceil((e['time']+2)*fps))
        if not clips or clips[-1]['end']<a:
            clips.append(dict(start=a,end=b,events=[]))
        clips[-1]['end']=b
        clips[-1]['events'].append(e)
    frames=0
    for c in clips:
        c['offset']=frames/fps
        frames+=c['end']-c['start']
    return clips,frames

def run(cmd):
    subprocess.run(['ffmpeg','-y','-nostdin','-v','error',*cmd],check=True)

def number_overlay(number):
    """One legible upper-left number, also used when exporting a reviewed cut."""
    return (f"drawtext=fontfile=/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf:"
            f"text='highlight/{int(number)}':fontsize=34:fontcolor=0xFFDC43:"
            "box=1:boxcolor=0x071624@0.86:boxborderw=15:x=47:y=47")


def render(source,parts,c):
    events=c['events']
    name='yellow_v1_'+str(events[0]['number'])+'_'+'_'.join(str(e['frame']) for e in events)+'.mov'
    path=parts/name
    if not path.exists():
        temp=path.with_suffix('.temp.mov')
        length=(c['end']-c['start'])/fps
        vf=['fps=30000/1001',f"trim=end_frame={c['end']-c['start']}",'format=yuv420p']
        for e in events:
            vf.append(number_overlay(e['number'])+
                      f":enable='gte(n,{e['first']})*lt(n,{e['stop']})'")
        run(['-threads','3','-ss',str(c['start']/fps),'-t',str(length+.15),'-i',source,
             '-map','0:v:0','-map','0:a:0','-filter_threads','1','-vf',','.join(vf),
             '-af',f'atrim=end_sample={round(length*48000)},afade=t=in:d=0.025,afade=t=out:st={length-.045}:d=0.04',
             '-c:v','libx264','-threads','3','-preset','veryfast','-crf','20','-c:a','pcm_s16le',str(temp)])
        temp.replace(path)
    return 'parts/'+name


def manifest(scan, mode, game=None):
    events=[]
    for c in plan(scan,mode)[0]:
        for e in c['events']:
            t=e['time']
            events.append(dict(id=f"r2_{e['frame']}",time=t,start=max(0,t-5),
                               end=min(scan['frames']/FPS,t+2),label='candidate',
                               detector='r2',frame=e['frame'],models=e['models'],
                               scores={m:e[m] for m in scan['weights']}))
    return dict(source=str(Path(scan['source']).resolve()),highlight_crop=None,
                rim_crop=scan['roi'],events=events,selection='r2',mode=mode,
                game=game,frames=scan['frames'],weights=scan['weights'],
                gate=scan['gate'],threshold=scan['threshold'])


def vscode_preview(source, destination):
    """Retain the H.264 stream and provide MP3 stereo for VS Code."""
    destination.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        preview=Path(tmp)/'preview.mp4'
        run(['-i',str(source),'-map','0:v:0','-map','0:a:0','-c:v','copy',
             '-c:a','libmp3lame','-b:a','192k','-ar','48000','-movflags','+faststart',str(preview)])
        preview.replace(destination)


def export(project, events, out, parts=None):
    """Merge overlapping footage, but give every prediction its own removable number."""
    import json
    if not events:
        raise ValueError('沒有可剪輯的進球預測')
    events=sorted(events,key=lambda e:e['time'])
    candidates=[dict(frame=e['frame'],time=e['time'],models=e['models']) for e in events]
    clips,frames=plan(dict(frames=project['frames'],candidates=candidates),project['mode'])
    if sum(len(c['events']) for c in clips)!=len(events):
        raise ValueError('預測與所選模型不符')
    out.parent.mkdir(parents=True,exist_ok=True)
    numbered=[]
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        work=Path(tmp)
        parts=parts or work/'parts'
        parts.mkdir(exist_ok=True)
        files=[]
        for c in clips:
            for i,e in enumerate(c['events']):
                a=c['start']/fps if i==0 else (e['time']+c['events'][i-1]['time'])/2
                b=c['end']/fps if i==len(c['events'])-1 else (e['time']+c['events'][i+1]['time'])/2
                start=c['offset']+a-c['start']/fps
                end=c['offset']+b-c['start']/fps
                n=len(numbered)+1
                title=f'highlight/{n}'
                numbered.append(dict(events[n-1],highlight_number=n,highlight_title=title,
                                     display_start=start,display_end=end))
                e.update(number=n,first=round(a*fps)-c['start'],stop=round(b*fps)-c['start'])
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=2) as pool:
            for name in pool.map(lambda c: render(project['source'],parts,c),clips):
                path=parts.parent/name
                files.append("file '"+str(path.resolve()).replace("'","'\\''")+"'\n")
        playlist=work/'clips.txt'
        playlist.write_text(''.join(files))
        mp4=work/'review.mp4'
        run(['-threads','2','-f','concat','-safe','0','-i',str(playlist),'-map','0:v:0','-map','0:a:0',
             '-c:v','copy','-c:a','aac','-b:a','192k','-movflags','+faststart',str(mp4)])
        data=dict(project,events=numbered,nominal_duration=frames/fps)
        doc=work/'review.json'
        doc.write_text(json.dumps(data,indent=2,ensure_ascii=False)+'\n')
        mp4.replace(out)
        doc.replace(out.with_suffix('.json'))
    if project['mode']=='5':
        vscode_preview(out,out.parent/'preview'/out.name)
    print('Numbered:',out,len(numbered),flush=True)
