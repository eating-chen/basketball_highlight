"""Create silent H.264 review reels with source time, shot ID and ±2 s context."""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from subprocess import run

OUT=Path('output/range_review')


def stem(game):
    return 'data/20261130/20261130-1' if game==4 else f'data/20261207-{game}'


def make_clip(job):
    game,e=job
    cx,cy=(888,532) if game==4 else (998,484)
    folder=OUT/f'G{game:02}'
    folder.mkdir(parents=True,exist_ok=True)
    file=folder/f"{e['id']:03}.mp4"
    start=e['start']-2
    length=e['end']-start+2
    title=f"G{game:02}   #{e['id']:02}     {e['range'].replace('–',' - ').replace(':',chr(92)+':')}"
    font='fontfile=/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf'
    active=f"enable='gte(t,2)*lt(t,{length-2})'"
    graph=(f"[0:v:0]fps=30,trim=end_frame={30*length},setpts=N/(30*TB),split=2[a][b];"
           f"[a]crop=800:480:{cx-400}:{cy-274}[left];[b]crop=200:240:{cx-100}:{cy-120},scale=400:480[right];"
           "[left][right]hstack,pad=1200:552:0:72:color=0x122231,"
           "drawbox=x=798:y=72:w=4:h=480:c=0x122231:t=fill,"
           f"drawtext={font}:text='{title}':x=22:y=20:fontsize=29:fontcolor=white,"
           f"drawtext={font}:text='SRC  %{{pts\\:gmtime\\:{start}\\:%M\\\\\\:%S}}':x=565:y=21:fontsize=28:fontcolor=white,"
           f"drawbox=x=917:y=10:w=262:h=46:c=0x374B61:t=fill,"
           f"drawtext={font}:text='CONTEXT':x=991:y=21:fontsize=25:fontcolor=white,"
           f"drawbox=x=917:y=10:w=262:h=46:c=0x49e2b2:t=fill:{active},"
           f"drawtext={font}:text='IN RANGE':x=985:y=21:fontsize=25:fontcolor=0x122231:{active},"
           f"drawbox=x=0:y=64:w=1200:h=8:c=0x49e2b2:t=fill:{active},format=yuv420p[v]")
    if not file.exists():
        tmp=file.with_suffix('.partial.mp4')
        run(['ffmpeg','-nostdin','-v','error','-y','-threads','3','-ss',str(start),'-t',str(length+.08),
             '-i',f'{stem(game)}.MP4','-filter_complex_threads','1','-filter_complex',graph,
             '-map','[v]','-an','-c:v','libx264','-preset','ultrafast','-threads','2','-crf','18',
             '-movflags','+faststart',str(tmp)],check=True)
        tmp.replace(file)
    return file,length


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--game',type=int,choices=range(1,5))
    chosen=parser.parse_args().game
    OUT.mkdir(exist_ok=True,parents=True)
    with ThreadPoolExecutor(2) as pool:
        for game in ([chosen] if chosen else [2,1,3]):
            events=json.loads(Path(f'{stem(game)}_made_ranges.json').read_text())['events']
            cuts=[]
            offset=0
            for e,(file,length) in zip(events,pool.map(make_clip,[(game,e) for e in events])):
                cuts.append(dict(**e,offset=offset,duration=length,file=str(file.relative_to(OUT))))
                offset+=length
                if e['id']%10==0: print(game,e['id'],flush=True)
            prefix=OUT/f'G{game:02}'
            prefix.with_suffix('.txt').write_text(''.join("file '"+e['file']+"'\n" for e in cuts))
            prefix.with_suffix('.json').write_text(json.dumps(cuts,ensure_ascii=False,indent=2))
            run(['ffmpeg','-v','error','-n','-f','concat','-safe','0','-i',str(prefix.with_suffix('.txt')),
                 '-c','copy','-movflags','+faststart',str(prefix.with_suffix('.mp4'))],check=True)
            print(game,offset,flush=True)

PAGE=r"""<!doctype html><html lang="zh-Hant"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>進球時間核對</title>
<style>
body{margin:0 auto;padding:20px;max-width:1200px;background:#101c27;color:#e9f1f8;font:16px/1.6 system-ui}
h1{font-size:24px;margin:0}p{margin:8px 0}button,a,input,select{background:#243949;color:inherit;border:1px solid #4a6476;border-radius:7px;padding:6px 11px;font:inherit;cursor:pointer}button:hover,button.active{background:#49e2b2;color:#102339}nav,footer{display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin:10px 0}video{display:block;width:100%;max-height:58vh;background:#091017}strong{color:#49e2b2}#list{display:flex;flex-wrap:wrap;gap:5px;max-height:160px;overflow:auto;margin-top:10px}#list button{font-variant-numeric:tabular-nums}button.marked{border:2px solid #ffb54b}input{width:145px;cursor:text}small{color:#bcd0dc}
</style>
<h1>進球時間核對</h1>
<p>看右邊的放大畫面。球穿過籃框時，若上方顯示 <strong>IN RANGE</strong> 就在原區間內。灰色 CONTEXT 是前後各補的 2 秒。</p>
<nav id="tabs"></nav>
<video controls playsinline id="player" preload="metadata"></video>
<nav><button id="prev">上一球</button><button id="again">重播本球</button><button id="next">下一球</button><select id="rate" aria-label="速度"><option value=".25">0.25 倍速</option><option value=".5">0.5 倍速</option><option value="1" selected>正常速度</option><option value="2">2 倍速</option></select><label><input type="checkbox" style="width:auto" id="loop">循環本球</label><strong id="where"></strong></nav>
<footer><label>修正原片時間 <input id="edit" placeholder="例如 02:10-02:13"></label><button id="save">記下並暫停</button><button id="export">下載修正清單</button><span id="status"></span></footer>
<small>只需改時間不準的球。橘框表示已修改，清空欄位再記下可取消。關閉前請下載清單，修正不會直接改寫原始資料。</small>
<div id="list"></div>
<script>
const games=__DATA__, $=id=>document.getElementById(id), v=$('player'),changes={};
let game='',i=0;
function key(){return game+' #'+(i+1)}
function update(){let r=games[game][i];$('where').textContent=key()+'　'+r.range;$('edit').value=changes[key()]||'';Array.from($('list').children).forEach((b,j)=>{b.classList.toggle('active',j===i);b.classList.toggle('marked',!!changes[game+' #'+(j+1)])})}
function jump(j){i=Math.max(0,Math.min(games[game].length-1,j));v.currentTime=games[game][i].offset;update();v.play().catch(()=>{})}
function show(g){v.pause();game=g;i=0;v.src=g+'.mp4';v.playbackRate=+$('rate').value;$('list').replaceChildren();games[g].forEach((r,j)=>{let b=document.createElement('button');b.textContent='#'+r.id;b.onclick=()=>jump(j);$('list').append(b)});Array.from($('tabs').children).forEach(b=>b.classList.toggle('active',b.dataset.g===g));update()}
for(let g of Object.keys(games)){let b=document.createElement('button');b.textContent='第 '+Number(g.slice(1))+' 部　'+games[g].length+' 球';b.dataset.g=g;b.onclick=()=>show(g);$('tabs').append(b)}
$('prev').onclick=()=>jump(i-1);$('next').onclick=()=>jump(i+1);$('again').onclick=()=>jump(i);
$('rate').onchange=()=>v.playbackRate=+$('rate').value;
v.ontimeupdate=()=>{let a=games[game],t=v.currentTime,r=a[i];if($('loop').checked&&!v.seeking&&t>=r.offset+r.duration-.03){jump(i);return}let j=a.findLastIndex(x=>x.offset<=t);if(j>=0&&i!==j){i=j;update()}};
$('edit').onfocus=()=>v.pause();
$('save').onclick=()=>{v.pause();let s=$('edit').value.trim().replace('–','-');if(s&&(!/^\d\d:[0-5]\d-\d\d:[0-5]\d$/.test(s)||s.slice(0,5)>=s.slice(-5))){$('status').textContent='請填寫 MM:SS-MM:SS';return}if(s)changes[key()]=s;else delete changes[key()];update();$('status').textContent='共改了 '+Object.keys(changes).length+' 球'};
$('export').onclick=()=>{let a=document.createElement('a');a.download='range-corrections.txt';a.href=URL.createObjectURL(new Blob([Object.entries(changes).map(([k,r])=>k+' '+r).join('\n')],{type:'text/plain'}));a.click();setTimeout(()=>URL.revokeObjectURL(a.href),2000)};
show('G01')
</script></html>"""
if __name__=='__main__':
    data={f'G0{g}':json.loads((OUT/f'G0{g}.json').read_text()) for g in range(1,6) if (OUT/f'G0{g}.json').exists()}
    (OUT/'index.html').write_text(PAGE.replace('__DATA__',json.dumps(data,ensure_ascii=False)))
