"""Find title candidates, acquire a selected source, split, and prepare editable ASR anchors."""
import argparse, json, re, subprocess, urllib.parse
from pathlib import Path

def save(p,data):
    p.parent.mkdir(exist_ok=True,parents=True)
    p.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf8')

def lrc(text):
    offset=re.search(r'\[offset:([+-]?\d+)\]',text,re.I)
    off=int(offset[1])/1000 if offset else 0
    pat=r'\[(\d{1,3}):(\d{1,2}(?:[.:]\d+)?)\]'
    rows=[]
    for line in text.splitlines():
        clean=re.sub(r'<\d+:\d+(?:\.\d+)?>','',re.sub(pat,'',line)).strip()
        for m,s in re.findall(pat,line):
            if clean:
                rows.append(dict(start=max(0,60*int(m)+float(s.replace(':','.'))+off),text=clean))
    return sorted(rows,key=lambda r:r['start'])

def lookup(title,out,artist=None):
    import requests
    query=' '.join(filter(None,[artist,title]))
    result={'query':query,'lyrics':[],'media':[],'errors':[]}
    try:
        params={'track_name':title,'artist_name':artist} if artist else {'q':title}
        with requests.get('https://lrclib.net/api/search',params=params,timeout=15,
                          headers={'User-Agent':'Yinmad/1.0 (song version matching)'}) as r:
            r.raise_for_status()
            for item in r.json():
                if item.get('syncedLyrics'):
                    path=out/f"lyrics-{int(item['id'])}.lrc"
                    path.write_text(item['syncedLyrics'],encoding='utf8')
                    result['lyrics'].append({k:item.get(k) for k in ('trackName','artistName','albumName','duration','id')}|{'file':str(path)})
    except Exception as e:
        result['errors'].append(str(e))
    for key,suffix in [('ytsearch5:',' official MV'),('bilisearch5:',' MV')]:
        try:
            run=subprocess.run(['yt-dlp','--ignore-config','--no-warnings','--flat-playlist','--dump-json',
                '--socket-timeout','8','--retries','1','--',key+query+suffix],capture_output=True,timeout=40)
            for line in run.stdout.splitlines():
                r=json.loads(line)
                result['media'].append(dict(title=r.get('title'),uploader=r.get('uploader') or r.get('channel'),
                  duration=r.get('duration'),url=r.get('webpage_url') or r.get('url')))
            if run.returncode:
                result['errors'].append(run.stderr.decode('utf8','replace')[-400:])
        except Exception as e:
            result['errors'].append(str(e))
    save(out/'candidates.json',result)
    print(json.dumps(result,ensure_ascii=False))

def recognize(path,out,model='paraformer-zh'):
    from funasr import AutoModel
    import soundfile as sf
    from audio_ops import tokens_of
    import numpy as np
    cached=Path.home()/'.cache/modelscope/hub/models/iic/speech_seaco_paraformer_large_asr_nat-zh-cn-16k-common-vocab8404-pytorch'
    if model=='paraformer-zh' and (cached/'model.pt').exists():
        model=str(cached)
    net=AutoModel(model=model,disable_update=True)
    src=out/'asr16.wav'
    subprocess.run(['ffmpeg','-v','error','-y','-i',str(path),'-vn','-ar','16000','-ac','1',str(src)],check=True)
    x,sr=sf.read(src,dtype='float32')
    cursor=0
    raw=[]
    words=[]
    while cursor<len(x):
        end=len(x)
        if end-cursor>28*sr:
            a=cursor+20*sr
            rms=(x[a:a+8*sr].reshape(-1,800)**2).mean(axis=1)
            end=a+int(np.argmin(np.convolve(rms,np.ones(5),'valid'))+2)*800
        if np.max(abs(x[cursor:end]))>.0005:
            row=net.generate(input=x[cursor:end],pred_timestamp=True,return_raw_text=True)[0]
            tokens=tokens_of(row.get('text',''))
            spans=row.get('timestamp',[])
            raw.append(dict(offset=cursor/sr,tokens=tokens,ms=spans))
            save(out/'asr-raw.json',raw)
            if len(tokens)!=len(spans):
                raise ValueError(f'ASR word/timestamp mismatch at {cursor/sr:.3f}s, review asr-raw.json')
            for ch,(a,b) in zip(tokens,spans):
                words.append(dict(char=ch,start=cursor/sr+a/1000,end=min(end/sr,cursor/sr+b/1000)))
        cursor=end
    if not words:
        raise ValueError('no ASR anchors')
    save(out/'anchors.json',words)
    groups=[]
    for w in words:
        if not groups or w['start']-groups[-1]['end']>.33 or len(groups[-1]['text'])>=14:
            groups.append(dict(start=w['start'],text=''))
        groups[-1].update(text=groups[-1]['text']+w['char'],end=w['end'])
    def stamp(t):
        n=round(t*100)
        return f'[{n//6000:02}:{n//100%60:02}.{n%100:02}]'
    (out/'recognized.lrc').write_text('\n'.join(stamp(g['start'])+g['text'] for g in groups),encoding='utf8')
    return words

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--song')
    p.add_argument('--artist')
    p.add_argument('--url')
    p.add_argument('--media',type=Path)
    p.add_argument('--lrc',type=Path)
    p.add_argument('--stems',action='store_true')
    p.add_argument('--asr',action='store_true')
    p.add_argument('--model',default='paraformer-zh')
    a=p.parse_args()
    out=a.out.resolve()
    out.mkdir(exist_ok=True,parents=True)
    if a.song:
        lookup(a.song,out,a.artist)
    if a.url:
        if a.media or urllib.parse.urlsplit(a.url).scheme not in ('http','https'):
            p.error('choose a single media path or HTTP(S) media URL')
        result=subprocess.check_output(['yt-dlp','--ignore-config','--no-playlist','--no-overwrites','--print','after_move:filepath',
            '-o',str(out/'source-%(id)s.%(ext)s'),'--',a.url])
        a.media=Path(result.decode('utf8').strip().splitlines()[-1])
    if a.lrc:
        lines=lrc(a.lrc.read_text(encoding='utf-8-sig'))
        if not lines:
            p.error('no timed lyrics')
        save(out/'lrc.json',lines)
    if a.media:
        media=a.media.resolve(strict=True)
        data=json.loads(subprocess.check_output(['ffprobe','-v','error','-show_entries','format=duration:stream=codec_type,width,height','-of','json',str(media)]))
        save(out/'probe.json',data|{'path':str(media)})
        if a.stems:
            subprocess.run(['rea-video','stems',str(media),'-o',str(out)],check=True)
            media=out/'stems/vocals.wav'
            if not media.is_file() or not (out/'stems/music.wav').is_file():
                raise ValueError('missing separated stems')
        if a.asr:
            recognize(media,out,a.model)
    elif a.stems or a.asr:
        p.error('supply selected --media or --url')
if __name__=='__main__':
    main()
