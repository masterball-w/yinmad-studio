"""Prepare singer-specific samples and render connected runs on the score clock."""
import argparse, subprocess, sys
from functools import lru_cache
from pathlib import Path
import numpy as np
import soundfile as sf
from audio_ops import load_audio, SR
from sources import save
from score import read, pronunciation

HERE=Path(__file__).resolve().parent

def bank(p):
    p=Path(p).resolve()
    doc=read(p)
    rows=doc if isinstance(doc,list) else doc['rows']
    for r in rows:
        clip=Path(r['path'])
        if not clip.is_absolute():
            clip=next((x for x in [p.parent/clip,p.parent/'clips'/clip.name,clip] if x.is_file()),p.parent/clip)
        r['path']=str(clip.resolve(strict=True))
    return rows

def select(rows,event):
    def rank(r):
        if event.get('clip_id') is not None:
            return 0 if r.get('id')==event['clip_id'] else 9
        ch=event['char']
        same=r['char']==ch
        target=event.get('pinyin') or pronunciation(ch)
        pron=r.get('pinyin') or pronunciation(r['char'])
        if pron!=target and (not same or event.get('pinyin')):
            return 9
        if r.get('kind')=='tts':
            return 2 if same else 9
        return 0 if same else 1
    candidates=[(rank(r),i,r) for i,r in enumerate(rows) if not r.get('review_required')]
    if not candidates:
        return None
    num,_,row=min(candidates)
    if num>2:
        return None
    return dict(row,match=('exact','homophone','tts')[num] if not event.get('clip_id') else 'explicit')

@lru_cache(maxsize=8)
def audio(path):
    return load_audio(path)

def extract(row):
    x=audio(row['path'])
    i=round(row.get('start',0)*SR)
    j=round(row.get('end',len(x)/SR)*SR)
    if not 0<=i<j<=len(x) or j-i<.023*SR:
        raise ValueError(f'invalid clip {row}')
    y=x[i:j].copy()
    rms=np.sqrt(np.mean(y**2))
    if not np.isfinite(rms) or rms<1e-5:
        raise ValueError(f'silent or invalid clip {row}')
    return y*min(.12/rms,.92/max(abs(y)))

def plan(score,voices,out):
    if any(not c.get('resolution') for c in score['commands']):
        raise ValueError('resolve every natural-language cue in score.json first')
    if not score.get('events'):
        raise ValueError('compile with checked anchors before rendering')
    cast=score['cast']
    unknown=set(cast)-voices.keys()
    if unknown:
        raise ValueError(f'missing voice configuration for {sorted(unknown)}')
    banks={v:sum((bank(p) for p in voices[v].get('banks',[])),[]) for v in cast}
    missing={v:[] for v in cast}
    runs=[]
    log=[]
    last=0
    for k,e in enumerate(score['events']):
        if not last<=e['start']<e['end']<=score['duration']+1/SR:
            raise ValueError(f'invalid score timing for event {k+1}')
        if not e['singers'] or set(e['singers'])-set(cast) or len(set(e['singers']))!=len(e['singers']):
            raise ValueError(f'assign singers manually for event {k+1}')
        last=e['end']
    for v in cast:
        run=[]
        for k,e in enumerate(score['events']):
            if v not in e['singers']:
                run=[]
                continue
            patch=e.get('by_singer',{}).get(v,{})
            if set(patch)&{'start','end','char','singers','line','index'}:
                raise ValueError('per-singer overrides must preserve the event clock and lyrics')
            e=e|patch
            row=select(banks[v],e)
            if row is None or (e.get('raw') and row.get('kind')=='tts'):
                missing[v].append(dict(id=f'm{k:04}',text=e['char'],line=e['line'],index=e['index'],
                        raw=bool(e.get('raw')),clip_id=e.get('clip_id')))
                run=[]
                continue
            if (not run or run[-1][0].get('raw') or e['start']-run[0][0]['start']>14
                or e.get('raw') or e['start']-run[-1][0]['end']>.25):
                run=[]
                runs.append((v,run))
            run.append((e,row))
            log.append(dict(singer=v,line=e['line'],index=e['index'],char=e['char'],source=row))
    save(out/'sources.json',log)
    save(out/'missing.json',missing)
    return runs,missing

def generated_sample(r):
    """Isolate the first voiced take if single-token synthesis repeats or produces a noise tail."""
    import pyworld as pw
    row=dict(id=r['id'],char=r['text'],kind='tts',path=str(Path(r['path']).resolve()))
    y=audio(row['path'])
    if len(y)<.06*SR:
        return row|dict(review_required=True)
    f,t=pw.dio(y.astype(np.float64),SR,f0_floor=60,f0_ceil=800)
    voiced=np.flatnonzero(f>0)
    groups=[g for g in np.split(voiced,np.where(np.diff(voiced)>14)[0]+1) if len(g)>=8]
    if not groups:
        return row|dict(review_required=True)
    # F0 may disappear in a growl without a real break. Use energy to place the cut.
    power=np.mean(y[:len(y)//441*441].reshape(-1,441)**2,axis=1)
    loud=np.flatnonzero(power>np.percentile(power,98)*.12)
    takes=[g for g in np.split(loud,np.where(np.diff(loud)>9)[0]+1) if len(g)>=4]
    if not takes:
        return row|dict(review_required=True)
    if len(y)>1.25*SR or len(takes)>1:
        a=max(0.,int(takes[0][0])*.01-.15)
        b=min(len(y)/SR,int(takes[0][-1])*.01+.09)
        if b-a>1.25 or a>.35 or not np.any((t[voiced]>=a)&(t[voiced]<b)):
            return row|dict(review_required=True)
        row.update(start=a,end=b,trimmed=True)
        print('Review auto-trimmed model output:',row['char'],row['path'],a,b)
    return row

def fill(voices,missing,out):
    """Only generate missing sung syllables for a configured singer; never substitute another voice."""
    for vi,(v,items) in enumerate(missing.items()):
        conf=voices[v]
        todo={i['text']:i['id'] for i in items if not i['raw'] and i['clip_id'] is None}
        if not todo or not conf.get('ref'):
            continue
        base=out/f'tts-{vi}'
        jobs=[dict(id=i,text=ch) for ch,i in todo.items()]
        save(base/'jobs.json',jobs)
        subprocess.run([sys.executable,str(HERE/'clone_voice.py'),'--ref',conf['ref'],
          '--backend',conf.get('backend','indextts'),'--ref-text',conf.get('ref_text',''),
          '--lines',str(base/'jobs.json'),'--out-dir',str(base)],check=True)
        rows=[generated_sample(r) for r in read(base/'manifest.json')['lines']]
        save(base/'generated.json',rows)
        conf.setdefault('banks',[]).append(str(base/'generated.json'))
    save(out/'voices-filled.json',voices)

def render_run(run,base,score):
    if run[0][0].get('raw'):
        e,r=run[0]
        x=extract(r)
        n=round(e['end']*SR)-round(e['start']*SR)
        if len(x)>n+.002*SR:
            raise ValueError('raw clip exceeds its window; adjust boundaries or select a shorter take')
        x=x[:n].copy()
        fade=min(len(x)//2,round(.005*SR))
        x[:fade]*=np.linspace(0,1,fade)
        x[-fade:]*=np.linspace(1,0,fade)
        return x*10**(e.get('gain_db',0)/20)
    pieces=[]
    segs=[]
    notes=[]
    cursor=0
    for k,(e,r) in enumerate(run):
        y=extract(r)
        pieces.append(y)
        segs.append([cursor/SR,(cursor+len(y))/SR])
        cursor+=len(y)
        gap=run[k+1][0]['start']-e['end'] if k+1<len(run) else 0
        n={key:e[key] for key in ('char','midi','shift','gain_db','curve','body','hold','join','vibrato','rate','ref_limit_st','keep_padding') if key in e}
        notes.append(n|dict(dur=e['end']-e['start'],gap=gap))
    save(base/'notes.json',notes)
    save(base/'segs.json',segs)
    sf.write(base/'in.wav',np.concatenate(pieces),SR,subtype='FLOAT')
    args=[sys.executable,str(HERE/'pitch_lock_tune.py'),'--src',str(base/'in.wav'),'--text',' '.join(n['char'] for n in notes),
          '--segs-json',str(base/'segs.json'),'--notes-json',str(base/'notes.json'),'--pitch-ref',score['ref'],
          '--pitch-ref-offset',str(run[0][0]['start']),'--pitch-transpose',str(score['transpose']),
          '--require-pitch-ref','--lead','0','--tail','0','--report',str(base/'articulation.json'),'--out',str(base/'dry.wav')]
    subprocess.run(args,check=True)
    return sf.read(base/'dry.wav',dtype='float32')[0]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--score',required=True)
    p.add_argument('--voices',required=True)
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--fill',action='store_true')
    p.add_argument('--check-only',action='store_true')
    a=p.parse_args()
    score,voices=read(a.score),read(a.voices)
    out=a.out.resolve()
    runs,missing=plan(score,voices,out)
    if any(missing.values()) and a.fill and not a.check_only:
        fill(voices,missing,out)
        runs,missing=plan(score,voices,out)
    if any(missing.values()):
        raise SystemExit(f'Unresolved syllables: see {out}/missing.json. Supply samples or use --fill with singer references.')
    if a.check_only:
        print('Source map complete:',len(runs),'runs')
        return
    tracks={v:np.zeros(round(SR*score['duration']),dtype=np.float32) for v in score['cast']}
    for i,(v,run) in enumerate(runs):
        base=out/f'run-{i:04}'
        y=render_run(run,base,score)
        start=round(run[0][0]['start']*SR)
        end=round(run[-1][0]['end']*SR)
        piece=tracks[v][start:end]
        piece[:len(y)]=y[:len(piece)]
    for vi,(v,x) in enumerate(tracks.items()):
        sf.write(out/f'singer-{vi}.wav',x,SR,subtype='FLOAT')
    mix=sum(tracks.values())
    if not np.isfinite(mix).all() or not np.any(mix):
        raise ValueError('invalid output')
    sf.write(out/'dry.wav',mix/max(1,np.max(np.abs(mix))/.96),SR,subtype='PCM_24')
    print('Wrote',out/'dry.wav')

if __name__=='__main__':
    main()
