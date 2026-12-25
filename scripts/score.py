"""Compile checked original syllable spans and annotated lyrics to one absolute score."""
import argparse, json, math, re
from functools import lru_cache
from pathlib import Path
import numpy as np
from pypinyin import lazy_pinyin
from audio_ops import load_audio, tokens_of, SR
from sources import save

def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8-sig'))

def parse(text,cast):
    if not cast or len(set(cast))!=len(cast) or any(not x.strip() for x in cast):
        raise ValueError('supply unique singer names')
    active=cast if len(cast)==1 else []
    lines=[]
    issues=[]
    commands=[]
    for num,line in enumerate(text.splitlines(),1):
        events=[]
        display=''
        for chunk in re.split(r'(\[[^][]+\]|【[^【】]+】|[（(][^()（）]+[）)])',line):
            if not chunk:
                continue
            if chunk[0] in '[【':
                tag=chunk[1:-1].strip()
                active=cast if tag=='合唱' else [s.strip() for s in re.split('[+、]',tag)]
                if set(active)-set(cast) or len(set(active))!=len(active):
                    raise ValueError(f'line {num}: invalid singer list {tag}')
            elif chunk[0] in '（(':
                commands.append(dict(id=len(commands)+1,line=len(lines)+1,after=len(events),text=chunk[1:-1]))
            else:
                if re.search(r'[][()（）【】]',chunk):
                    raise ValueError(f'line {num}: ambiguous brackets')
                display+=chunk
                events.extend(dict(char=ch,singers=active) for ch in tokens_of(chunk))
        if events:
            if any(not e['singers'] for e in events):
                issues.append(f'line {num}: missing singer for {display}')
            lines.append(dict(text=display.strip(),events=events))
    if not lines or issues:
        raise ValueError('\n'.join(issues) or 'no lyrics')
    return {'cast':cast,'lines':lines,'commands':commands}

@lru_cache(maxsize=8192)
def pronunciation(s):
    return lazy_pinyin(s,errors=lambda x:[x.lower()])[0]

def align(original,events):
    """Monotonic edit DP. One-to-one is compulsory on equal counts.
    Penalize edits at accents, ornamental runs and breaths, keep matching words."""
    m,n=len(original),len(events)
    if not m or not n or abs(m-n)>max(1,min(3,m//3)):
        raise ValueError(f'{m} original syllables vs {n} new: ask for wording or explicit windows')
    best={(0,0):(0,[])}
    moves=[(1,1)]+([(1,2)] if n>m else [(2,1)] if n<m else [])
    for i in range(m):
        for j in range(n):
            if (i,j) not in best:
                continue
            base,path=best[i,j]
            for a,b in moves:
                if i+a>m or j+b>n:
                    continue
                rows=original[i:i+a]
                left,right=rows[0]['start'],rows[-1]['end']
                dur=right-left
                if a==2 and rows[1]['start']-rows[0]['end']>.012:
                    continue
                if b==2 and dur<.16:
                    continue
                match=any(pronunciation(s['char'])==pronunciation(e['char']) for s in rows for e in events[j:j+b])
                cost=base+(0 if match else 1)
                if a!=b:
                    cost+=2+sum(3*bool(s.get('accent'))+min(6,s.get('range',0))*.35 for s in rows)
                    cost+=.25/dur if b==2 else dur
                    if i+a==m:
                        cost+=1.4
                if cost<best.get((i+a,j+b),(math.inf,))[0]:
                    best[i+a,j+b]=(cost,path+[(i,a,b)])
    if (m,n) not in best:
        raise ValueError('would cut across a breath or crush syllables; request manual timing')
    return best[m,n][1]

def split_at(x,a,b):
    # For an extra lyric token only. Prefer a local energy minimum between attacks.
    lo=max(a+.067,a+.30*(b-a))
    hi=min(b-.067,a+.70*(b-a))
    candidates=np.linspace(lo,hi,31)
    energy=np.array([np.mean(x[round((p-.012)*SR):round((p+.012)*SR)]**2) for p in candidates])
    return float(candidates[np.argmin(energy/(energy.max()+1e-10)+.4*np.abs((candidates-a)/(b-a)-.45))])

def compile_score(parsed,anchors,x,transpose):
    import pyworld as pw
    if len(anchors)!=len(parsed['lines']):
        raise ValueError('one checked reference group per sung line required')
    last=0
    for group in anchors:
        if not group:
            raise ValueError('empty reference line')
        for row in group:
            if not row['char'] or not last<=row['start']<row['end']<=len(x)/SR+1/SR:
                raise ValueError(f'overlap or invalid reference: {row}')
            last=row['end']
    out=[]
    for line,(group,lyrics) in enumerate(zip(anchors,parsed['lines']),1):
        lo=round(group[0]['start']*SR)
        clip=x[lo:round(group[-1]['end']*SR)].astype(np.float64)
        f,t=pw.harvest(clip,SR,f0_floor=60,f0_ceil=700,frame_period=5)
        t=t+lo/SR
        def pitch(a,b):
            v=f[(t>=a)&(t<b)&(f>0)]
            return 69+12*np.log2(v/440)+transpose
        for row in group:
            v=pitch(row['start'],row['end'])
            row['range']=float(np.ptp(np.percentile(v,[10,90]))) if len(v) else 0
        seq=lyrics['events']
        try:
            path=align(group,seq)
        except ValueError as exc:
            raise ValueError(f"line {line} {lyrics['text']}: {exc}") from exc
        j=0
        for start,count,num in path:
            old=group[start:start+count]
            a,b=old[0]['start'],old[-1]['end']
            cuts=[a,b] if num==1 else [a,split_at(x,a,b),b]
            for left,right in zip(cuts,cuts[1:]):
                v=pitch(left,right)
                if len(v)<2 and 'midi' not in old[0]:
                    raise ValueError(f"line {line} at {left:.3f}s has no reliable F0; verify and supply original midi")
                midi=old[0]['midi']+transpose if 'midi' in old[0] else float(np.median(v))
                out.append(seq[j]|dict(line=line,index=j+1,ref_indices=list(range(start+1,start+count+1)),
                           original=''.join(r['char'] for r in old),start=left,end=right,midi=round(midi,3),
                           mapping='split' if num>1 else 'merge' if count>1 else 'direct'))
                j+=1
    return dict(cast=parsed['cast'],duration=len(x)/SR,transpose=transpose,
                display=[l['text'] for l in parsed['lines']],events=out,commands=parsed['commands'])

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--lyrics',required=True,type=Path)
    p.add_argument('--cast',nargs='+',required=True)
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--anchors',type=Path)
    p.add_argument('--ref')
    p.add_argument('--transpose',type=float,default=0)
    a=p.parse_args()
    parsed=parse(a.lyrics.read_text(encoding='utf-8-sig'),a.cast)
    if a.anchors or a.ref:
        if not (a.anchors and a.ref):
            p.error('provide both --ref and --anchors')
        parsed=compile_score(parsed,read(a.anchors),load_audio(a.ref),a.transpose)
        parsed['ref']=str(Path(a.ref).resolve())
    save(a.out,parsed)
    print('Saved',a.out,'annotations to resolve:',len(parsed['commands']))

if __name__=='__main__':
    main()
