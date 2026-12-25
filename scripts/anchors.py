"""Match lyric text to timed ASR tokens, or build a local singer bank. No guessed splits."""
import argparse
from pathlib import Path
from score import read,pronunciation
from sources import save
from audio_ops import tokens_of

def match(lines,words):
    seq=[(i,ch) for i,l in enumerate(lines) for ch in tokens_of(l['text'])]
    if not seq or not words:
        raise ValueError('empty lyrics or anchors')
    prev=list(range(len(words)+1))
    trace=[bytearray([2]*(len(words)+1))]
    sounds={x:pronunciation(x) for x in {w['char'] for w in words}|{ch for _,ch in seq}}
    for i,(line,ch) in enumerate(seq,1):
        row=[i]
        ops=bytearray([1])
        for j,w in enumerate(words,1):
            val=0 if ch==w['char'] else .16 if sounds[ch]==sounds[w['char']] else 1.3
            if 'start' in lines[line]:
                val+=min(.3,.045*abs(w['start']-lines[line]['start']))
            costs=(prev[j-1]+val,prev[j]+1,row[-1]+1)
            row.append(min(costs))
            ops.append(costs.index(row[-1]))
        trace.append(ops)
        prev=row
    groups=[[] for _ in lines]
    issues=[]
    i,j=len(seq),len(words)
    while i or j:
        op=trace[i][j]
        if op==2:
            issues.append(dict(reason='extra ASR',word=words[j-1]))
            j-=1
            continue
        ln,ch=seq[i-1]
        if op==1:
            issues.append(dict(reason='missing ASR',line=ln+1,char=ch))
            item=dict(char=ch,start=None,end=None)
        else:
            word=words[j-1]
            item=dict(word,char=ch,heard=word['char'])
            if ch!=word['char']:
                why='homophone' if sounds[ch]==sounds[word['char']] else 'different ASR'
                issues.append(dict(reason=why,line=ln+1,word=word,char=ch))
            j-=1
        groups[ln].append(item)
        i-=1
    for ln,group in enumerate(groups):
        group.reverse()
        if not group:
            issues.append(dict(reason='no lyric tokens',line=ln+1))
    return groups,list(reversed(issues))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--words',type=Path,required=True)
    p.add_argument('--lines',type=Path,help='checked lrc.json or plain text, actual sung lines only')
    p.add_argument('--audio',type=Path,help='for singer library mode')
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    words=read(a.words)
    if a.audio:
        rows=[dict(w,id=f'{a.audio.stem}-{k}',path=str(a.audio.resolve(strict=True))) for k,w in enumerate(words)]
        save(a.out/'bank.json',rows)
    if a.lines:
        lines=read(a.lines) if a.lines.suffix=='.json' else [dict(text=l.strip()) for l in a.lines.read_text(encoding='utf-8-sig').splitlines() if l.strip()]
        groups,issues=match(lines,words)
        save(a.out/'review.json',dict(groups=groups,issues=issues))
        if issues:
            raise SystemExit(f'{len(issues)} alignment issues: inspect review.json before exporting windows')
        save(a.out/'windows.json',groups)
    if not a.audio and not a.lines:
        p.error('choose --audio or --lines')
if __name__=='__main__':
    main()
