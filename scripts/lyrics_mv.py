"""Overlay the checked subtitle area, staggered two-line lyrics and timed stickers."""
import argparse, json, subprocess, re
from fractions import Fraction
from functools import lru_cache
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))

def rect(spec,w,h):
    x,y,b,c=spec
    if not (0<=x<x+b<=1.000001 and 0<=y<y+c<=1.000001):
        raise ValueError(f'expected fractional x y width height: {spec}')
    return round(w*x),round(h*y),round(w*(x+b)),round(h*(y+c))

def group(score):
    lines=[]
    for e in score['events']:
        if not lines or lines[-1][0]['line']!=e['line']:
            lines.append([])
        lines[-1].append(e)
    if not lines:
        raise ValueError('empty lyrics')
    return lines

def active_rows(lines,t):
    for i,row in enumerate(lines):
        if row[-1]['end']>t:
            if row[0]['start']>t+.72:
                return []
            result=[(i,row)]
            if i+1<len(lines) and lines[i+1][0]['start']-row[-1]['end']<1.25:
                result.append((i+1,lines[i+1]))
            elif i and t<row[0]['start']+.22 and t-lines[i-1][-1]['end']<.5:
                result.append((i-1,lines[i-1]))
            return result
    return []

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--score',required=True)
    p.add_argument('--mv',help='omit for a lyrics-only video')
    p.add_argument('--audio',required=True)
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--layout',help='JSON with area, covers, stickers, font')
    p.add_argument('--duration',type=float)
    p.add_argument('--font',default='C:/Windows/Fonts/msyhbd.ttc')
    a=p.parse_args()
    score=read(a.score)
    if any(not c.get('resolution') for c in score.get('commands',[])):
        p.error('resolve all annotations before rendering')
    lines=group(score)
    layout=read(a.layout) if a.layout else {}
    w,h,fps=1280,720,Fraction(30)
    duration=a.duration or score['duration']
    if a.mv:
        data=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_entries',
            'stream=width,height,avg_frame_rate:format=duration','-of','json',a.mv]))
        st=data['streams'][0]
        w,h=st['width'],st['height']
        fps=Fraction(st['avg_frame_rate'])
        if not 1<=fps<=120:
            raise ValueError('check source frame rate')
        duration=a.duration or float(data['format']['duration'])
    if w%2 or h%2:
        p.error('normalize video dimensions to even numbers')
    area=layout.get('area',[.07,.756,.86,.213])
    x,y,r,b=rect(area,w,h)
    covers=layout.get('covers',[dict(area=area,start=z[0]['start']-.16,end=z[-1]['end']+.24) for z in lines] if a.mv else [])
    stickers=[]
    for s in layout.get('stickers',[]):
        l,u,v,d=rect(s['area'],w,h)
        art=Image.open(s['file']).convert('RGBA')
        art.thumbnail((v-l,d-u),Image.Resampling.LANCZOS)
        stickers.append((s,art,l+(v-l-art.width)//2,u+(d-u-art.height)//2))
    fontpath=layout.get('font',a.font)
    @lru_cache(maxsize=64)
    def font(size):
        return ImageFont.truetype(fontpath,size)
    @lru_cache(maxsize=100)
    def letter_layout(idx):
        row=lines[idx]
        labels=[e.get('display',e['char']) for e in row]
        text=score.get('display',[])
        if len(text)>idx and not any('display' in e for e in row):
            raw=text[idx]
            matches=list(re.finditer(r'[\u4e00-\u9fff]|[A-Za-z0-9]+',raw))
            if [m[0] for m in matches]==labels:
                labels=[raw[m.start() if k else 0:matches[k+1].start() if k+1<len(matches) else len(raw)] for k,m in enumerate(matches)]
        size=max(8,int((b-y)*.326))
        target=(r-x)*.91
        size=max(8,min(size,int(size*target/max(1,font(size).getlength(''.join(labels))))))
        f=font(size)
        widths=[f.getlength(ch) for ch in labels]
        if sum(widths)>r-x:
            raise ValueError('split a long subtitle line')
        return labels,f,widths,max(1,round(size/18))

    a.out.parent.mkdir(exist_ok=True,parents=True)
    src=None
    if a.mv:
        src=subprocess.Popen(['ffmpeg','-v','error','-noautorotate','-i',a.mv,'-an','-vf',f'fps={fps}',
                        '-pix_fmt','rgb24','-f','rawvideo','-'],stdout=subprocess.PIPE)
    enc=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s',f'{w}x{h}',
        '-r',str(fps),'-i','-','-i',a.audio,'-map','0:v','-map','1:a','-c:v','libx264','-crf','17',
        '-preset','veryfast','-pix_fmt','yuv420p','-c:a','aac','-b:a','256k','-af','apad','-shortest',
        '-movflags','+faststart',str(a.out)],stdin=subprocess.PIPE)
    frames=0
    try:
        for frame in range(round(duration*float(fps))):
            t=frame/float(fps)
            if src:
                buf=src.stdout.read(w*h*3)
                if not buf:
                    break
                rgb=np.frombuffer(buf,dtype='uint8').reshape(h,w,3).copy()
            else:
                rgb=np.full((h,w,3),(17,23,36),dtype='uint8')
            regions={tuple(c.get('area',area)) for c in covers if c['start']<=t<c['end']}
            for box in regions:
                l,u,v,d=rect(box,w,h)
                patch=rgb[u:d,l:v]
                # Lower resolution before blur so strokes do not show through the panel.
                low=cv2.resize(patch,(max(2,(v-l)//22),max(2,(d-u)//22)),interpolation=cv2.INTER_AREA)
                patch[:]=cv2.resize(cv2.GaussianBlur(low,(5,5),1.6),(v-l,d-u))*.46
            img=Image.fromarray(rgb)
            for s,art,l,u in stickers:
                if s['start']<=t<s['end']:
                    img.paste(art,(l,u),art)
            draw=ImageDraw.Draw(img)
            for idx,row in active_rows(lines,t):
                labels,f,widths,stroke=letter_layout(idx)
                xx=(x+r-sum(widths))/2
                yy=y+(b-y)*(.248+.5*(idx%2))
                for e,ch,width in zip(row,labels,widths):
                    active=e['start']<=t<e['end']
                    color='#FFDA55' if active else '#FFFFFF' if t>=row[0]['start'] else '#D8E1E8'
                    draw.text((xx+width/2,yy),ch,font=f,fill=color,anchor='mm',stroke_width=stroke,stroke_fill='#12141E')
                    xx+=width
            enc.stdin.write(img.tobytes())
            frames+=1
    finally:
        if src:
            src.stdout.close()
            if src.poll() is None and a.duration:
                src.terminate()
            src.wait()
        enc.stdin.close()
        status=enc.wait()
    if status or frames<1 or abs(frames-duration*float(fps))>2 or (src and src.returncode and not a.duration):
        raise RuntimeError(f'incomplete render: {frames} frames, encoder {status}')
    print(a.out,frames,'frames at',fps)

if __name__=='__main__':
    main()
