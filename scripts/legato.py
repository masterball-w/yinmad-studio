"""Shape a complete phrase, preserving attacks while sustaining the sung vowel."""
import numpy as np
from scipy.ndimage import gaussian_filter1d

def level(samples,sr,t,ms=20):
    half=max(1,round(sr*ms*.0005))
    idx=np.rint(t*sr).astype(int)
    cs=np.r_[0.,np.cumsum(samples.astype(float)**2)]
    l=np.clip(idx-half,0,len(samples))
    r=np.clip(idx+half,0,len(samples))
    return 10*np.log10((cs[r]-cs[l])/np.maximum(1,r-l)+1e-12)

def continuous(ref,start,end):
    """Require sustained voicing AND energy, not just room noise under a gap."""
    if ref is None or len(ref)<4 or end-start>.23:
        return False
    t,m,_,db=ref
    ix=(t>=start-.012)&(t<end+.012)
    side=((t>start-.135)&(t<start))|((t>=end)&(t<end+.135))
    if ix.sum()<3 or not side.any():
        return False
    valid=np.isfinite(m[ix])
    if valid.mean()<.92 or np.percentile(db[ix],10)<max(np.percentile(db[side],70)-12,np.percentile(db,85)-21):
        return False
    return bool(np.max(np.abs(np.diff(m[ix][valid])))<3.5)

def link_gaps(notes,windows,ref):
    for k,(left,right) in enumerate(zip(windows,windows[1:])):
        note=notes[k]
        gap=right['start']-left['end']
        join=note.get('join','auto')
        if join=='rest' or gap<=0:
            continue
        short=gap<=(.045 if join=='link' else .008)+1e-10
        manual=any(key in note for key in ('hold','curve','body','keep_padding'))
        if short or ((not manual or join=='link') and continuous(ref,left['end'],right['start'])):
            left['end']=right['start']
            left['bridged_ms']=round(gap*1000)

def consonant(token):
    try:
        from pypinyin import lazy_pinyin,Style
        return lazy_pinyin(token,style=Style.INITIALS,strict=False)[0]
    except (ImportError,IndexError):
        return ''

def anticipate(notes,windows,ref):
    """Move the attack, never a rest, into a measured pre-beat intensity trough."""
    if ref is None:
        return
    rt,midi,_,energy=ref
    for k in range(1,len(notes)):
        left,right=windows[k-1:k+1]
        a=right['start']
        if abs(a-left['end'])>1e-8 or notes[k-1].get('join')=='rest':
            continue
        if any(key in note for note in notes[k-1:k+1] for key in ('curve','hold','body','keep_padding')):
            continue
        if consonant(notes[k]['char']) not in ('z','j','q','zh','sh','s','x','ch','c','f','h'):
            continue
        limit=min(.069,(a-left['start'])*.21,(right['end']-a)*.24)
        candidates=np.flatnonzero((rt>=a-limit)&(rt<a-.012))
        if len(candidates)<3:
            continue
        valley=candidates[np.argmin(energy[candidates])]
        front=(rt>=a-.15)&(rt<a-limit)
        if front.any() and energy[valley]<np.median(energy[front])-4:
            left['end']=right['start']=float(rt[valley])

def focus(power,noise,hz,sr,dt):
    """Dampen isolated noise bursts and support the vowel's upper harmonics."""
    freq=np.linspace(0,sr/2,power.shape[1])
    v=hz>0
    mask=gaussian_filter1d(v.astype(float),.006/dt)
    presence=np.exp(-.5*((freq-2650)/1350)**2)
    power*=10**(mask[:,None]*(2.8*presence[None,:])/10)
    low=power[:,freq<1400].sum(axis=1)
    high=power[:,freq>3800].sum(axis=1)
    fricative=(high>low*2.0)&(noise[:,2]>.97)
    hz[fricative]=0
    noise[fricative]=1
    # Only smooth the voiced interior. Consonants retain their transient shape.
    weight=gaussian_filter1d((v&~fricative).astype(float),.007/dt)
    weight=np.clip((weight-.65)/.35,0,1)[:,None]
    smoothed=gaussian_filter1d(power,.012/dt,axis=0)
    power+=weight*(smoothed-power)*.85

def landmarks(n,s0,s1,t,sp,f0,db,sr,d,following,prev):
    """Locate the vowel in actual source power, not the first pitch guess in a noisy onset."""
    ix=np.flatnonzero((t>=s0)&(t<s1))
    if len(ix)<12 or d<.065 or n.get('keep_padding') or 'body' in n:
        return None
    time=t[ix]
    env=db[ix]
    freq=np.linspace(0,sr/2,sp.shape[1])
    band=sp[ix,:(np.searchsorted(freq,3300))]
    low=10*np.log10(band.sum(axis=1)+1e-14)
    strength=.65*(low-np.percentile(low,88))+.35*(env-np.percentile(env,88))
    strength=gaussian_filter1d(strength,1.2)
    initial=consonant(n['char'])
    if initial in ('m','n','l','r'):
        # A nasal onset has ample bass but not the mid-band resonance of its vowel.
        vowel=10*np.log10(band[:,(freq[:band.shape[1]]>=480)].sum(axis=1)+1e-14)
        strength=.40*strength+.60*(vowel-np.percentile(vowel,88))
    peak=np.percentile(strength,88)
    active=np.flatnonzero((strength>=peak-4.4)&(f0[ix]>0))
    if len(active)<5:
        return None
    a,b=time[active[[0,-1]]]
    if b-a<.022:
        return None
    # A sustained high front vowel often opens into a different vowel in a
    # spoken release. Keep the bright core when the upper formant collapses.
    if initial in ('j','q','x','y') and b-a>.085:
        from pypinyin import lazy_pinyin,Style
        if lazy_pinyin(n['char'],style=Style.FINALS,strict=False)[0]=='i':
            bright=10*np.log10(sp[ix][:,(freq>=2100)&(freq<3900)].sum(axis=1)+1e-14)
            top=np.percentile(bright[active],80)
            stable=active[(bright[active]>top-4.)&(strength[active]>peak-3.)]
            if len(stable)>5 and time[stable[-1]]-a>.055:
                b=time[stable[-1]]
    soft=initial in ('m','n','l','r','w','y','')
    # Quiet nasal onsets connect into the previous vowel. Unvoiced frication stays short.
    left=max(s0,a-(.064 if soft else .118))
    if not soft:
        audible=time[env>=np.percentile(env,90)-19]
        if len(audible):
            left=max(left,min(a-.009,audible[0]-.005))
    right=min(s1,b+(.020 if following else .063))
    head=min((a-left)*.84,.058 if soft else .063,d*.225)
    tail=min((right-b)*1.10,.049 if following else .071,d*.23)
    if soft and prev:
        head=min(head,.053)
    a=max(a,left+.003)
    b=min(b,right-.003)
    length=right-left
    if length<.042 or b-a<.018:
        return None
    if n.get('hold'):
        head=n['hold'][0]*d
        tail=(1-n['hold'][1])*d
    return left,right,[0.,float((a-left)/length),float((b-left)/length),1.],[0.,float(head/d),float(1-tail/d),1.]

def connect(pos,left,right,f0,sp,ap,dt,glide,sonorant):
    """Bridge weak boundaries between sonorants. Never smear an unvoiced attack."""
    w=min(round(.037/dt),left//4,right//4)
    if w<2:
        return False
    if not sonorant:
        return False
    lo=pos-w
    hi=pos+w
    l=np.flatnonzero(f0[lo:pos]>0)
    r=np.flatnonzero(f0[pos:hi]>0)
    if len(l)<2 or len(r)<2:
        return False
    a=lo+l[-1]
    b=pos+r[0]
    if (b-a-1)*dt>.031:
        return False
    if b>a+1:
        f0[a:b+1]=np.geomspace(f0[a],f0[b],b-a+1)
    # Two-sided interpolation of power at distinct syllable edges.
    frac=np.linspace(0,1,2*w)[:,None]
    z=frac*frac*(3-2*frac)
    for arr in (sp,ap):
        L=arr[lo:pos]
        R=arr[pos:hi]
        x=np.linspace(0,w-1,2*w)
        i=x.astype(int)
        j=np.minimum(i+1,w-1)
        s=(x-i)[:,None]
        a=(1-s)*L[i]+s*L[j]
        b=(1-s)*R[i]+s*R[j]
        arr[lo:hi]=(1-z)*a+z*b
    if glide>0 and (f0[lo:hi]>0).all():
        trend=gaussian_filter1d(np.log(f0[lo:hi]),min(.012,glide*.0007)/dt,mode='nearest')
        f0[lo:hi]=np.exp(trend)
    return True

def nasals(notes,stats,grid,ref,sr,dt,power,noise,hz):
    """Time a nasal closure from the guide. Use only the target voice for its timbre."""
    if ref is None:
        return
    try:
        from pypinyin import lazy_pinyin,Style
    except ImportError:
        return
    rt,midi,shape=ref[:3]
    bass=np.interp(grid,rt,shape[:,0]**2)
    bass*=np.interp(grid,rt,np.isfinite(midi).astype(float))
    cutoff=round(390*2*(power.shape[1]-1)/sr)
    for k,(note,row) in enumerate(zip(notes,stats)):
        if 'hold' in note or 'body' in note or note.get('keep_padding'):
            continue
        final=lazy_pinyin(note['char'],style=Style.FINALS,strict=False)[0]
        nasal=final.endswith(('n','ng'))
        linked=k+1<len(notes) and stats[k+1]['blended']
        approaching=linked and consonant(notes[k+1]['char']) in ('m','n')
        if not (nasal or approaching):
            continue
        i,j=row['frames']
        if (j-i)*dt<.18:
            continue
        # If a clipped sample ends before the /n/, borrow a few frames from
        # its own /m/ or the following onset, without borrowing reference audio.
        own=consonant(note['char']) in ('m','n')
        onset=range(i,min(i+round(.056/dt),j)) if own else []
        end=range(max(i,j-round(.065/dt)),j) if nasal else []
        following=range(j,min(j+round(.052/dt),stats[k+1]['frames'][1])) if approaching else []
        candidates=np.array([u for group in (onset,end,following) for u in group if hz[u]>0],int)
        if not len(candidates):
            continue
        p=power[candidates]
        level=p.sum(axis=1)
        ratio=p[:,:cutoff].sum(axis=1)/np.maximum(level,1e-14)
        select=(ratio>.63)&(level>np.percentile(power[i:j].sum(axis=1),75)*.003)
        if not select.any():
            continue
        template=np.average(p[select]/level[select,None],axis=0,weights=ratio[select]**3)
        ap=np.mean(noise[candidates[select]],axis=0)
        # Require a sustained bass-dominant region after a brighter vowel.
        start=max(i+int(.39*(j-i)),j-round(.255/dt))
        if np.median(bass[i+(j-i)//5:start])>.45:
            continue
        mask=np.clip((bass[start:j]-.48)/.35,0,1)
        if np.sum(mask)*dt<.042:
            continue
        z=gaussian_filter1d(np.r_[np.zeros(start-i),mask],.016/dt)
        z*=np.clip((j-np.arange(i,j))*dt/.024,0,1) if not approaching else 1
        z=(z*.973*(hz[i:j]>0))[:,None]
        dest=power[i:j]
        dest+=z*(dest.sum(axis=1,keepdims=True)*template-dest)
        noise[i:j]+=z*(ap-noise[i:j])
        row['nasal_ms']=round(float(z.sum()*dt*1000))

def attacks(wave,y,sr,stats,noise,dt):
    """Restore the unpitched burst from the same take. Never mix two pitched vowels."""
    for row in stats:
        if row['timing']!='nucleus' or consonant(row['char']) not in ('z','j','q','zh','sh','s','x','ch','c','f','h'):
            continue
        i,j=row['frames']
        a,b=row['source']
        span=min(.072,(row['end']-row['start'])*row['hold'][0],(b-a)*row['body'][0])
        n=min(j-i,round(span/dt))
        hiss=np.flatnonzero(noise[i:i+n,2]>=.82)
        run=max(np.split(hiss,np.where(np.diff(hiss)>1)[0]+1),key=len)
        if len(run)*dt<.017:
            continue
        # Center the dry attack inside the unvoiced portion of the time map.
        size=round(len(run)*dt*sr)
        off=round((row['start']+run[0]*dt)*sr)
        scale=(b-a)*row['body'][0]/((row['end']-row['start'])*row['hold'][0])
        src=min(round((a+scale*(run[-1]+1)*dt)*sr),round(b*sr))
        dry=y[max(round((a+scale*run[0]*dt)*sr),src-size):src]
        dst=wave[off+size-len(dry):off+size]
        if len(dry)<.015*sr or len(dst)!=len(dry):
            continue
        rms=np.sqrt(np.mean(dry**2))
        if rms<1e-6:
            continue
        ratio=np.clip(np.sqrt(np.mean(dst**2))/rms,.3,2)
        pos=np.arange(len(dry))
        w=.92*np.sin(np.minimum(1,np.minimum(pos,pos[::-1])/(sr*.007))*np.pi/2)**2
        dst[:]=w*dry*ratio+np.sqrt(1-w*w)*dst
        row['attack_ms']=round(len(dry)*1000/sr)

def dynamics(wave,sr,ref,windows,notes):
    """Match broad intensity gestures; don't copy reference sound or raise true rests."""
    grid=np.arange(0,len(wave)/sr,.005)
    db=level(wave,sr,grid,26)
    active=np.zeros(len(grid),bool)
    gain=np.zeros_like(db)
    for event,n in zip(windows,notes):
        sel=(grid>=event['start'])&(grid<event['end'])
        active[sel]=True
        gain[sel]=float(n.get('gain_db',0))
    if not active.any():
        return wave
    smooth=gaussian_filter1d(np.maximum(db,np.percentile(db[active],75)-25),2.4)
    threshold=np.percentile(smooth[active],75)
    wanted=np.full(len(grid),threshold-2)
    if ref is not None:
        ref_db=np.interp(grid,ref[0],ref[3])
        contour=gaussian_filter1d(ref_db,3.5)
        wanted+=np.clip((contour-np.median(contour[active]))*.72,-7,5)
    diff=gaussian_filter1d(np.clip((wanted+gain-smooth)*.78,-7,10),2)
    diff*=np.clip((smooth-threshold+25)/8,0,1)
    return wave*10**(np.interp(np.arange(len(wave))/sr,grid,diff)/20)


def find_voiced_onset(s0,s1,t,f0,sp,apow,sr,min_frames=4):
    """Find the true vowel nucleus (v0, v1) by selecting the dominant contiguous voiced run
    (f0>0 and low aperiodicity), ignoring residual previous-word tails and plosive bursts."""
    ix=np.flatnonzero((t>=s0)&(t<s1))
    if len(ix)<3:
        return None
    fr=np.linspace(0.,sr/2.,sp.shape[1])
    mid_ap=np.clip(apow[ix][:,(fr>=300.)&(fr<=3000.)].mean(axis=1),0.,1.)
    e_low=sp[ix][:,fr<1200.].sum(axis=1)*(1.-mid_ap)
    v_raw=(f0[ix]>0.)&(mid_ap<.65)
    if not np.any(v_raw):
        return None
    # Split voiced runs across deep stop-closure energy pits (-15 dB below vowel low-band peak)
    e_peak=float(np.percentile(e_low[v_raw],95))
    voiced_ok=v_raw&(e_low>=0.03*e_peak) if e_peak>1e-12 else v_raw
    if not np.any(voiced_ok):
        voiced_ok=v_raw
    # Bridge tiny (<=2 frame) glottal/creaky dips so 3rd-tone vowels stay intact,
    # never bridging unvoiced stop/affricate closures (>=3 frames of mid_ap>=0.65).
    v_bridged=voiced_ok.copy()
    n=len(v_bridged)
    i=0
    while i<n:
        if not v_bridged[i]:
            j=i
            while j<n and not v_bridged[j]:
                j+=1
            if i>0 and j<n and (j-i)<=2 and np.all(mid_ap[i:j]<0.92):
                v_bridged[i:j]=True
            i=j
        else:
            i+=1
    idx_cand=np.flatnonzero(v_bridged)
    if not len(idx_cand):
        return None
    runs=np.split(idx_cand,np.where(np.diff(idx_cand)>1)[0]+1)
    # Prefer the longest contiguous voiced run (this cleanly skips short previous-word tails
    # and plosive pops separated from the vowel by an unvoiced aspiration/closure gap).
    best=None
    for need in (max(1,int(min_frames)),2,1):
        valid_runs=[r for r in runs if len(r)>=need]
        if valid_runs:
            best=max(valid_runs,key=lambda r:(len(r),float(np.sum(e_low[r]))))
            break
    if best is None:
        return None
    # Tighten outer edges against leading/trailing silence inside the dominant run
    rmax=float(np.max(e_low[best]))
    if rmax>1e-12:
        active=best[e_low[best]>=0.04*rmax]
        if len(active)>=2:
            v_start=int(active[0])
            v_end=int(active[-1])
        else:
            v_start,v_end=int(best[0]),int(best[-1])
    else:
        v_start,v_end=int(best[0]),int(best[-1])
    return float(t[ix[v_start]]),float(t[ix[v_end]])


def anticipate_pcenter(notes,segs,windows,t,f0,sp,apow,sr,lead,max_ms=55.0):
    """Pre-shift unvoiced consonant onsets before the beat so the vowel nucleus (P-center)
    lands squarely on target start. Covers stops (p/t/k/b/d/g), affricates, and fricatives.
    Always records the original beat-aligned ref_start/ref_end before mutating windows."""
    for win in windows:
        win.setdefault('ref_start',float(win['start']))
        win.setdefault('ref_end',float(win['end']))
    shifts=[0.0]*len(notes)
    if max_ms<=0:
        return shifts
    cap=float(max_ms)/1000.0
    for k,(note,span) in enumerate(zip(notes,segs)):
        s0,s1,_=span
        vo=find_voiced_onset(s0,s1,t,f0,sp,apow,sr)
        if vo is None:
            continue
        lead_in=max(0.0,vo[0]-s0)
        windows[k]['v0_offset_ms']=round(lead_in*1000.0,1)
        if any(key in note for key in ('body','hold','keep_padding')):
            continue
        if lead_in<0.012:
            continue
        init=consonant(note.get('char',''))
        if not init or (init in ('m','n','l','r','w','y') and lead_in<0.015):
            continue
        note_dur=windows[k]['end']-windows[k]['start']
        local_cap=min(cap,0.08*note_dur) if note_dur<0.40 else cap
        want=min(lead_in*0.85,local_cap)
        if k==0:
            avail=max(0.0,min(windows[0]['start'],float(lead)))
        else:
            prev=windows[k-1]
            cur=windows[k]
            gap=max(0.0,cur['start']-prev['end'])
            if notes[k-1].get('join')=='rest':
                avail=max(0.0,gap-0.015)
            else:
                prev_dur=prev['end']-prev['start']
                prev_orig_dur=prev.get('ref_end',prev['end'])-prev.get('ref_start',prev['start'])
                prev_min=max(0.085,0.85*prev_orig_dur)
                borrow=min(0.040,0.22*prev_dur,max(0.0,prev_dur-prev_min))
                avail=gap+borrow
        shift=min(want,avail)
        if shift>=0.008:
            windows[k]['start']=float(windows[k]['start']-shift)
            if k>0 and windows[k]['start']<windows[k-1]['end']:
                windows[k-1]['end']=windows[k]['start']
            windows[k]['pcenter_shift_ms']=round(shift*1000.0,1)
            shifts[k]=shift*1000.0
    return shifts


def level_syllables(wave,sr,windows,notes,strength=0.55):
    """Gently tighten per-syllable RMS spread on active regions without lifting silence/noise."""
    if strength<=0 or not windows:
        return wave
    s=float(np.clip(strength,0.0,1.0))
    wave_f=wave.astype(np.float64,copy=False)
    syl_dbs=[]
    valid_meta=[]
    for win,n in zip(windows,notes):
        i0=max(0,round(win['start']*sr))
        i1=min(len(wave_f),round(win['end']*sr))
        if i1-i0<max(8,round(0.020*sr)):
            continue
        seg=wave_f[i0:i1]
        act=seg[np.abs(seg)>1e-4]
        if len(act)<max(4,round(0.010*sr)):
            continue
        rms=float(np.sqrt(np.mean(act**2)+1e-12))
        db=20.0*np.log10(rms+1e-12)
        if db>-45.0:
            syl_dbs.append(db)
            valid_meta.append((win,n,db))
    if not syl_dbs:
        return wave
    target_db=float(np.median(syl_dbs))
    grid=np.arange(0,len(wave_f)/sr,0.005)
    if len(grid)<2:
        return wave
    gain_db=np.zeros(len(grid),dtype=np.float64)
    for win,n,db in valid_meta:
        sel=(grid>=win['start'])&(grid<win['end'])
        if np.any(sel):
            offset=float(n.get('gain_db',0.0))
            delta=np.clip((target_db+offset-db)*s,-4.0,6.0)
            gain_db[sel]=delta
    local_db=level(wave_f,sr,grid,20)
    gate=np.clip((local_db-(target_db-26.0))/8.0,0.0,1.0)
    gain_db=gaussian_filter1d(gain_db*gate,3.0,mode='nearest')
    g_lin=10.0**(np.interp(np.arange(len(wave_f))/sr,grid,gain_db)/20.0)
    return (wave_f*g_lin).astype(wave.dtype,copy=False)


def trim_linked_edges(notes,segs,windows,y,sr,t,f0,sp,apow):
    """Trim dead spoken-closure silence pits and leaked trailing unvoiced fricatives/aspiration
    on linked syllable boundaries, while keeping all real consonant attacks intact."""
    out=[]
    hop=max(1,round(0.005*sr))
    fr=np.linspace(0.,sr/2.,sp.shape[1])
    for k,(note,span) in enumerate(zip(notes,segs)):
        s0,s1,tok=span
        if any(key in note for key in ('body','keep_padding')):
            out.append(span)
            continue
        prev_linked=k>0 and notes[k-1].get('join')!='rest' and abs(windows[k]['start']-windows[k-1]['end'])<=0.040
        next_linked=k+1<len(notes) and notes[k].get('join')!='rest' and abs(windows[k+1]['start']-windows[k]['end'])<=0.040
        a,b=round(s0*sr),round(s1*sr)
        if b-a<hop*8:
            out.append(span)
            continue
        seg=y[a:b].astype(np.float64,copy=False)
        n_blk=len(seg)//hop
        if n_blk<6:
            out.append(span)
            continue
        rms=np.sqrt(np.mean(seg[:n_blk*hop].reshape(n_blk,hop)**2,axis=1)+1e-12)
        db=20.0*np.log10(rms+1e-12)
        pk=float(np.percentile(db,95))
        ns0,ns1=float(s0),float(s1)
        # Leading edge: trim dead closure silence before first audible consonant or vowel
        aud=np.flatnonzero(db>=pk-20.0)
        if len(aud):
            first_t=s0+int(aud[0])*hop/sr
            if first_t-ns0>0.015:
                cand_s0=first_t-0.012
                if ns1-cand_s0>=0.085:
                    ns0=cand_s0
        # Trailing edge (ONLY when linked into the next syllable)
        if next_linked:
            vo=find_voiced_onset(ns0,ns1,t,f0,sp,apow,sr)
            if vo is not None:
                v1=vo[1]
                if ns1-v1>0.025:
                    ix_t=np.flatnonzero((t>v1+0.015)&(t<ns1))
                    if len(ix_t)>=2:
                        mid_ap_t=np.clip(apow[ix_t][:,(fr>=300.)&(fr<=3000.)].mean(axis=1),0.,1.)
                        # Trim leaked unvoiced next-word consonant (e.g. trailing /s/ or aspiration)
                        if float(np.median(mid_ap_t))>=0.70:
                            cand_s1=min(ns1,v1+0.015)
                            if cand_s1-ns0>=0.085:
                                ns1=cand_s1
            # Also trim dead trailing decay below pk-16dB beyond 12ms
            aud_e=np.flatnonzero(db>=pk-16.0)
            if len(aud_e):
                last_t=s0+(int(aud_e[-1])+1)*hop/sr
                if ns1-last_t>0.020:
                    cand_s1=min(ns1,last_t+0.012)
                    if cand_s1-ns0>=0.085:
                        ns1=cand_s1
        out.append((ns0,ns1,tok))
    return out


def smooth_linked_transitions(notes,windows,grid,out,power,noise,dt,glide_ms=20.0):
    """Bridge sonorant boundaries smoothly with portamento and keep obstruent-linked vowel tails
    full right up to the consonant onset (without smearing unvoiced bursts)."""
    freqs=np.linspace(0.,22050.,power.shape[1])
    mid_mask=(freqs>=300.)&(freqs<=3000.)
    for k in range(1,len(notes)):
        if notes[k-1].get('join')=='rest':
            continue
        left_w,right_w=windows[k-1],windows[k]
        if right_w['start']-left_w['end']>0.015:
            continue
        pos=int(np.searchsorted(grid,right_w['start']-1e-10))
        left_i=int(np.searchsorted(grid,left_w['start']-1e-10))
        right_j=int(np.searchsorted(grid,right_w['end']-1e-10))
        left_len=pos-left_i
        right_len=right_j-pos
        if left_len<4 or right_len<4 or pos<=0 or pos>=len(out):
            continue
        sonorant=consonant(notes[k].get('char','')) in ('m','n','l','r','w','y','')
        if sonorant:
            connect(pos,left_len,right_len,out,power,noise,dt,glide_ms,True)
        else:
            # Keep previous syllable's voiced tail sung/full right up to the consonant attack
            w_tail=min(round(0.035/dt),left_len//2)
            if w_tail>=2:
                interior_end=max(left_i+2,pos-w_tail)
                int_v=out[left_i:interior_end]>0
                if np.any(int_v):
                    int_p=float(np.median(power[left_i:interior_end][int_v].sum(axis=1)))
                    if int_p>1e-12:
                        for idx_rel,q in enumerate(range(pos-w_tail,pos)):
                            if out[q]<=0:
                                continue
                            if float(noise[q,mid_mask].mean())>=0.65:
                                continue
                            qp=float(power[q].sum())
                            if qp>1e-12 and qp<int_p*0.251:  # >6dB below interior vowel
                                drop_db=10.0*np.log10(int_p/qp)
                                boost_db=min(5.0,max(0.0,drop_db-4.0))
                                ramp=(idx_rel+1)/w_tail
                                power[q]*=10.0**(boost_db*(0.4+0.6*ramp)/10.0)
            # Clean 2-frame (10ms) anti-click spectral blend strictly when both boundary frames are voiced
            w_b=min(2,left_len//2,right_len//2)
            if w_b>=1 and np.all(out[pos-w_b:pos+w_b]>0):
                if np.all(noise[pos-w_b:pos+w_b,mid_mask].mean(axis=1)<0.65):
                    sl=slice(pos-w_b,pos+w_b)
                    zz=np.log(np.maximum(power[sl],1e-15))
                    ll=np.vstack([zz[:w_b],np.repeat(zz[w_b-1:w_b],w_b,axis=0)])
                    rr=np.vstack([np.repeat(zz[w_b:w_b+1],w_b,axis=0),zz[w_b:]])
                    wt=np.linspace(0,1,2*w_b+2)[1:-1,None]
                    wt=wt*wt*(3-2*wt)
                    power[sl]=np.exp((1-wt)*ll+wt*rr)


def vocal_belting_polish(wave,sr,drive=0.22):
    """Add chest authority, upper-harmonic belting bite, and tight vocal compression
    without pumping silence/room noise."""
    if drive<=0 or len(wave)<64:
        return wave
    from scipy.signal import butter,sosfiltfilt
    d=float(np.clip(drive,0.0,1.0))
    x=wave.astype(np.float64,copy=False)
    # 1) High-pass at 105 Hz to clear sub-fundamental woolliness
    x=sosfiltfilt(butter(2,105.0,btype='highpass',fs=sr,output='sos'),x)
    # 2) Gentle low-mid mud cut (~-1.8 dB centered around 260 Hz)
    mud=sosfiltfilt(butter(2,[180.0,380.0],btype='bandpass',fs=sr,output='sos'),x)
    x=x-0.18*mud
    # 3) Parallel mid-high harmonic exciter / soft asymmetric saturation (adds H3-H8 bite)
    mid_hi=sosfiltfilt(butter(2,[750.0,4500.0],btype='bandpass',fs=sr,output='sos'),x)
    mh_act=mid_hi[np.abs(mid_hi)>1e-4]
    if len(mh_act)>=16:
        mh_rms=float(np.sqrt(np.mean(mh_act**2)+1e-12))
        norm_mh=np.clip(mid_hi/(mh_rms*2.0+1e-9),-3.0,3.0)
        sat=np.tanh(norm_mh*2.2+0.12)-np.tanh(0.12)
        sat=sosfiltfilt(butter(2,[1200.0,6500.0],btype='bandpass',fs=sr,output='sos'),sat)
        sat_act=sat[np.abs(x)>1e-4]
        if len(sat_act)>=16:
            sat_rms=float(np.sqrt(np.mean(sat_act**2)+1e-12))
            x_rms=float(np.sqrt(np.mean(x[np.abs(x)>1e-4]**2)+1e-12))
            x=x+d*sat*(x_rms/(sat_rms+1e-12))*0.55
    # 4) Tight soft-knee vocal compression (ratio 2.5:1, gated above silence floor)
    act=x[np.abs(x)>1e-4]
    if len(act)>=64:
        win=max(8,round(0.012*sr))
        cs=np.r_[0.0,np.cumsum(x*x)]
        # Centered 12ms RMS envelope
        half=win//2
        idx=np.arange(len(x))
        l=np.clip(idx-half,0,len(x))
        r=np.clip(idx+half,0,len(x))
        env_rms=np.sqrt((cs[r]-cs[l])/np.maximum(1,r-l)+1e-12)
        env_db=20.0*np.log10(env_rms+1e-12)
        act_db=env_db[np.abs(x)>1e-4]
        p80=float(np.percentile(act_db,80))
        thr=p80-4.0
        gate_lo=p80-28.0
        over=np.maximum(0.0,env_db-thr)
        # Smooth attack/release gain reduction (~2.5:1 ratio)
        gr_db=-over*(1.0-1.0/2.5)
        gr_db*=np.clip((env_db-gate_lo)/8.0,0.0,1.0)
        # 12ms smoothing prevents distortion
        gr_db=gaussian_filter1d(gr_db,max(1.0,0.010*sr/10.0)) if len(gr_db)>5000 else gr_db
        # Fast exact box-smoothing for sample-level smoothness
        k_rel=max(1,round(0.025*sr))
        cs_g=np.r_[0.0,np.cumsum(gr_db)]
        gr_s=(cs_g[np.clip(idx+k_rel//2,0,len(x))]-cs_g[np.clip(idx-k_rel//2,0,len(x))])/np.maximum(1,np.clip(idx+k_rel//2,0,len(x))-np.clip(idx-k_rel//2,0,len(x)))
        x=x*(10.0**(gr_s/20.0))
    return np.nan_to_num(x,nan=0.0,posinf=0.0,neginf=0.0).astype(wave.dtype,copy=False)


