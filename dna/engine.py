from __future__ import annotations
from pathlib import Path
import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfilt

SR=44100

def _load(path):
    x,sr=sf.read(path,dtype="float32",always_2d=True)
    if not len(x): raise ValueError("Audio file is empty.")
    x=x.mean(axis=1)
    if sr>22050:
        step=max(1,round(sr/22050)); x=x[::step]; sr=sr/step
    return x,float(sr)

def _key(x,sr):
    if len(x)<sr: return "Unknown"
    x=x[:int(sr*50)]; n=1<<int(np.ceil(np.log2(min(len(x),2**19))))
    spec=np.abs(np.fft.rfft(x*np.hanning(len(x)),n=n))
    f=np.fft.rfftfreq(n,1/sr); mask=(f>55)&(f<1500)
    f,spec=f[mask],spec[mask]
    if not len(f): return "Unknown"
    midi=np.rint(69+12*np.log2(f/440)).astype(int)
    chroma=np.bincount(midi%12,weights=spec,minlength=12)
    return ["C","C#","D","D#","E","F","F#","G","G#","A","A#","B"][int(chroma.argmax())]+" (rough)"

def analyse(path,start_seconds=0.0,end_seconds=None):
    x,sr=_load(path); full_duration=len(x)/sr
    a=max(0,int(start_seconds*sr)); b=len(x) if end_seconds is None else min(len(x),int(end_seconds*sr))
    if b<=a: raise ValueError("Select a valid section of the reference track.")
    x=x[a:b]
    n=len(x); seg=x
    spec=np.abs(np.fft.rfft(seg*np.hanning(n))); f=np.fft.rfftfreq(n,1/sr); power=spec**2
    total=power.sum()+1e-12; bands=[]
    for lo,hi in ((25,150),(150,2000),(2000,min(10000,sr/2))):
        m=(f>=lo)&(f<hi); bands.append(float(power[m].sum()/total))
    frame=max(128,int(sr*.02)); count=len(x)//frame
    frames=x[:count*frame].reshape(count,frame)
    rms=np.sqrt(np.mean(frames**2,axis=1)+1e-12); flux=np.maximum(0,np.diff(rms))
    transient=float(np.mean(flux)/(np.mean(rms)+1e-9))
    sos=butter(4,150,fs=sr,output="sos"); low=sosfilt(sos,x)
    lf=low[:count*frame].reshape(count,frame)
    lr=np.sqrt(np.mean(lf**2,axis=1)+1e-12)
    lowpulse=float(np.std(lr)/(np.mean(lr)+1e-9))
    brightness=float((f*spec).sum()/(spec.sum()+1e-12))
    return {"duration":n/sr,"sample_rate":int(sr),"key":_key(x,sr),
            "low":bands[0],"mid":bands[1],"high":bands[2],"brightness":brightness,
            "transient":transient,"low_pulse":lowpulse,
            "selection_start":a/sr,"selection_end":b/sr,"full_duration":full_duration}

def _save(path,y):
    y=np.asarray(y,dtype=np.float32); peak=float(np.max(np.abs(y))) if len(y) else 0
    if peak>0.98: y*=.98/peak
    sf.write(path,y,SR,subtype="PCM_24")

def _kick(i,d):
    rng=np.random.default_rng(110+i); t=np.arange(int(SR*(.48+.055*(i%6))))/SR
    start=95+12*(i%5)+d["brightness"]/1800; end=42+3*(i%4)
    freq=end+(start-end)*np.exp(-t*(20+3*(i%4)))
    phase=2*np.pi*np.cumsum(freq)/SR
    body=np.sin(phase)*np.exp(-t*(5.5+.5*(i%5)))
    click=rng.normal(0,1,len(t))*np.exp(-t*115)*(.012+.012*d["transient"])
    drive=1.7+min(1.2,d["transient"]*5)+i*.08
    return np.tanh((body+click)*drive)

def _bass(i,d):
    t=np.arange(SR*2)/SR; f=41.2*2**((i%12)/12)
    saw=2*((f*t)%1)-1; sub=np.sin(2*np.pi*f*t)
    cutoff=np.clip(500+d["brightness"]*.18+i*130,350,6500)
    tone=sosfilt(butter(3,cutoff,fs=SR,output="sos"),.72*sub+.28*saw)
    rate=1.5+(i%4)*.25; gate=.24+.76*np.maximum(0,np.sin(2*np.pi*rate*t))**(1.1+.2*(i%3))
    return np.tanh(tone*gate*(1.8+d["low"]*3))*.75

def _synth(i,d):
    t=np.arange(int(SR*2.4))/SR; root=110*2**((i%12)/12); detune=1+(i-2)*.0015
    tone=np.sin(2*np.pi*root*t)+.38*np.sin(2*np.pi*root*2*t)+.2*np.sin(2*np.pi*root*3*detune*t)
    env=np.minimum(1,t/.035)*np.maximum(0,np.minimum(1,(2.4-t)/.3))
    brightness=np.clip(d["brightness"]/6000,.15,1.5)
    return np.tanh(tone*env*(1.2+brightness+i*.08))*.28

def _fingerprint(y):
    y=np.asarray(y,dtype=np.float32)
    n=len(y); spec=np.abs(np.fft.rfft(y*np.hanning(n)))
    f=np.fft.rfftfreq(n,1/SR); total=spec.sum()+1e-12
    bands=[]
    for lo,hi in ((25,150),(150,2000),(2000,10000)):
        m=(f>=lo)&(f<hi); bands.append(float(spec[m].sum()/total))
    centroid=float((f*spec).sum()/total)/10000
    frame=max(128,int(SR*.02)); count=max(1,n//frame)
    rms=np.sqrt(np.mean(y[:count*frame].reshape(count,frame)**2,axis=1)+1e-12)
    crest=float(np.sqrt(np.mean(y*y)+1e-12)/(np.max(np.abs(y))+1e-9))
    attack=float(np.max(np.diff(rms,prepend=0))/(np.max(rms)+1e-9))
    decay=float(np.mean(rms[max(1,count//2):])/(np.mean(rms[:max(1,count//2)])+1e-9))
    return np.asarray([*bands,centroid,crest,attack,decay],dtype=np.float32)

def generate_pack(data,kinds,count,root):
    root.mkdir(parents=True,exist_ok=True); made=[]
    # Compare generated candidates against broad spectral and envelope traits
    # extracted from the selected reference section. Ranking is heuristic.
    target=np.asarray(data.get("fingerprint") or [
        data["low"],data["mid"],data["high"],data["brightness"]/10000,
        .35,data["transient"],data["low_pulse"]],dtype=np.float32)
    weights=np.asarray([1.4,1.0,1.1,.8,.55,.65,.65],dtype=np.float32)
    for kind in kinds:
        folder=root/kind.upper(); folder.mkdir(exist_ok=True)
        candidates=[]
        for i in range(max(count*4,count)):
            y={"kick":_kick,"bass":_bass,"synth":_synth}[kind](i,data)
            score=float(np.sqrt(np.mean((( _fingerprint(y)-target)*weights)**2)))
            candidates.append((score,y))
        candidates.sort(key=lambda item:item[0])
        for rank,(score,y) in enumerate(candidates[:count],1):
            p=folder/f"DNA_{kind.upper()}_{rank:02d}_MATCH{max(0,100-score*100):02.0f}.wav"
            _save(p,y); made.append(p)
    return made
