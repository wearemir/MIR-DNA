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
    # Downsample cheaply for analysis only.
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

def analyse(path):
    x,sr=_load(path); x=x[:int(sr*100)]
    # FFT on bounded signal keeps memory and CPU use predictable.
    n=min(len(x),int(sr*60)); seg=x[:n]
    spec=np.abs(np.fft.rfft(seg*np.hanning(n))); f=np.fft.rfftfreq(n,1/sr); power=spec**2
    total=power.sum()+1e-12
    bands=[]
    for lo,hi in ((25,150),(150,2000),(2000,min(10000,sr/2))):
        m=(f>=lo)&(f<hi); bands.append(float(power[m].sum()/total))
    # RMS envelope transient activity and low-band frame variation.
    frame=max(128,int(sr*.02)); count=len(x)//frame
    frames=x[:count*frame].reshape(count,frame)
    rms=np.sqrt(np.mean(frames**2,axis=1)+1e-12)
    flux=np.maximum(0,np.diff(rms))
    transient=float(np.mean(flux)/(np.mean(rms)+1e-9))
    sos=butter(4,150,fs=sr,output="sos")
    low=sosfilt(sos,x)
    lf=low[:count*frame].reshape(count,frame)
    lr=np.sqrt(np.mean(lf**2,axis=1)+1e-12)
    lowpulse=float(np.std(lr)/(np.mean(lr)+1e-9))
    brightness=float((f*spec).sum()/(spec.sum()+1e-12))
    return {"duration":len(x)/sr,"sample_rate":int(sr),"key":_key(x,sr),
            "low":bands[0],"mid":bands[1],"high":bands[2],
            "brightness":brightness,"transient":transient,"low_pulse":lowpulse}

def _save(path,y):
    y=np.asarray(y,dtype=np.float32); peak=float(np.max(np.abs(y))) if len(y) else 0
    if peak>0.98: y*=.98/peak
    sf.write(path,y,SR,subtype="PCM_24")

def _kick(i,d):
    rng=np.random.default_rng(110+i); t=np.arange(int(SR*(.48+.055*(i%6))))/SR
    start=95+12*(i%5)+d["brightness"]/1800
    end=42+3*(i%4); freq=end+(start-end)*np.exp(-t*(20+3*(i%4)))
    phase=2*np.pi*np.cumsum(freq)/SR
    body=np.sin(phase)*np.exp(-t*(5.5+.5*(i%5)))
    click=rng.normal(0,1,len(t))*np.exp(-t*115)*(.012+.012*d["transient"])
    drive=1.7+min(1.2,d["transient"]*5)+i*.08
    return np.tanh((body+click)*drive)

def _bass(i,d):
    t=np.arange(SR*2)/SR; f=41.2*2**((i%12)/12)
    saw=2*((f*t)%1)-1; sub=np.sin(2*np.pi*f*t)
    cutoff=np.clip(500+ d["brightness"]*.18 + i*130,350,6500)
    sos=butter(3,cutoff,fs=SR,output="sos")
    tone=sosfilt(sos,.72*sub+.28*saw)
    rate=1.5+(i%4)*.25
    gate=.24+.76*np.maximum(0,np.sin(2*np.pi*rate*t))**(1.1+.2*(i%3))
    return np.tanh(tone*gate*(1.8+d["low"]*3))*.75

def _synth(i,d):
    t=np.arange(int(SR*2.4))/SR; root=110*2**((i%12)/12)
    detune=1+(i-2)*.0015
    tone=np.sin(2*np.pi*root*t)+.38*np.sin(2*np.pi*root*2*t)+.2*np.sin(2*np.pi*root*3*detune*t)
    attack=np.minimum(1,t/.035); release=np.minimum(1,(2.4-t)/.3)
    env=attack*np.maximum(0,release)
    brightness=np.clip(d["brightness"]/6000,.15,1.5)
    return np.tanh(tone*env*(1.2+brightness+i*.08))*.28

def generate_pack(data,kinds,count,root):
    root.mkdir(parents=True,exist_ok=True); made=[]
    for kind in kinds:
        folder=root/kind.upper(); folder.mkdir(exist_ok=True)
        for i in range(count):
            y={"kick":_kick,"bass":_bass,"synth":_synth}[kind](i,data)
            p=folder/f"DNA_{kind.upper()}_{i+1:02d}.wav"; _save(p,y); made.append(p)
    return made
