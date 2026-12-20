from pathlib import Path
import json, math, re
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly, butter, sosfilt, stft, istft
from scipy.ndimage import median_filter

NOTES = ["C","C#","D","D#","E","F","F#","G","G#","A","A#","B"]

def load_audio(path, target_sr=22050, max_seconds=180):
    x, sr = sf.read(path, always_2d=True, dtype="float32")
    x = x.mean(axis=1)[:int(max_seconds * sr)]
    if sr != target_sr:
        g = math.gcd(sr, target_sr)
        x = resample_poly(x, target_sr // g, sr // g).astype(np.float32)
        sr = target_sr
    if len(x) < sr:
        raise ValueError("Reference audio is too short (minimum 1 second).")
    return x, sr

def _hpss_proxy(x, sr):
    # Lightweight STFT median-mask decomposition. This is a harmonic/percussive
    # proxy, not a learned stem separator and not a kick/bass/synth stem export.
    f, t, z = stft(x, sr, nperseg=2048, noverlap=1536, boundary="zeros")
    mag = np.abs(z)
    hm = median_filter(mag, size=(1, 17))
    pm = median_filter(mag, size=(17, 1))
    hmask = hm**2 / (hm**2 + pm**2 + 1e-10)
    pmask = pm**2 / (hm**2 + pm**2 + 1e-10)
    _, hp = istft(z * hmask, sr, nperseg=2048, noverlap=1536)
    _, pp = istft(z * pmask, sr, nperseg=2048, noverlap=1536)
    return hp[:len(x)], pp[:len(x)]

def _band_rms(x, sr, lo, hi):
    sos = butter(3, [lo/(sr/2), min(hi/(sr/2), .98)], btype="bandpass", output="sos")
    y = sosfilt(sos, x)
    return float(np.sqrt(np.mean(y*y) + 1e-12))

def _onset_strength(x, sr):
    hop = 256
    usable = len(x) // hop * hop
    env = np.mean(np.abs(x[:usable].reshape(-1, hop)), axis=1)
    return np.maximum(0, np.diff(env, prepend=env[0]))

def estimate_bpm(x, sr):
    onset = _onset_strength(x, sr)
    onset -= onset.mean()
    corr = np.correlate(onset, onset, mode="full")[len(onset)-1:]
    frame_rate = sr / 256
    candidates = []
    for bpm in range(110, 141):
        lag = round(frame_rate * 60 / bpm)
        if 0 < lag < len(corr):
            candidates.append((corr[lag], bpm))
    return int(max(candidates)[1]) if candidates else 128

def analyse_reference(path):
    x, sr = load_audio(path)
    x = x[:min(len(x), sr * 90)]
    harmonic, percussive = _hpss_proxy(x, sr)
    transient = _onset_strength(percussive, sr)
    peak = float(np.percentile(transient, 99)) if len(transient) else 0.0
    activity = float(np.mean(transient > max(peak * .12, 1e-7))) if peak else 0.0
    low = _band_rms(x, sr, 30, 150)
    sub = _band_rms(x, sr, 30, 75)
    low_mid = _band_rms(x, sr, 75, 180)
    mid = _band_rms(harmonic, sr, 180, 2000)
    high = _band_rms(harmonic, sr, 2000, 10000)
    frame = 4096
    cents = []
    for i in range(0, max(0, len(harmonic)-frame), frame):
        chunk = harmonic[i:i+frame] * np.hanning(frame)
        spec = np.abs(np.fft.rfft(chunk))
        freq = np.fft.rfftfreq(frame, 1/sr)
        cents.append(float((freq*spec).sum()/(spec.sum()+1e-9)))
    fft = np.abs(np.fft.rfft(harmonic * np.hanning(len(harmonic))))
    freq = np.fft.rfftfreq(len(harmonic), 1/sr)
    mask = (freq > 45) & (freq < 2000)
    midi = np.rint(69 + 12*np.log2(freq[mask]/440)).astype(int)
    chroma = np.array([fft[mask][midi % 12 == i].sum() for i in range(12)])
    key = NOTES[int(chroma.argmax())]
    return {
        "duration": len(x)/sr, "sample_rate": sr, "bpm": estimate_bpm(x, sr),
        "key": key, "brightness_hz": float(np.mean(cents)) if cents else 0.0,
        "kick_transient_activity": activity, "low_rms": low, "sub_rms": sub,
        "low_mid_rms": low_mid, "harmonic_mid_rms": mid, "harmonic_high_rms": high,
        "analysis_note": "Band and harmonic/percussive proxy measurements from the full mix; not isolated stems."
    }

def write_wav(path, audio, sr=44100):
    audio = np.asarray(audio, dtype=np.float32)
    audio = audio / (np.max(np.abs(audio)) + 1e-9) * .94
    sf.write(str(path), audio, sr, subtype="PCM_16")

def make_kick(sr, variant, transient_level=.5, low_weight=.5):
    n = int(sr * (.48 + .07*(variant % 5)))
    t = np.arange(n)/sr
    starts = [155,132,178,118,145]
    ends = [42,48,39,52,44]
    start, end = starts[variant%5], ends[variant%5]
    freq = end + (start-end)*np.exp(-t*(20+variant*2))
    phase = 2*np.pi*np.cumsum(freq)/sr
    body = np.sin(phase)*np.exp(-t*(6.5-low_weight*1.8))
    rng = np.random.default_rng(700+variant)
    click = rng.normal(0,1,n)*np.exp(-t*(110+transient_level*130))*(.04+transient_level*.15)
    return np.tanh((body*(.8+low_weight*.7)+click)*1.7)

def make_bass(sr, bpm, key, variant, cutoff_hz, sub_weight):
    root = NOTES.index(key)
    base = 43.65*2**(root/12)
    beat = 60/bpm
    length = int(sr*beat*16)
    out = np.zeros(length, dtype=np.float32)
    patterns = [
        [(0,.68,0),(.75,.30,7),(1.5,.38,12),(2.25,.30,7),(3,.45,3)],
        [(0,.52,0),(.5,.25,0),(1.25,.34,7),(2,.5,12),(3.25,.32,7)],
        [(0,.72,0),(1.5,.35,12),(2.25,.30,7),(2.75,.25,3),(3.5,.3,7)],
        [(0,.6,0),(.875,.25,7),(1.75,.28,12),(2.5,.4,7),(3.25,.25,3)],
        [(0,.8,0),(1.25,.32,7),(2.5,.42,12),(3.25,.28,7)]
    ]
    for bar in range(4):
        for pos, dur, interval in patterns[variant%5]:
            start = int((bar*4+pos)*beat*sr)
            count = min(int(dur*beat*sr), length-start)
            if count <= 0: continue
            t = np.arange(count)/sr
            f = base*2**(interval/12)
            ph = 2*np.pi*f*t
            tone = np.sin(ph)+.25*np.sin(2*ph)+.08*np.sin(3*ph)
            out[start:start+count] += tone*np.exp(-t*(5.5+variant*.35))*(.25+sub_weight*.28)
    cutoff_hz = int(np.clip(cutoff_hz, 100, 16000))
    out = sosfilt(butter(4, cutoff_hz/(sr/2), btype="lowpass", output="sos"), out)
    return np.tanh(out*1.8)

def make_synth(sr, key, variant, brightness):
    base = 110*2**(NOTES.index(key)/12)
    n = sr*4
    t = np.arange(n)/sr
    ratios = [1,1.5,2,1.25,1.75]
    f = base*ratios[variant%5]
    detune = 1.002 + (variant%5)*.003
    raw = np.sin(2*np.pi*f*t)+.45*np.sin(2*np.pi*f*detune*t)+.18*np.sin(4*np.pi*f*t)
    lfo = .65+.35*np.sin(2*np.pi*(.08+.02*variant)*t)
    env = np.minimum(1,t/.08)*np.exp(-t*(.38+.1*variant))
    cutoff = int(np.clip(brightness*1.8, 700, 9000))
    raw = sosfilt(butter(2, cutoff/(sr/2), btype="lowpass", output="sos"), raw*lfo*env*.3)
    return np.tanh(raw*1.6)

def create_sound_pack(data, reference, out_root, selected, count, bpm, key, bass_cutoff=3500):
    stem = re.sub(r"[^A-Za-z0-9_-]+", "_", Path(reference).stem)[:36]
    folder = Path(out_root)/f"{stem}_MIR_DNA"
    folder.mkdir(parents=True, exist_ok=True)
    sr = 44100
    manifest = {"app":"MIR DNA","version":"0.5.0","reference":Path(reference).name,
                "analysis":data,"bpm":bpm,"key":key,"bass_cutoff_hz":bass_cutoff,"sounds":[]}
    transient = float(np.clip(data.get("kick_transient_activity", .4)*8, .15, 1))
    sub_weight = float(np.clip(data.get("sub_rms", .1)/(data.get("low_rms", .1)+1e-9), .1, .95))
    brightness = data.get("brightness_hz", 2500)
    for category in selected:
        sub = folder/category.upper()
        sub.mkdir(exist_ok=True)
        for i in range(count):
            if category == "kick":
                audio = make_kick(sr, i, transient, sub_weight)
            elif category == "bass":
                audio = make_bass(sr, bpm, key, i, bass_cutoff, sub_weight)
            else:
                audio = make_synth(sr, key, i, brightness)
            name = f"{category.capitalize()}_DNA_{i+1:02d}.wav"
            write_wav(sub/name, audio, sr)
            manifest["sounds"].append(str(Path(category.upper())/name))
    (folder/"MIR_DNA_Report.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (folder/"README.txt").write_text(
        "MIR DNA v0.5\nOriginal kick, bass and synth variations guided by full-mix analysis.\n"
        "Analysis uses harmonic/percussive and frequency-band proxies; it does not provide isolated stems.\n"
        "Import exported WAV files into FL Studio.\n", encoding="utf-8")
    return folder
