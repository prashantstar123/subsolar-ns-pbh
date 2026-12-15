"""Noise spectra of the nine real-noise windows of the SSM200308 noise test (one detector per call).

Same method as make_psd.py (median Welch of 128-s Tukey-windowed segments with a 0.4-s roll-off, stride 64 s, 15-Hz
high-pass, gwpy auto-gating), for each usable window listed in noise_test/rn_windows.json. For each window the segments
lie outside the window and outside the on-source segment (16-s margins), are free of DATA, CBC_CAT1 and CBC_CAT2
failures, and come from the whole 12288-s span of the three GWOSC files (read from data/ssm200308/raw and
data/ssm200308/raw_offsource of the package).
Usage: python make_window_psd.py OUTDIR DET
Output: one folder per window, named by its GPS start time, inside a subfolder of OUTDIR, each with
<DET>_offsource_psd.txt (never overwritten), and an information JSON per detector. The noise test checks every window
spectrum against its expected checksum (SSM_NT_PSD_SUMS).
"""
import sys, os, json, time, hashlib, numpy as np, h5py
from scipy.signal import butter, sosfiltfilt, get_window
from scipy.signal._spectral_py import _median_bias
from gwpy.timeseries import TimeSeries
G = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data', 'ssm200308', '')
out, det = sys.argv[1], sys.argv[2]
DUR = 1024; ON0, ON1 = 1267724949, 1267725973; MARGIN = 16; ROLL = 0.4; EDGE = 16; L = 128; S = 64
W = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'rn_windows.json')))['windows']; WIN = sorted(int(k) for k, w in W.items() if w['dq_ok'] and not w['onsource'])
FILES = [G + 'raw_offsource/%s-%s_GWOSC_O3b_4KHZ_R1-1267720192-4096.hdf5' % (det[0], det), G + 'raw/%s-%s_GWOSC_O3b_4KHZ_R1-1267724288-4096.hdf5' % (det[0], det),
         G + 'raw_offsource/%s-%s_GWOSC_O3b_4KHZ_R1-1267728384-4096.hdf5' % (det[0], det)]
t0c = time.time(); xs, oks, x0s = [], [], []
for f in FILES:
    with h5py.File(f, 'r') as h:
        d = h['strain/Strain']; x0s.append(float(d.attrs['Xstart'])); FS = round(1/float(d.attrs['Xspacing'])); xs.append(d[:].astype(float))
        dq = h['quality/simple/DQmask'][:]; names = [n.decode() if isinstance(n, bytes) else n for n in h['quality/simple/DQShortnames'][:]]
        ok = np.ones(len(dq), bool)
        for nm in ('DATA', 'CBC_CAT1', 'CBC_CAT2'): ok &= ((dq >> names.index(nm)) & 1).astype(bool)
        oks.append(ok)
for a, b, xa in zip(x0s[:-1], x0s[1:], xs[:-1]): assert abs(a + len(xa)/FS - b) < 1e-6
x = np.concatenate(xs); del xs; ok = np.concatenate(oks); T0 = int(x0s[0]); assert FS == 4096 and not np.isnan(x).any()
x = sosfiltfilt(butter(8, 15.0, btype='highpass', fs=FS, output='sos'), x)
ts = TimeSeries(x, t0=T0, sample_rate=FS); GATES = [[float(a), float(b)] for a, b in ts.find_gates(tzero=1.0, threshold=50.0, cluster_window=0.5, whiten=True)]
x = ts.mask(deadtime=[tuple(g) for g in GATES], const=0, tpad=0.5).value.copy(); del ts
print(det, 'loaded, high-passed, %d autogates, %.1f s; windows %s' % (len(GATES), time.time() - t0c, WIN), flush=True)
N = L*FS; w = get_window(('tukey', 2*ROLL/L), N); scale = 2.0/(FS*np.sum(w**2)); fr = np.arange(N//2 + 1)/L
info = dict(det=det, gates=GATES, windows={}, fftlength_s=L, stride_s=S, tukey_roll_off_s=ROLL, method='E (128-s segments, held-out choice)')
for t0 in WIN:
    usable = ok.copy(); usable[:EDGE] = False; usable[-EDGE:] = False
    usable[t0 - MARGIN - T0: t0 + DUR + MARGIN - T0] = False; usable[ON0 - MARGIN - T0: ON1 + MARGIN - T0] = False
    e = np.diff(np.r_[0, usable.astype(int), 0]); s0 = [int(v) for v in np.where(e == 1)[0] + T0]; s1 = [int(v) for v in np.where(e == -1)[0] + T0]; segs = []
    for a, b in zip(s0, s1):
        n = (b - a - L)//S + 1 if b - a >= L else 0
        if n <= 0: continue
        segs += ([b - L - k*S for k in range(n)] if b <= t0 else [a + k*S for k in range(n)])
    segs = sorted(int(s) for s in segs)
    for s in segs: assert usable[s - T0: s + L - T0].all()
    pers = np.empty((len(segs), N//2 + 1))
    for i, s in enumerate(segs):
        y = x[(s - T0)*FS:(s - T0 + L)*FS]; y = y - y.mean(); X = np.fft.rfft(y*w); p = (X.real**2 + X.imag**2)*scale; p[0] /= 2; p[-1] /= 2; pers[i] = p
    P = np.median(pers, axis=0)/_median_bias(len(segs)); del pers
    od = os.path.join(out, 'window_psd', str(t0)); os.makedirs(od, exist_ok=True); fn = os.path.join(od, '%s_offsource_psd.txt' % det)
    if os.path.exists(fn): sys.exit('ERROR: %s exists' % fn)
    np.savetxt(fn, np.c_[fr, P]); sh = hashlib.sha256(open(fn, 'rb').read()).hexdigest()
    info['windows'][str(t0)] = dict(n_segments=len(segs), segment_starts=segs, stretches=list(zip(s0, s1)), file=fn, sha256=sh)
    print(det, t0, '%d segments' % len(segs), segs, sh[:16], '%.1f s' % (time.time() - t0c), flush=True)
jn = os.path.join(out, 'window_psd_%s_info.json' % det)
if not os.path.exists(jn): json.dump(info, open(jn, 'w'), indent=1)
print(det, 'done %.1f s' % (time.time() - t0c), flush=True)
