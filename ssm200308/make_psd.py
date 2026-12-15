"""Noise spectra of SSM200308 for the real-data analysis (one detector per call).

Median Welch average of 128-s Tukey-windowed segments (0.4-s roll-off, stride 64 s, constant detrend, median-bias
correction). This method was chosen on held-out off-source segments only: among five candidate methods it gave the
smallest bias of the mean whitened power. Data: the three contiguous GWOSC O3b 4-kHz files of the detector around the
event (12288 s), high-passed as in the analysis (8th-order Butterworth at 15 Hz, zero phase) and auto-gated with gwpy
(the defaults of TimeSeries.gate). Only segments outside the analysis segment (with 16-s margins) and free of DATA,
CBC_CAT1 and CBC_CAT2 failures are used.
Usage: python make_psd.py OUTDIR DET [--crosscheck]
  DET is H1, L1 or V1. The GWOSC files (the event file and the files before and after it) are read from
  data/ssm200308/raw and data/ssm200308/raw_offsource of the package. --crosscheck compares the result with gwpy's own
  median Welch on the longest clean stretch.
Output: OUTDIR/<DET>_offsource_psd.txt (two columns: frequency, PSD; never overwritten) and an information JSON
OUTDIR/<DET>_offsource_psd_info.json. The run codes read the spectra as <DET>_offsource_psd.txt from their spectrum
folder.
"""
import sys, os, json, time, hashlib, numpy as np, h5py
from scipy.signal import butter, sosfiltfilt, get_window
from scipy.signal._spectral_py import _median_bias
G = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data', 'ssm200308', '')
out, det = sys.argv[1], sys.argv[2]; XCHECK = '--crosscheck' in sys.argv
TRIG = 1267725971.0234; DUR = 1024; FFTLEN = 128; START = round(TRIG + 2 - DUR); MARGIN = 16; ROLL = 0.4; OVL = 0.5; EDGE = 16; GATEKW = dict()
FILES = [G + 'raw_offsource/%s-%s_GWOSC_O3b_4KHZ_R1-1267720192-4096.hdf5' % (det[0], det), G + 'raw/%s-%s_GWOSC_O3b_4KHZ_R1-1267724288-4096.hdf5' % (det[0], det),
         G + 'raw_offsource/%s-%s_GWOSC_O3b_4KHZ_R1-1267728384-4096.hdf5' % (det[0], det)]
t0 = time.time(); xs, oks, x0s = [], [], []
for f in FILES:
    with h5py.File(f, 'r') as h:
        d = h['strain/Strain']; x0 = float(d.attrs['Xstart']); dt = float(d.attrs['Xspacing']); xs.append(d[:].astype(float)); x0s.append(x0)
        dq = h['quality/simple/DQmask'][:]; names = [n.decode() if isinstance(n, bytes) else n for n in h['quality/simple/DQShortnames'][:]]
        ok = np.ones(len(dq), bool)
        for nm in ('DATA', 'CBC_CAT1', 'CBC_CAT2'): ok &= ((dq >> names.index(nm)) & 1).astype(bool)
        oks.append(ok)
FS = round(1/dt); assert FS == 4096
for a, b, xa in zip(x0s[:-1], x0s[1:], xs[:-1]): assert abs(a + len(xa)/FS - b) < 1e-6, 'files not contiguous'
x = np.concatenate(xs); del xs; ok = np.concatenate(oks); T0 = int(x0s[0]); TEND = T0 + len(x)//FS
assert not np.isnan(x).any() and len(ok) == TEND - T0
sos = butter(8, 15.0, btype="highpass", fs=FS, output="sos"); x = sosfiltfilt(sos, x)
from gwpy.timeseries import TimeSeries as _TS
_t = time.time(); _ts = _TS(x, t0=T0, sample_rate=FS)
GATES = [[float(a), float(b)] for a, b in _ts.find_gates(tzero=1.0, threshold=50.0, cluster_window=0.5, whiten=True)]
x = _ts.mask(deadtime=[tuple(g) for g in GATES], const=0, tpad=0.5).value.copy(); del _ts
print(det, "autogating (gwpy find_gates + mask, tzero 1.0 s, tpad 0.5 s, threshold 50, cluster 0.5 s): %d gates in %.1f s: %s" % (len(GATES), time.time() - _t, GATES), flush=True)
print(det, 'loaded + high-passed %d s (%d..%d) in %.1f s; flagged seconds (DATA/CBC_CAT1/CBC_CAT2): %s' % (TEND - T0, T0, TEND, time.time() - t0,
      (np.where(~ok)[0] + T0).tolist()), flush=True)
usable = ok.copy(); usable[:EDGE] = False; usable[-EDGE:] = False
usable[START - MARGIN - T0: START + DUR + MARGIN - T0] = False
edges = np.diff(np.r_[0, usable.astype(int), 0]); s0 = [int(v) for v in np.where(edges == 1)[0] + T0]; s1 = [int(v) for v in np.where(edges == -1)[0] + T0]
L = FFTLEN; S = int(OVL*FFTLEN); segs = []
for a, b in zip(s0, s1):
    n = (b - a - L)//S + 1 if b - a >= L else 0
    if n <= 0: continue
    if b <= START: segs += [b - L - k*S for k in range(n)][::-1]
    else: segs += [a + k*S for k in range(n)]
segs = sorted(int(s) for s in segs)
for s in segs: assert usable[s - T0: s + L - T0].all() and (s + L <= START - MARGIN or s >= START + DUR + MARGIN)
N = L*FS; alpha = 2*ROLL/L; w = get_window(('tukey', alpha), N); scale = 2.0/(FS*np.sum(w**2))
pers = np.empty((len(segs), N//2 + 1))
for i, s in enumerate(segs):
    y = x[(s - T0)*FS:(s - T0 + L)*FS]; y = y - y.mean(); X = np.fft.rfft(y*w); p = (X.real**2 + X.imag**2)*scale; p[0] /= 2; p[-1] /= 2; pers[i] = p
P = np.median(pers, axis=0)/_median_bias(len(segs)); fr = np.arange(N//2 + 1)/L
print(det, 'stretches', list(zip(s0, s1)), '| %d segments of %d s, stride %d s, Tukey alpha %.6g (roll-off %.1f s); starts %s' % (len(segs), L, S, alpha, ROLL,
      segs), flush=True)
if XCHECK:
    from gwpy.timeseries import TimeSeries
    j = int(np.argmax([(b - a) if a >= START else 0 for a, b in zip(s0, s1)])); a, b = int(s0[j]), int(s1[j])
    ts = TimeSeries(x[(a - T0)*FS:(b - T0)*FS], t0=a, sample_rate=FS)
    pg = ts.psd(fftlength=L, overlap=OVL*L, window=('tukey', alpha), method='median').value
    ss = [a + k*S for k in range((b - a - L)//S + 1)]; idx = [segs.index(s) for s in ss]
    pm = np.median(pers[idx], axis=0)/_median_bias(len(idx)); r = pm[1:-1]/pg[1:-1]
    print(det, 'CROSSCHECK vs gwpy psd on stretch %d-%d (%d segments): max |own/gwpy - 1| = %.3e' % (a, b, len(idx), np.max(np.abs(r - 1))), flush=True)
fn = os.path.join(out, '%s_offsource_psd.txt' % det)
if os.path.exists(fn): sys.exit('ERROR: %s exists, not overwritten' % fn)
np.savetxt(fn, np.c_[fr, P])
info = dict(det=det, files=FILES, gps_span=[T0, TEND], analysis_segment=[START, START + DUR], excluded=[START - MARGIN, START + DUR + MARGIN], outer_edge_drop_s=EDGE,
            flagged_seconds=(np.where(~ok)[0] + T0).tolist(), dq_flags_required=['DATA', 'CBC_CAT1', 'CBC_CAT2'], stretches=list(zip(s0, s1)), autogates=GATES,
            n_segments=len(segs), segment_starts=segs, fftlength_s=L, overlap_s=S, window='tukey', tukey_alpha=alpha, tukey_roll_off_s=ROLL, average='median',
            median_bias=float(_median_bias(len(segs))), detrend='constant', highpass='butter(8, 15 Hz, highpass), sosfiltfilt, whole 12288-s series', df=1.0/L,
            n_rows=len(fr), sha256=hashlib.sha256(open(fn, 'rb').read()).hexdigest())
jn = os.path.join(out, '%s_offsource_psd_info.json' % det)
if not os.path.exists(jn): json.dump(info, open(jn, 'w'), indent=1)
print(det, 'wrote', fn, info['sha256'], '| total %.1f s' % (time.time() - t0), flush=True)
