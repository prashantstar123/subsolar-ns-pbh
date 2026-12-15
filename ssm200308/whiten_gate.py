"""Whitening alarm of the SSM200308 analysis: whitened power of the analysed segment per detector and band.

The analysed 1024-s segment of each detector (GWOSC event file, 15-Hz high-pass, the glitch gates of the analysis if
switched on, Tukey window with a 0.4-s roll-off) is whitened with the given spectra, and its mean whitened power is
formed in the bands 25-40, 40-60, 60-100, 100-200, 200-500, 500-1000 and 1000-1600 Hz. Each value is compared with the
expected value and the width max(0.05, 3 sd) measured on held-out off-source segments (ssm200308/heldout/<DET>.json;
GATE_METHOD selects the spectrum method of these summaries, default the 128-s method).
Usage: python whiten_gate.py SEGMENT_START PSD_DIR [on|off]   (on, the default: the gates H1:514.0;L1:174.0,632.7)
Prints, per detector, NO ALARM or ALARM with every band value, and a final WHITENING ALARM line. An alarm is reported;
the analysis with the spectrum rescaled per band (ssm_like_checks.py l1scale) is then the sensitivity test. The
likelihood checks also use the band list and the functions of this file.
"""
import numpy as np, h5py, sys, os, time
from scipy.signal import butter, sosfiltfilt
from scipy.signal.windows import tukey
RAW = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data', 'ssm200308', 'raw')
T0 = 1267724288; DUR = 1024; FS = 4096.0
def series(det, start, gates):
    with h5py.File(os.path.join(RAW, '%s-%s_GWOSC_O3b_4KHZ_R1-%d-4096.hdf5' % (det[0], det, T0)), 'r') as h:
        d = h['strain/Strain']; x0 = float(d.attrs['Xstart']); dt = float(d.attrs['Xspacing']); i0 = int(round((start - 64 - x0)/dt)); i1 = int(round((start + DUR + 64 - x0)/dt)); x = d[i0:i1].astype(float)
    if np.isnan(x).any(): return None
    x = sosfiltfilt(butter(8, 15.0, btype='highpass', fs=1/dt, output='sos'), x); n0 = int(round(64/dt)); x = x[n0:n0 + int(DUR*FS)]
    t = np.arange(len(x))/FS
    for tc in gates:
        a = np.abs(t - tc); w = np.ones_like(x); w[a <= 1.0] = 0.0; m = (a > 1.0) & (a < 1.5); w[m] = 0.5*(1 - np.cos(np.pi*(a[m] - 1.0)/0.5)); x = x*w
    return x
def ratio(x, psd_file):
    w = tukey(len(x), alpha=2*0.4/DUR); wf = np.mean(w**2); d = np.fft.rfft(x*w)/FS; f = np.fft.rfftfreq(len(x), 1/FS)
    P = np.loadtxt(psd_file); S = np.interp(f, P[:, 0], P[:, 1]); r = 2*np.abs(d)**2/(S*DUR*wf); return f, r
bands = [(25, 40), (40, 60), (60, 100), (100, 200), (200, 500), (500, 1000), (1000, 1600)]
start, psd_dir = int(sys.argv[1]), sys.argv[2]; on = (len(sys.argv) < 4 or sys.argv[3] == 'on')
G = {'H1': [514.0], 'L1': [174.0, 632.7]} if on else {}
import json
HO = {d: json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'heldout', d + '.json')))['summary'][os.environ.get('GATE_METHOD', 'E')] for d in ('H1', 'L1', 'V1')}
ok_all = True
for det in ('H1', 'L1', 'V1'):
    x = series(det, start, G.get(det, []))
    f, r = ratio(x, os.path.join(psd_dir, det + '_offsource_psd.txt'))
    vals = [float(r[(f >= a) & (f < b)].mean()) for a, b in bands]; c = HO[det]['mean']; w = [max(0.05, 3*sd) for sd in HO[det]['sd']]
    flags = [abs(v - ci) <= wi for v, ci, wi in zip(vals, c, w)]; ok = all(flags); ok_all &= ok
    print(det, 'NO ALARM' if ok else 'ALARM', ' '.join('%d-%d Hz %.3f (expected %.3f +- %.3f)%s' % (a, b, v, ci, wi, '' if fl else ' <-') for (a, b), v, ci, wi, fl in zip(bands, vals, c, w, flags)))
print('WHITENING ALARM', 'NONE' if ok_all else 'RAISED (reported; sensitivity analysis with the spectrum rescaled per band)'); sys.exit(0)
