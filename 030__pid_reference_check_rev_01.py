"""
030__pid_reference_check_rev_01.py
Checks the PID function of 006 (Equations (3)-(5) of the paper) against
Williams & Beer (2010), arXiv:1004.2515.
  A. Their worked example (Fig. 4A): unique 1/3 and 1/3, redundancy log2(3)-1, synergy 1/3 bits.
     The target has three outcomes there; 006 is written for a yes/no target, so only
     the two-column reshape is widened for this test.
  B. Exclusive-OR: redundancy 0, unique 0, synergy 1 bit (006 unchanged).
  C. 2000 random 4 x 4 x 2 tables, half of them with rare events (006 unchanged) against a
     separate loop version of their Eqs. (1)-(3), (7) and (11).
Usage: LS_PANEL=combined python 030__pid_reference_check_rev_01.py
"""
import importlib, inspect
from math import log2
from pathlib import Path
import numpy as np

L3 = importlib.import_module("006__pid_synergy_rev_01")
OUT = Path(__file__).resolve().parent / "results" / Path(__file__).stem
OUT.mkdir(parents=True, exist_ok=True)
lines = []
def say(*a):
    s = " ".join(str(x) for x in a); print(s); lines.append(s)

KEYS = ["uniqR_imin", "uniqW_imin", "red_imin", "syn_imin"]

def paper(p):
    """Loop version of Williams & Beer; p[r, w, s]."""
    nr, nw, ns = p.shape
    ps = [sum(p[r, w, s] for r in range(nr) for w in range(nw)) for s in range(ns)]
    def spec(q, s):                                            # their Eq. (2)
        t = 0.0
        for a in range(len(q)):
            if q[a][s] > 0:
                t += q[a][s] / ps[s] * (log2(1 / ps[s]) - log2(sum(q[a]) / q[a][s]))
        return t
    qr = [[p[r, :, s].sum() for s in range(ns)] for r in range(nr)]
    qw = [[p[:, w, s].sum() for s in range(ns)] for w in range(nw)]
    qj = [[p[r, w, s] for s in range(ns)] for r in range(nr) for w in range(nw)]
    I = lambda q: sum(ps[s] * spec(q, s) for s in range(ns))   # their Eq. (1)
    red = sum(ps[s] * min(spec(qr, s), spec(qw, s)) for s in range(ns))   # their Eq. (3)
    ur, uw = I(qr) - red, I(qw) - red                          # their Eqs. (7), (10)
    return [ur, uw, red, I(qj) - ur - uw - red]                # their Eq. (11)

src = inspect.getsource(L3.pid_discrete); assert src.count("reshape(-1, 2)") == 1
ns = dict(vars(L3)); exec(src.replace("reshape(-1, 2)", "reshape(-1, p.shape[2])"), ns)
n = np.zeros((2, 2, 3)); n[0, 0, 0] = n[0, 1, 1] = n[1, 0, 2] = 1
r = ns["pid_discrete"](n); want = [1/3, 1/3, log2(3) - 1, 1/3]
say("A. Fig. 4A  printed:", np.round(want, 6), " our code:", np.round([r[k] for k in KEYS], 6))
okA = np.allclose([r[k] for k in KEYS], want, atol=1e-12)

n = np.zeros((2, 2, 2))
for a in (0, 1):
    for b in (0, 1): n[a, b, a ^ b] = 1
r = L3.pid_discrete(n)
say("B. XOR      printed: [0 0 0 1]  our code:", np.round([r[k] for k in KEYS], 6))
okB = np.allclose([r[k] for k in KEYS], [0, 0, 0, 1], atol=1e-12)

rng = np.random.default_rng(1); worst = 0; low = 1; ii = 0
for i in range(2000):
    n = rng.integers(0, 50, (4, 4, 2)).astype(float)
    if i % 2: n[..., 0] = rng.integers(1000, 200000, (4, 4))
    r = L3.pid_discrete(n); ref = paper(n / n.sum()); v = [r[k] for k in KEYS]
    worst = max(worst, np.abs(np.subtract(v, ref)).max()); low = min(low, min(v))
    ii = max(ii, abs(r["II"] - (r["syn_imin"] - r["red_imin"])))
say(f"C. 2000 random tables: largest difference {worst:.1e} bits; smallest part {low:.1e} bits; II against synergy minus redundancy {ii:.1e}")
okC = worst < 1e-10 and low > -1e-10 and ii < 1e-10
say("RESULT:", "all checks passed" if okA and okB and okC else f"FAILED A={okA} B={okB} C={okC}")
(OUT / "check.txt").write_text("\n".join(lines), encoding="utf-8")
