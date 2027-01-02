#!/usr/bin/env python3
"""Analytic controls for cif_dgram_diff.py's bin reconstruction.

Every case here is a boundary that distinguishes one arithmetic order from another. They
exist because two of them were wrong in the first version of the probe, and neither showed
up on real data -- a threshold case is measure-zero in float, so only a fixture placed
deliberately on the boundary will catch it.

  KITE's pair           a comparator input of exactly 3.25 bins 0, but a coordinate
                        DISPLACEMENT of (3.25, 0, 0) bins 1, because the kernel computes
                        sqrt((double)sq + 1e-10) and sq is exactly 10.5625 in float.
  PLUMB's rounding      confidenceBinK takes `const float* beta`, so each COORDINATE is
                        rounded before subtracting. x of 15.123 and 18.373 bins 0 that way
                        and 1 if you subtract float64 values and cast the result.
  spacing               (dmax-dmin)/(bins-1), not linspace's (dmax-dmin)/(bins-2).
"""
import sys
import numpy as np

DMIN, DMAX, BINS = 3.25, 50.75, 40
THR = np.array([DMIN + k * ((DMAX - DMIN) / (BINS - 1)) for k in range(BINS - 1)])


def kbin(d):
    return int((d > THR).sum())


def kernel_distance(a, b):
    """Exactly what the probe does: round coordinates to float, then the kernel's sqrt."""
    X = np.asarray([a, b], dtype=np.float32)
    d = X[0] - X[1]
    sq = np.float32((d * d).sum(dtype=np.float32))
    return float(np.sqrt(np.float64(sq) + 1e-10))


CASES = []


def case(name, got, want, note):
    CASES.append((name, got, want, note))


# KITE's pair: the comparator input and the coordinate fixture bin DIFFERENTLY.
case("comparator 3.25", kbin(3.25), 0, "exactly on threshold 0, strict > gives bin 0")
d = kernel_distance([0.0, 0.0, 0.0], [3.25, 0.0, 0.0])
case("displacement (3.25,0,0)", kbin(d), 1, f"sqrt(10.5625+1e-10) = {d:.16f} > 3.25")

# PLUMB's rounding case: the order of rounding and subtraction changes the bin.
d = kernel_distance([15.123, 0.0, 0.0], [18.373, 0.0, 0.0])
case("x 15.123 vs 18.373", kbin(d), 0, f"inputs rounded first -> {d:.16f} < 3.25")
wrong = float(np.sqrt(np.float64(np.float32((18.373 - 15.123) ** 2)) + 1e-10))
case("  same, wrong order", kbin(wrong), 1, f"subtract float64 then cast -> {wrong:.16f}")

# Spacing and the ends.
case("spacing", round((DMAX - DMIN) / (BINS - 1), 6), 1.217949, "not linspace's /(bins-2)")
case("last threshold", round(float(THR[-1]), 6), 49.532051, "THR[38]")
case("d = 49.54", kbin(49.54), 39, "just past the last threshold")
case("d = 51.0", kbin(51.0), 39, "beyond dmax stays in the top bin, clamped")
case("d = 0.0", kbin(0.0), 0, "coincident atoms")

bad = 0
print(f"{'case':26s} {'got':>6} {'want':>6}   note")
for name, got, want, note in CASES:
    ok = got == want
    bad += not ok
    print(f"{name:26s} {got!s:>6} {want!s:>6}   {'' if ok else 'FAIL '}{note}")
print(f"\n{len(CASES) - bad}/{len(CASES)} pass")
sys.exit(1 if bad else 0)
