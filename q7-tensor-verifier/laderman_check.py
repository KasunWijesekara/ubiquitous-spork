#!/usr/bin/env python3
"""Run Laderman's rank-23 <3,3,3> decomposition two independent ways.

1. tensor identity: delegate to tensor_verify.py on laderman_3x3x3.json (exhaustive,
   exact over Q, all 729 components).
2. algorithm: interpret the same 23 terms as 23 scalar products of linear forms in the
   entries of A and B, accumulate into C through the output matrices, and compare to
   naive O(n^3) multiplication on random integer matrices (fixed seed, so a re-run is
   byte-identical).

Both must pass. The two checks fail differently on purpose: (1) is exhaustive but static,
(2) is a sample but runs the actual code path. A file that only satisfies one of them is
not a scheme.
"""
import json
import os
import random
import subprocess
import sys
from fractions import Fraction

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "laderman_3x3x3.json")
TRIALS = 200
SEED = 20261128


def parse_term(term):
    coeff, U, V, W = term
    def to_map(m):
        if isinstance(m, dict):
            return {tuple(int(x) for x in k.split(",")): Fraction(v) for k, v in m.items()}
        return {(i, j): Fraction(m[i][j]) for i in range(len(m)) for j in range(len(m[i])) if m[i][j]}
    return Fraction(coeff), to_map(U), to_map(V), to_map(W)


def dot(form, M):
    return sum(c * M[i][j] for (i, j), c in form.items())


def algo(terms, A, B):
    out = [[Fraction(0)] * 3 for _ in range(3)]
    for coeff, U, V, W in terms:
        p = coeff * dot(U, A) * dot(V, B)
        for (i, j), c in W.items():
            out[i][j] += p * c
    return out


def naive(A, B):
    return [[sum(A[i][k] * B[k][j] for k in range(3)) for j in range(3)] for i in range(3)]


def main():
    spec = json.load(open(DATA))
    terms = [parse_term(t) for t in spec["terms"]]
    assert (spec["n"], spec["m"], spec["p"]) == (3, 3, 3)
    print("data: %s  terms=%d (rank %d)" % (os.path.basename(DATA), len(terms), len(terms)),
          flush=True)

    # (1) exhaustive exact tensor identity, via the shared verifier
    rc = subprocess.call([sys.executable, os.path.join(HERE, "tensor_verify.py"),
                          "--check-file", DATA])
    if rc != 0:
        print("FAIL: tensor identity check rejected the data file")
        return 1

    # (2) algorithm-level cross-check against naive multiplication
    rng = random.Random(SEED)
    bad = 0
    for _ in range(TRIALS):
        A = [[rng.randint(-9, 9) for _ in range(3)] for _ in range(3)]
        B = [[rng.randint(-9, 9) for _ in range(3)] for _ in range(3)]
        if algo(terms, A, B) != naive(A, B):
            bad += 1
    print("algorithm cross-check: %d random 3x3 integer pairs (seed %d, entries -9..9), "
          "mismatches=%d" % (TRIALS, SEED, bad))
    print("worked example A=[[1,2,3],[4,5,6],[7,8,10]] B=[[2,0,1],[1,3,0],[0,1,4]]")
    A = [[1, 2, 3], [4, 5, 6], [7, 8, 10]]
    B = [[2, 0, 1], [1, 3, 0], [0, 1, 4]]
    got = [[int(x) for x in row] for row in algo(terms, A, B)]
    want = naive(A, B)
    print("  decomposition: %s" % (got,))
    print("  naive        : %s" % (want,))
    if bad or got != want:
        print("FAIL: Laderman rank-23: tensor identity ok but algorithm cross-check failed")
        return 1
    print("PASS: Laderman rank-23: 729-component exact identity + %d/%d algorithm "
          "cross-checks vs naive matmul" % (TRIALS - bad, TRIALS))
    return 0


if __name__ == "__main__":
    sys.exit(main())
