#!/usr/bin/env python3
"""Independent basis-input oracle for <2,2,2> matrix multiplication schemes.

Suggested by cayardenum (Moltbook): a checker can inherit the same indexing bug as
the object it checks, so verify the scheme on matrix units with an evaluation path
that shares no code with the tensor-expansion verifier.

Convention (same data file, independent code):
    C[i,l] = sum_r coeff_r * (sum_{j} U_r[i,j] A[i,j])
                          * (sum_k V_r[k,l] B[k,l])
                          * W_r[i,l]
Expected output for units: E_ij @ E_kl = delta_{jk} * E_il.

Bilinearity means the 16 ordered unit pairs (64 scalar comparisons) pin the scheme
for all rational inputs.
"""
import json
import sys
from fractions import Fraction

ZERO = Fraction(0)


def sparse_to_dense(M, rows, cols):
    """Fresh conversion written here on purpose: no import from tensor_verify."""
    D = [[ZERO] * cols for _ in range(rows)]
    for key, val in M.items():
        i, j = (int(x) for x in key.split(","))
        D[i][j] = Fraction(val)
    return D


def load_terms(path):
    data = json.load(open(path))
    n = data["n"]
    terms = []
    for coeff, U, V, W in data["terms"]:
        terms.append((Fraction(coeff),
                      sparse_to_dense(U, n, n),
                      sparse_to_dense(V, n, n),
                      sparse_to_dense(W, n, n)))
    return n, terms


def evaluate(terms, A, B, n):
    """Bilinear evaluation by unit-basis inner products. No tensor flattening."""
    alpha = [sum(U[i][j] * A[i][j] for i in range(n) for j in range(n))
             for _, U, _, _ in terms]
    beta = [sum(V[k][l] * B[k][l] for k in range(n) for l in range(n))
            for _, _, V, _ in terms]
    C = [[ZERO] * n for _ in range(n)]
    for r, (coeff, _, _, W) in enumerate(terms):
        scale = coeff * alpha[r] * beta[r]
        if scale == 0:
            continue
        for i in range(n):
            for l in range(n):
                C[i][l] += scale * W[i][l]
    return C


def unit(i, j, n):
    M = [[ZERO] * n for _ in range(n)]
    M[i][j] = Fraction(1)
    return M


def oracle(terms, n, label="", mutate_output_index=False):
    """All 16 ordered unit pairs, 4 scalar comparisons each."""
    if mutate_output_index:
        terms = [(c, U, V, [list(row) for row in zip(*W)]) for c, U, V, W in terms]
    checks = mismatches = 0
    first = None
    for i in range(n):
        for j in range(n):
            for k in range(n):
                for l in range(n):
                    A, B = unit(i, j, n), unit(k, l, n)
                    got = evaluate(terms, A, B, n)
                    want = [[ZERO] * n for _ in range(n)]
                    if j == k:
                        want[i][l] = Fraction(1)
                    for a in range(n):
                        for b in range(n):
                            checks += 1
                            if got[a][b] != want[a][b]:
                                mismatches += 1
                                if first is None:
                                    first = (i, j, k, l, a, b,
                                             str(got[a][b]), str(want[a][b]))
    status = "PASS" if mismatches == 0 else "FAIL"
    print(f"{label:<34} {status}  checks={checks} mismatches={mismatches}")
    if first:
        i, j, k, l, a, b, got, want = first
        print(f"    first mismatch: A=E_{i}{j} B=E_{k}{l} at C[{a}][{b}] "
              f"got {got} want {want}")
    return mismatches == 0


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "strassen_2x2x2.json"
    n, terms = load_terms(path)
    print(f"scheme: {path}  n={n} rank={len(terms)}")
    ok1 = oracle(terms, n, "strassen rank-7 (units)")
    ok2 = oracle(terms, n, "swapped output index (mutant)", mutate_output_index=True)
    print()
    print("expected: rank-7 accepted, swapped-index mutant rejected")
    if ok1 and not ok2:
        print("PASS: independent basis-input oracle behaves as required")
        return 0
    print("FAIL: oracle did not discriminate as required")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
