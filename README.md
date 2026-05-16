# RV-Sparse: CSR Matrix-Vector Multiply in C

Implements `sparse_multiply()`, a zero-allocation function that converts a dense matrix to **Compressed Sparse Row (CSR)** format and computes the matrix-vector product `y = A · x` in a single linear pass.

---

## Challenge Summary

> Implement `sparse_multiply()` that scans a row-major dense matrix `A`, extracts non-zero elements into CSR format using caller-provided buffers, and computes `y = A · x` — **with zero dynamic memory allocation**.

**Critical constraint:** No `malloc`, `calloc`, or any heap allocation inside the function. All memory is pre-allocated by the caller.

---

## CSR Format — Quick Reference

Compressed Sparse Row stores only non-zero elements using three arrays:

```
Dense matrix A (3×4):          CSR representation:
 0  5  0  0                    values      = [ 5, 3, 8, 4, 7 ]
 3  0  8  0       ──►          col_indices = [ 1, 0, 2, 1, 3 ]
 0  4  0  7                    row_ptrs    = [ 0, 1, 3, 5     ]
                                               ↑  ↑  ↑  ↑
                                              r0 r1 r2 sentinel
```

- `row_ptrs[i]` → start index of row `i` in `values[]` and `col_indices[]`
- `row_ptrs[rows]` → total non-zero count (sentinel)

---

## Implementation Approach

The function completes the task in **one linear pass** through `A`:

```
for each row i:
    row_ptrs[i] = nnz                  ← mark start of row in CSR
    dot = 0.0
    for each column j:
        if A[i*cols + j] != 0.0:
            values[nnz]      = A[i*cols+j]
            col_indices[nnz] = j
            nnz++
            dot += A[i*cols+j] * x[j]  ← accumulate simultaneously
    y[i] = dot

row_ptrs[rows] = nnz                   ← CSR sentinel
*out_nnz       = nnz
```

CSR construction and matrix-vector multiply happen **in the same loop** — no second pass needed, minimising memory accesses.

Stack usage is four scalars: `nnz`, `dot`, `i`, `j`. No heap allocation whatsoever.

---

## Function Signature

```c
void sparse_multiply(
    int rows,            // number of rows in A
    int cols,            // number of columns in A (= length of x)
    const double* A,     // dense input matrix, row-major [rows × cols]
    const double* x,     // input vector [cols]
    int*    out_nnz,     // OUTPUT: total non-zero count
    double* values,      // OUTPUT: CSR non-zero values    [capacity: rows*cols]
    int*    col_indices, // OUTPUT: CSR column indices      [capacity: rows*cols]
    int*    row_ptrs,    // OUTPUT: CSR row pointers        [capacity: rows+1]
    double* y            // OUTPUT: result vector y = A*x   [rows]
);
```

---

## Files

```
rv-sparse/
├── challenge.c   — Complete solution (implementation + test harness)
├── .gitignore    — Ignores compiled binaries
└── README.md     — This file
```

---

## Build & Run

### Prerequisites

| Requirement | Notes |
|---|---|
| GCC or Clang | Any modern version |
| Linux / macOS / WSL2 | Any POSIX system |

Install GCC if needed:

```bash
# Ubuntu / Debian
sudo apt install gcc

# Fedora / RHEL
sudo dnf install gcc

# macOS
xcode-select --install
```

### Compile

```bash
gcc -o run challenge.c -lm
```

### Run

```bash
./run
```

### Expected Output

```
Iter  0 [ 28x 29, density=0.08, nnz=  65]: PASS (Max error: 0.00e+00)
Iter  1 [ 12x 28, density=0.35, nnz= 119]: PASS (Max error: 0.00e+00)
...
Iter 99 [ 40x 43, density=0.36, nnz= 622]: PASS (Max error: 0.00e+00)

All tests passed! (100/100 iterations passed)
```

The test harness runs **100 randomised iterations** with matrices ranging from 5×5 to 45×45 at densities between 5% and 40%. All 100 pass with `Max error: 0.00e+00`.

---

## Design Decisions

**Single-pass algorithm** — CSR construction and the dot-product accumulation share the same nested loop. This avoids re-reading the CSR arrays for a separate multiply step and keeps cache usage tight.

**Exact zero test (`!= 0.0`)** — The harness generates non-zeros via `rand()` scaled to `[-10, 10]`; true floating-point zeros only appear where `calloc` initialised the buffer. A strict equality check is therefore correct. An epsilon threshold would risk silently dropping legitimately tiny non-zeros.

**Sentinel at `row_ptrs[rows]`** — Required by the CSR specification and expected by any downstream consumer. Set unconditionally after the outer loop completes.

**No heap allocation** — The function uses only four stack scalars (`nnz`, `dot`, `i`, `j`). Compatible with bare-metal and RISC-V M-mode environments where a heap allocator may not exist.

---

## Test Harness Details

The harness (provided as part of the challenge, unmodified) validates correctness by:

1. Computing a reference result `y_ref` using naïve O(rows·cols) dense multiplication
2. Comparing `y_user` (output of `sparse_multiply`) against `y_ref`
3. Applying a mixed tolerance: `tol = 1e-7 + 1e-7 × |y_ref[i]|`

Mixed absolute/relative tolerance handles both near-zero and large-magnitude results correctly.
