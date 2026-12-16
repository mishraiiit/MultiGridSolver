# GPU AGMG: review and verdict

Scope: `src/GPU_CUDAC++` only. Reference: Notay's nonsymmetric AGMG paper (`docs/AGMG_For_Convection_Diffusion.pdf`), Algorithms 4.1 to 4.3.

## Verdict

**The parallelisation idea is good. The project as it stands does not yet show a faster solver.**

- **Good:** pairing nodes level by level along a BFS is a neat way to parallelise a greedy, sequential algorithm. Nodes in one level never pair with each other, so one compare-and-swap is enough to avoid conflicts. After the fixes below, the aggregates match the serial code's convergence on the matrices tested.
- **Weak, scaling:** the number of levels grows with the grid diameter, so the GPU has to launch thousands of tiny kernels.
- **Weak, impact:** only aggregation and the coarse matrix product run on the GPU. In a full solve of Poisson 1000², serial aggregation was 23% of the time. Making it free would speed up the whole solve by about 1.3x.
- **Old benchmark needs redoing:** the best speedup in `results.txt` (matvf3dSky80, 1.23 s to 0.09 s) probably comes from a run that barely coarsened the matrix (bug 1).

It is a solid project and a reasonable base for a GPU solver. It is not a new result yet: GPU aggregation AMG is well covered (see Related work).

## How this was checked

There is no GPU here, so **nothing was compiled with nvcc or run on a GPU**. The kernels were run one thread at a time on a small CPU emulator with memory checking, with cuSPARSE and CUB replaced by simple stand-ins. That checks logic and memory use. It does not check GPU speed, real concurrency or nvcc compilation.

Aggregate quality is the exact mu(G) from the paper, computed separately in Python. The paper requires mu(G) <= ktg. All runs use ktg = 10, npass = 2, tou = 8.

## Bugs found and fixed

### Wrong results

1. **Rounding decided which pairs were allowed.** `okay()` tested `aii - si + ajj - sj >= 0`. For most PDE nodes that value is exactly 0 in theory, and rounding noise in practice. Multiplying the Poisson matrix by 0.1 cut coarsening from 4.16x to 1.07x. Reference AGMG uses a tolerance here, and now this code does too.
2. **The quality check was missing in pass 2.** The paper says the pair formula is only a *lower bound* once aggregates have more than two nodes, and requires a second check on the original matrix. Without it there is no convergence guarantee. Added as `isAggregateGood`.
3. **Disconnected graphs lost nodes.** BFS only reached node 0's component. Everything else had uninitialised distances and could be left out of the coarse grid. All components are now searched.
4. **`si` was wrong in pass 2.** It was computed from the coarse matrix, which no longer contains couplings to G0 nodes. It is now summed from the original matrix, as in the paper.

### Crashes and memory

5. **Out-of-bounds GPU writes in BFS.** `allowed` had `n` entries but is indexed by edge. This happens on the bundled `CSky2d3`.
6. **GPU memory leaks in every pass:** the A*P product, the neighbour list, the transpose buffer and the old P. The emulator counted 26 leaked blocks per run; now 0.
7. **`assert(cudaMalloc(...))`** disappears when built with `-DNDEBUG`, taking the allocation with it. Replaced by `CHECK_CUDA`. Kernel errors are now checked as well.
8. **Empty coarse grid** (every node in G0) read index -1. It now exits with a message.

### Smaller

9. `make test_matrix` could not compile: the 2025 cleanup commit (`f8dc448`) removed three helpers it uses. Restored.
10. `convertCSCGPU_cudaSparse` swapped rows and columns for non-square matrices (currently unused).
11. `TicToc::toc()` looped forever on long names or a second call.
12. The reader accepted truncated files and silently read half of a symmetric matrix. Both are now errors.
13. Removed the unused simple BFS, which had a race, and compile flags that did nothing.

### Faster

- Each aggregation launch now covers only its own BFS level, instead of all `n` nodes every time.
- Each `mu` is computed once per neighbour instead of at every sort comparison.
- The prefix-sum buffer is reused instead of reallocated twice per level.

## Before and after (emulated)

| Matrix | Nodes / aggregates, before | after | Aggregates over the limit, before | after |
|---|---|---|---|---|
| Poisson 100² | 4.16 | 4.16 | 48 of 2401 | 0 |
| Poisson 100² x 0.1 | **1.07** | 4.16 | 0 of 289 | 0 |
| CSky2d100 | 3.81 | 3.44 | 564 of 2433 | 0 |
| CSky3d30 | 3.46 | 2.98 | **1962 of 7098** | 0 |
| Random coefficients 100² | 2.53 | 2.93 | 812 of 2815 | 0 |
| Two separate 60² grids | 3364 of 7200 nodes lost | 4.28 | 28 of 841 | 0 |
| matvf3dSky80 | **1.23** | 3.59 | not measured | not measured |

| Scheduled GPU threads | before | after |
|---|---|---|
| Poisson 1000² | 2,778 million | 33 million |
| matvf3dSky80 | 199 million | 14 million |

Fewer threads does not mean the same factor in run time. Launch overhead remains: Poisson 1000² still needs about 17,500 launches.

**The trade-off:** enforcing the quality limit sometimes gives a larger coarse grid. On matvf3dSky30 it went from 7,949 to 9,706 nodes, the coarse factorisation took longer (0.26 s to 0.42 s), and the iteration count stayed at 6. The limit is a worst-case guarantee, not always a speed gain. The serial code in `src/CPU_C++` also skips this check.

## Where the time goes

Poisson 1000², serial code on an Apple M2 Pro, one run:

| Phase | Seconds | On the GPU today? |
|---|---|---|
| Aggregation | 0.74 | yes |
| Coarse matrix product | 0.05 | yes |
| Coarse LU factorisation | 1.01 | no |
| ILUT smoother setup | 0.50 | no |
| BiCGStab solve | 0.94 | no |

Two consequences:

- `bicg` times only the last row, so `results.txt` leaves out the LU and ILUT cost.
- The coarse problem is solved directly, and its size stays near n/4. Direct factorisation grows faster than n, especially in 3D, so this two-level setup will not scale. Real AGMG repeats the coarsening over many levels.

The serial baseline is also slow: it copies sparse rows and looks up entries one by one. Some of the reported 4x to 8x Poisson speedup is down to that.

## What to do next

1. **Compile and rerun on the L4.** Run `make test_matrix && ./test_matrix`, then `make main`, then every row of `results.txt`. Record the aggregate count next to each time, since a time without it can hide bug 1.
2. **Coarsen recursively** until the coarse problem is tiny. The kernels can already be applied to their own output. This matters most.
3. **Move the solve to the GPU** with a Jacobi or Chebyshev smoother. ILU triangular solves suit GPUs poorly.
4. **Reduce the number of levels.** Start BFS from many nodes at once, or replace it with parallel matching, where each node proposes to its best neighbour and mutual proposals pair up.
5. **Compare with AmgX** on the same GPU. That comparison decides whether this is worth pursuing beyond learning.

Known limit: when several nodes compete for one neighbour, the winner depends on GPU timing, so results can vary between runs. Over five emulated thread orders, CSky3d30 gave 8,133 to 9,061 aggregates, all within the limit.

## Related work

- [Gandham, Esler, Zhang: A GPU accelerated aggregation AMG method](https://arxiv.org/abs/1403.1649). Says pairwise aggregation is "not readily parallelizable on GPUs", which is the problem this project tackles.
- [Brannick et al.: Parallel unsmoothed aggregation AMG on GPUs](https://arxiv.org/abs/1302.2547).
- [Bernaschi, D'Ambra, Pasquini: AMG based on compatible weighted matching for GPUs](https://arxiv.org/abs/1810.04221). Closest in spirit, and uses matching instead of BFS.
- NVIDIA AmgX: a production library with aggregation AMG based on parallel graph matching.

I did not find a GPU port of AGMG's quality-checked aggregation in a brief search. If there is something new here, it is **quality-guaranteed aggregation on the GPU**, which the code only does now that bug 2 is fixed.
