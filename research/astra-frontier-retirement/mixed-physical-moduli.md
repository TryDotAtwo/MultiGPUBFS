# Future exclusion for mixed physical moduli

The original algebraic route required one uniform physical ring. There are two distinct generalizations, both with exact exclusion rather than a physical-credit estimate.

## 1. Common quotient, native versioned ABI

For a physical action (g_i(x)=\operatorname{wrap}_{64}(A_i x)\bmod m_i), with modulus zero denoting the signed word, choose a common residue quotient $q$. If $q$ divides every positive $m_i$ and $2^{64}$, physical wrap and every subsequent modulus commute with projection to (\mathbb Z/q\mathbb Z). If all labels have positive moduli and a no-wrap bound holds over the canonical domain ([0,M)), (M=\max_i m_i), the common gcd itself is valid even with odd factors. An exceptional physical root conservatively consumes an extra edge before the nonpower-of-two linear suffix.

Thus the exact native span verifier now derives the full common gcd when certified, or its largest power-of-two divisor otherwise. A common quotient can be strictly smaller than the physical domain. **Checking a physical key against ([0,q)) would be unsound.** The CUDA v2 entry point takes a separate physical bound $M$ (zero for full signed word), and evaluates congruences on signed physical values. The v1 ABI remains unchanged; Rust resolves v2 only. No projected image is used to debit or cap physical predecessor occurrences.

Known edge cases: coprime labels with a canonical root have no nontrivial common quotient, hence this span proposal declines; a noncanonical root can still be ruled out by the range-only certificate. The selected quotient is strongest within the stated uniform divisibility/no-wrap criteria, not necessarily strongest among all possible algebraic descriptions.

## 2. Label-separated lifted modules, including coprime moduli

A stronger independent proof eliminates the requirement of a nontrivial common quotient. When no-wrap is certified for every positive label over ([0,M)), use (R=\mathbb Z/\operatorname{lcm}$m_i$\mathbb Z); otherwise use the full word ring (R=\mathbb Z/2^{64}\mathbb Z). For each source branch (B) and action $(A,m)$, the target is contained in
\[
\operatorname{im}(AB)+m R^n,
\]
with **its own** physical bound (m) (or the entire signed word domain if $m=0$). When $m>0$, the integer difference between the wrapped dot product and the physical residue is a multiple of (m). The residual basis needs only (\gcd(m,q)e_i) in each unconstrained output coordinate.

Two exact refinements are important:

- If a row of (AB) vanishes in the chosen ring, the physical output in that row is zero: either the ring is the word ring and the wrapped dot product vanishes, or $m\mid q$ and the exact dot product is divisible by (m). Do **not** add an arbitrary residual generator in that row.
- For a source branch with bound $m>0$, the possible values in a row have projected ideal (dR), where (d=\gcd(q,B_{i,:})). If $d\ge m$, the only physical value in its allowed interval is zero. Project that row to zero before applying the next operator; every physically feasible source is fixed by this projection. Dropping correlations in this projection only enlarges the containing module.

The next union contains all actual source/operator images, by induction. A branch can dominate another only if its **physical range and column module** both contain the latter. A future target is excluded only when all branches exclude it. This is a suffix certificate, not a claim that the algebraic set equals reachable physical states. Fixed-point pruning is sufficient pairwise containment, not a proof that arbitrary unions are optimally represented.

The Python reference automatically chooses this general lifted alternative when the original uniform proof is unavailable. The page summaries use branch-specific ranges; the correlated affine summary remains conservative without a range test. The lifted alternative is not yet bound to native CUDA; v2 currently implements common quotient only.

## Evidence

- Native Rust: 13 focused tests passed, including independent physical signed-wrap/mixed-modulus controls and prior exact module/certificate tests. CUDA host arithmetic tests and sm75 fixture link pass; sm120 kernel compilation passes; GPU execution skipped with code 77 (no device).
- In a constructed 32-coordinate shift, moduli 2 and 3 are coprime, so a common quotient is useless. The lifted reference completes all 33 layers exactly with only 3 reserved one-row pages instead of 33. Uncertified retain-all traversal cannot finish with 3. This is a CPU capacity demonstration and not a GPU speed result.
- The general lifted model includes nonpower-of-two, coprime and word labels, and multiple state columns; independent physical word expansion and page-summary tests are part of the checked reference.
