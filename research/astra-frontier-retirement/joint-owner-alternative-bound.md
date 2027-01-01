# Owner migration against a certified delegation alternative (conditional model)

## Decision
An owner swap changes placement and copies all admitted bitmap planes. It is
not the same operation as temporarily borrowing generation rows. The previous
joint gate ran the (potentially budget-interrupted) generation selector on
four recent count/rate combinations and subtracted the largest *feasible*
saving from a separate migration forecast. A feasible saving is a lower
bound on the optimal saving, not an upper bound. Paying for migration before
resolving that distinction can buy the wrong action.

Instead bound the better fixed-owner alternative directly, without buying
four exact serialized search runs. Keep the existing prospective one-layer
migration price, live memory vote, physical owner mapping, invalidation and
actual whole-work pilot. This is a robust screening decision under the
existing model, not a proof of future physical times.

## Exact relaxed bound
For baseline time t_i = c_i a_i, a lease i->j transfers an integer x in
[1, min(c_i-1, staging_i, staging_j)]. Its isolated price is
p_ij(x) = max(t_i-a_i x, t_j+b_j x) + s_ij + w_ij x.
The existing crossing calculation obtains the minimum integer price (or
no strictly beneficial transfer); rates and idle helper assumptions are
identical to the execution selector. A missing link price is relaxed to
zero startup and zero slope; actual prices are nonnegative. This does not
invent an observed link or admit a lease to execution.

Given target P, all ranks with t_i>P must donate; a helper cannot have
t_j>P because delegation adds work. For every donor make edges only to
helpers whose exact minimum isolated pair price is <=P. A matching covering
all donors is necessary and sufficient for a relaxed plan with no rank
participating twice. Test only the finite breakpoints t_i and pair minima,
using augmenting paths and monotone search. The relaxed objective is the
maximum over untouched ranks and isolated pair prices. The serialized
objective is max(untouched, max(pair compute)+sum(pair wire)), which is at
least the relaxed objective for every plan. Thus baseline minus the exact
relaxed minimum is an upper bound on even the best serialized saving. No
search timeout or feasible incumbent is interpreted as a certificate.
Take the maximum over the four count/rate combinations used by the existing
gate. Subtract it before comparing against the migration cost. When the
bound is loose, the gate can decline a good move; it cannot claim global
optimality or infer speed from this model. The pilot is still required.

## Evidence
- Constructed 4-rank control with counts [100,90,0,0], rates [10,10,10,1],
  two admissible directed links with slopes 1 and 5, others too expensive.
  Legacy feasible saving 100 ns; joint feasible saving 250 ns; relaxed
  bound 450 ns. A hypothetical net owner saving 200 ns is not enough to
  justify migration against the better fixed-owner plan.
- Three-rank Hall obstruction: two equal critical donors and one helper;
  every strict improvement is impossible, bound exactly zero. A missing
  link can only enlarge the bound.
- 400 independent exhaustive small disjoint matchings and every integral
  row count across 2-5 ranks, varied directed price/capacity and missing
  quote. Exact match to the relaxed optimum in every case. Existing exact
  serialized tests retained.
- Native agreement descriptor and receipt identify
  one-layer-whole-owner-bottleneck-bound-v2; old v1 reports readable but
  production must match the pilot policy family. Mixed-rank policy receipt
  cannot be accepted. No change to CUDA ABI or state semantics.

No actual GPU available. Rust host tests linked against existing diagnostic
CUDA library and Python selector tests measure correctness only. No speed,
memory-peak, or physical scaling claim. Next work should shift to other
selector geometry rather than paying for a tighter bound without evidence
of blocked beneficial migrations.
