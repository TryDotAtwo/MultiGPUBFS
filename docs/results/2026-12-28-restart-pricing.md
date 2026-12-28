# Pricing a resident layout replay

[Source observation](https://github.com/TryDotAtwo/MultiGPUBFS/actions/runs/52367450373)
and [physical scope](2026-12-28-five-rank-affine.md).
This is an offline sensitivity calculation for 689d9b8. It holds the order
and launch budgets of the recorded alternatives fixed. It assumes all
previous trials sharing this control pass the identical-geometry gate.
The published summary does not reproduce every gate input. Actual auto may
reorder trials or have a smaller evidence set.

For each trial use only earlier committed measurements and its offered
budget. In matched_rates, pooled denotes the sum of two block paces.
Recover the whole-prefix time as (pooled-reset)*first_inputs +
reset*last_inputs. Subtract this time from wall time for the overhead.
Use the certified orbit size minus expanded inputs for future work.
Price each recorded incumbent against the next alternative with the same
switch event across pooled and reset forecasts. Values are seconds.

| Next historical proposal | Scale only, corrected net | Shared cost net | Predicted wall with shared cost | Observed wall |
|---|---:|---:|---:|---:|
| interval | 156.78 | 156.78 | 46.56 | 19.50 |
| layout | 164.18 | 16.98 | 20.87 | 20.06 |
| dual | 161.03 | 6.10 | 20.25 | 20.07 |
| flag | 157.82 | -1.68 | 20.11 | 19.31 |
| dual flag | 159.82 | -7.55 | 19.82 | 16.15 |
| owner | 160.02 | -10.89 | 19.07 | 20.15 |

The first refusal is flag. Subsequent rows are conditional forecasts along
the historical trajectory only. Skipping those final three probes would
avoid 55.62 s of measured pilot wall but miss dual flag. Its modeled
production advantage over the initial control was 18.95 to 22.55 s.
The initial control did not run to completion. Real end-to-end savings
are unknown. The first forecast still overprices wall time, and the
shared-cost model does not discover a qualitatively new class of layouts
from measurements of an old one.

## Model and limits

For comparable launches use X = a + Exp(lambda) for pace, with a >= 0.
The free location allows common work. This is a forecast and introduces
no hardware limit. Translation in a and change of units in rate motivate
the reference measure da d(lambda)/lambda restricted to nonnegative a.
With sum S, minimum m, and n observations, integrating out lambda yields
density proportional to (S-na)^(-n) on [0,m]. Conditional survival past
x >= a is ((S-na)/(S-na+x-a))^n. Integrate over a for capped time and
switch probability. With no measured variation this posterior is improper,
so retain the scale-only predictive distribution. Keep overhead and phase
ratio paired, with empirical predictive weights across comparable launches.
Independence between this pair and pace is an assumption.

For cutoff c the uncapped first moment below c equals E[min(X,c)] minus
c times survival at c. Subtracting c times the CDF instead gives the wrong
switch payoff except at equal odds. Each overhead profile pays its own
capped charge even when it cannot produce a switch.
