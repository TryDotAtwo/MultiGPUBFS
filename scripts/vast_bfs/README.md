# Running the paired BFS experiment on Vast

[Controller workflow](../../.github/workflows/vast-bfs.yml) ·
[Why the candidate changes HASH admission](../../docs/resident-capacity-recovery.md)

This controller belongs to MultiGPUBFS. All preparation, SSH and collection
run in this repository's GitHub Actions jobs. No other repository provides
credentials or dispatches work. The owner sends a short-lived link for the run's input artifact through
SSH standard input. GitHub serves the wheels and benchmark files
directly to the worker. The guest verifies the bundle against the
owner-supplied digest before unpacking it. Each installed package resolves
its runtime and CUDA library directly from pinned public GitHub assets. The worker has no GitHub, HF or Vast
account credential from the controller.

## Default operation

A change to the workflow or its scripts on `codex/prime-orders-delivery`
runs the no-rental path. It exercises the installed packages and native
planner over an ephemeral SSH server on the hosted CPU runner. One worker
exits early to test recovery of an unfinished result. The other loses the
acknowledgement of a successful launch. The second SSH session attaches to
the same process instead of starting another benchmark. Two independent
Actions jobs exercise the real job timing and a simulated provider.
The watch job removes the simulated contract after the owner exits
without publishing a contract ID. A dry run never reports GPU timings.

For a Python comparison the packer checks identical native sources, Cargo
configuration and component indexes. With `CONTROL_WHEEL` it reads a
digest-pinned published control wheel and verifies the recorded source
revision. Both GPU calls load the same released native components. The
worker installs CPU Torch and CayleyPy 0.2.0 for the graph adapter. With
no released control selected the older build path rebuilds a shared CLI.
For a CUDA comparison `PAIR_AXIS=cuda` makes the packer verify
that all executable Python modules in the two installed wheels match,
together with the Rust sources, shared runtime and executable digest.
Each kernel must match its own tracked CUDA source fingerprint. The
worker resolves each release through its own index, then checks the
actual loaded executable and CUDA digests in the public API reports.
The host class is part of this experiment's contract only.

A ticket-only push can reuse the exact input
from the successful dry run at its parent commit. The worker verifies
the profile and interval ABI. The CPU preparation also invokes the
installed planner on two unequal memory budgets. It checks that a
larger requested batch pays for its queues on every rank. See
[the matching SM86 and universal loader check](https://github.com/TryDotAtwo/MultiGPUBFS/actions/runs/51980754349).

## Authorizing a measured pair

Only an explicit new owner push on the delivery branch can spend money.
The push must change only `.github/vast-bfs.json` in a single commit.
The file is a JSON object with these fields.

| Field | Meaning |
|---|---|
| `mode` | `paired` |
| `parent` | Exact preceding commit on the branch |
| `before`, `after` | The two full revisions pinned in the workflow |
| `allocation_usd` | Positive per-run allowance from the remaining campaign budget, capped at USD 1 for this experiment |
| `expires` | UTC Unix time in seconds after which a queued request must not start |
| `retry_of` | Optional prior controller run IDs. Only a closed attempt with no GPU result can exclude a failed machine. |

Each request reserves its own allowance. Reconcile any previous run
against the provider's billing before reusing money. A rerun cannot create
a second lease. This controller does not impose an account-wide credit
limit. All four jobs run in the GitHub Actions environment `bfs-remote`, with
its deployment policy restricted to `codex/prime-orders-delivery`.
Keep the provider and dataset credentials in this environment. The
controller needs authorized Vast access
(`VAST_API_KEY`, `VASTAI_API_KEY` or `VAST_AI_API_KEY`). Without that
access the verification jobs can run, but no paid request can proceed.
An additional `HF_TOKEN` for the project's dataset enables publication.
None of these values belong in a request file, log, worker or benchmark.

## Lease and cancellation

A candidate must be an on-demand, verified pair of RTX 3060s with
a direct SSH endpoint. The controller reads the required CUDA driver API
from both wheels, filters the [market offers](https://docs.vast.ai/api-reference/search/search-offers)
and checks the actual driver on arrival before fetching large assets.
The [instance request](https://docs.vast.ai/api-reference/instances/create-instance)
uses Docker flags for the NVIDIA environment and immediate cancellation
when the machine is unavailable. These constraints apply only to the experiment.
The dispatcher chooses the lowest quoted cost over the reservation
window. It includes the quoted hourly rate, a conservative extra disk
allowance and transfer prices in both directions. Each direction is
budgeted for two disk volumes. The provider does not enforce the
controller's traffic estimate. Invoices and predicted costs are separate.
The absolute deadline includes provisioning, installation, both warmups
per preset and retrieval. A further five minutes are reserved for cleanup.

- The owner waits for an armed watch job before issuing a single create
  request. Lost create responses are reconciled by a unique run label.
  The controller never retries the charge. Inventory reads handle
  pagination and rate limiting.
- The on-start script creates `/root/.no_auto_tmux` before installing the
  ephemeral SSH public key. [Vast's automatic tmux login](https://github.com/vast-ai/base-image/blob/main/README.template.md)
  can otherwise intercept the non-interactive payload stream. An explicit
  terminal failure ends provisioning immediately.
- The owner checks machine identity, live prices, the provider's direct
  address/port pair and the running instance timer. It checks the actual
  devices again on the worker. Cleanup checks absence after deletion.
- The benchmark runs in a detached process group. New SSH connections read
  its status and retrieve the evidence within the same lease deadline.
  Connection loss never triggers a second rental.
- A separate Actions runner observes the owner and can recover without
  its output. The watcher remembers the contract ID it observes directly
  in Vast inventory. Once the owner exits it checks for that same lease,
  even if the benchmark failed. On a failure, early exit requires both
  a known contract and a successful owner cleanup check. An ambiguous
  creation or owner loss keeps the deadline guard active.
- The worker also starts a detached timer using Vast's
  [instance-only credential](https://docs.vast.ai/guides/instances/docker-environment).
  The timer has no account-wide authority. Loss of both runners before
  the container starts can defeat these measures. An unavailable API can
  delay deletion. Treat missing provider confirmation as an unresolved
  charge and check the same run label before another request.

## Posted charges

After confirmed deletion the owner requests [Vast instance charges](https://docs.vast.ai/api-reference/billing/show-charges)
for the relevant UTC days. Only the aggregate for this contract can enter
`lease.json`. It already includes the itemized charges. The controller
does not publish the account response. `POSTED_TO_DATE` records a snapshot.
`PENDING`, `UNAVAILABLE` and `NOT_RECONCILED` leave the amount unknown.
Keep the reservation until accounting is complete. No billing request
runs while the instance awaits deletion.

## Evidence and interpretation

Each version is installed separately. The ordinary public `open_session`
call selects the execution plan. Each enabled preset in `worker.PRESETS`
uses the same workload, devices and native executable on both sides.
The [ownership-map comparison](../../docs/affine-owner-intervals.md)
covered both presets. The [route-batch comparison](../../docs/resident-route-batches.md)
uses balanced because this experiment does not alter maxmemory. The benchmark checks the first layers by
independent row operations, all shared counts, the expected total for
completed calls, and sampled terminal states. Report a full API speed
ratio only for matched complete traversals. A capacity win and a time
comparison are different claims.

The `bfs-capacity-results` Actions artifact contains the lease record
and available JSON evidence. After cleanup, the optional publication job
sends only the finished public measurement bundle to
[MultiGPUBFS-results](https://huggingface.co/datasets/TryDotAtwo/MultiGPUBFS-results)
and verifies its bytes at the returned immutable revision. The publication step excludes the lease record
and checks the payload for private fields. Only the graph digest, layer
counts, completion status and current terminal sample are retained from
the raw per-run output files.
