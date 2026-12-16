"""One launch boundary for local and external native plan selection."""

from __future__ import annotations


class NativeSelectionError(RuntimeError):
    """Keep the original per-candidate diagnostics when no launch is legal."""

    def __init__(self, selection, reason):
        self.selection = selection
        self.reason = reason
        super().__init__(f"NATIVE_SELECTION_REFUSED {selection.get('selected')!r}: {reason}")


def require_native_selection(selection, admitted):
    """Check the chosen plan without substituting another one.

    A sole admitted recipe or a request without pilots needs no timing proof.
    Once pilots have run, an inconclusive comparison can keep a plan with a
    verified prefix, but must never start an untested or failed default.
    A new maxmemory attempt after a committed capacity stop has its own
    admission and budget in capacity_recovery.
    """
    selected = selection.get("selected")
    candidates = selection.get("candidates")
    if not selected or (candidates is not None and selected not in candidates):
        raise NativeSelectionError(selection, "NOT_IN_ADMITTED_CATALOG")
    status = selection.get("status")
    if status in {"LIVE_ADMISSION_FALLBACK", "STRUCTURAL_FALLBACK_UNVERIFIED", "GENERIC_FALLBACK"}:
        raise NativeSelectionError(selection, "IMPLICIT_PLAN_CHANGE")
    trials = selection.get("attempts") or ()
    own = [trial for trial in trials if trial.get("candidate") == selected]
    # A rotation descriptor, unlike a dihedral plan, has no separate native
    # preflight. Its admission is part of the timed traversal itself.
    rotation = (selected.startswith("rotation_dense_") and selected not in admitted
                and status in {"MEASURED", "NO_ADMISSIBLE_MEMORY_GAIN", "SMALL_NATIVE_COMPLETE",
                               "COMPLETION_FALLBACK_UNVERIFIED"}
                and any(t.get("scope") and not t.get("comparison_excluded") for t in own))
    if admitted.get(selected) is not True and not rotation:
        exclusion = selection.get("excluded", {}).get(selected, {})
        raise NativeSelectionError(selection, exclusion.get("reason") or "LIVE_ADMISSION_REQUIRED")
    if not trials:
        return
    if status in {"INCONCLUSIVE", "PHYSICAL_PEAK_UNAVAILABLE", "ADMISSION_ONLY_UNVERIFIED"}:
        if not own:
            raise NativeSelectionError(selection, "NO_PILOT_FOR_SELECTED_PLAN")
        last = own[-1]
        failure = (last.get("admission") or last.get("external_trial_failure", {}).get("reason")
                   or last.get("comparison_excluded")
                   or last.get("capacity_stop"))
        if failure:
            raise NativeSelectionError(selection, failure)
        if not (last.get("scope") or len(last.get("checkpoint_layer_sizes", ())) > 1):
            raise NativeSelectionError(selection, last.get("reason") or "NO_COMMITTED_PILOT_WORK")
        selection["speed_status"] = "UNVERIFIED"


class LocalPilotResult:
    """Retain only the first local counts pilot, inside the request's ExitStack."""

    def __init__(self, stack, output):
        self.stack = stack
        self.output = output
        self.started = False
        self.retained = None

    def capture(self, key, target, report):
        if self.started:
            return
        self.started = True
        if report.get("status") != "COMPLETE" or report.get("state_archive") is not None:
            return
        from pathlib import Path
        from tempfile import TemporaryDirectory

        if not (target / "states.json").is_file():
            return
        parent = self.stack.enter_context(TemporaryDirectory(prefix=".bfs-first-", dir=self.output.parent))
        held = Path(parent) / "result"
        target.rename(held)
        self.retained = (key, held, report)

    def publish(self, selection):
        if (selection is None or selection.get("status") != "SMALL_NATIVE_COMPLETE"
                or selection.get("reused")):
            return None
        from copy import deepcopy
        from .execution_selection import confirms_execution

        if self.retained is None:
            raise NativeSelectionError(selection, "COMPLETED_PILOT_OUTPUT_MISSING")
        key, held, report = self.retained
        if key != selection["selected"] or not confirms_execution(deepcopy(selection), report):
            raise NativeSelectionError(selection, "COMPLETED_PILOT_CONTRACT_MISMATCH")
        if self.output.exists():
            raise FileExistsError(self.output)
        held.rename(self.output)
        self.retained = None
        selection["production_result_source"] = "COMPLETED_LOCAL_PILOT"
        return report
