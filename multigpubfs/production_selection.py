"""One launch boundary for local and external native plan selection."""

from __future__ import annotations

from contextlib import ExitStack


class NativeSelectionError(RuntimeError):
    """Keep the original per-candidate diagnostics when no launch is legal."""

    def __init__(self, selection, reason):
        self.selection = selection
        self.reason = reason
        selected = selection.get("selected")
        detail = ""
        if reason == "NOT_IN_ADMITTED_CATALOG":
            # Keep the selector's reason separate from the original admission.
            # Only a proved pilot refusal can trigger a maxmemory retry here.
            exclusion = (selection.get("excluded") or {}).get(selected)
            if isinstance(exclusion, dict):
                detail = "".join(f" {key}={exclusion[key]}" for key in ("status", "native_code")
                                 if exclusion.get(key))
                if not exclusion.get("native_code") and exclusion.get("reason"):
                    detail += f" admission={str(exclusion['reason']).splitlines()[0][:180]}"
        super().__init__(f"NATIVE_SELECTION_REFUSED {selected!r}: {reason}{detail}")


def _require_quota_trial(selection, *, local=False):
    """The quota is a result of the first launch, never a reusable launch recipe."""
    trials = selection.get("attempts")
    trial = trials[0] if isinstance(trials, (list, tuple)) and len(trials) == 1 else None
    sizes = selection.get("matched_layer_sizes")
    proof = selection.get("archive_quota_prefix")
    if (not isinstance(trial, dict) or selection.get("reused")
            or selection.get("scope") != "COMMITTED_PREFIX" or selection.get("speed_status") != "UNVERIFIED"
            or selection.get("completed_pilot_preset") not in ("balanced", "maxmemory")
            or selection.get("requested_result_contract") != "STATE_ARCHIVE"
            or selection.get("pilot_result_contract") != "STATE_ARCHIVE"
            or not isinstance(sizes, list) or not sizes or sizes[0] != 1
            or any(type(n) is not int or n <= 0 for n in sizes)
            or not isinstance(proof, dict) or type(proof.get("failed_depth")) is not int
            or proof["failed_depth"] != len(sizes) - 1
            or trial.get("candidate") != selection.get("selected")
            or trial.get("scope") != "COMMITTED_PREFIX" or not trial.get("rank_geometry")
            or trial["rank_geometry"] != selection.get("selected_rank_geometry")
            or trial.get("reason") != "STATE_ARCHIVE_DISK_BUDGET"
            or trial.get("archive_stop") != trial["reason"]
            or trial.get("layer_sizes") != sizes or type(trial.get("last_depth")) is not int
            or trial["last_depth"] != proof["failed_depth"]
            or any(trial.get(key) for key in ("admission", "comparison_excluded", "external_trial_failure",
                                              "reused_full_pilot", "capacity_stop"))):
        raise NativeSelectionError(selection, "ARCHIVE_QUOTA_TRIAL_MISMATCH")
    if "external_trial" in trial or "selected_external_trial" in selection:
        if (local or type(trial.get("external_trial")) is not int or trial["external_trial"] != 0
                or type(selection.get("selected_external_trial")) is not int
                or selection["selected_external_trial"] != 0):
            raise NativeSelectionError(selection, "ARCHIVE_QUOTA_TRIAL_MISMATCH")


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
    if status == "ARCHIVE_QUOTA_PREFIX":
        _require_quota_trial(selection)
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
                   or last.get("archive_stop")
                   or last.get("capacity_stop"))
        if failure:
            raise NativeSelectionError(selection, failure)
        if not (last.get("scope") or len(last.get("checkpoint_layer_sizes", ())) > 1):
            raise NativeSelectionError(selection, last.get("reason") or "NO_COMMITTED_PILOT_WORK")
        selection["speed_status"] = "UNVERIFIED"


class LocalPilotResult:
    """Hold the first local result on the output volume until selection commits."""

    def __init__(self, stack, output):
        self.stack = stack
        self.output = output
        self.started = False
        self.retained = None
        self._first_counts_digest = None
        self._challenger = None
        self._challenger_stack = stack.enter_context(ExitStack())
        self._quota_graph = None
        self._direct_counts = None
        self.layouts = {}
        self._capacity = {}
        self._fixed_counts = set()
        self._capacity_remaining = 64 << 20

    def capture_capacity(self, graph, key, target, report, *, fixed_completion=False):
        """Retain complete local counts on the output filesystem without copying."""
        from .execution_selection import _FULL_REASONS

        if (key in self._capacity or (self.started and not fixed_completion) or report.get("status") != "COMPLETE"
                or report.get("reason") not in _FULL_REASONS or report.get("state_archive") is not None
                or "external_trial" in report or not report.get("states_sha256")
                or not (target / "states.json").is_file() or target.is_symlink()):
            return
        size = 0
        for path in target.rglob("*"):
            if path.is_symlink():
                return
            if path.is_file():
                size += path.stat().st_size
                if size > self._capacity_remaining:
                    return
        self._capacity[key] = (graph.digest(), self._hold(target), report)
        if fixed_completion:
            self._fixed_counts.add(key)
        self._capacity_remaining -= size

    def capture(self, key, target, report, *, layout_graph=None):
        if self.started:
            if layout_graph is not None:
                self._capture_layout(layout_graph, key, target, report)
                self._capture_challenger(layout_graph, key, target, report)
            return
        self.started = True
        if report.get("status") != "COMPLETE" or report.get("state_archive") is not None:
            return
        if (target / "states.json").is_file():
            self._retain(key, target, report)
            if layout_graph is not None and report.get("states_sha256"):
                self._first_counts_digest = layout_graph.digest()

    def _capture_challenger(self, graph, key, target, report):
        """Keep one additional timed result, independent of the number of pilots."""
        from .execution_selection import _seconds, _FULL_REASONS

        elapsed = _seconds(report.get("bfs_seconds"))
        if (not elapsed or report.get("status") != "COMPLETE" or report.get("reason") not in _FULL_REASONS
                or report.get("state_archive") is not None or not report.get("states_sha256")
                or "external_trial" in report or key in self.layouts
                or self.retained and key == self.retained[0]
                or self._challenger and elapsed >= self._challenger[3]["bfs_seconds"]
                or not (target / "states.json").is_file()):
            return
        self._challenger_stack.close()
        self._challenger = None
        self._challenger = (key, graph.digest(), self._hold(target, self._challenger_stack), report)

    def _capture_layout(self, graph, key, target, report):
        """Keep at most one pair of complete local coordinate outputs."""
        from .memory_admission import DENSE_LAYOUT_CONTROLS

        if (len(self.layouts) >= 2 or key in self.layouts
                or key not in DENSE_LAYOUT_CONTROLS and key not in DENSE_LAYOUT_CONTROLS.values()
                or report.get("status") != "COMPLETE" or report.get("state_archive") is not None
                or not (target / "states.json").is_file()):
            return
        self.layouts[key] = (graph.digest(), self._hold(target), report)

    def capture_counts(self, graph, key, target, report):
        """Keep the first complete, admitted counts result on the output volume."""
        from hashlib import sha256

        from .execution_selection import _RECOVERY_HASH_ARMS

        if (self.started or (key != "current" and key not in _RECOVERY_HASH_ARMS)
                or "external_trial" in report or report.get("state_archive") is not None):
            return False
        held = self._capacity.get(key)
        if held is not None:
            if held[2] is not report or held[0] != graph.digest():
                return False
            target = held[1]
        if (report.get("graph_digest") != graph.digest()
                or sha256((target / "states.json").read_bytes()).hexdigest() != report.get("states_sha256")):
            raise RuntimeError("COMPLETED_PILOT_COUNTS_INVALID")
        if held is not None:
            self.started = True
            self.retained = key, target, report
        else:
            self.capture(key, target, report)
        return self.retained is not None

    def confirm_direct_counts(self, graph, key, target, report):
        """The local balanced probe already moved its first complete output."""
        from .execution_selection import _direct_counts_arm

        if ((key != "current" and not _direct_counts_arm(key)) or self.retained is None or self.retained[0] != key
                or self.retained[2] is not report or "external_trial" in report
                or report.get("state_archive") is not None):
            return False
        self._direct_counts = graph.digest(), report.get("states_sha256")
        return True

    def capture_archive(self, graph, key, target, report):
        """Only a self-contained local archive can survive the pilot directory cleanup."""
        if self.started:
            return False
        self.started = True
        if target.is_symlink() or "external_trial" in report:
            raise RuntimeError("COMPLETED_PILOT_ARCHIVE_INVALID")
        held = self._hold(target)
        self._check_archive(graph, held, report)
        if report["status"] == "INCOMPLETE":
            self._quota_graph = graph
        self.retained = key, held, report
        return True

    @staticmethod
    def _check_archive(graph, held, report):
        from hashlib import sha256
        from json import loads
        from .traversal_receipt import (
            _ARCHIVE, _RANK_MANIFEST, _STATE_ENCODING, _checked_column_ranks, _verified_locator,
            _verify_rank_manifest, iter_archived_states,
        )

        archive = report.get("state_archive")
        quota = report.get("status") == "INCOMPLETE"
        if (not isinstance(archive, dict) or archive.get("schema") != 1
                or archive.get("state_encoding") != _STATE_ENCODING
                or report.get("graph_digest") != graph.digest()
                or archive.get("state_width") != graph.state_elements
                or quota and (report.get("reason") != "STATE_ARCHIVE_DISK_BUDGET"
                              or report.get("state_archive_failed_depth") is None)):
            raise RuntimeError("COMPLETED_PILOT_ARCHIVE_INVALID")
        # Native schema 1 is the storage locator checked before column projection.
        # Its prefix validator binds all ranks, including an empty sealed prefix.
        try:
            if held.is_symlink() or (held / _ARCHIVE).is_symlink() or (held / "states.json").is_symlink():
                raise ValueError("nonlocal archive")
            held = held.resolve(strict=True)
            snapshot = (held / "states.json").read_bytes()
            if sha256(snapshot).hexdigest() != report.get("states_sha256"):
                raise ValueError("terminal states digest")
            if any(row["path"] != f"rank-{i}/{_RANK_MANIFEST}" for i, row in enumerate(archive["ranks"])):
                raise ValueError("nonlocal rank")
            ranks = _checked_column_ranks(held, archive, report)
            if quota and report["state_archive_failed_depth"] <= 1:
                field = "current" if not archive["layer_sizes"] else "previous_small"
                if loads(snapshot)[field] != [list(graph.start)]:
                    raise ValueError("terminal root")
            for rank in ranks:
                path = held / rank["path"]
                if path.resolve(strict=True) != path or any(
                        (path.parent / rank[part]["file"]).is_symlink() for part in ("layers", "states")):
                    raise ValueError("nonlocal rank files")
            if not archive["layer_sizes"]:
                # No depth zero exists for the ordinary reader to open.
                _verified_locator(held, archive)
                for rank in ranks:
                    path = held / rank["path"]
                    _verify_rank_manifest(path, rank)
                    for part in ("layers", "states"):
                        payload = path.parent / rank[part]["file"]
                        if (not payload.is_file() or payload.stat().st_size
                                or rank[part]["sha256"] != sha256(b"").hexdigest()):
                            raise ValueError("invalid empty rank payload")
                return
            # This checks the moved locator, manifests, full indices and root.
            # Other payload digests are checked when their layers are consumed.
            root = list(iter_archived_states(held, archive, 0))
        except (OSError, RuntimeError, ValueError, KeyError, IndexError, TypeError) as error:
            raise RuntimeError("COMPLETED_PILOT_ARCHIVE_UNREADABLE") from error
        if root != [tuple(graph.start)]:
            raise RuntimeError("COMPLETED_PILOT_ARCHIVE_START")

    def _retain(self, key, target, report):
        self.retained = (key, self._hold(target), report)

    def _hold(self, target, stack=None):
        from pathlib import Path
        from tempfile import TemporaryDirectory

        parent = (self.stack if stack is None else stack).enter_context(
            TemporaryDirectory(prefix=".bfs-first-", dir=self.output.parent))
        held = Path(parent) / "result"
        target.rename(held)
        return held

    def can_publish_counts(self, selection):
        """Check ownership now. The digest and execution are verified on publication."""
        from copy import deepcopy
        from .execution_selection import confirms_execution

        proof = deepcopy(selection)
        if proof.get("status") == "COMPLETION_FALLBACK_UNVERIFIED":
            winner = self._completed_unrated(proof, publishing=False)
            proof["production_result_source"] = "COMPLETED_UNRATED_LOCAL_PILOT"
        else:
            winner = self._winner(proof, publishing=False)
        return winner is not None and confirms_execution(proof, winner[2])

    def _winner(self, selection, *, publishing=True):
        from hashlib import sha256

        from .execution_selection import _FULL_REASONS, _seconds

        key = selection.get("selected")
        pair = selection.get("completed_layout_screen") or {}
        if (selection.get("scope") != "FULL_BFS"
                or selection.get("requested_result_contract", "LAYER_COUNTS") != "LAYER_COUNTS"
                or selection.get("pilot_result_contract") == "STATE_ARCHIVE"):
            return None
        # The final round may cite a completed screening launch. Only a
        # fresh launch can own the retained files, and it must be unique.
        rows = [r for r in selection.get("attempts", ()) if r["candidate"] == key]
        trials = [r for r in rows if not r.get("reused_full_pilot")]
        if len(trials) != 1:
            return None
        identity = ("scope", "reason", "layer_sizes", "native_seconds")
        if any(r.get("comparison_excluded") or any(r.get(k) != trials[0].get(k) for k in identity)
               for r in rows if r.get("reused_full_pilot")):
            return None
        if (key in self.layouts and key in (pair.get("canonical"), pair.get("layout"))
                and selection.get("final_round_skipped") == "COMPLETE_LAYOUT_LAUNCH_OVERHEAD"):
            digest, held, report = self.layouts[key]
        else:
            # A mean across rounds or a different invocation of this recipe
            # cannot identify the generation still on disk.
            if key in self._capacity:
                from .execution_selection import confirmed_capacity_cohort

                if len(trials) != 1 or not confirmed_capacity_cohort(selection, trials[0]):
                    return None
                digest, held, report = self._capacity[key]
            elif self.retained and self.retained[0] == key and self._first_counts_digest:
                _, held, report = self.retained
                digest = self._first_counts_digest
            elif self._challenger and self._challenger[0] == key:
                _, digest, held, report = self._challenger
            elif key in self.layouts:
                digest, held, report = self.layouts[key]
            else:
                return None
            times = selection.get("compared_seconds") or {}
            elapsed = _seconds(report.get("bfs_seconds"))
            if (selection.get("timing_basis") != "native_seconds" or "external_trial" in report
                    or (key not in self._capacity and selection.get("balanced_reference") != key) or len(times) < 2
                    or not elapsed or times.get(key) != elapsed or len(trials) != 1
                    or trials[0].get("native_seconds") != elapsed or "external_trial" in trials[0]
                    or trials[0].get("reason") != report.get("reason")):
                return None
        if (len(trials) != 1 or trials[0].get("reused_full_pilot") or trials[0].get("comparison_excluded")
                or trials[0].get("scope") != "FULL_BFS" or report.get("reason") not in _FULL_REASONS
                or trials[0].get("layer_sizes") != selection.get("matched_layer_sizes")
                or report.get("layer_sizes") != selection.get("matched_layer_sizes")
                or report.get("status") != "COMPLETE" or report.get("state_archive") is not None):
            raise NativeSelectionError(selection, "COMPLETED_PILOT_CONTRACT_MISMATCH")
        if not publishing and not (held / "states.json").is_file():
            return None
        if (report.get("graph_digest") != digest
                or publishing and sha256((held / "states.json").read_bytes()).hexdigest() != report.get("states_sha256")):
            raise NativeSelectionError(selection, "COMPLETED_PILOT_COUNTS_INVALID")
        return key, held, report

    def _completed_unrated(self, selection, *, publishing=True):
        """Reuse a single completed local trial even if its controls timed out."""
        from hashlib import sha256
        from .execution_selection import _FULL_REASONS

        key = selection.get("selected")
        if (not key or key != selection.get("completed_candidate")
                or selection.get("requested_result_contract", "LAYER_COUNTS") != "LAYER_COUNTS"
                or selection.get("speed_status") != "UNVERIFIED"):
            return None
        if self.retained and self.retained[0] == key:
            digest = self._first_counts_digest
            _, held, report = self.retained
        elif key in self._fixed_counts:
            # A fixed-domain live launch may exhaust after another arm timed
            # out. Its privately held counts have the same publication checks
            # as a challenger. Do not convert a capacity-only trial into one.
            digest, held, report = self._capacity[key]
        elif key in self.layouts:
            digest, held, report = self.layouts[key]
        elif self._challenger and self._challenger[0] == key:
            digest, held, report = self._challenger[1:]
        else:
            return None
        trials = [a for a in selection.get("attempts", ()) if a.get("candidate") == key
                  and a.get("scope") == "FULL_BFS" and not a.get("reused_full_pilot")]
        if len(trials) != 1 or not digest:
            return None
        trial = trials[0]
        if (trial.get("comparison_excluded") or "external_trial" in trial or "external_trial" in report
                or report.get("status") != "COMPLETE" or report.get("state_archive") is not None
                or report.get("reason") not in _FULL_REASONS or report["reason"] != trial.get("reason")
                or not report.get("layer_sizes") or report["layer_sizes"] != trial.get("layer_sizes")
                or report["layer_sizes"] != selection.get("completed_candidate_layer_sizes")
                or trial.get("rank_geometry") != selection.get("completed_candidate_geometry")
                or not report.get("bfs_seconds") or report["bfs_seconds"] != trial.get("native_seconds")):
            return None
        path = held / "states.json"
        if not publishing and (not path.is_file() or not report.get("states_sha256")):
            return None
        if (digest != report.get("graph_digest") or path.is_symlink()
                or publishing and sha256(path.read_bytes()).hexdigest() != report.get("states_sha256")):
            raise NativeSelectionError(selection, "COMPLETED_PILOT_COUNTS_INVALID")
        return key, held, report

    def publish(self, selection):
        quota = selection is not None and selection.get("status") == "ARCHIVE_QUOTA_PREFIX"
        if quota:
            _require_quota_trial(selection, local=True)
        elif selection is None or selection.get("reused"):
            return None
        from copy import deepcopy
        from .execution_selection import _LOCAL_DIRECT_RESULTS, _SHORT_LOCAL_COUNTS, confirms_execution

        measured = selection.get("status") == "MEASURED" or (
            selection.get("status") == "NO_ADMISSIBLE_MEMORY_GAIN" and selection.get("selected") in self._capacity)
        # Incompatible device baselines invalidate the memory comparison,
        # not the exact counts already produced by the ordinary plan.
        retained_base = (selection.get("status") == "PHYSICAL_PEAK_UNAVAILABLE"
                         and selection.get("selected") == "current" and "current" in self._capacity)
        if (selection.get("status") == "FIXED_DOMAIN_CAPACITY"
                and selection.get("final_round_skipped") == "COMPLETE_FIXED_DOMAIN"):
            from hashlib import sha256

            key = selection["selected"]
            if key not in self._capacity:
                return None  # Retention is bounded independently of traversal.
            digest, held, report = self._capacity[key]
            if (digest != report.get("graph_digest") or report.get("status") != "COMPLETE"
                    or selection.get("scope") != "FULL_BFS" or report.get("state_archive") is not None
                    or sha256((held / "states.json").read_bytes()).hexdigest() != report.get("states_sha256")):
                raise NativeSelectionError(selection, "COMPLETED_PILOT_COUNTS_INVALID")
            winner = key, held, report
            retained_base = True
        elif selection.get("status") == "COMPLETION_FALLBACK_UNVERIFIED":
            winner = self._completed_unrated(selection)
            if winner is None:
                if selection.get("final_round_skipped") == "RETAINED_EXACT_COUNTS":
                    raise NativeSelectionError(selection, "COMPLETED_PILOT_OUTPUT_MISSING")
                return None
            retained_base = True
        elif measured or retained_base:
            winner = self._winner(selection)
            if winner is None:
                return None
        elif quota or selection.get("status") == "SMALL_NATIVE_COMPLETE":
            winner = self.retained
        else:
            return None
        if winner is None:
            raise NativeSelectionError(selection, "COMPLETED_PILOT_OUTPUT_MISSING")
        key, held, report = winner
        if selection.get("final_round_skipped") in (*_LOCAL_DIRECT_RESULTS, _SHORT_LOCAL_COUNTS):
            from hashlib import sha256

            if (self._direct_counts is None or "external_trial" in report
                    or (report.get("graph_digest"), report.get("states_sha256")) != self._direct_counts
                    or not (held / "states.json").is_file()
                    or sha256((held / "states.json").read_bytes()).hexdigest() != self._direct_counts[1]):
                raise NativeSelectionError(selection, "COMPLETED_PILOT_COUNTS_INVALID")
        if quota:
            if self._quota_graph is None or report.get("status") != "INCOMPLETE":
                raise NativeSelectionError(selection, "COMPLETED_PILOT_CONTRACT_MISMATCH")
            try:
                self._check_archive(self._quota_graph, held, report)
            except RuntimeError as error:
                raise NativeSelectionError(selection, "ARCHIVE_QUOTA_OUTPUT_INVALID") from error
        proof = deepcopy(selection)
        if retained_base:
            proof["production_result_source"] = "COMPLETED_UNRATED_LOCAL_PILOT"
        elif (selection.get("status") == "SMALL_NATIVE_COMPLETE" and not selection.get("attempts")
              and not selection.get("final_round_skipped") and key == "current" and winner is self.retained):
            # An in-process output can establish completion without
            # establishing timing, launch savings or a reusable profile.
            proof["production_result_source"] = "COMPLETED_LOCAL_PILOT"
        if key != selection["selected"] or not confirms_execution(proof, report):
            if (selection.get("status") == "COMPLETION_FALLBACK_UNVERIFIED"
                    and selection.get("final_round_skipped") != "RETAINED_EXACT_COUNTS"):
                return None  # Run the selected plan when its pilot cannot attest execution.
            raise NativeSelectionError(selection, "COMPLETED_PILOT_CONTRACT_MISMATCH")
        if self.output.exists():
            raise FileExistsError(self.output)
        held.rename(self.output)
        if retained_base:
            selection.update(speed_status="UNVERIFIED", production_performance_status="UNVERIFIED")
        self.retained = None
        self._challenger = None
        self._quota_graph = None
        self.layouts.clear()
        self._capacity.clear()
        self._fixed_counts.clear()
        selection["production_result_source"] = (
            "COMPLETED_UNRATED_LOCAL_PILOT" if retained_base else
            "QUOTA_LIMITED_LOCAL_ARCHIVE_PILOT" if quota else
            "COMPLETED_MEASURED_PILOT" if measured else "COMPLETED_LOCAL_PILOT")
        return report


def resident_reference(inventory, native, devices, prepare):
    """Can the admitted reference run here when isolated trials cannot start?"""
    from .generic_session import owner_pilot_selection
    from .path_capacity import _cold_restart_risk

    if not inventory or len(devices) < 2 or len(inventory) != len(devices):
        return None
    risk = _cold_restart_risk(inventory)
    if not risk or not owner_pilot_selection(native, devices, prepare(), inventory):
        return None
    return risk


def resident_coordinate_plan(configs, admitted, inventory, *, native, devices, prepare,
                             deadline, save_all_states, preset):
    """Use an admitted direct coordinate plan when isolated pilots would lose NCCL.

    The box is a coverage bound only. Compare rounded per-owner storage among
    independent plans. Admission of queues, scratch and output stays native.
    """
    from time import monotonic
    from .execution_selection import admission_only_execution_eligible
    from .generic_session import owner_pilot_selection
    from .memory_admission import DenseTraversalRecipe
    from .path_capacity import _cold_restart_risk

    world = len(devices)
    if world < 2 or not inventory or len(inventory) != world or monotonic() >= deadline:
        return None
    # Balanced borrows the warm group only on a proven cold shortfall.
    # The additional near-margin policy belongs to maxmemory exports.
    risk = _cold_restart_risk(inventory, isolated_archive=save_all_states and preset == "maxmemory")
    if not risk:
        return None
    choices = []
    for name, arm in configs.items():
        plan = arm.recipe
        if (admitted.get(name) is not True or not isinstance(plan, DenseTraversalRecipe)
                or not admission_only_execution_eligible(name) or name not in prepare
                or plan.candidate != name or plan.generation != "direct" or plan.expansion != "push"
                or plan.frontier_bits != 3 or plan.color_control or not plan.certificate
                or plan.control or plan.execution_control or plan.coordinate_control
                or arm.preset != preset or plan.route_geometry != "requested"
                or arm.memory.backend != "permutation_bitmap" or not arm.rank_domain
                or sorted(plan.logical_owners) != list(range(world))):
            continue
        q, r = divmod(arm.rank_domain, world)
        planes = [24 * max(1, (q + (owner < r) + 63) // 64) for owner in plan.logical_owners]
        if any(size > row["warm_headroom_bytes"] for size, row in zip(planes, risk)):
            continue
        load = max(size / row["warm_headroom_bytes"] for size, row in zip(planes, risk))
        choices.append((load, arm.rank_domain, name, planes))
    for _, domain, name, planes in sorted(choices):
        if monotonic() >= deadline:
            break
        if owner_pilot_selection(native, devices, prepare[name](), inventory):
            return risk, dict(candidate=name, preset=preset, rank_domain=domain, plane_bytes_by_rank=planes,
                              save_all_states=save_all_states, speed_status="UNVERIFIED")
    return None


def resident_hash_plan(graph, configs, admitted, inventory, *, native, devices, env, prepare,
                       host_budget, deadline, excluded, save_all_states=False):
    """Admit a larger compact Batch window on an otherwise irreplaceable warm group.

    The index can stay on device or use the bounded host allocation. Keep
    the original, smaller mapped plan available for a fresh capacity attempt.
    The catalog and recovery plan must support the requested output. A
    direct production call still performs normal disk admission and seals
    the requested archive. No timings or coverage transfer to this placement.
    """
    from dataclasses import replace
    from time import monotonic

    from .capacity_recovery import recovery_candidates
    from .distributed_launch import preflight_execution_candidates
    from .generic_session import owner_pilot_selection
    from .launch import _MAXMEMORY_QUEUE_ROWS, _PACKET_ADDR
    from .memory_admission import explicit_frontier_environment
    from .path_capacity import _cold_restart_risk, _no_cold_workspace

    key, control = "hash_index_hybrid", "hash_index_mapped"
    world = len(devices)
    if (world < 2 or not inventory or len(inventory) != world or monotonic() >= deadline
            or explicit_frontier_environment(env)
            or any(name not in configs or admitted.get(name) is not True for name in (key, control))
            or any(admitted.get(name) is not False and (
                arm.rank_domain is not None or arm.memory.backend == "permutation_bitmap"
                or arm.memory.workers.affine_packed or arm.memory.launch_options.get("resident_alphabet8")
            ) for name, arm in configs.items())):
        return None
    hybrid, mapped = configs[key], configs[control]
    memory = hybrid.memory
    host = memory.workers.hash_index_host_bytes
    if (hybrid.preset != "maxmemory" or memory.backend != "segmented24" or memory.strategy != "batch"
            or memory.launch_options or memory.workers.cold_history is not None
            or memory.workers.hash_index_vram_bytes is not None or not host
            or mapped != replace(hybrid, memory=replace(
                memory, workers=replace(memory.workers, hash_index_vram_bytes="0")))):
        return None
    risk = _cold_restart_risk(inventory, isolated_archive=save_all_states)
    if not risk or any(type(row.get("physical_free_bytes")) is not int for row in inventory):
        return None
    # Use the weakest physical headroom even if a worker reports additional
    # reusable storage. Estimate TX3/RX3, two decode windows, two producers
    # and 8 bytes per wire header per row. This only sizes the proposed
    # queues. The native allocator still admits scratch and history.
    room = min(min(item["free_bytes"], item["physical_free_bytes"]) - item["additional_reserve_bytes"]
               for item in inventory)
    row_bytes = (8 + 2 * min(world, 4)) * (32 + 8 * graph.state_elements) + 6 * 8
    queue_budget = max(0, room) // 64
    rows = min(32768, queue_budget // row_bytes)
    if (rows < 2 * _MAXMEMORY_QUEUE_ROWS or not 0 < graph.generator_count <= _MAXMEMORY_QUEUE_ROWS
            or not 0 < int(host) <= host_budget()):
        return None
    cap = 1 << (rows.bit_length() - 1)
    proposal = replace(hybrid, memory=replace(memory, reason="RESIDENT_COMPACT_HASH_WINDOW",
                                              launch_options={"queue_capacity": cap}))
    arms = {**configs, key: proposal}
    if control not in recovery_candidates(key, arms, admitted, {}, save_all_states=save_all_states,
                                          stop="SEGMENT_MEMORY_BUDGET"):
        return None
    settings = {name: prepare(arms[name]) for name in (key, control)}
    for name, expected in ((key, cap), (control, _MAXMEMORY_QUEUE_ROWS)):
        options = settings[name]
        if (not options.get(_PACKET_ADDR) or options.get("MGBFS_SEGMENT_QUEUE_CAP") != str(expected)
                or options.get("MGBFS_SEGMENT_HASH_HOST_BYTES") != host
                or options.get("MGBFS_SEGMENT_HASH_INDEX_VRAM_BYTES") != (None if name == key else "0")):
            return None
    workers = owner_pilot_selection(native, devices, settings[key], inventory)
    if not workers or monotonic() >= deadline:
        return None
    accepted, reasons = preflight_execution_candidates(
        graph, native, {name: lambda opts=opts: opts for name, opts in settings.items()}, inventory, deadline,
    )
    if any(accepted.get(name) is not True for name in settings):
        excluded.update({f"resident_{name}": reason for name, reason in reasons.items()})
        return None
    if monotonic() >= deadline or any(
            owner_pilot_selection(native, devices, opts, inventory) != workers for opts in settings.values()):
        return None
    # An archive preserves committed work for compatible capacity retries.
    # A cold pilot would lose NCCL, but the admitted device plan can run
    # directly on this generation. Reserve mapped snapshots for a real stop.
    current = configs.get("current")
    if (save_all_states and current is not None and current.preset == "balanced"
            and admitted.get("current") is True and current.memory.backend == "segmented24"
            and current.memory.workers.hash_index_host_bytes in (None, "0")
            and current.memory.workers.cold_history is None
            and _no_cold_workspace(risk)):
        retries = recovery_candidates("current", arms, admitted, {}, save_all_states=True,
                                      stop="SEGMENT_MEMORY_BUDGET")
        if (key in retries and control in retries
                and owner_pilot_selection(native, devices, prepare(current), inventory) == workers
                and monotonic() < deadline):
            return proposal, risk, dict(
                candidate="current", save_all_states=True, policy="DEVICE_FIRST_ARCHIVE_RECOVERY",
                deferred_candidate=key, deferred_queue_capacity=cap,
                recovery_candidate=control, recovery_queue_capacity=_MAXMEMORY_QUEUE_ROWS,
                host_limit_bytes_per_rank=int(host),
            )
    return proposal, risk, dict(candidate=key, save_all_states=save_all_states,
                                queue_capacity=cap, queue_budget_bytes=queue_budget,
                                estimated_queue_bytes=cap * row_bytes, host_limit_bytes_per_rank=int(host),
                                recovery_candidate=control, recovery_queue_capacity=_MAXMEMORY_QUEUE_ROWS)


def warm_archive_choice(configs, admitted, inventory, candidates, excluded, env, *, admitted_joint=None):
    """Keep the resident group when an isolated archive pilot cannot even reserve NCCL."""
    from .capacity_recovery import recovery_selection
    from .memory_admission import explicit_frontier_environment
    from .path_capacity import _cold_restart_risk

    key = "hash_index_mapped"
    arm = configs.get(key)
    if (arm is None or key not in candidates or admitted.get(key) is not True
            or arm.preset != "maxmemory" or explicit_frontier_environment(env)
            or arm.memory.backend != "segmented24" or arm.memory.strategy != "batch"
            or arm.memory.workers.hash_index_vram_bytes != "0"
            or not inventory or len(inventory) < 2):
        return None
    risk = _cold_restart_risk(inventory)
    if not risk:
        return None
    # A packed hash codec is still a hash alternative for capacity recovery.
    # Leave dense/orbit portfolios to their dedicated selection policy.
    if any(name not in configs or configs[name].rank_domain is not None
           or configs[name].memory.backend != "segmented24" for name in candidates):
        return None
    joint = None
    if admitted_joint is not None:
        plan, proof = admitted_joint
        source = proof["source"]
        if (source in candidates and admitted.get(source) is True and plan.recipe.archive
                and plan.recipe.candidate not in configs and proof["risk_by_rank"] == risk):
            key, arm = plan.recipe.candidate, plan
            configs[key] = arm
            admitted[key] = True
            candidates = [*candidates, key]
            joint = proof
    evidence = recovery_selection(dict(candidates=candidates, excluded=excluded, attempts=[]), key, arm)
    if joint is not None:
        evidence["warm_archive_placement"] = joint
    evidence.update(pilot_skip_reason="COLD_ARCHIVE_RESERVE_UNAVAILABLE", risk_by_rank=risk)
    return dict(selected=key, evidence=evidence)


def resident_archive_choice(configs, admitted, inventory, candidates, excluded, env, *,
                            native, devices, prepare, proposal, host_budget):
    """Bind the preflighted composite only while its local worker group is still live."""
    from .generic_session import owner_pilot_selection
    from .path_capacity import _cold_restart_risk

    arm, proof = proposal
    key = arm.recipe.candidate
    source = proof["source"]
    if (not inventory or len(inventory) != len(devices) or key not in prepare
            or source not in candidates or admitted.get(source) is not True
            or not arm.recipe.archive or not (risk := _cold_restart_risk(inventory))
            or int(arm.memory.workers.hash_index_host_bytes) > host_budget(ceiling=1 << 30)
            or not owner_pilot_selection(native, devices, prepare[key](), inventory)):
        return None
    return warm_archive_choice(configs, admitted, inventory, candidates, excluded, env,
                               admitted_joint=(arm, dict(proof, risk_by_rank=risk)))


def warm_capacity_proposal(configs, inventory, *, save_all_states, env, snapshot_budget=0):
    """Preflight one joint placement while the current NCCL group is still usable."""
    from .memory_admission import explicit_frontier_environment, mapped_packed_affine_recovery
    from .path_capacity import _cold_restart_risk

    mapped = configs.get("hash_index_mapped")
    if (mapped is None or not inventory or len(inventory) < 2 or explicit_frontier_environment(env)
            or not (risk := _cold_restart_risk(inventory))):
        return None
    options = []
    for name, source in configs.items():
        if not source.memory.workers.affine_packed:
            continue
        plan = mapped_packed_affine_recovery(source, mapped, save_all_states=save_all_states)
        if plan is not None and plan.recipe.candidate not in configs:
            cert = plan.recipe.certificate
            if cert["key_bytes"] < 8 * cert["original_elements"]:
                options.append((cert["key_bytes"], name, plan))
    if not options:
        return None
    _, source, plan = min(options, key=lambda item: item[:2])
    proof = dict(source=source, placement="hash_index_mapped", risk_by_rank=risk)
    if save_all_states and snapshot_budget:
        from .capacity_recovery import live_snapshot_arm

        expanded = live_snapshot_arm(plan, env, len(inventory), shared_budget=snapshot_budget)
        if expanded is not None:
            plan = expanded
            proof["snapshot_limit_bytes_per_rank"] = int(plan.memory.workers.hash_index_host_bytes)
    return plan, proof


def select_native_plan(selection, admitted, configs, preset, *, save_all_states=False, warm_proposal=None):
    """Respond to a certified pilot memory limit only in capacity mode."""
    try:
        require_native_selection(selection, admitted)
    except NativeSelectionError as denied:
        from .execution_selection import EXECUTION_MEMORY_REFUSALS
        from .capacity_recovery import pilot_capacity_stop, recovery_candidates, recovery_selection

        key = selection.get("selected")
        if preset != "maxmemory" or key not in configs or selection.get("reused"):
            raise
        latest = {row["candidate"]: row for row in selection.get("attempts", ())}
        last = latest.get(key, {})
        refusal = last.get("admission")
        stopped = pilot_capacity_stop(last)
        if not ((refusal in EXECUTION_MEMORY_REFUSALS and denied.reason == refusal)
                or (stopped and denied.reason == stopped)):
            raise

        # Never retry a failed dispatch, carry over a winner's timings, or
        # reinstate stale rank geometry. The normal launch admits fresh arenas.
        eligible = dict(admitted)
        for name, trial in latest.items():
            if (trial.get("admission") or trial.get("comparison_excluded")
                    or trial.get("external_trial_failure") or trial.get("archive_stop")
                    or not (trial.get("scope") or pilot_capacity_stop(trial)
                            or trial.get("checkpoint_layer_sizes"))):
                eligible[name] = False
        prefix_evidence = []
        choices = recovery_candidates(key, configs, eligible, selection, save_all_states=save_all_states,
                                      stop=stopped or refusal, prefix_evidence=prefix_evidence)
        if not choices:
            raise
        selected = choices[0]
        pressure = None
        if (warm_proposal is not None and refusal == "GENERIC_DISTRIBUTED_HEADROOM"
                and selected == "hash_index_mapped" and not latest.get(selected)):
            plan, proof = warm_proposal
            source = proof["source"]
            proposed = plan.recipe.candidate
            # A cold pilot launch can be impossible even when the same codec
            # fits on the resident ranks. Require actual joint preflight plus
            # both operands. The production launch still checks the live group.
            if (proposed not in admitted and admitted.get(source) is True
                    and latest.get(source, {}).get("admission") == refusal
                    and not any(trial.get("external_trial_failure") or trial.get("comparison_excluded")
                                for trial in selection["attempts"] if trial["candidate"] == source)):
                selected = proposed
                configs[selected] = plan
                admitted[selected] = True
                pressure = proof
        revised = recovery_selection(selection, selected, configs[selected])
        if pressure is not None:
            revised["candidates"] = list(dict.fromkeys([*selection.get("candidates", ()), selected]))
        revised["pilot_capacity_replan"] = {
            "candidate": key, "reason": denied.reason, "last_depth": last.get("last_depth"),
            "selected": selected,
        }
        if pressure is not None:
            revised["pilot_capacity_replan"]["warm_placement"] = pressure
        if prefix_evidence:
            revised["pilot_capacity_replan"]["bitmap_prefix_comparisons"] = prefix_evidence
        for field in ("catalog_digest", "cache_decision", "owner_layout_screening", "external_trials"):
            if field in selection:
                revised[field] = selection[field]
        require_native_selection(revised, admitted)
        selection.clear()
        selection.update(revised)
    return selection["selected"]
