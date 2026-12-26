"""Inputs shared by exact prefix, frontier-size and resident profile caches."""

from pathlib import Path


def selector_inputs():
    """Track the same selector code for disk and process-local reuse."""
    return tuple(Path(__file__).with_name(name + '.py') for name in (
        'autotune', 'hardware_profiles', 'generation', 'specialized', 'preset_policy',
        'gpu_memory', 'execution_selection', 'transport_evidence', 'profile_families',
        'profile_cache', 'size_profiles', 'shard_policy', 'workload_geometry',
    ))


def admission_geometry(admission):
    """Bind the actual rank layout as well as the common plan.

    The caller separately binds the complete graph digest (including start),
    native runtime and environment. Free memory is checked on live admission.
    """
    return {key: admission.get(key) for key in (
        'devices', 'plan', 'rank_plans', 'size_profile_capability', 'owner_cuts',
    )}
