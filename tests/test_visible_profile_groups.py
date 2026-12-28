"""Only an eligible previously measured group may request fresh admission."""
from multigpubfs.profile_selection import _other_local_groups


def test_group_outside_capacity_seed_uses_current_physical_slot_mapping():
    def entry(slots, cost):
        return dict(local_slots=slots, graph_digest="input", hardware={"slots": slots},
                    runtime={}, evidence_sha256=f"{slots}-{cost}",
                    profiles={"balanced": dict(api_seconds=cost, pressure_namespace="ambient")})

    visible = {8: 2, 1: 0, 4: 1}
    topology = dict(topology_devices=[1, 4], local_topology="same")
    catalog = dict(entries=[entry([1, 4], 1.), entry([8, 1], 2.), entry([1, 8], 4.),
                            entry([8], 1.), entry([9, 1], 1.), entry([8, 8], 1.)])
    choices = _other_local_groups(catalog, "input", topology, visible, 2, 3., "ambient")
    assert choices == [(2., (2, 0), dict(topology, topology_devices=[8, 1]), None)]
    assert not _other_local_groups(catalog, "other", topology, visible, 2, 3., "ambient")
    single = _other_local_groups(catalog, "input", dict(topology_devices=[1]), visible, 1, 3., "ambient")
    assert single == [(1., (2,), dict(topology_devices=[8]), None)]
