from dataclasses import replace
import json
import os
import unittest,tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from multigpubfs.host_memory import (
    ColdHistoryBudget, admit, archive_finalization_reserve, cold_history_budgets, cold_history_inventory, inventory,
    grouped_tmpfs_history, mapped_hash_inventory, tmpfs_history_budgets,
)
from multigpubfs.graph_definition import GraphDefinition
class HostMemoryTests(unittest.TestCase):
 def fixture(self,v2=True):
  tmp=tempfile.TemporaryDirectory();p=Path(tmp.name);(p/'proc/self').mkdir(parents=True);m=p/'mount';(m/'child').mkdir(parents=True)
  (p/'proc/meminfo').write_text('MemAvailable: 1048576 kB\n')
  (p/'proc/self/cgroup').write_text('0::/root/child\n' if v2 else '3:memory:/root/child\n')
  (p/'proc/self/mountinfo').write_text('1 0 0:1 /root '+str(m)+' rw - '+('cgroup2 cgroup rw' if v2 else 'cgroup cgroup rw,memory')+'\n')
  return tmp,p,m
 def test_nested_v2_parent_limit(self):
  tmp,p,m=self.fixture()
  with tmp:
   (m/'child/memory.max').write_text('max');(m/'child/memory.current').write_text('10')
   (m/'memory.max').write_text('500');(m/'memory.current').write_text('120')
   self.assertEqual(inventory(p/'proc')['available_bytes'],380)
 def test_v1_unlimited_and_child(self):
  tmp,p,m=self.fixture(False)
  with tmp:
   (m/'memory.limit_in_bytes').write_text(str(1<<62));(m/'memory.usage_in_bytes').write_text('0')
   (m/'child/memory.limit_in_bytes').write_text('100');(m/'child/memory.usage_in_bytes').write_text('101')
   self.assertEqual(inventory(p/'proc')['available_bytes'],0)
 def test_namespaced_container_uses_mounted_root_limit(self):
  tmp,p,m=self.fixture()
  with tmp:
   (p/'proc/self/cgroup').write_text('0::/\n')
   (m/'memory.max').write_text(str(512<<20))
   (m/'memory.current').write_text(str(400<<20))
   self.assertEqual(inventory(p/'proc')['available_bytes'],112<<20)
 def test_unknown(self):
  with tempfile.TemporaryDirectory() as p:self.assertIsNone(inventory(Path(p))['available_bytes'])
 def test_mapped_hash_requires_a_valid_kernel_id(self):
  tmp,p,m=self.fixture()
  with tmp:
   proc=p/'proc'
   path=proc/'sys/kernel/random/boot_id'
   path.parent.mkdir(parents=True)
   self.assertIsNone(mapped_hash_inventory(proc))
   path.write_text('not a UUID\n')
   self.assertIsNone(mapped_hash_inventory(proc))
   path.write_text('3CA424C5-1F01-42F9-9D7B-79FA1166F7F8\n')
   self.assertEqual(mapped_hash_inventory(proc), ('3ca424c51f0142f99d7b79fa1166f7f8', 1<<30))
 def test_insufficient_memory_rejected(self):
  graph=GraphDefinition.permutation([[0]],[0])
  with patch('multigpubfs.host_memory.inventory',return_value={'available_bytes':100,'sources':[]}):
   with self.assertRaisesRegex(RuntimeError,'HOST_MEMORY_ADMISSION_FAILED'):admit(graph)
 def test_escaped_mount_path(self):
  tmp,p,m=self.fixture()
  with tmp:
   new=m.with_name('mount space');m.rename(new)
   (p/'proc/self/mountinfo').write_text('1 0 0:1 /root '+str(new).replace(' ','\\040')+' rw - cgroup2 cgroup rw\n')
   (new/'memory.max').write_text('500');(new/'memory.current').write_text('200')
   self.assertEqual(inventory(p/'proc')['available_bytes'],300)
 def test_disk_refusal_before_native(self):
  graph=GraphDefinition.permutation([[0]],[0])
  from collections import namedtuple
  usage=namedtuple('usage','total used free')(100,99,1)
  with patch('multigpubfs.host_memory.inventory',return_value={'available_bytes':None,'sources':[]}),patch('multigpubfs.host_memory.shutil.disk_usage',return_value=usage):
   with self.assertRaisesRegex(RuntimeError,'HOST_DISK_ADMISSION_FAILED'):admit(graph,output=Path('/tmp/nonexistent-cold-output'))
 def test_external_rank_does_not_require_system_temp_space(self):
  graph=GraphDefinition.permutation([[0]],[0])
  with tempfile.TemporaryDirectory() as output:
   with patch('multigpubfs.host_memory.inventory',return_value={'available_bytes':None,'sources':[]}),patch('multigpubfs.host_memory.tempfile.gettempdir',side_effect=AssertionError('unused system scratch')):
    self.assertEqual(len(admit(graph,world=2,external=True,output=output)['disk']),1)

class ColdHistoryBudgetTests(unittest.TestCase):
    def test_grouped_tmpfs_uses_independent_boot_budgets_in_rank_order(self):
        mib = 1 << 20
        first = dict(node="a" * 32, directory="/scratch-a", ram_bytes=320 * mib, tmpfs_bytes=256 * mib,
                     tmpfs_device="0:42", tmpfs_group="group-a", tmpfs_grouped_cgroup_identity="a" * 64)
        second = dict(first, node="b" * 32, directory="/scratch-b", ram_bytes=64 * mib, tmpfs_bytes=32 * mib,
                      tmpfs_group="group-b", tmpfs_grouped_cgroup_identity="b" * 64)
        third = dict(first, directory="/scratch-c", ram_bytes=256 * mib)
        budgets, manifest = grouped_tmpfs_history([first, second, third])
        self.assertEqual(budgets, (
            ColdHistoryBudget("/scratch-a", 8 * mib, 0, tmpfs_bytes=23 * mib, tmpfs_cgroup_identity="a" * 64),
            ColdHistoryBudget("/scratch-b", 4 * mib, 0, tmpfs_bytes=11 * mib, tmpfs_cgroup_identity="b" * 64),
            ColdHistoryBudget("/scratch-c", 8 * mib, 0, tmpfs_bytes=23 * mib, tmpfs_cgroup_identity="a" * 64),
        ))
        self.assertEqual(manifest, dict(version=1, group_by_rank=[0, 1, 0], groups=[
            dict(boot_id="a" * 32, device="0:42", cgroup_identity="a" * 64, ram_bytes=8 * mib, tmpfs_bytes=23 * mib),
            dict(boot_id="b" * 32, device="0:42", cgroup_identity="b" * 64, ram_bytes=4 * mib, tmpfs_bytes=11 * mib),
        ]))
        from multigpubfs.distributed_launch import _segmented_environment_identity
        from multigpubfs.host_memory import HISTORY_TMPFS_ENV, HISTORY_TMPFS_GROUPS_ENV
        from multigpubfs.launch import _COLD_HISTORY_RANK_BUDGET
        from multigpubfs.memory_admission import WorkerPlan

        encoded = json.dumps(manifest, sort_keys=True, separators=(",", ":"))
        rank_envs = [
            WorkerPlan(cold_history=replace(budget, tmpfs_group_manifest=encoded)).apply(
                {_COLD_HISTORY_RANK_BUDGET: "1"},
            ) for budget in budgets
        ]
        self.assertEqual([int(env[HISTORY_TMPFS_ENV]) for env in rank_envs], [23 * mib, 11 * mib, 23 * mib])
        self.assertEqual([env[HISTORY_TMPFS_GROUPS_ENV] for env in rank_envs], [encoded] * 3)
        signatures = [_segmented_environment_identity(env) for env in rank_envs]
        self.assertEqual(signatures, [signatures[0]] * 3)
        changed = dict(manifest, group_by_rank=[1, 0, 0])
        rank_envs[0][HISTORY_TMPFS_GROUPS_ENV] = json.dumps(changed, sort_keys=True, separators=(",", ":"))
        self.assertNotEqual(_segmented_environment_identity(rank_envs[0]), signatures[1])
        variants = (
            dict(third, tmpfs_device="0:43"),
            dict(third, tmpfs_group="distinct-membership"),
            dict(third, tmpfs_grouped_cgroup_identity="b" * 64),
            dict(second, tmpfs_grouped_cgroup_identity="UPPER"),
            dict(second, node="0" * 32),
            dict(second, node="not-a-kernel-id"),
            dict(second, tmpfs_device="0:042"),
            dict(second, tmpfs_device="4294967296:0"),
            dict(second, ram_bytes=mib),
        )
        for mixed in variants:
            with self.subTest(observation=mixed):
                self.assertEqual(grouped_tmpfs_history([first, mixed]), ((), None))
        old = dict(second)
        old.pop("tmpfs_grouped_cgroup_identity")
        self.assertTrue(tmpfs_history_budgets([old], external=True))
        self.assertEqual(grouped_tmpfs_history([first, old]), ((), None))

    @unittest.skipUnless(hasattr(os, "statvfs"), "requires Linux-style filesystem inventory")
    def test_active_host_swap_requires_stable_private_zero_swap_cgroup_and_new_worker(self):
        from multigpubfs.host_memory import HISTORY_TMPFS_CGROUP_ENV
        from multigpubfs.memory_admission import (
            COLD_HISTORY_TMPFS_ABI, COLD_HISTORY_TMPFS_CGROUP_ABI, TMPFS_HISTORY_ARM, TraversalMemory,
            compile_traversal_arms,
        )

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            proc, scratch, group = root / "proc", root / "shmem", root / "cgroup"
            (proc / "self/ns").mkdir(parents=True)
            (proc / "sys/kernel/random").mkdir(parents=True)
            scratch.mkdir()
            group.mkdir()
            (proc / "sys/kernel/random/boot_id").write_text("3ca424c5-1f01-42f9-9d7b-79fa1166f7f8\n")
            (proc / "meminfo").write_text("MemAvailable: 2097152 kB\n")
            (proc / "swaps").write_text("Filename Type Size Used Priority\n/dev/swap file 4096 0 -2\n")
            (proc / "self/cgroup").write_text("0::/\n")
            namespace = proc / "self/ns/cgroup"
            namespace.symlink_to("cgroup:[100]")
            for name, value in (
                ("memory.max", str(512 << 20)), ("memory.current", str(256 << 20)),
                ("cgroup.type", "domain"), ("cgroup.events", "populated 1\nfrozen 0"),
                ("memory.swap.max", "0"), ("memory.swap.current", "0"),
            ):
                (group / name).write_text(value + "\n")

            def major_minor(path):
                device = path.stat().st_dev
                return f"{os.major(device)}:{os.minor(device)}"

            cgroup_mount = f"1 0 {major_minor(group)} / {group} ro - cgroup2 cgroup rw,nsdelegate"
            mounts = proc / "self/mountinfo"

            def mount_according_to(entry):
                mounts.write_text(f"{entry}\n2 0 {major_minor(scratch)} / {scratch} rw - tmpfs tmpfs rw\n")

            mount_according_to(cgroup_mount)
            volume = SimpleNamespace(f_flag=0, f_frsize=4096, f_bavail=1 << 19)
            with (patch("multigpubfs.host_memory._CGROUP_ROOT", group),
                  patch("multigpubfs.host_memory.os.statvfs", return_value=volume)):
                def observe():
                    return cold_history_inventory(scratch, proc, medium="tmpfs")

                policy = root / "shmem_enabled"
                with patch("multigpubfs.host_memory._SHMEM_POLICY", policy):
                    policy.write_text("always [force] never")
                    self.assertIsNone(observe())
                    policy.write_text("force [never]")
                    original = observe()
                    with patch("multigpubfs.host_memory.os.sysconf", return_value=65536):
                        large_pages = observe()
                    self.assertEqual(large_pages["tmpfs_page_reserve_bytes"], (64 + 2) * 65536)
                    limited = dict(large_pages, tmpfs_bytes=2 * 4 * (1 << 20))
                    self.assertFalse(tmpfs_history_budgets([limited]))
                budgets = tmpfs_history_budgets([original] * 2, external=True)
                self.assertEqual(len(budgets), 2)
                self.assertEqual(budgets[0].tmpfs_cgroup_identity, original["tmpfs_cgroup_identity"])
                self.assertEqual((budgets[0].ram_bytes, budgets[0].tmpfs_bytes), (8 << 20, 23 << 20))
                (proc / "swaps").write_text("Filename Type Size Used Priority\n")
                swapless = observe()
                self.assertIsNone(swapless["tmpfs_cgroup_identity"])
                self.assertEqual(grouped_tmpfs_history([swapless] * 2)[0], budgets)
                (proc / "swaps").write_text("Filename Type Size Used Priority\n/dev/swap file 4096 0 -2\n")
                for key, value in (("memory.swap.max", "max"), ("memory.swap.current", "4096")):
                    (group / key).write_text(value)
                    self.assertIsNone(observe(), key)
                    (group / key).write_text("0\n")
                (group / "memory.swap.current").unlink()
                self.assertIsNone(observe())
                (group / "memory.swap.current").write_text("0\n")
                mount_according_to(cgroup_mount.replace(" ro ", " rw "))
                self.assertIsNone(observe())
                mount_according_to(cgroup_mount)
                namespace.unlink()
                namespace.symlink_to("cgroup:[200]")
                other = observe()
                self.assertNotEqual(other["tmpfs_cgroup_identity"], original["tmpfs_cgroup_identity"])
                self.assertFalse(tmpfs_history_budgets([original, other]))

            graph = GraphDefinition.permutation([[1, 2, 0]], [0, 1, 2])
            baseline = TraversalMemory("segmented24", "batch", "BASELINE", {"transport": "exact"})
            capabilities = {COLD_HISTORY_TMPFS_ABI: True, "segmented_exact_cold_history_v1": True,
                            "segmented_exact_exchange_v1": True, "segmented_strategies_v1": {"batch": True}}

            def compile_arms():
                return compile_traversal_arms(
                    graph, "maxmemory", baseline, lambda _: baseline, capabilities, {},
                    balanced_key="current", automatic=True, compact_allowed=False, save_all_states=False,
                    world=2, same_host=True, tmpfs_budget=budgets[0],
                )

            self.assertNotIn(TMPFS_HISTORY_ARM, compile_arms())
            capabilities[COLD_HISTORY_TMPFS_CGROUP_ABI] = True
            guarded = compile_arms()[TMPFS_HISTORY_ARM].memory
            _, worker_env = guarded.compile_launch({})
            self.assertEqual(worker_env[HISTORY_TMPFS_CGROUP_ENV], budgets[0].tmpfs_cgroup_identity)

    @unittest.skipUnless(hasattr(os, "statvfs"), "requires Linux-style filesystem inventory")
    def test_tmpfs_history_shares_cgroup_headroom_and_keeps_worker_media_exclusive(self):
        from multigpubfs.memory_admission import WorkerPlan

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            proc, scratch, cgroup = root / "proc", root / "shmem", root / "cgroup"
            (proc / "self").mkdir(parents=True)
            (proc / "sys/kernel/random").mkdir(parents=True)
            scratch.mkdir()
            cgroup.mkdir()
            (proc / "sys/kernel/random/boot_id").write_text("3ca424c5-1f01-42f9-9d7b-79fa1166f7f8\n")
            (proc / "meminfo").write_text("MemAvailable: 2097152 kB\n")
            (proc / "swaps").write_text("Filename\tType\tSize\tUsed\tPriority\n")
            (proc / "self/cgroup").write_text("0::/group\n")
            (cgroup / "memory.max").write_text(str(512 << 20))
            (cgroup / "memory.current").write_text(str(256 << 20))
            dev = scratch.stat().st_dev
            (proc / "self/mountinfo").write_text(
                f"1 0 0:1 /group {cgroup} rw - cgroup2 cgroup rw\n"
                f"2 0 {os.major(dev)}:{os.minor(dev)} / {scratch} rw - tmpfs tmpfs rw\n"
            )
            volume = SimpleNamespace(f_flag=0, f_frsize=4096, f_bavail=1 << 19)
            with patch("multigpubfs.host_memory.os.statvfs", return_value=volume):
                observation = cold_history_inventory(scratch, proc, medium="tmpfs")
                self.assertEqual(observation["ram_bytes"], 256 << 20)
                self.assertIsNone(cold_history_inventory(scratch, proc))
                (proc / "swaps").write_text("Filename\tType\tSize\tUsed\tPriority\n/dev/swap\tfile\t1\t0\t-2\n")
                self.assertIsNone(cold_history_inventory(scratch, proc, medium="tmpfs"))

            budgets = tmpfs_history_budgets([observation] * 2)
            self.assertEqual(budgets, (ColdHistoryBudget(str(scratch), 8 << 20, 0, tmpfs_bytes=23 << 20),) * 2)
            self.assertFalse(tmpfs_history_budgets([observation, dict(observation, node="another-kernel")]))
            self.assertFalse(tmpfs_history_budgets([observation, dict(observation, tmpfs_device="0:42")]))
            disk = "MGBFS_SEGMENT_HISTORY_DISK_BYTES"
            tmpfs = "MGBFS_SEGMENT_HISTORY_TMPFS_BYTES"
            worker = WorkerPlan(cold_history=budgets[0]).apply({disk: "1"})
            self.assertEqual(worker[tmpfs], str(23 << 20))
            self.assertNotIn(disk, worker)
            worker = WorkerPlan(cold_history=ColdHistoryBudget(str(scratch), 1 << 20, 1 << 20)).apply(worker)
            self.assertNotIn(tmpfs, worker)
            self.assertEqual(worker[disk], str(1 << 20))

    def test_disk_quota_keeps_exact_joint_minimum(self):
        archive = archive_finalization_reserve(25) + 8 * 25 + 256
        disk = 2 * ((1 << 20) + archive)
        first = {"node": "node-a", "directory": "/scratch", "ram_bytes": 32 << 20, "disk_bytes": disk}
        self.assertEqual(cold_history_budgets([first], archive_state_elements=25), (
            ColdHistoryBudget(first["directory"], 8 << 20, 1 << 20, archive),
        ))
        self.assertEqual(cold_history_budgets([dict(first, disk_bytes=disk - 1)], archive_state_elements=25), ())

    def test_explicit_archive_disk_quota_reserves_space_before_history(self):
        archive = 3 << 20
        history = 1 << 20
        observation = {"node": "node-a", "directory": "/scratch", "ram_bytes": 32 << 20,
                       "disk_bytes": 2 * (archive + history), "archive_disk_limit": f"+00{archive}"}
        self.assertEqual(cold_history_budgets([observation], archive_state_elements=25), (
            ColdHistoryBudget("/scratch", 8 << 20, history, archive),
        ))
        for limit in (str(archive + 1), str(1 << 20), "-1", "", str(1 << 64)):
            with self.subTest(limit=limit):
                self.assertEqual(cold_history_budgets(
                    [dict(observation, archive_disk_limit=limit)], archive_state_elements=25,
                ), ())

    @unittest.skipUnless(hasattr(os, "statvfs"), "requires Linux-style filesystem inventory")
    def test_escaped_mount_and_rank_quotas(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            proc = root / "proc"
            scratch = root / "disk volume"
            scratch.mkdir()
            (proc / "self").mkdir(parents=True)
            (proc / "sys/kernel/random").mkdir(parents=True)
            boot = "3ca424c5-1f01-42f9-9d7b-79fa1166f7f8"
            (proc / "sys/kernel/random/boot_id").write_text(boot + "\n")
            (proc / "meminfo").write_text("MemAvailable: 262144 kB\n")
            mount = str(scratch).replace(" ", r"\040")
            device = scratch.stat().st_dev
            device = f"{os.major(device)}:{os.minor(device)}"
            mounts = f"1 0 {device} / / rw - tmpfs tmpfs rw\n2 1 {device} / {mount} rw"
            mountinfo = proc / "self/mountinfo"
            mountinfo.write_text(mounts + " - xfs /dev/disk rw\n")
            volume = SimpleNamespace(f_flag=0, f_frsize=4096, f_bavail=1 << 19)
            with patch("multigpubfs.host_memory.os.statvfs", return_value=volume):
                first = cold_history_inventory(scratch / "future-output", proc)
                self.assertEqual(first, {"node": boot.replace("-", ""), "directory": str(scratch),
                                         "ram_bytes": 256 << 20, "disk_bytes": 2 << 30})
                split = cold_history_inventory(scratch, proc, medium="split_archive")
                self.assertEqual(split, dict(first, filesystem="xfs", device=scratch.stat().st_dev))
                mountinfo.write_text(mounts + " - overlay overlay rw\n")
                self.assertIsNone(cold_history_inventory(scratch, proc, medium="split_archive"))
                self.assertEqual(cold_history_inventory(scratch, proc), first)
                mountinfo.write_text(mounts + " - tmpfs tmpfs rw\n")
                self.assertIsNone(cold_history_inventory(scratch, proc))

            second = dict(first, directory="/other-rank-scratch", disk_bytes=1 << 30)
            third = dict(first, node="node-b")
            self.assertEqual(cold_history_budgets([first, second, third]), (
                ColdHistoryBudget(str(scratch), 32 << 20, 256 << 20),
                ColdHistoryBudget(second["directory"], 32 << 20, 256 << 20),
                ColdHistoryBudget(str(scratch), 64 << 20, 1 << 30),
            ))
            joint = cold_history_budgets([first, second, third], archive_state_elements=25)
            self.assertEqual([item.disk_bytes + item.archive_disk_bytes for item in joint],
                             [256 << 20, 256 << 20, 1 << 30])
            cramped = dict(first, disk_bytes=8 << 20)
            (wide,) = cold_history_budgets([cramped], archive_state_elements=25)
            (packed,) = cold_history_budgets([cramped], archive_state_elements=25, history_coordinate_bytes=1)
            self.assertEqual(wide.disk_bytes + wide.archive_disk_bytes, 4 << 20)
            self.assertEqual(packed.disk_bytes + packed.archive_disk_bytes, 4 << 20)
            self.assertGreater(wide.archive_disk_bytes, 2 << 20)
            self.assertGreater(packed.archive_disk_bytes, wide.archive_disk_bytes)
            cramped["disk_bytes"] = 6 << 20
            self.assertEqual(cold_history_budgets([cramped], archive_state_elements=25), ())


if __name__=='__main__':unittest.main()
