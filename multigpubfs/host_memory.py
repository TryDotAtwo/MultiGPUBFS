"""Cold launch inventory; no host checks in the GPU iteration path."""
from dataclasses import dataclass, replace
from hashlib import sha256
import logging
from pathlib import Path
import os
import re,shutil,tempfile
from uuid import UUID


def _mountinfo_path(value):
    return Path(re.sub(r"\\([0-7]{3})", lambda match: chr(int(match[1], 8)), value))

def inventory(proc=Path('/proc'), *, require_cgroup=False):
 limits=[];sources=[];checked_cgroup=False;incomplete_cgroup=False
 try:
  for line in (proc/'meminfo').read_text().splitlines():
   if line.startswith('MemAvailable:'):limits.append(int(line.split()[1])*1024);sources.append('MemAvailable')
 except (OSError,ValueError):pass
 try:
  groups=[line.split(':',2) for line in (proc/'self/cgroup').read_text().splitlines()]
  for line in (proc/'self/mountinfo').read_text().splitlines():
   left,right=line.split(' - ',1);fields=left.split();kind=right.split()[0]
   if kind not in ('cgroup','cgroup2'):continue
   root=_mountinfo_path(fields[3]);mount=_mountinfo_path(fields[4]);v2=kind=='cgroup2'
   for _,controllers,location in groups:
    if (v2 and controllers) or (not v2 and 'memory' not in controllers.split(',')):continue
    group = Path(location)
    if not group.is_absolute() or '..' in group.parts:
     continue
    try:
     relative = group.relative_to(root)
    except ValueError:
     # A container can report its cgroup relative to the namespace root
     # while mountinfo names the backing subtree in the host hierarchy.
     # Resolve this mismatch only when the process reports the root itself.
     if group != Path('/'):
      continue
     relative = Path()
    node=mount/relative
    while True:
     try:
      maximum=(node/('memory.max' if v2 else 'memory.limit_in_bytes')).read_text().strip()
      current=int((node/('memory.current' if v2 else 'memory.usage_in_bytes')).read_text())
      if maximum!='max' and int(maximum)<1<<60:limits.append(max(0,int(maximum)-current));sources.append(str(node))
      checked_cgroup=True
     except FileNotFoundError:
      # The top-level cgroup v2 has no memory.max or memory.current files.
      if v2 and node==mount and root==Path('/') and (mount/'cgroup.controllers').is_file():
       checked_cgroup=True
      else:incomplete_cgroup=True
     except (OSError,ValueError):incomplete_cgroup=True
     if node==mount:break
     node=node.parent
 except (OSError,ValueError):pass
 available=min(limits) if limits else None
 if require_cgroup and (not checked_cgroup or incomplete_cgroup or 'MemAvailable' not in sources):available=None
 return {'available_bytes':available,'sources':sources}


def kernel_boot_id(proc=Path("/proc")):
    """Identify ranks sharing a Linux kernel, including separate UTS namespaces."""
    try:
        boot = UUID((proc / "sys/kernel/random/boot_id").read_text(encoding="ascii").strip())
    except (OSError, ValueError):
        return None
    return boot.hex if boot.int else None


def mapped_hash_inventory(proc=Path("/proc")):
    node = kernel_boot_id(proc)
    if node is None:
        return None
    available = inventory(proc)["available_bytes"]
    return (node, available) if available is not None else None


_LOCAL_DISK_FILESYSTEMS = frozenset({
    "bcachefs", "btrfs", "ext2", "ext3", "ext4", "f2fs", "jfs", "overlay", "xfs", "zfs",
})
# Keep in sync with ColdHistorySpec::admit_split_archive. The upper layer
# of an overlay need not be on a disk independent of the tmpfs memory pool.
SPLIT_ARCHIVE_FILESYSTEMS = _LOCAL_DISK_FILESYSTEMS - {"overlay"}
STATE_ARCHIVE_DISK_ENV = "MGBFS_STATE_ARCHIVE_DISK_BYTES"
HISTORY_TMPFS_ENV = "MGBFS_SEGMENT_HISTORY_TMPFS_BYTES"
HISTORY_TMPFS_CGROUP_ENV = "MGBFS_SEGMENT_HISTORY_TMPFS_CGROUP"
HISTORY_TMPFS_GROUPS_ENV = "MGBFS_SEGMENT_HISTORY_TMPFS_GROUPS"
_CGROUP_ROOT = Path("/sys/fs/cgroup")
_SHMEM_POLICY = Path("/sys/kernel/mm/transparent_hugepage/shmem_enabled")

# Match TmpfsHistory::certify. The cgroup guard checks these against live
# headroom at startup. They are part of the existing native storage contract.
_TMPFS_RESERVE_FACTOR = 4
_TMPFS_METADATA_BYTES = 1 << 20


def _tmpfs_page_reserve(options):
    """One partial page per u64 merge level and two live compaction files."""
    try:
        policy = _SHMEM_POLICY.read_text().split()
    except FileNotFoundError:
        policy = ()
    if ({"[force]", "[-2]"}.intersection(policy)
            or any(opt.startswith("huge=") and opt not in {"huge=never", "huge=0"} for opt in options)):
        return None
    page = os.sysconf("SC_PAGE_SIZE")
    return page * (64 + 2) if page > 0 else None


def parse_archive_disk_budget(value):
    """Match the native positive decimal u64 setting."""
    if not isinstance(value, str) or not re.fullmatch(r"\+?[0-9]+", value):
        return None
    digits = value.removeprefix("+").lstrip("0")
    if not digits or len(digits) > 20:
        return None
    budget = int(digits)
    return budget if budget < 1 << 64 else None


def archive_finalization_reserve(state_elements):
    # The native writer reserves blocks for terminal samples and metadata.
    return (1 << 20) + 44_000 * state_elements


@dataclass(frozen=True)
class ColdHistoryBudget:
    directory: str
    ram_bytes: int
    disk_bytes: int
    archive_disk_bytes: int | None = None
    tmpfs_bytes: int | None = None
    tmpfs_cgroup_identity: str | None = None
    tmpfs_group_manifest: str | None = None


def _zero_swap_cgroup(proc):
    """Identify a provider-controlled cgroup v2 for freshly written tmpfs pages."""
    if (proc / "self/cgroup").read_text().strip() != "0::/":
        return None
    root = _CGROUP_ROOT
    info = root.stat()
    device = f"{os.major(info.st_dev)}:{os.minor(info.st_dev)}"
    mounts = []
    for line in (proc / "self/mountinfo").read_text().splitlines():
        left, right = line.split(" - ", 1)
        fields = left.split()
        if _mountinfo_path(fields[4]) == root:
            mounts.append((fields, right.split()))
    if len(mounts) != 1:
        return None
    (fields, (kind, _, options)) = mounts[0]
    if (fields[2:4] != [device, "/"] or "ro" not in fields[5].split(",")
            or kind != "cgroup2" or "nsdelegate" not in options.split(",")
            or (root / "cgroup.type").read_text().strip() != "domain"
            or "populated 1" not in (root / "cgroup.events").read_text().splitlines()
            or any((root / f"memory.swap.{key}").read_text().strip() != "0" for key in ("max", "current"))):
        return None
    namespace = os.readlink(proc / "self/ns/cgroup")
    if not re.fullmatch(r"cgroup:\[[1-9][0-9]*\]", namespace):
        return None
    return sha256(f"{namespace}:{info.st_dev}:{info.st_ino}".encode("ascii")).hexdigest()


def cold_history_inventory(scratch, proc=Path("/proc"), *, medium="disk"):
    """Read the actual writable mount and host headroom for exact history."""
    if medium not in {"disk", "tmpfs", "split_archive"}:
        raise ValueError("unknown exact history medium")
    try:
        path = Path(scratch).resolve()
        while not path.exists():
            path = path.parent
        if not path.is_dir() or not os.access(path, os.W_OK | os.X_OK):
            return None
        node = kernel_boot_id(proc)
        if node is None:
            return None
        # Use the actual mount for this directory, including a deeper bind
        # or volume mount inside a writable container overlay.
        stat = path.stat()
        device = f"{os.major(stat.st_dev)}:{os.minor(stat.st_dev)}"
        mount = None
        for line in (proc / "self/mountinfo").read_text().splitlines():
            left, right = line.split(" - ", 1)
            fields = left.split()
            if fields[2] != device:
                continue
            point = _mountinfo_path(fields[4])
            depth = len(point.parts)
            if path.is_relative_to(point) and (mount is None or depth >= mount[0]):
                kind, _, options = right.split()[:3]
                mount = (depth, kind, fields[5].split(","), options.split(","))
        kinds = {"tmpfs"} if medium == "tmpfs" else _LOCAL_DISK_FILESYSTEMS
        if medium == "split_archive":
            kinds = SPLIT_ARCHIVE_FILESYSTEMS
        if mount is None or mount[1] not in kinds or "rw" not in mount[2]:
            return None
        volume = os.statvfs(path)
        if volume.f_flag & os.ST_RDONLY:
            return None
        cgroup_identity = grouped_identity = None
        if medium == "tmpfs":
            # Count base-page file storage only when swapping is disabled
            # globally or for the cgroup that allocates these fresh pages.
            swaps = (proc / "swaps").read_text().splitlines()
            page_reserve = _tmpfs_page_reserve(mount[3])
            if not swaps or not swaps[0].startswith("Filename") or page_reserve is None:
                return None
            try:
                grouped_identity = _zero_swap_cgroup(proc)
            except (IndexError, OSError, ValueError):
                pass
            if len(swaps) != 1:
                if grouped_identity is None:
                    return None
                cgroup_identity = grouped_identity
        ram = inventory(proc, require_cgroup=medium == "tmpfs")["available_bytes"]
        if ram is None:
            return None
        result = {"node": node, "directory": str(path), "ram_bytes": ram}
        space = volume.f_frsize * volume.f_bavail
        if medium == "tmpfs":
            try:
                namespace = os.readlink(proc / "self/ns/cgroup")
                membership = (proc / "self/cgroup").read_text().strip()
            except OSError:
                namespace = membership = ""
            group = sha256(f"{namespace}:{membership}".encode()).hexdigest() if namespace and membership else None
            result.update(tmpfs_bytes=space, tmpfs_device=device, tmpfs_group=group,
                          tmpfs_page_reserve_bytes=page_reserve,
                          tmpfs_cgroup_identity=cgroup_identity)
            if grouped_identity is not None:
                result["tmpfs_grouped_cgroup_identity"] = grouped_identity
            return result
        if medium == "split_archive":
            return dict(result, disk_bytes=space, filesystem=mount[1], device=stat.st_dev)
        return dict(result, disk_bytes=space)
    except (AttributeError, IndexError, OSError, RuntimeError, ValueError):
        return None


def cold_history_budgets(rank_observations, *, archive_state_elements=None, history_coordinate_bytes=8):
    """Reserve each rank's optional archive_disk_limit within its share of the node."""
    minimum_history = 1 << 20
    minimum_archive = 0
    if archive_state_elements is not None:
        archive_row = 8 * archive_state_elements
        minimum_archive = archive_finalization_reserve(archive_state_elements) + archive_row + 256
        # Account for both inputs and the replacement during compaction.
        history_row = 2 * (8 + history_coordinate_bytes * archive_state_elements)
    minimum_disk = minimum_history + minimum_archive

    observations = []
    nodes = {}
    for row in rank_observations:
        if (not isinstance(row, dict)
                or not all(isinstance(row.get(key), str) and row[key] for key in ("node", "directory"))
                or not all(type(row.get(key)) is int and row[key] > 0 for key in ("ram_bytes", "disk_bytes"))):
            return ()
        explicit = row.get("archive_disk_limit") if minimum_archive else None
        archive_disk = None
        if explicit is not None:
            archive_disk = parse_archive_disk_budget(explicit)
            if archive_disk is None or archive_disk < minimum_archive:
                return ()
        observation = row, archive_disk
        observations.append(observation)
        nodes.setdefault(row["node"], []).append(observation)

    limits = {}
    for node, rows in nodes.items():
        # Independent overlay mount IDs can share a backing volume. Budget
        # the smallest visible free space once for all ranks on this node.
        ram = min(64 << 20, min(row["ram_bytes"] for row, _ in rows) // (4 * len(rows)))
        disk_pool = min(row["disk_bytes"] for row, _ in rows) // 2
        archive_caps = [cap for _, cap in rows if cap is not None]
        if archive_caps and len(archive_caps) != len(rows):
            return ()
        disk = (disk_pool - sum(archive_caps)) // len(rows)
        required = minimum_history if archive_caps else minimum_disk
        # The native planner checks its final width-dependent RAM footprint.
        if ram < minimum_history or disk < required:
            return ()
        # Small changes in free space should keep the actual recipe and its
        # session cache key stable. Preserve admission at the exact minimum.
        disk_step = 1 << min(25, max(0, disk.bit_length() - 9))
        disk = max(required, disk // disk_step * disk_step)
        implicit_archive = None
        if minimum_archive and not archive_caps:
            remaining = disk - minimum_disk
            implicit_archive = minimum_archive + remaining * archive_row // (archive_row + history_row)
            disk -= implicit_archive
        limits[node] = ram, disk, implicit_archive

    budgets = []
    for row, cap in observations:
        ram, disk, implicit_archive = limits[row["node"]]
        budgets.append(ColdHistoryBudget(row["directory"], ram, disk, cap or implicit_archive))
    return tuple(budgets)


def tmpfs_history_budgets(rank_observations, *, external=False):
    """Share one observed filesystem and one host/cgroup memory pool among local ranks."""
    rows = tuple(rank_observations)
    if not rows or any(
        not isinstance(row, dict) or not all(isinstance(row.get(key), str) and row[key]
                                             for key in ("node", "directory", "tmpfs_device"))
        or not all(type(row.get(key)) is int and row[key] > 0 for key in ("ram_bytes", "tmpfs_bytes"))
        for row in rows
    ):
        return ()
    if len({(row["node"], row["tmpfs_device"]) for row in rows}) != 1:
        return ()
    if external and (not isinstance(rows[0].get("tmpfs_group"), str) or not rows[0]["tmpfs_group"]
                     or any(row.get("tmpfs_group") != rows[0]["tmpfs_group"] for row in rows)):
        return ()
    identity = rows[0].get("tmpfs_cgroup_identity")
    if ((identity is not None and (not isinstance(identity, str) or not re.fullmatch(r"[0-9a-f]{64}", identity)))
            or any(row.get("tmpfs_cgroup_identity") != identity for row in rows)):
        return ()
    count = len(rows)
    # The quarter of available host/cgroup memory includes both userspace
    # scratch and tmpfs data pages. Leave additional room for file metadata.
    per_rank = min(row["ram_bytes"] for row in rows) // (_TMPFS_RESERVE_FACTOR * count)
    scratch = min(64 << 20, per_rank // 4)
    volume_share = min(row["tmpfs_bytes"] for row in rows) // (2 * count)
    files = min(volume_share, per_rank - scratch - _TMPFS_METADATA_BYTES) // (1 << 20) * (1 << 20)
    # Older peers omit the reserve and still enforce it at native startup.
    reserves = [row.get("tmpfs_page_reserve_bytes", 0) for row in rows]
    if (scratch < 1 << 20 or files < 2 << 20
            or any(type(reserve) is not int or not 0 <= reserve < files for reserve in reserves)):
        return ()
    return tuple(ColdHistoryBudget(row["directory"], scratch, 0, tmpfs_bytes=files, tmpfs_cgroup_identity=identity)
                 for row in rows)


def local_tmpfs_refusal(env, world):
    """Recheck the exact local request without changing its quota or storage identity."""
    ram = parse_archive_disk_budget(env.get("MGBFS_SEGMENT_HISTORY_RAM_BYTES"))
    quota = parse_archive_disk_budget(env.get(HISTORY_TMPFS_ENV))
    if ram is None or quota is None:
        raise ValueError("EXACT_HISTORY_LIMIT_REQUIRED")
    if "MGBFS_SEGMENT_HISTORY_DISK_BYTES" in env:
        raise ValueError("EXACT_HISTORY_MEDIUM_CONFLICT")
    path = Path(env["MGBFS_SEGMENT_HISTORY_DIRECTORY"])
    if not path.is_dir():
        return "EXACT_HISTORY_TMPFS_DIRECTORY"
    live = cold_history_inventory(path, medium="tmpfs")
    if live is None:
        return "EXACT_HISTORY_TMPFS_UNVERIFIED"
    expected = env.get(HISTORY_TMPFS_CGROUP_ENV)
    if expected is not None:
        # A cgroup guard remains binding when global swap has since been disabled.
        if expected != live.get("tmpfs_grouped_cgroup_identity"):
            return "EXACT_HISTORY_TMPFS_CGROUP"
        if (ram + quota + _TMPFS_METADATA_BYTES) * _TMPFS_RESERVE_FACTOR * world > live["ram_bytes"]:
            return "EXACT_HISTORY_TMPFS_LIMIT"
    elif live["tmpfs_cgroup_identity"] is not None:
        return "EXACT_HISTORY_TMPFS_SWAP"
    if quota <= live["tmpfs_page_reserve_bytes"] or quota * world > live["tmpfs_bytes"]:
        return "EXACT_HISTORY_TMPFS_LIMIT"
    return None


def split_archive_history_budget(graph, parent, world):
    """Local ranks share one certified tmpfs pool and a separate disk writer pool."""
    disk = cold_history_inventory(parent, medium="split_archive")
    if disk is None or world < 1:
        return None
    scratch = cold_history_inventory("/dev/shm", medium="tmpfs")
    if not scratch or scratch["node"] != disk["node"]:
        return None
    # Even on a machine with no active swaps the split ABI requires a
    # cgroup proof that remains checkable after the first layer.
    identity = scratch.get("tmpfs_cgroup_identity") or scratch.get("tmpfs_grouped_cgroup_identity")
    if not identity:
        return None
    budgets = tmpfs_history_budgets([dict(scratch, tmpfs_cgroup_identity=identity)] * world)
    if not budgets:
        return None
    # Free space already excludes the retained generation. The restart
    # planner separately deducts its bytes from any explicit user cap.
    cap = (disk["disk_bytes"] - _compact_output_reserve(graph, world)) // world
    if cap < archive_finalization_reserve(graph.state_elements) + graph.state_elements * 8 + 256:
        return None
    return replace(budgets[0], archive_disk_bytes=cap)


def grouped_tmpfs_history(rank_observations):
    """Compile equal per-rank quotas within each independently guarded kernel."""
    groups_by_boot = {}
    group_by_rank = []
    for rank, row in enumerate(rank_observations):
        if not isinstance(row, dict):
            return (), None
        boot = row.get("node")
        device = row.get("tmpfs_device")
        identity = row.get("tmpfs_grouped_cgroup_identity")
        if (not isinstance(boot, str) or not re.fullmatch(r"[0-9a-f]{32}", boot) or boot == "0" * 32
                or not isinstance(device, str) or not re.fullmatch(r"(?:0|[1-9][0-9]{0,9}):(?:0|[1-9][0-9]{0,9})", device)
                or any(int(component) >= 1 << 32 for component in device.split(":"))
                or not isinstance(identity, str) or not re.fullmatch(r"[0-9a-f]{64}", identity)
                or row.get("tmpfs_cgroup_identity") not in (None, identity)
                or not all(type(row.get(key)) is int and 0 < row[key] < 1 << 64
                           for key in ("ram_bytes", "tmpfs_bytes"))):
            return (), None
        # A single kernel can expose multiple device and cgroup views of
        # overlapping RAM. Admit one proved pool per boot.
        if boot not in groups_by_boot:
            groups_by_boot[boot] = (len(groups_by_boot), [])
        group_id, members = groups_by_boot[boot]
        members.append((rank, dict(row, tmpfs_cgroup_identity=identity)))
        group_by_rank.append(group_id)

    if not groups_by_boot:
        return (), None
    budgets = [None] * len(group_by_rank)
    manifest_groups = []
    for boot, (_, members) in groups_by_boot.items():
        ranks, rows = zip(*members)
        group_budgets = tmpfs_history_budgets(rows, external=True)
        if not group_budgets:
            return (), None
        for rank, budget in zip(ranks, group_budgets, strict=True):
            budgets[rank] = budget
        common = group_budgets[0]
        manifest_groups.append(dict(boot_id=boot, device=rows[0]["tmpfs_device"],
                                    cgroup_identity=common.tmpfs_cgroup_identity,
                                    ram_bytes=common.ram_bytes, tmpfs_bytes=common.tmpfs_bytes))
    return tuple(budgets), dict(version=1, group_by_rank=group_by_rank, groups=manifest_groups)


def private_tmpfs_history(env):
    """Give a launched rank private scratch without changing the admitted mount identity."""
    if HISTORY_TMPFS_ENV not in env:
        return env, None
    key = "MGBFS_SEGMENT_HISTORY_DIRECTORY"
    path = tempfile.mkdtemp(prefix="mgbfs-history-", dir=env[key])
    return dict(env, **{key: path}), path


def release_private_tmpfs_history(path):
    """Retire reaped-rank files without replacing the rank's run outcome."""
    if path is None:
        return
    try:
        shutil.rmtree(path)
    except FileNotFoundError:
        pass
    except OSError as error:
        logging.getLogger(__name__).warning("Could not remove retired rank history at %s: %s", path, error)


COMPACT_CONTROL_BYTES = 64 << 20


def _compact_output_reserve(graph, world):
    payload = 2000 * graph.state_elements * 22 + (1 << 20)
    return COMPACT_CONTROL_BYTES + payload * 4 + len(graph.to_json()) * 4 + world * (1 << 20)


class HostMemoryAdmissionError(RuntimeError):
    code = "HOST_MEMORY_ADMISSION_FAILED"


class HostDiskAdmissionError(RuntimeError):
    code = "HOST_DISK_ADMISSION_FAILED"


def admit(graph,world=1,external=False,output=None):
 info=inventory()
 # Compact retention is globally <=1999 rows. Allow Python integers/lists,
 # simultaneous parsed receipts, serialization and graph definition copies.
 required=COMPACT_CONTROL_BYTES+2000*graph.state_elements*192+len(graph.to_json())*8+(world*(1<<20) if external else 0)
 payload=2000*graph.state_elements*22+(1<<20)
 if external and payload>64<<20:raise RuntimeError('HOST_CONTROL_PAYLOAD_EXCEEDS_LIMIT')
 available=info['available_bytes']
 if available is not None and required>available//2:
  raise HostMemoryAdmissionError(
   f'{HostMemoryAdmissionError.code}: estimated cold control memory {required}; available {available}')
 disk=[]
 if output is not None:
  # Native rank snapshots and final merged JSON coexist. Pilots live in temp.
  disk_required=_compact_output_reserve(graph,world)
  targets = [Path(output)]
  if not external:
   # Local native admission and profiling can use system scratch. External
   # production stages each rank's definition and output under output.parent.
   targets.append(Path(tempfile.gettempdir()))
  checked_filesystems = set()
  for target in targets:
   while not target.exists():target=target.parent
   filesystem = target.stat().st_dev
   if filesystem in checked_filesystems:
    continue
   checked_filesystems.add(filesystem)
   free=shutil.disk_usage(target).free
   if free<disk_required:
    raise HostDiskAdmissionError(
     f'{HostDiskAdmissionError.code}: estimated compact output {disk_required}; free {free}')
   disk.append({'free_bytes':free,'estimated_required_bytes':disk_required})
 return dict(info,estimated_control_bytes=required,disk=disk,scope='cold compact control/output estimate; excludes native pinned transfer allocations')
