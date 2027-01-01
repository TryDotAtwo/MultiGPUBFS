//! Visible host/cgroup headroom for optional proof storage.
//! A hidden backing subtree is not evidence about its ancestors.

use std::io::{self, ErrorKind};
use std::path::{Component, Path, PathBuf};

fn mount_path(s: &str) -> Option<PathBuf> {
    use std::os::unix::ffi::OsStringExt;
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'\\' {
            let digits = b.get(i + 1..i + 4)?;
            if !digits.iter().all(|x| matches!(x, b'0'..=b'7')) {
                return None;
            }
            let num = (digits[0] - b'0') as u16 * 64
                + (digits[1] - b'0') as u16 * 8
                + (digits[2] - b'0') as u16;
            if num == 0 || num > 255 {
                return None;
            }
            out.push(num as u8);
            i += 4;
        } else {
            out.push(b[i]);
            i += 1;
        }
    }
    let path = PathBuf::from(std::ffi::OsString::from_vec(out));
    if path.is_absolute()
        && path
            .components()
            .all(|c| matches!(c, Component::RootDir | Component::Normal(_)))
    {
        Some(path)
    } else {
        None
    }
}
fn kb(line: &str, name: &str) -> Option<u64> {
    line.strip_prefix(name)?
        .split_whitespace()
        .next()?
        .parse::<u64>()
        .ok()?
        .checked_mul(1024)
}
fn controller_path_groups(data: &str) -> Option<Vec<(bool, PathBuf)>> {
    if data.trim().is_empty() {
        return None;
    }
    let mut result = Vec::new();
    for line in data.lines() {
        let mut f = line.splitn(3, ':');
        let id = f.next()?;
        let ctr = f.next()?;
        let location = f.next()?;
        let v2 = ctr.is_empty();
        if v2 && id != "0" {
            return None;
        }
        if v2 || ctr.split(',').any(|c| c == "memory") {
            let p = PathBuf::from(location);
            if !p.is_absolute()
                || !p
                    .components()
                    .all(|c| matches!(c, Component::RootDir | Component::Normal(_)))
            {
                return None;
            }
            result.push((v2, p));
        }
    }
    Some(result)
}
fn mount_candidates(data: &str, v2: bool) -> Vec<PathBuf> {
    data.lines()
        .filter_map(|line| {
            let (left, right) = line.split_once(" - ")?;
            let mut fields = left.split_whitespace().skip(3);
            let root = mount_path(fields.next()?)?;
            let mount = mount_path(fields.next()?)?;
            let mut fs = right.split_whitespace();
            let kind = fs.next()?;
            let _source = fs.next()?;
            let options = fs.next()?;
            // Only a full hierarchy root exposes all ancestors. A cgroup
            // namespace's backing subtree does not establish total headroom.
            if root != Path::new("/")
                || if v2 {
                    kind != "cgroup2"
                } else {
                    kind != "cgroup" || !options.split(',').any(|x| x == "memory")
                }
            {
                return None;
            }
            Some(mount)
        })
        .collect()
}
fn hierarchy(
    mount: &Path,
    group: &Path,
    v2: bool,
    read: &impl Fn(&Path) -> io::Result<String>,
) -> Option<u64> {
    let mut path = mount.join(group.strip_prefix("/").ok()?);
    let mut available = u64::MAX;
    loop {
        let max = read(&path.join(if v2 {
            "memory.max"
        } else {
            "memory.limit_in_bytes"
        }));
        let used = read(&path.join(if v2 {
            "memory.current"
        } else {
            "memory.usage_in_bytes"
        }));
        match (max, used) {
            (Ok(max), Ok(used)) => {
                let usage = used.trim().parse::<u64>().ok()?;
                if max.trim() != "max" {
                    let cap = max.trim().parse::<u64>().ok()?;
                    available = available.min(cap.saturating_sub(usage));
                } else if !v2 {
                    return None;
                }
            }
            (Err(max), Err(used))
                if v2
                    && max.kind() == ErrorKind::NotFound
                    && used.kind() == ErrorKind::NotFound
                    && read(&path.join("cgroup.controllers")).is_ok() =>
            {
                // Top-level or a child without an enabled memory
                // controller. Ancestors are still independently read.
            }
            _ => return None,
        }
        if path == mount {
            break;
        }
        if !path.pop() {
            return None;
        }
    }
    Some(available)
}
pub(crate) fn headroom_with(read: &impl Fn(&Path) -> io::Result<String>) -> Option<u64> {
    let mem = read(Path::new("/proc/meminfo")).ok()?;
    let mut bytes = mem.lines().find_map(|l| kb(l, "MemAvailable:"))?;
    let groups = controller_path_groups(&read(Path::new("/proc/self/cgroup")).ok()?)?;
    let mounts = read(Path::new("/proc/self/mountinfo")).ok()?;
    // If a controller is reported but no complete visible hierarchy
    // can be read, decline this optional allocation.
    for (v2, group) in groups {
        let limit = mount_candidates(&mounts, v2)
            .iter()
            .filter_map(|m| hierarchy(m, &group, v2, read))
            .min()?;
        bytes = bytes.min(limit);
    }
    // An explicit finite process address-space hard/soft limit can be
    // tighter than physical RAM; the soft limit controls allocation.
    let limits = read(Path::new("/proc/self/limits")).ok()?;
    let address = limits
        .lines()
        .find_map(|l| l.strip_prefix("Max address space"))?
        .split_whitespace()
        .next()?;
    if address != "unlimited" {
        let cap = address.parse::<u64>().ok()?;
        let status = read(Path::new("/proc/self/status")).ok()?;
        let used = status.lines().find_map(|l| kb(l, "VmSize:"))?;
        bytes = bytes.min(cap.saturating_sub(used));
    }
    Some(bytes)
}
pub(crate) fn live_headroom() -> Option<u64> {
    headroom_with(&|p| std::fs::read_to_string(p))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;
    fn fake(group: &str, entry: &str) -> BTreeMap<String, String> {
        BTreeMap::from([
            ("/proc/meminfo".into(), "MemAvailable: 1000 kB\n".into()),
            ("/proc/self/cgroup".into(), group.into()),
            ("/proc/self/mountinfo".into(), entry.into()),
            (
                "/proc/self/limits".into(),
                "Max address space         unlimited unlimited bytes\n".into(),
            ),
        ])
    }
    fn get(m: &BTreeMap<String, String>) -> Option<u64> {
        headroom_with(&|p| {
            m.get(p.to_str().unwrap())
                .cloned()
                .ok_or_else(|| io::Error::from(ErrorKind::NotFound))
        })
    }
    #[test]
    fn nested_v2_uses_tightest_visible_ancestor() {
        let mut m = fake("0::/worker/job\n", "1 0 0:1 / /cg rw - cgroup2 cgroup rw\n");
        for (path, value) in [
            ("/cg/cgroup.controllers", "memory"),
            ("/cg/worker/memory.max", "500"),
            ("/cg/worker/memory.current", "300"),
            ("/cg/worker/job/memory.max", "max"),
            ("/cg/worker/job/memory.current", "100"),
        ] {
            m.insert(path.into(), value.into());
        }
        assert_eq!(get(&m), Some(200));
        m.remove("/cg/worker/memory.current");
        assert_eq!(get(&m), None);
    }
    #[test]
    fn v1_and_process_limit() {
        let mut m = fake(
            "5:memory:/x\n",
            "1 0 0:1 / /cg rw - cgroup memory rw,memory\n",
        );
        for (path, value) in [
            ("/cg/memory.limit_in_bytes", "1000000"),
            ("/cg/memory.usage_in_bytes", "0"),
            ("/cg/x/memory.limit_in_bytes", "900000"),
            ("/cg/x/memory.usage_in_bytes", "1000"),
            ("/proc/self/limits", "Max address space 50000 50000 bytes"),
            ("/proc/self/status", "VmSize: 25 kB"),
        ] {
            m.insert(path.into(), value.into());
        }
        assert_eq!(get(&m), Some(24400));
    }
    #[test]
    fn concealed_ancestor_refuses_to_infer_headroom() {
        let m = fake("0::/\n", "1 0 0:1 /hidden /cg rw - cgroup2 cgroup rw\n");
        assert_eq!(get(&m), None);
    }
}
