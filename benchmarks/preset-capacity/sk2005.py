"""Run in an empty Vast working directory with JDK 17, Maven and curl.
Allow 16 GiB host RAM and 22 GiB free disk. Run python sk2005.py prepare
once, then before and after on the same files. Only publish JSON results.
Source and citation instructions: https://law.di.unimi.it/webdata/sk-2005/
P. Boldi and S. Vigna, The WebGraph Framework I, WWW 2004.
"""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from real_csr import measure, require

BASE = "http://data.law.di.unimi.it/webdata/sk-2005/sk-2005"
N, E = 50_636_154, 1_949_412_601


def prepare():
    from multigpubfs import CsrDataset

    files = {}
    for suffix in ("properties", "graph"):
        path = Path("sk-2005." + suffix)
        subprocess.run(["curl", "-fsSL", "--retry", "3", "--max-time", "600",
                        "-o", str(path), BASE + "." + suffix], check=True)
        with path.open("rb") as f:
            files[path.name] = hashlib.file_digest(f, "sha256").hexdigest()
    Path("decoder.xml").write_text("""<project>
      <modelVersion>4.0.0</modelVersion><groupId>local</groupId>
      <artifactId>sk-decoder</artifactId><version>1</version>
      <dependencies><dependency><groupId>it.unimi.dsi</groupId>
      <artifactId>webgraph</artifactId><version>3.6.10</version></dependency></dependencies>
    </project>""")
    subprocess.run(["mvn", "-q", "-f", "decoder.xml",
                    "org.apache.maven.plugins:maven-dependency-plugin:3.6.1:build-classpath",
                    "-Dmdep.outputFile=decoder.cp"], check=True)
    Path("dataset").mkdir()
    subprocess.run(["java", "-Xmx12g", "-cp", Path("decoder.cp").read_text().strip(),
                    str(Path(__file__).with_name("Sk2005.java"))], check=True)
    root, visits = map(int, Path("oracle.txt").read_text().split())
    dist = np.fromfile("oracle.i32", dtype="<i4")
    require(dist.size == N and dist[root] == 0, "invalid oracle")
    np.save("distance.npy", dist)
    dataset = CsrDataset.from_files([Path(f"dataset/rank-{i}.mgcsr") for i in range(2)])
    require(sum(s.edge_count for s in dataset.shards) == E, "edge count mismatch")
    metadata = dict(url=BASE + ".graph", source_sha256=files, vertices=N, directed_edges=E,
                    root=root, reachable_edges=visits, shards=[s.sha256 for s in dataset.shards],
                    shard_bytes=[s.path.stat().st_size for s in dataset.shards])
    Path("input.json").write_text(json.dumps(metadata))
    print(metadata, flush=True)


if __name__ == "__main__":
    mode, = sys.argv[1:]
    require(mode in ("prepare", "before", "after"), "expected prepare, before or after")
    if mode == "prepare":
        prepare()
    else:
        measure(mode)
