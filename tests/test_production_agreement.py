"""Exercise the production poller with rank-local files and a delayed peer."""

import json
from types import SimpleNamespace

import pytest

from multigpubfs.distributed_launch import _ProductionAgreement


def test_production_agreement_progress_and_backoff(tmp_path):
    published, exchanges = [], []
    local = dict(schema=1, phase="base", rank=0, world=2, descriptor=None, error=None)
    peer = None

    def exchange(key, vote, *, ranks):
        assert ranks == 2
        if key == "production/agreement/finish-prepared/":
            raise RuntimeError("DISTRIBUTED_PEER_ERROR")
        assert key == "production/agreement/base/" and vote == local
        exchanges.append(key)
        return None if peer is None else [vote, peer]

    store = SimpleNamespace(put=lambda key, value: published.append(key), exchange_ranks=exchange)
    bootstrap = tmp_path / "nccl-id"
    bootstrap.write_bytes(bytes(128))
    agreement = _ProductionAgreement(store, "production", bootstrap, 0, 2)
    root = agreement.relay.root
    root.mkdir()
    # Native phase publication can precede the corresponding atomic rename.
    quick = agreement.poll("segmented-host-base")
    assert agreement.delivered and 0 < quick < 0.02 and not exchanges
    (root / "base-rank-0.json").write_text(json.dumps(local))
    waits = [agreement.poll("segmented-host-base") for _ in range(8)]
    assert waits[0] == quick and waits == sorted(waits) and waits[-1] == 0.02
    assert len(exchanges) == len(waits) and not (root / "base-rank-1.json").exists()
    peer = dict(local, rank=1)
    assert agreement.poll("segmented-host-base") == quick
    assert json.loads((root / "base-rank-1.json").read_text()) == peer
    assert [agreement.poll("bfs") for _ in range(3)] == [0.05] * 3
    assert len(exchanges) == len(waits) + 1 and published == ["production/nccl-id"]
    assert agreement.poll("retiring") == quick
    (root / "finish-prepared-rank-0.json").write_text(json.dumps(dict(local, phase="finish-prepared")))
    with pytest.raises(RuntimeError, match="DISTRIBUTED_PEER_ERROR"):
        agreement.poll("segmented-host-finish-prepared")
