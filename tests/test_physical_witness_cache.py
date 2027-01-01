from multigpubfs.physical_witness_cache import PhysicalWitnessCache
from multigpubfs.structural_storage import ProofStorageExceeded


class Storage:
    pointer=8
    refuse=False
    def retain(self,_):
        if self.refuse: raise ProofStorageExceeded
    def refresh(self): pass


def test_exact_keys_and_resource_fallback():
    storage=Storage()
    cache=PhysicalWitnessCache(storage)
    cache.start_layer()
    assert not cache.seen((1,0))
    cache.record((1,0),1)
    assert cache.seen((1,0))
    assert not cache.seen((0,1))
    storage.refuse=True
    cache.record((0,1),1)
    assert not cache.seen((1,0))
    assert not cache.known and not cache.allowed
    cache.start_layer()
    assert not cache.active
    assert cache.stats["resource_deferred"]==1


def test_cost_receipt_and_layer_reprobe(monkeypatch):
    import multigpubfs.physical_witness_cache as module
    clock=iter(range(100))
    monkeypatch.setattr(module,"perf_counter",lambda:next(clock))
    cache=PhysicalWitnessCache(Storage())
    cache.start_layer()
    assert not cache.seen((0,))
    cache.record((0,),10)
    cache.finish_row()
    assert not cache.active and cache.stats["price_deferred"]==1
    cache.start_layer()
    assert cache.seen((0,))
    cache.finish_row()
    assert cache.active
    assert cache.saved==10 and cache.overhead==3
