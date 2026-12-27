"""Host workspace for exact structural proofs. No speed or orbit estimates."""

from struct import calcsize
from sys import getsizeof

from .host_memory import inventory


class ProofStorageExceeded(Exception):
    """Decline an optional proof before publishing any partial evidence."""


class ProofStorage:
    """Track compulsory objects added since the last live memory reading.

    A fresh phase can release scratch and reclaim memory. Count newly
    retained references and containers only, never the entire set of
    possible states. Physical allocations can still fail independently.
    """

    pointer = calcsize("P")
    tuple_header = getsizeof(())

    def __init__(self, check):
        self.check = check
        self.refresh()

    def refresh(self):
        self.check()
        self.remaining = inventory()["available_bytes"]
        self.check()

    def fits(self, size):
        self.check()
        if self.remaining is not None and size > self.remaining:
            raise ProofStorageExceeded

    def retain(self, size):
        self.fits(size)
        if self.remaining is not None:
            self.remaining -= size

    def tuple_bytes(self, width):
        return self.tuple_header + width * self.pointer
