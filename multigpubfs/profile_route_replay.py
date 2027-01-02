"""Warm structural subroute evidence, bound to the exact public request."""
from dataclasses import dataclass
from time import perf_counter

from .host_memory import inventory


def available_memory():
    return inventory()["available_bytes"]


@dataclass(frozen=True)
class ProfileRouteHistory:
    key: tuple
    required_bytes: int
    routes: tuple
    avoided_seconds: float
    count: int
    diameter_bound: int

    @classmethod
    def observe(cls,key,available,plan):
        if available is None:return None
        required=plan.profile_storage_receipt.get("required_replay_bytes")
        if required is None:return None
        routes=[];saved=0.0
        for receipt in plan.group_profile_quotient:
            if receipt is None:
                routes.append(None);continue
            if receipt.get("selected"):
                saved+=receipt.get("profile_seconds_before_selection",0.0)
                routes.append("quotient")
            else:
                saved+=receipt.get("race_seconds",0.0)
                routes.append("profile")
        if not any(routes):return None
        return cls(key,required,tuple(routes),saved,plan.domain,
                   plan.profile_distance_upper_bound)

    def replay(self,key):
        started=perf_counter()
        if key!=self.key:return None,None
        available=available_memory()
        if available is None or available<self.required_bytes:return None,available
        # A direct, already successful exact arm replaces only the
        # measured discarded work of the preceding compatible race.
        # Lookup overhead must be smaller than that actual work.
        if self.avoided_seconds<=perf_counter()-started:return None,available
        return self.routes,available
