"""Immutable coordinator-built traversal catalog, before native rank admission."""

from dataclasses import asdict, dataclass
from hashlib import sha256
import json

from . import memory_admission as policy


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _binding(request, context):
    value = asdict(request)
    value.pop("deadline")  # Monotonic clock origins are rank-local, never execution identity.
    value["output"] = request.output.value
    return sha256(_json([value, context]).encode()).hexdigest()


def _reference(value, objects, identities):
    if value is None:
        return None
    # The same immutable proof/request occurs in direct, materialized, color
    # and matched-control recipes. Hash its full content once, not once per arm.
    identity = id(value)
    if identity not in identities:
        digest = sha256(_json(value).encode()).hexdigest()
        objects.setdefault(digest, value)
        identities[identity] = digest
    return identities[identity]


def _object(reference, objects):
    if reference is None:
        return None
    if reference not in objects:
        raise ValueError("TRAVERSAL_CATALOG_OBJECT_MISSING")
    return objects[reference]


def _memory_wire(memory, resources, objects, identities):
    if memory is None:
        return None
    workers = dict(vars(memory.workers))
    history = workers.pop("cold_history")
    slot = None
    if history is not None:
        slot = next((name for name, budget in resources.items() if budget == history), None)
        if slot is None:
            raise ValueError("TRAVERSAL_CATALOG_UNBOUND_RESOURCE")
    worker_objects = {key: _reference(value, objects, identities) for key, value in workers.items()
                      if isinstance(value, str) and len(value) > 256}
    workers = {key: value for key, value in workers.items() if key not in worker_objects}
    return dict(vars(memory), workers=dict(workers, cold_history=slot), worker_objects=worker_objects)


def _memory_from_wire(value, resources, objects):
    if value is None:
        return None
    memory = dict(value)
    workers = dict(memory.pop("workers"))
    workers.update((key, _object(reference, objects)) for key, reference in memory.pop("worker_objects").items())
    slot = workers.pop("cold_history")
    history = None
    if slot is not None:
        history = resources.get(slot)
        if history is None:
            raise ValueError("TRAVERSAL_CATALOG_LOCAL_RESOURCE_UNAVAILABLE")
    return policy.TraversalMemory(**memory, workers=policy.WorkerPlan(**workers, cold_history=history))


_RECIPE_OBJECTS = ("certificate", "request", "proposal", "compilation", "operator_certificate")

def _codec_abi(codec):
    value = asdict(codec)
    # The available operator portfolio can grow independently. Bind this
    # coordinate contract and the selected generation operator separately.
    value.pop("generation_operators")
    return value


def _recipe_wire(recipe, objects, identities):
    if recipe is None:
        return None
    if isinstance(recipe, policy.PackedAffineHashRecipe):
        value=dict(kind="packed-affine-hash", adapter=recipe.adapter, archive=recipe.archive,
                    certificate_json=_reference(recipe.certificate_json, objects, identities))
        if recipe.reduced: value["reduced"]=True
        if recipe.sparse_rows: value["sparse_rows"]=True
        return value
    value = dict(vars(recipe))
    value["coordinates"] = dict(key=recipe.coordinates.candidate, abi=_codec_abi(recipe.coordinates))
    value["operator"] = None if recipe.operator is None else dict(key=recipe.operator.key, abi=asdict(recipe.operator))
    for key in _RECIPE_OBJECTS:
        value[key] = _reference(value[key], objects, identities)
    return value


def _recipe_from_wire(value, objects):
    if value is None:
        return None
    value = dict(value)
    if value.get("kind") == "packed-affine-hash":
        if set(value)-{"reduced","sparse_rows"} != {"kind", "adapter", "archive", "certificate_json"} or type(value.get("reduced",False)) is not bool or type(value.get("sparse_rows",False)) is not bool:
            raise ValueError("TRAVERSAL_CATALOG_PACKED_AFFINE_SHAPE")
        from .affine_packed import PACKED_AFFINE_PROGRAMS as adapters, validate_certificate
        certificate = _object(value["certificate_json"], objects)
        if (value["adapter"] not in adapters or type(value["archive"]) is not bool
                or not isinstance(certificate, str) or not validate_certificate(json.loads(certificate))
                or json.loads(certificate).get("adapter") != adapters[value["adapter"]]):
            raise ValueError("TRAVERSAL_CATALOG_PACKED_AFFINE_PROGRAM")
        return policy.PackedAffineHashRecipe(value["adapter"], certificate, value["archive"],reduced=value.get("reduced",False),sparse_rows=value.get("sparse_rows",False))
    coordinate_id = value.pop("coordinates")
    codec = next((codec for codec in policy.DENSE_COORDINATE_CODECS if codec.candidate == coordinate_id["key"]), None)
    if codec is None or _json(_codec_abi(codec)) != _json(coordinate_id["abi"]):
        raise ValueError("TRAVERSAL_CATALOG_COORDINATE_ABI")
    operator_id = value.pop("operator")
    operator = (None if operator_id is None else next(
        (operator for operator in codec.generation_operators if operator.key == operator_id["key"]), None))
    if operator_id is not None and (operator is None or _json(asdict(operator)) != _json(operator_id["abi"])):
        raise ValueError("TRAVERSAL_CATALOG_GENERATION_ABI")
    for key in _RECIPE_OBJECTS:
        value[key] = _object(value[key], objects)
    value["logical_owners"] = tuple(value["logical_owners"])
    if value.get("pull_grouping") is not None:
        value["pull_grouping"] = tuple(value["pull_grouping"])
    return policy.DenseTraversalRecipe(**value, coordinates=codec, operator=operator)


def _arm_wire(arm, resources, objects, identities):
    return dict(memory=_memory_wire(arm.memory, resources, objects, identities), preset=arm.preset,
                rank_domain=arm.rank_domain, recipe=_recipe_wire(arm.recipe, objects, identities),
                alternatives=[_arm_wire(other, resources, objects, identities) for other in arm.alternatives])


def _arm_from_wire(value, resources, objects):
    return policy.TraversalArm(_memory_from_wire(value["memory"], resources, objects), value["preset"],
                               value["rank_domain"], _recipe_from_wire(value["recipe"], objects),
                               tuple(_arm_from_wire(other, resources, objects) for other in value["alternatives"]))


@dataclass(frozen=True)
class TraversalCatalog:
    """One JSON snapshot; registered ABI identities, no executable object decoding.

    Resources are named slots into the already agreed rank-local cold-history
    budgets. Neither a coordinator filesystem path nor its quota is transplanted
    onto a peer. Native admission still decides whether each full plan fits.
    Full exact proofs/requests are interned once across compatible recipes.
    """

    payload_json: str

    @classmethod
    def freeze(cls, request, dense, geometry, arms, excluded, *, baseline=None, portfolio, resources, context):
        objects, identities = {}, {}
        body = dict(schema=1, binding=_binding(request, context), portfolio=portfolio,
                    baseline=_memory_wire(baseline, resources, objects, identities),
                    dense=_memory_wire(dense, resources, objects, identities), geometry=geometry,
                    arms=[(key, _arm_wire(arm, resources, objects, identities)) for key, arm in arms.items()],
                    excluded=excluded, objects=objects)
        return cls(_json(body))

    @classmethod
    def receive(cls, wire, request, *, context):
        if (not isinstance(wire, dict) or set(wire) != {"digest", "payload"}
                or not isinstance(wire["payload"], str)
                or sha256(wire["payload"].encode()).hexdigest() != wire["digest"]):
            raise ValueError("TRAVERSAL_CATALOG_DIGEST")
        body = json.loads(wire["payload"])
        if body.get("schema") != 1 or body.get("binding") != _binding(request, context):
            raise ValueError("TRAVERSAL_CATALOG_REQUEST_BINDING")
        if type(body.get("portfolio")) is not bool:
            raise ValueError("TRAVERSAL_CATALOG_SHAPE")
        return cls(wire["payload"])

    @property
    def digest(self):
        return sha256(self.payload_json.encode()).hexdigest()

    def wire(self):
        return dict(digest=self.digest, payload=self.payload_json)

    def plans(self, resources):
        body = json.loads(self.payload_json)
        objects = body["objects"]
        if any(sha256(_json(value).encode()).hexdigest() != digest for digest, value in objects.items()):
            raise ValueError("TRAVERSAL_CATALOG_OBJECT_DIGEST")
        arms = {key: _arm_from_wire(value, resources, objects) for key, value in body["arms"]}
        if len(arms) != len(body["arms"]):
            raise ValueError("TRAVERSAL_CATALOG_DUPLICATE_CANDIDATE")
        geometry = None if body["geometry"] is None else tuple(body["geometry"])
        return (_memory_from_wire(body["baseline"], resources, objects),
                _memory_from_wire(body["dense"], resources, objects), geometry,
                arms, body["excluded"], body["portfolio"])
