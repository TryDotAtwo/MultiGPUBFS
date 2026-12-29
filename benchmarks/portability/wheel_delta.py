"""Reuse byte-identical compressed members. Preserve the target ZIP verbatim."""
from email.parser import BytesParser
from hashlib import sha256
from io import BytesIO
from struct import Struct
from zipfile import ZipFile

# Offset and length are ZIP64-sized. The maximum offset denotes a literal.
SPAN = Struct("<QQ")
LITERAL = (1 << 64) - 1


def members(raw):
    with ZipFile(BytesIO(raw)) as z:
        info, = (v for v in z.infolist() if v.filename.endswith(".dist-info/METADATA"))
        meta = BytesParser().parsebytes(z.read(info))
        contract = tuple(sorted(meta.get_all("Requires-Dist", []))), meta.get("Requires-Python")
        spans = []
        for member in sorted(z.infolist(), key=lambda x: x.header_offset):
            offset = member.header_offset
            name, extra = Struct("<HH").unpack_from(raw, offset + 26)
            start = offset + 30 + name + extra
            if member.compress_size:
                spans.append((start, member.compress_size))
        return contract, spans


def encode(base, target):
    contract, old = members(base)
    other, new = members(target)
    if contract != other:
        raise ValueError("dependency contract changed")
    original, revised = memoryview(base), memoryview(target)
    known = {(n, sha256(original[i:i+n]).digest()): i for i, n in old}
    output = BytesIO()
    cursor = 0
    for start, n in new:
        offset = known.get((n, sha256(revised[start:start+n]).digest()))
        if offset is None:
            continue
        output.write(SPAN.pack(LITERAL, start-cursor))
        output.write(revised[cursor:start])
        output.write(SPAN.pack(offset, n))
        cursor = start + n
    output.write(SPAN.pack(LITERAL, len(target)-cursor))
    output.write(revised[cursor:])
    return output.getvalue()


def restore(base, delta, destination, expected):
    digest = sha256()
    with base.open("rb") as old, delta.open("rb") as update, destination.open("xb") as out:
        while header := update.read(SPAN.size):
            offset, n = SPAN.unpack(header)
            source = update if offset == LITERAL else old
            if source is old:
                old.seek(offset)
            while n:
                block = source.read(min(n, 1024 * 1024))
                if not block:
                    raise ValueError("truncated revision")
                digest.update(block)
                out.write(block)
                n -= len(block)
    if digest.hexdigest() != expected:
        raise ValueError("incorrect reconstructed wheel")
