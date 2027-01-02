"""Generate independent exact small-orbit control rows for the C++ codec."""
from random import Random
from collections import deque
from math import prod
from multigpubfs.lifted_tuple_grade import compile_lifted_tuple_grade,compile_graded_digit_machine,machine_witnesses
from multigpubfs.graded_digit_return import verify_machine_returns
from multigpubfs.structural_storage import ProofStorage


def cases():
    rng=Random(202701021749)
    for _ in range(160):
        sizes=tuple(rng.randrange(2,7) for _ in range(rng.randrange(1,5)))
        moves=[tuple(tuple(rng.sample(range(s),s)) for s in sizes) for _ in range(rng.randrange(1,5))]
        root=(0,)*len(sizes);orbit={root};queue=deque([root])
        while queue:
            u=queue.popleft()
            for a in moves:
                v=tuple(row[x] for row,x in zip(a,u))
                if v not in orbit:orbit.add(v);queue.append(v)
        grade=compile_lifted_tuple_grade(sizes,moves,ProofStorage(lambda:None),lease=10**7)
        if grade is None:continue
        machine=compile_graded_digit_machine(grade,ProofStorage(lambda:None),lease=10**7)
        assert machine;payload=machine.native_payload();assert payload
        r={};assert verify_machine_returns(machine,ProofStorage(lambda:None),lease=10**7,receipt=r)
        payload.update(witnesses=machine_witnesses(machine),proof_work=r["work"],proof_nodes=r["nodes"])
        # Independent forward edges define the inverse lookup; neither
        # inverse transducer nor the native codec produces expected rows.
        predecessor={}
        for u in orbit:
            for k,j in enumerate(grade.labels):
                v=tuple(row[x] for row,x in zip(moves[j],u));predecessor[v,k]=u
        controls=[]
        for v in sorted(orbit):
            digits=grade.encode(v);g,i=grade.grade_rank(digits)
            ordinal=0
            for r,d in zip(grade.radices,digits):ordinal=ordinal*r+d
            controls.append((g,i,ordinal,*(grade.grade_rank(grade.encode(predecessor[v,k]))[1]
                                           for k in range(len(grade.labels)))))
        yield payload,controls


if __name__=="__main__":
    values=list(cases());print(len(values))
    for p,rows in values:
        print(len(p["radices"]),p["period"],len(p["starts"]),len(p["levels"]),len(p["edges"])//2,
              len(p["phases"]),p["domain"],p["domain"]//p["period"],p["history"],p["proof_work"],p["proof_nodes"])
        for key in ("radices","phase_offsets","phases","suffix","starts","offsets","levels","shifts","edges","witnesses"):
            print(*p[key])
        print(len(rows))
        for row in rows:print(*row)
