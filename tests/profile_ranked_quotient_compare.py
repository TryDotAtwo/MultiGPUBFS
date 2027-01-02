from test_profile_dominance import build,controls
from multigpubfs.profile_factor_types import compress_factor_types
from multigpubfs.profile_multiplicity_quotient import MultiplicitySearch,TupleMultiplicitySearch
from multigpubfs.structural_storage import ProofStorage
from time import monotonic
for k in (4,8,16,32):
    d,p,s=list(controls(20270102))[143];d=d*k;p=p*k;s=[m*k for m in s]
    rows,edges,actions,root=build(d,p,s);results=[]
    for cls in (TupleMultiplicitySearch,MultiplicitySearch):
        storage=ProofStorage(None);t=monotonic()
        types=compress_factor_types(edges,actions,root,storage)
        q=cls((0,)*len(d),[(i,) for i in range(len(d))],rows,types,storage)
        while not q.done:q.step()
        plan=q.result();elapsed=monotonic()-t
        print(k,cls.__name__,plan.domain,plan.enumerated_states,plan.label_applications,elapsed,plan.profile_quotient,flush=True)
        results.append(plan.sizes)
    assert results[0]==results[1]
