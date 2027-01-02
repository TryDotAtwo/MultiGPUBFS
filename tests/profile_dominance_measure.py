from test_profile_dominance import controls,build
from multigpubfs.coupled_layers import _profile_product,_ProfileDominance
from multigpubfs.structural_storage import ProofStorage
from time import perf_counter
from unittest.mock import patch
total=[0,0];seconds=[0.,0.];pruned=0;largest=(0,None);improved=0
for case,(dims,p,s) in enumerate(controls(20270102)):
    rows,edges,actions,root=build(dims,p,s)
    result=[]
    def run():
        return _profile_product((0,)*len(dims),[(i,) for i in range(len(dims))],
            rows,edges,actions,root,ProofStorage(None),len(s),allow_quotient=False)
    for j in ((0,1) if case%2==0 else (1,0)):
        t=perf_counter()
        if j==0:
            with patch.object(_ProfileDominance,'dominates',lambda *_:False):plan=run()
        else:plan=run()
        seconds[j]+=perf_counter()-t
        total[j]+=plan.profile_count
        result.append((j,plan.profile_count,plan.layer_sizes()))
        if j:pruned+=plan.profile_dominance_pruned
    result.sort()
    assert result[0][2]==result[1][2]
    improved+=result[1][1]<result[0][1]
    if result[0][1]/result[1][1]>largest[0]:largest=result[0][1]/result[1][1],case,result[0][1],result[1][1]
print('actual profile-product 200 small independent cases, profiles',total,'seconds',seconds,'improved',improved,'pruned',pruned,'largest',largest)
