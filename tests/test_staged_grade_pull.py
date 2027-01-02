from random import Random
from time import monotonic
from multigpubfs.staged_grade_pull import staged_candidates,staged_step,ceildiv


def test_general_staged_predecessor_predicate_and_retirement():
    rng=Random(729)
    for _ in range(1200):
        source_size=rng.randrange(1,150);target_size=rng.randrange(1,150)
        source=[rng.randrange(5) for _ in range(source_size)]
        target=[rng.randrange(5) for _ in range(target_size)]
        s,t=rng.randrange(1,5),rng.randrange(1,5)
        incoming=[rng.choices(range(source_size),k=rng.randrange(0,9)) for _ in target]
        expected=[];count=0
        for digit,row in zip(target,incoming):
            hit=digit==0 and any(source[u]==s for u in row)
            expected.append(t if hit else 0 if digit==t else digit)
            count+=hit
        actual=staged_step(incoming,source,target,s,t,rng.randrange(1,33),rng.randrange(1,6),rng.randrange(1,6))
        assert actual==(expected,count)


def test_breakpoint_pareto_menu_against_complete_integer_geometry():
    rng=Random(732)
    for _ in range(500):
        local=rng.randrange(1,80);remote=[rng.randrange(1,80) for _ in range(rng.randrange(1,5))]
        slack=rng.randrange(2,90);host=rng.randrange(1,50)
        naive=set()
        for t in range(1,min(local,slack-1)+1):
            for b in range(1,min(max(remote),host,slack-t)+1):
                tiles=ceildiv(local,t);strips=sum(ceildiv(w,b) for w in remote)
                naive.add((8*sum(remote)*tiles,local*(strips+2),tiles*(strips+2)))
        frontier={v for v in naive if not any(u!=v and all(a<=b for a,b in zip(u,v)) for u in naive)}
        result=staged_candidates(local,remote,slack,host,deadline=monotonic()+5)
        assert {(p.device_transfer_bytes,p.target_word_visits,p.kernel_launches) for p in result}==frontier
        assert all(p.target_words+p.staging_words<=slack and p.staging_words<=host for p in result)


def test_full_directed_translation_orbits_with_independent_bfs():
    from math import gcd,lcm
    rng=Random(22471)
    for _ in range(180):
        q=rng.randrange(2,25);p=rng.randrange(2,6)
        actions=tuple(rng.sample(range(q),rng.randrange(1,q+1)))
        # Positive inverse of every label is its order minus one.
        J=max(lcm(q//gcd(q,a),p)//p for a in actions)
        incoming=[[(x-a)%q for a in actions] for x in range(q)]
        planes=[[0]*q for _ in range(p)];planes[0][0]=1
        oracle=[{(0,0)}];seen=set(oracle[-1])
        while True:
            nxt={((x+a)%q,(g+1)%p) for x,g in oracle[-1] for a in actions}-seen
            if not nxt:break
            seen|=nxt;oracle.append(nxt)
        actual=[{(0,0)}];i=1
        while True:
            g=i%p;src=(i-1)%p
            tgt_slot=1+(i//p)%J;src_slot=1+((i-1)//p)%J
            planes[g],count=staged_step(incoming,planes[src],planes[g],src_slot,tgt_slot,
                rng.randrange(1,9),rng.randrange(1,5),rng.randrange(1,5))
            if not count:break
            layer={(x,g) for x,digit in enumerate(planes[g]) if digit==tgt_slot}
            assert count==len(layer);actual.append(layer);i+=1
            assert i<=q*p
        assert actual==oracle
