"""Exact structural operation counts from the acquired compact graph program.
No execution timing, no CUDA device, no fitted graph-specific selector.
"""
from struct import unpack_from
from test_rooted_flat_module import flat_row_correlation_graph
from multigpubfs.rooted_flat_module import compile_rooted_flat_module
from multigpubfs.rooted_sparse_packed import compile_rooted_sparse_certificate

def report(q, count):
    g=flat_row_correlation_graph(q,count)
    p=compile_rooted_flat_module(g)
    c=compile_rooted_sparse_certificate(p.graph)
    rank,width,key=c["rank_digits"],c["digit_bits"],c["key_bytes"]
    raw=bytes.fromhex(c["rooted_program"])
    at=4*(rank+c["original_elements"])
    old_reads=new_reads=old_rows=new_rows=0
    for _ in c["original_generators"]:
        n=unpack_from("<I",raw,at)[0];at+=4
        changed=[]
        for _ in range(n):
            d,bias,terms=unpack_from("<III",raw,at);at+=12+8*terms
            changed.append(d)
        masks=[0]*key
        for d in changed:
            for bit in range(d*width,(d+1)*width):
                masks[bit//8]|=1<<(bit%8)
        old_reads+=sum((d*width+width-1)//8-d*width//8+1
                       for d in range(rank) if d not in changed)
        new_reads+=sum(m!=((1<<min(8,max(0,rank*width-i*8)))-1)
                       for i,m in enumerate(masks))
        old_rows+=rank
        new_rows+=len(changed)
    assert at==len(raw)
    return (rank,width,key,len(c["original_generators"]),old_reads,new_reads,old_rows,new_rows)

if __name__=="__main__":
    outcome=report(12,64)
    assert outcome==(64,4,32,128,8064,4096,8192,128),outcome
    print(outcome)
