"""Exact work counts from the acquired sparse program, not GPU timing."""
from struct import unpack_from
from test_rooted_flat_module import flat_row_correlation_graph
from multigpubfs.rooted_flat_module import compile_rooted_flat_module
from multigpubfs.rooted_sparse_packed import compile_rooted_sparse_certificate

def counts(graph):
    c=compile_rooted_sparse_certificate(graph)
    rank,width,key=c["rank_digits"],c["digit_bits"],c["key_bytes"]
    raw=bytes.fromhex(c["rooted_program"])
    at=4*(rank+c["original_elements"]);first=[]
    for _ in c["original_generators"]:
        n=unpack_from("<I",raw,at)[0];at+=4;f=key
        for i in range(n):
            digit,bias,terms=unpack_from("<III",raw,at);at+=12+8*terms
            if i==0:f=digit*width//8
        first.append(f)
    assert at==len(raw)
    m,s,p,g=max(first),sum(first),sum(x>0 for x in first),len(first)
    return key,g,m,s,p,key*g,m+key*g-s,s-m-8*(m+p)

if __name__=="__main__":
    graph=flat_row_correlation_graph(12,64)
    compact=compile_rooted_flat_module(graph)
    a,b=counts(graph),counts(compact.graph)
    assert a==(64,128,63,4032,126,8192,4223,2457),a
    assert b==(32,128,31,1984,124,4096,2143,713),b
    print(a,b)
