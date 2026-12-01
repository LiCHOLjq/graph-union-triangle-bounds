"""Compute tight bounds on the number of triangles after two-choice entity alignment."""
from collections import defaultdict
from pathlib import Path
from time import perf_counter
import argparse
import json
from itertools import combinations

def edge(u,v):
    return (u,v) if u<v else (v,u)

def triangles(adj):
    for i,neighbors in enumerate(adj):
        for j in neighbors:
            if j>i:
                for k in neighbors & adj[j]:
                    if k>j:
                        yield i,j,k

def transform(vector, inverse=False):
    """In place subset zeta transform, or its Möbius inverse."""
    step=1
    while step<len(vector):
        for base in range(0,len(vector),2*step):
            for k in range(base+step,base+2*step):
                if inverse: vector[k]-=vector[k-step]
                else: vector[k]+=vector[k-step]
        step*=2

def compile_factors(row):
    n=row['n']
    a,b=({tuple(e) for e in row[name]} for name in ('a','b'))
    block=[-1]*n
    mate=list(range(n))
    for idx,(u,v) in enumerate(row['pairs']):
        block[u]=block[v]=idx
        mate[u],mate[v]=v,u
    support=[set() for _ in range(n)]
    for u,v in a:
        support[u].add(v)
        support[v].add(u)
    for u,v in b:
        for i in {u,mate[u]}:
            for j in {v,mate[v]}:
                if i!=j:
                    support[i].add(j)
                    support[j].add(i)
    factors={}
    lo=hi=0
    for tri in triangles(support):
        scope=tuple(sorted({block[v] for v in tri if block[v]>=0}))
        Size=1<<len(scope)
        if scope not in factors:
            factors[scope]=([0]*Size,[0]*Size)
        union,common=factors[scope]
        left=[edge(i,j) in a for i,j in combinations(tri,2)]
        bit=[(1<<scope.index(block[v])) if block[v]>=0 else 0 for v in tri]
        hits=0
        for assignment in range(Size):
            u,v,w=(mate[v] if bit[k]&assignment else v for k,v in enumerate(tri))
            right=[edge(u,v) in b,edge(u,w) in b,edge(v,w) in b]
            exists=all(l or r for l,r in zip(left,right))
            hits+=exists
            union[assignment]+=exists
            common[assignment]+=all(left) and all(right)
        lo+=int(hits==Size)
        hi+=int(hits>0)
    return factors,[lo,hi]

def coefficients(factors,m,index):
    coef=[0]*(1<<m)
    for scope,tables in factors.items():
        local=list(tables[index])
        transform(local,inverse=True)
        for small,value in enumerate(local):
            if value:
                mask=sum(1<<v for j,v in enumerate(scope) if small & (1<<j))
                coef[mask]+=value
    return coef

def recount(row, mask):
    """Rebuild adjacency without any triangle factors and count via ordered bit intersections."""
    perm=list(range(row['n']))
    for k,(u,v) in enumerate(row['pairs']):
        if mask&(1<<k):perm[u],perm[v]=v,u
    edges={tuple(e) for e in row['a']}
    edges.update(edge(perm[u],perm[v]) for u,v in row['b'])
    upper=[0]*row['n']
    for u,v in edges:upper[u]|=1<<v
    return sum((upper[u]&upper[v]).bit_count() for u,v in edges)

def solve(row):
    start=perf_counter()
    m=len(row['pairs'])
    factors,local=compile_factors(row)
    c=coefficients(factors,m,0)
    d=coefficients(factors,m,1)
    compiled=perf_counter()
    cubic={i:v for i,v in enumerate(c) if v and i.bit_count()==3}
    linearized=list(c)
    for i in cubic:linearized[i]=0
    vals=list(c)
    for vector in (vals,d,linearized): transform(vector)
    lo,hi=min(vals),max(vals)
    lmask,hmask=vals.index(lo),vals.index(hi)
    common_max=max(d)
    kept=[v for v,r in zip(vals,d) if r==common_max]
    solved=perf_counter()
    for i in {0,lmask,hmask,vals.index(vals[-1])}:
        assert vals[i]==recount(row,i)
    grouped=[sum(fun(t[0]) for t in factors.values()) for fun in (min,max)]
    assert local[0]<=grouped[0]<=lo<=hi<=grouped[1]<=local[1]
    return dict(id=row['id'],n=row['n'],bits=m,edges=[len(row['a']),len(row['b'])],
                lo=lo,hi=hi,lo_mask=lmask,hi_mask=hmask,identity=vals[0],triangle_bounds=local,
                scope_bounds=grouped,cubic_terms=len(cubic),largest_cubic=max(map(abs,cubic.values()),default=0),
                truncation_max_error=max(abs(x-y) for x,y in zip(vals,linearized)),
                truncation_wrong_worlds=sum(x!=y for x,y in zip(vals,linearized)),
                truncated_extrema=[min(linearized),max(linearized)],
                conserved_max=common_max,conserved_optima=len(kept),union_at_conserved_max=[min(kept),max(kept)],
                attainable_counts=len(set(vals)),scope_count=len(factors),compile_seconds=compiled-start,
                transform_and_summary_seconds=solved-compiled)

def main():
    args=argparse.ArgumentParser()
    args.add_argument('instances',type=Path)
    args.add_argument('output',type=Path)
    cfg=args.parse_args()
    with cfg.instances.open() as data,cfg.output.open('w') as out:
        for line in data:
            result=solve(json.loads(line))
            out.write(json.dumps(result)+'\n')
            out.flush()
    print('completed',cfg.output)
if __name__=='__main__': main()
