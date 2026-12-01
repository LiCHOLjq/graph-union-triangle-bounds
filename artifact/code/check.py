"""Verify the recorded primary endpoints and the independent per-world counts."""
import hashlib
import json
from pathlib import Path
from solve import compile_factors, coefficients, transform, recount
here=Path(__file__).resolve().parent
def index(file):
    rows=[json.loads(x) for x in (here/file).read_text().splitlines()]
    assert len(rows)==len({r['id'] for r in rows})
    return {r['id']:r for r in rows}
ins=index('instances.jsonl')
res=index('results.jsonl')
base=index('frontier_results.jsonl')
projected=index('walsh_results.jsonl')
assert len(ins)==64 and ins.keys()==res.keys()==base.keys()==projected.keys()
oracle=json.loads((here/'oracle_results.json').read_text())
full=oracle['real_graph_exhaustive']
assert full['instances_sha256']==hashlib.sha256((here/'instances.jsonl').read_bytes()).hexdigest()
verified_worlds=0
for row in full['rows']:
    graph=ins[row['id']]
    factors,_=compile_factors(graph)
    values=coefficients(factors,len(graph['pairs']),0)
    transform(values)
    assert row['counts']==values
    verified_worlds+=len(values)
for name,row in res.items():
    for side in ['lo','hi']:
        assert recount(ins[name],row[side+'_mask'])==row[side]
        assert base[name]['hill'][side]==row[side]
        assert projected[name][{'lo':'min','hi':'max'}[side]]['worst_regret']==0
assert verified_worlds==17408 and oracle['mismatches']==0
scale=index('scale_results.jsonl')
assert all(scale[name]['exact_grid_match'] for name in ins)
print('All 64 primary endpoint pairs, 17,408 individual real-network worlds, and 64 elimination comparisons verified.')
