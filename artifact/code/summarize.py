"""Reproduce the main descriptive statistics and figure from the raw case records."""
from pathlib import Path
from collections import defaultdict
import json
from statistics import median
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

HOME = Path(__file__).resolve().parent
def read(name):
    return [json.loads(line) for line in (HOME/name).read_text().splitlines()]
def shrink(row, key):
    lower,upper=row[key]
    return 1-(row['hi']-row['lo'])/(upper-lower)
rows=read('results.jsonl')
checks={r['id']:r for r in read('frontier_results.jsonl')}
spectral={r['id']:r for r in read('walsh_results.jsonl')}
groups=defaultdict(list)
for row in rows: groups[row['id'].split('/')[0]].append(row)
figure,axes=plt.subplots(2,2,figsize=(9,5.4),sharex=True,sharey=True,layout='constrained')
short=['Aarhus','Lazega','Vickers–Chan','European airlines']
for ax,name,(key,rr) in zip(axes.flat,short,groups.items()):
    rr=sorted(rr,key=lambda r:shrink(r,'triangle_bounds'))
    xs=range(1,len(rr)+1)
    ax.scatter(xs,[shrink(r,'triangle_bounds') for r in rr],color='#136f76',s=25,label='Individual triangles',zorder=3)
    ax.scatter(xs,[shrink(r,'scope_bounds') for r in rr],color='#934a16',marker='^',s=25,label='Shared variable set',zorder=3)
    ax.set_title(name,loc='left',fontsize=12)
    ax.set_ylim(-0.04,1.04)
    ax.set_xticks([1,4,8,12,16])
    ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
    ax.grid(axis='y',color='#d3dadb',lw=.65)
    ax.spines[['top','right']].set_visible(False)
    ex=next(r for r in rr if '/random/107/12' in r['id'])
    result=dict(cases=len(rr), exact_width_median=median(r['hi']-r['lo'] for r in rr), motifwise_width_reduction_median=median(shrink(r,'triangle_bounds') for r in rr),
                same_scope_width_reduction_median=median(shrink(r,'scope_bounds') for r in rr),
                cubic_cases=sum(bool(r['cubic_terms']) for r in rr), reference_truncation_wrong_bounds=sum(r['truncated_extrema']!=[r['lo'],r['hi']] for r in rr),
                strong_uniform_both=sum((checks[r['id']]['uniform']['lo'],checks[r['id']]['uniform']['hi'])==(r['lo'],r['hi']) for r in rr),
                any_wrong_conserved_max=sum(r['hi']>r['union_at_conserved_max'][1] for r in rr),
                example_12={k:ex[k] for k in ['triangle_bounds','scope_bounds','lo','hi','conserved_optima','union_at_conserved_max','identity','attainable_counts']})
    print(key,json.dumps(result))
axes[0,0].legend(frameon=False,fontsize=9,loc='upper left',ncol=1,bbox_to_anchor=(0,1.01))
figure.supxlabel('Configuration within network, sorted by triangle-wise reduction',fontsize=11)
figure.supylabel('Reduction in bound width',fontsize=11)
figure.savefig(HOME/'bounds.png',dpi=180)
