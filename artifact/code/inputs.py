"""Reconstruct the benchmark from the four locally archived, attributed sources."""
import hashlib
import io
import json
import random
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPOS = ['CS-Aarhus', 'Lazega-Law-Firm', 'Vickers-Chan-7th-Graders', 'EU-Air-Transportation-Multiplex']
def read_source(repo):
    directory = HERE/'inputs'/repo
    archive = directory/'source.zip'
    data = archive.read_bytes()
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        url = f'https://codeload.github.com/CoMuNeLab/{repo}/zip/{z.comment.decode()}'
        name, = [p for p in z.namelist() if p.lower().endswith('.edges') and '/._' not in p]
        raw = z.read(name)
    layers = defaultdict(set)
    for line in raw.decode('utf-8-sig').splitlines():
        if not line.strip() or line.startswith('#'): continue
        layer, left, right = map(int,line.split()[:3])
        if left != right: layers[layer].add(tuple(sorted((left,right))))
    ids = sorted(layers, key=lambda i: (-len(layers[i]), i))[:2]
    vs = sorted({node for i in ids for edge in layers[i] for node in edge})
    index = {v:k for k,v in enumerate(vs)}
    a,b = [sorted((index[u],index[v]) for u,v in layers[i]) for i in ids]
    meta=dict(source=url,source_repository=f'https://github.com/CoMuNeLab/{repo}', archive_sha256=hashlib.sha256(data).hexdigest(),edge_file=name,edge_sha256=hashlib.sha256(raw).hexdigest(),layers=ids,original_ids=vs,edges=[len(a),len(b)])
    return a,b,meta
def main():
    rows=[]; provenance={}
    for repo in REPOS:
        a,b,meta=read_source(repo)
        provenance[repo]=meta
        n=len(meta['original_ids'])
        degrees=Counter(v for e in a+b for v in e)
        for style in ('random','degree'):
            for seed in (107,211,307,401):
                rng=random.Random(seed)
                vs=list(range(n))
                rng.shuffle(vs)
                if style=='degree':
                    vs.sort(key=degrees.get)
                    pairs=list(zip(vs[::2],vs[1::2]))
                    rng.shuffle(pairs)
                else: pairs=list(zip(vs[::2],vs[1::2]))
                for bits in (8,12):
                    assert len(pairs)>=bits
                    rows.append(dict(id=f'{repo}/{style}/{seed}/{bits}',n=n,a=a,b=b,pairs=pairs[:bits]))
    # Preserve the CRLF serialization used for the experiment's frozen hashes.
    (HERE/'instances.jsonl').write_text(''.join(json.dumps(r,separators=(',',':'))+'\n' for r in rows),encoding='utf8',newline='\r\n')
    (HERE/'inputs.json').write_text(json.dumps(provenance,indent=2),encoding='utf8',newline='\r\n')
    print('instances',len(rows),[(k,v['edges'],len(v['original_ids'])) for k,v in provenance.items()])
if __name__=='__main__': main()
