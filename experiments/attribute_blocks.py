"""Build pairs from shared Lazega attributes and audit a fixed 5% sensitivity threshold.

From the repository root, run python3 -B experiments/attribute_blocks.py.
The four fields, exact-size-two eligibility rule and threshold were fixed before
evaluating the selected graph layers for this follow-up.
"""
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile


HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "artifact" / "data"
sys.dont_write_bytecode = True
sys.path.insert(0, str(DATA.parent / "code"))
from solve import coefficients, compile_factors, recount, transform

NETWORK = "Lazega-Law-Firm"
FIELDS = ("nodeStatus", "nodeOffice", "nodePractice", "nodeLawSchool")
INCREASE_PERCENT = 5


def block_people():
    path = DATA / "inputs" / NETWORK / "source.zip"
    with ZipFile(path) as archive:
        member, = [p for p in archive.namelist() if p.endswith("_nodes.txt")]
        raw = archive.read(member)
    header, *lines = raw.decode("utf-8-sig").splitlines()
    columns = header.split()
    groups = defaultdict(list)
    people = set()
    for line in lines:
        if not line.strip():
            continue
        values = line.split()
        assert len(values) == len(columns)
        record = dict(zip(columns, values))
        person = int(record["nodeID"])
        key = tuple(int(record[col]) for col in FIELDS)
        # All four blocking fields in this archived release are complete category codes.
        assert all(1 <= x <= limit for x, limit in zip(key, (2,3,2,3)))
        assert person not in people
        people.add(person)
        groups[key].append(person)
    pairs = sorted(tuple(sorted(members)) for members in groups.values() if len(members) == 2)
    sizes = Counter(len(members) for members in groups.values())
    return pairs, people, sizes, member, hashlib.sha256(raw).hexdigest()


def main():
    pairs, people, group_sizes, member, digest = block_people()
    manifest = json.loads((DATA / "inputs.json").read_text(encoding="utf-8"))[NETWORK]
    official_ids = manifest["original_ids"]
    assert people == set(official_ids)
    index = {v: i for i, v in enumerate(official_ids)}
    # Read only the graph data, ignoring the artificial pairs in the primary design.
    with (DATA / "instances.jsonl").open(encoding="utf-8") as source:
        for line in source:
            frozen = json.loads(line)
            if frozen["id"].split("/")[0] == NETWORK:
                break
        else:
            raise ValueError(f"No graph data for {NETWORK}")
    row = {k: frozen[k] for k in ("n", "a", "b")}
    row["pairs"] = [[index[u], index[v]] for u, v in pairs]
    assert row["n"] == len(people)
    factors, triangle_interval = compile_factors(row)
    totals = coefficients(factors, len(pairs), 0)
    transform(totals)
    assert totals == [recount(row, state) for state in range(len(totals))]
    grouped_interval = [sum(fun(tables[0]) for tables in factors.values()) for fun in (min,max)]
    exact = [min(totals), max(totals)]
    assert triangle_interval[0] <= grouped_interval[0] <= exact[0]
    assert exact[1] <= grouped_interval[1] <= triangle_interval[1]
    reference = totals[0]
    assert reference > 0
    target = ((100 + INCREASE_PERCENT) * reference + 99) // 100
    fixed_large = sum(size*n for size,n in group_sizes.items() if size > 2)
    fixed_single = group_sizes.get(1,0)
    assert fixed_large + fixed_single + 2*len(pairs) == len(people)
    out = dict(
        network=NETWORK, attribute_member=member.split('/',1)[-1], attribute_file_sha256=digest,
        fields=list(FIELDS), law_school_encoding="1 Harvard/Yale, 2 UConn, 3 other",
        eligibility="Exactly two people with the same four released categorical codes",
        topology_used_in_blocking=False, shared_attribute_file_across_layers=True,
        source_repository=manifest["source_repository"],
        groups_by_size=dict(sorted(group_sizes.items())), people=len(people),
        interchangeable_people=2*len(pairs), pairs=len(pairs), fixed_singleton_people=fixed_single,
        fixed_people_in_oversize_groups=fixed_large, fixed_people_total=fixed_large+fixed_single,
        aligned_layer_ids=manifest["layers"], states=len(totals),
        reference_alignment_mask=0, reference_is_feasible=True,
        coverage_condition=("The released reference correspondence is in the feasible set by construction. "
                            "A different true correspondence is covered only when all fixed identities are "
                            "correct and each retained pair is either fixed or swapped within its own block."),
        reference_triangles=reference, triangle_wise_interval=triangle_interval,
        grouped_interval=grouped_interval, exact_interval=exact,
        witness_masks=[totals.index(v) for v in exact],
        threshold_percent=INCREASE_PERCENT, threshold_triangles=target,
        alignments_at_or_above_threshold=sum(t >= target for t in totals),
        feasible_increase_at_least_threshold=exact[1] >= target,
        increase_at_least_threshold_for_every_alignment=exact[0] >= target,
        triangle_wise_upper_reaches_threshold=triangle_interval[1] >= target,
        grouped_upper_reaches_threshold=grouped_interval[1] >= target,
        all_masks_checked_by_independent_graph_recount=True,
    )
    (HERE / "attribute_blocks.json").write_bytes((json.dumps(out, indent=2)+"\n").encode("utf-8"))
    print(f"{len(pairs)} pairs, {len(totals)} alignments; reference {reference}, "
          f"exact {exact}, 5% threshold {target}")


if __name__ == "__main__":
    main()
