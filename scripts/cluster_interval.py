"""Re-interval the held-out recovery over sequence-similarity clusters, not structures.

`recovery_ci_over_structures` in src/train_mpnn.py argues, correctly, that residues within one
protein are not independent observations because they share a fold, a composition and a
crystallography run, so the structure is the unit of evidence. That argument does not stop at the
structure. `cluster_by_similarity` exists in the same file precisely because near-identical
structures are not independent either, and it is what builds the split. The test set's 60
structures occupy only 27 clusters, and the largest holds 20 HIV-1 protease entries, so resampling
60 structures treats 20 near-duplicates as 20 pieces of evidence and reports an interval that is
too narrow.

This script recomputes the interval over clusters. It needs no GPU and no torch: it reads the
per-structure recoveries already saved in results/training_summary.json and re-derives the cluster
membership from the PDB files.

One caveat on the re-derivation. Sequences here are read straight from the CA records rather than
through the vendored parse_PDB, which needs torch. Over all 352 structures that gives 214 clusters
where training reported 213, so one structure parses differently somewhere. The ten largest
cluster sizes agree exactly, and the test-set partition sums to 60, so the figures below stand;
the all-352 count is this script's, not a reproduction of the training run's.

Usage:  python scripts/cluster_interval.py
"""
import glob
import json
import os
from collections import defaultdict

import numpy as np

R = os.path.join(os.path.dirname(__file__), "..")
N_BOOT, SEED = 10000, 0
THREE_TO_ONE = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q", "GLU": "E",
    "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F",
    "PRO": "P", "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}


def sequence_from_pdb(path):
    """Concatenate one-letter residues per chain, chains in alphabetical order, from CA records."""
    chains = defaultdict(list)
    with open(path, errors="ignore") as fh:
        for line in fh:
            if line.startswith("ATOM") and line[12:16].strip() == "CA":
                chains[line[21]].append(THREE_TO_ONE.get(line[17:20].strip(), "X"))
    return "".join("".join(chains[c]) for c in sorted(chains))


def cluster_by_similarity(names, seqs, k=5, threshold=0.3):
    """Single-linkage on k-mer Jaccard. Same algorithm and threshold as src/train_mpnn.py."""
    kmers = {n: {seqs[n][i:i + k] for i in range(len(seqs[n]) - k + 1)} for n in names}
    parent = {n: n for n in names}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a in range(len(names)):
        ka = kmers[names[a]]
        for b in range(a + 1, len(names)):
            kb = kmers[names[b]]
            if ka and kb and len(ka & kb) / len(ka | kb) >= threshold:
                ra, rb = find(names[a]), find(names[b])
                if ra != rb:
                    parent[rb] = ra
    out = {}
    for n in names:
        out.setdefault(find(n), []).append(n)
    return list(out.values())


def weighted_recovery(rec, w, idx):
    return (rec[idx] * w[idx]).sum() / w[idx].sum()


def interval(rec, w, groups, n_boot=N_BOOT, seed=SEED):
    """Percentile bootstrap resampling whole groups (a group may be one structure)."""
    rng = np.random.default_rng(seed)
    draws = np.empty(n_boot)
    for i in range(n_boot):
        pick = np.concatenate([groups[j] for j in rng.integers(0, len(groups), len(groups))])
        draws[i] = weighted_recovery(rec, w, pick)
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return float(lo), float(hi), draws


def main():
    summary = json.load(open(f"{R}/results/training_summary.json"))
    splits = json.load(open(f"{R}/data/structures/splits.json"))
    test_ids = splits["test_pdb_ids"]

    seqs = {}
    for pid in test_ids:
        hits = glob.glob(f"{R}/data/structures/{pid}*.pdb")
        if hits:
            seqs[pid] = sequence_from_pdb(hits[0])
    missing = [p for p in test_ids if p not in seqs]
    if missing:
        raise SystemExit(f"no PDB file for {len(missing)} test structures: {missing[:5]}")

    clusters = cluster_by_similarity(test_ids, seqs)
    sizes = sorted((len(c) for c in clusters), reverse=True)
    print(f"test set: {len(test_ids)} structures in {len(clusters)} clusters, sizes {sizes}")

    report = {"n_test_structures": len(test_ids), "n_test_clusters": len(clusters),
              "cluster_sizes": sizes, "n_bootstrap": N_BOOT, "seed": SEED, "models": {}}

    blocks = [("trained", summary["trained_model"]["heldout_test_metrics"]),
              ("pretrained_full_pdb", summary["pretrained_pdb_model"])]
    paired = {}
    for name, block in blocks:
        per = {p["pdb_id"]: p for p in block["per_structure"]}
        ids = [p for p in test_ids if p in per]
        rec = np.array([per[i]["recovery_mean"] for i in ids])
        w = np.array([per[i]["residues"] for i in ids], float)
        pos = {p: k for k, p in enumerate(ids)}
        singles = [np.array([k]) for k in range(len(ids))]
        groups = [np.array([pos[p] for p in c if p in pos]) for c in clusters]
        groups = [g for g in groups if len(g)]

        s_lo, s_hi, _ = interval(rec, w, singles)
        c_lo, c_hi, _ = interval(rec, w, groups)
        point = weighted_recovery(rec, w, np.arange(len(ids)))
        published = block.get("recovery_ci_over_structures")
        report["models"][name] = {
            "recovery": point,
            "ci_over_structures": [s_lo, s_hi],
            "ci_over_clusters": [c_lo, c_hi],
            "width_structures": s_hi - s_lo,
            "width_clusters": c_hi - c_lo,
            "published_ci_over_structures": published,
        }
        paired[name] = (rec, w, groups, pos, ids)
        print(f"\n{name}: recovery {point:.4f}")
        print(f"  over structures ({len(ids):>2}): [{s_lo:.4f}, {s_hi:.4f}]  width {s_hi - s_lo:.4f}")
        if published:
            agree = abs(s_lo - published[0]) < 2e-3 and abs(s_hi - published[1]) < 2e-3
            print(f"    published:         [{published[0]:.4f}, {published[1]:.4f}]"
                  f"  {'reproduced' if agree else 'DOES NOT MATCH'}")
        print(f"  over clusters   ({len(groups):>2}): [{c_lo:.4f}, {c_hi:.4f}]  width {c_hi - c_lo:.4f}"
              f"   ({(c_hi - c_lo) / (s_hi - s_lo):.2f}x wider)")

    # Paired difference, so the ordering claim is tested rather than eyeballed from two intervals.
    if len(paired) == 2:
        (r_t, w_t, groups, pos_t, ids_t) = paired["trained"]
        (r_p, w_p, _, pos_p, _) = paired["pretrained_full_pdb"]
        shared = [p for p in ids_t if p in pos_p]
        it = np.array([pos_t[p] for p in shared]); ip = np.array([pos_p[p] for p in shared])
        gmap = {p: k for k, p in enumerate(shared)}
        g2 = [np.array([gmap[p] for p in c if p in gmap]) for c in clusters]
        g2 = [g for g in g2 if len(g)]
        rt, wt = r_t[it], w_t[it]
        rp, wp = r_p[ip], w_p[ip]
        rng = np.random.default_rng(SEED)
        diff = np.empty(N_BOOT)
        for i in range(N_BOOT):
            pick = np.concatenate([g2[j] for j in rng.integers(0, len(g2), len(g2))])
            diff[i] = weighted_recovery(rp, wp, pick) - weighted_recovery(rt, wt, pick)
        lo, hi = np.percentile(diff, [2.5, 97.5])
        point = weighted_recovery(rp, wp, np.arange(len(shared))) - \
            weighted_recovery(rt, wt, np.arange(len(shared)))
        report["paired_pretrained_minus_trained_over_clusters"] = {
            "n_structures": len(shared), "difference": float(point), "ci": [float(lo), float(hi)]}
        print(f"\npretrained minus trained, paired, clusters resampled:")
        print(f"  {point:.4f}  95% CI [{lo:.4f}, {hi:.4f}]"
              f"  {'excludes 0' if lo > 0 else 'includes 0'}")

    out = f"{R}/results/cluster_interval.json"
    json.dump(report, open(out, "w"), indent=2)
    print(f"\nwritten {os.path.relpath(out, R)}")


if __name__ == "__main__":
    main()
