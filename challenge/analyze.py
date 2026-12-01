"""Analyse the challenge grid against the interpretation pre-committed in challenge/2026-12-01_forks.md.

    python challenge/analyze.py --campaign ~/reactive-reach/runs/campaign --grid ~/reactive-reach/runs/challenge --out challenge/results
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ARMS, SEEDS = ("e2e", "ts_dls", "ts_qp"), ("s0", "s1", "s2")
INK, MUTED, GRID, SURFACE = "#1f1f1e", "#6b6a63", "#e6e5df", "#fcfcfb"
BLUE, ORANGE = "#2a78d6", "#eb6834"
N_BOOT = 10000


def jsonl(p):
    return [json.loads(line) for line in Path(p).read_text().splitlines() if line.strip()]


def load_cell(root: Path):
    """{arm: {seed: [episodes]}} or None if any run is missing or failed."""
    out = {}
    for arm in ARMS:
        for s in SEEDS:
            f = root / arm / s / "episodes.jsonl"
            if not f.exists():
                return None
            out.setdefault(arm, {})[s] = jsonl(f)
    return out


def per_scene(cell, arm, key, seeds=SEEDS):
    tables = [{e["seed"]: float(e[key]) for e in cell[arm][s]} for s in seeds]
    common = set.intersection(*(set(t) for t in tables))
    return {k: np.mean([t[k] for t in tables]) for k in sorted(common)}


def boot(d, rng):
    m = rng.choice(d, (N_BOOT, len(d))).mean(axis=1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def contrast(cell, a, b, key, seeds=SEEDS, scenes=None):
    sa, sb = per_scene(cell, a, key, seeds), per_scene(cell, b, key, seeds)
    ks = [k for k in sorted(set(sa) & set(sb)) if scenes is None or k in scenes]
    d = np.array([sa[k] - sb[k] for k in ks])
    lo, hi = boot(d, np.random.default_rng(0))
    return dict(delta=float(d.mean()), lo=lo, hi=hi, n=len(d))


def checkpoint_mean_cell(cells):
    """Per episode, average the outcome over the 80k, 90k and 100k policies (F4)."""
    out = {}
    for arm in ARMS:
        for s in SEEDS:
            runs = [c[arm][s] for c in cells]
            merged = []
            for eps in zip(*runs):
                row = dict(eps[0])
                for key in ("success", "held", "collided"):
                    row[key] = float(np.mean([float(e[key]) for e in eps]))
                merged.append(row)
            out.setdefault(arm, {})[s] = merged
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--campaign", required=True)
    ap.add_argument("--grid", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    camp, grid, out = Path(args.campaign).expanduser(), Path(args.grid).expanduser(), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    failed = sorted(str(p.parent.relative_to(grid)) for p in grid.rglob("failed.json"))

    cells = {"base (r 2 cm, hold 0.5 s)": load_cell(camp / "final")}
    for r in ("0.02", "0.01", "0.03"):
        for h in ("0.5", "0.25", "1.0"):
            if (r, h) != ("0.02", "0.5"):
                cells[f"r {float(r) * 100:g} cm, hold {h} s"] = load_cell(grid / f"measure_r{r}_h{h}")
    ck = [load_cell(grid / "checkpoint_80000"), load_cell(grid / "checkpoint_90000"), cells["base (r 2 cm, hold 0.5 s)"]]
    cells["checkpoints 80k-100k mean"] = checkpoint_mean_cell(ck) if all(ck) else None
    cells["stochastic actions"] = load_cell(grid / "stochastic")
    cells["fresh scenes 200000+"] = load_cell(grid / "fresh_scenes")
    missing = [k for k, v in cells.items() if v is None]
    cells = {k: v for k, v in cells.items() if v is not None}

    lines = ["# Challenge results — H1 and H2", "",
             "Plan and pre-committed interpretation: `challenge/2026-12-01_forks.md` (commit 1b83da4). "
             "Every cell is a full 200-episode evaluation of the 9 trained final policies (3 seeds per arm), "
             "except the checkpoint cell. Intervals: 95 % bootstrap over scenes, 10,000 resamples.", ""]
    if failed or missing:
        lines += [f"**Failed jobs:** {failed or 'none'}. **Cells missing:** {missing or 'none'}.", ""]

    # ---- specification table, both F3 branches, two contrasts
    table, curve = [], []
    for name, c in cells.items():
        row = {"cell": name}
        for branch, key in (("voids", "success"), ("ignored", "held")):
            row[f"h1_{branch}"] = contrast(c, "ts_qp", "e2e", key)
            row[f"qd_{branch}"] = contrast(c, "ts_qp", "ts_dls", key)
        row["h2_e2e"] = contrast(c, "ts_qp", "e2e", "collided")
        row["h2_dls"] = contrast(c, "ts_qp", "ts_dls", "collided")
        row["rates"] = {arm: float(np.mean([np.mean([e["success"] for e in c[arm][s]]) for s in SEEDS])) for arm in ARMS}
        row["contact"] = {arm: float(np.mean([np.mean([e["collided"] for e in c[arm][s]]) for s in SEEDS])) for arm in ARMS}
        table.append(row)
    fmt = lambda x: f"{x['delta']:+.3f} [{x['lo']:+.3f}, {x['hi']:+.3f}]"
    lines += ["## Specification table", "",
              "H1 = TS-QP − E2E success. F3 is an estimand fork: \"contact voids\" is the preregistered "
              "outcome; \"contact ignored\" counts any held episode. The two are never averaged.", "",
              "| Cell | Success TS-QP / TS-DLS / E2E | H1, contact voids | H1, contact ignored | TS-QP − TS-DLS, contact voids | "
              "H2 TS-QP − E2E | H2 TS-QP − TS-DLS | Contact rate TS-QP / TS-DLS / E2E |",
              "|---|---|---|---|---|---|---|---|"]
    for r in table:
        lines.append(f"| {r['cell']} | {r['rates']['ts_qp']:.3f} / {r['rates']['ts_dls']:.3f} / {r['rates']['e2e']:.3f} | "
                     f"{fmt(r['h1_voids'])} | {fmt(r['h1_ignored'])} | {fmt(r['qd_voids'])} | {fmt(r['h2_e2e'])} | "
                     f"{fmt(r['h2_dls'])} | {r['contact']['ts_qp']:.3f} / {r['contact']['ts_dls']:.3f} / {r['contact']['e2e']:.3f} |")

    voids = [r["h1_voids"] for r in table]
    h1_vals = np.array([v["delta"] for v in voids])
    base_val = table[0]["h1_voids"]["delta"]
    pct = float((h1_vals <= base_val).mean() * 100)
    h2_ok = all(r["h2_e2e"]["hi"] < 0 and r["h2_dls"]["hi"] < 0 for r in table)
    h1_cells_ok = all(v["delta"] > 0 and v["lo"] > 0 for v in voids)
    lines += ["", "## Distribution (contact-voids branch, the preregistered outcome)", "",
              f"- H1 Δ over {len(voids)} cells: min {h1_vals.min():+.3f}, median {np.median(h1_vals):+.3f}, max {h1_vals.max():+.3f}.",
              f"- Same sign as the baseline: {int((h1_vals > 0).sum())}/{len(voids)}. Interval excluding 0: "
              f"{sum(v['lo'] > 0 for v in voids)}/{len(voids)}.",
              f"- Baseline percentile in its own distribution: {pct:.0f}th.",
              "- Spread by fork (range of H1 Δ when only that fork varies, others at base):"]
    groups = {"F1 success radius": [n for n in [r["cell"] for r in table] if "hold 0.5 s" in n or n.startswith("base")],
              "F2 hold time": [n for n in [r["cell"] for r in table] if n.startswith("r 2 cm") or n.startswith("base")],
              "F4 checkpoint": ["base (r 2 cm, hold 0.5 s)", "checkpoints 80k-100k mean"],
              "F5 action sampling": ["base (r 2 cm, hold 0.5 s)", "stochastic actions"],
              "F6 scene set": ["base (r 2 cm, hold 0.5 s)", "fresh scenes 200000+"]}
    by_name = {r["cell"]: r["h1_voids"]["delta"] for r in table}
    spreads = {}
    for g, names in groups.items():
        vals = [by_name[n] for n in names if n in by_name]
        spreads[g] = max(vals) - min(vals) if len(vals) > 1 else 0.0
        lines.append(f"  - {g}: {spreads[g]:.3f} ({', '.join(f'{n}: {by_name[n]:+.3f}' for n in names if n in by_name)})")
    lines.append(f"- Largest mover: **{max(spreads, key=spreads.get)}**.")

    # ---- inference forks (I1) on the base cell
    base = cells["base (r 2 cm, hold 0.5 s)"]
    rng = np.random.default_rng(0)
    per_seed = [contrast(base, "ts_qp", "e2e", "success", seeds=(s,))["delta"] for s in SEEDS]
    ep = np.array([float(e["success"]) for s in SEEDS for e in base["ts_qp"][s]]) - \
         np.array([float(e["success"]) for s in SEEDS for e in base["e2e"][s]])
    ep_ci = boot(ep, rng)
    sa = {s: {e["seed"]: float(e["success"]) for e in base["ts_qp"][s]} for s in SEEDS}
    sb = {s: {e["seed"]: float(e["success"]) for e in base["e2e"][s]} for s in SEEDS}
    scenes = sorted(sa["s0"])
    hier = []
    for _ in range(N_BOOT):
        ss = rng.choice(SEEDS, 3)
        ks = rng.choice(scenes, len(scenes))
        hier.append(np.mean([np.mean([sa[s][k] for s in ss]) - np.mean([sb[s][k] for s in ss]) for k in ks]))
    hier_ci = (float(np.percentile(hier, 2.5)), float(np.percentile(hier, 97.5)))
    i1_ok = ep_ci[0] > 0 and hier_ci[0] > 0 and min(per_seed) > 0
    lines += ["", "## Unit of independence (I1, base cell, H1)", "",
              f"- Scene bootstrap (preregistered): {fmt(table[0]['h1_voids'])}.",
              f"- Episode bootstrap (scene × seed): {ep.mean():+.3f} [{ep_ci[0]:+.3f}, {ep_ci[1]:+.3f}].",
              f"- Seed level: per-seed Δ {', '.join(f'{v:+.3f}' for v in per_seed)} (n = 3; range only).",
              f"- Hierarchical (seeds, then scenes): [{hier_ci[0]:+.3f}, {hier_ci[1]:+.3f}]."]

    # ---- seed and task sensitivity
    loso = {s: contrast(base, "ts_qp", "e2e", "success", seeds=tuple(x for x in SEEDS if x != s)) for s in SEEDS}
    n_obs = {e["seed"]: e["n_obstacles"] for e in base["ts_qp"]["s0"]}
    strata = {k: {sc for sc, n in n_obs.items() if n == k} for k in (0, 1, 2)}
    strat = {k: (contrast(base, "ts_qp", "e2e", "success", scenes=v), contrast(base, "ts_qp", "e2e", "collided", scenes=v))
             for k, v in strata.items()}
    loo = {k: contrast(base, "ts_qp", "e2e", "success", scenes=set(n_obs) - v) for k, v in strata.items()}
    strata_ok = all(strat[k][0]["delta"] > 0 for k in strata) and all(loo[k]["lo"] > 0 for k in strata)
    lines += ["", "## Seed and task sensitivity (base cell)", "",
              "| Left-out seed | H1 Δ (others) |", "|---|---|"] + \
             [f"| {s} | {fmt(v)} |" for s, v in loso.items()] + \
             ["", "| Obstacles in scene | Scenes | H1 Δ | H2 Δ (TS-QP − E2E contact) | H1 Δ leaving this stratum out |",
              "|---|---|---|---|---|"] + \
             [f"| {k} | {strat[k][0]['n']} | {fmt(strat[k][0])} | {fmt(strat[k][1])} | {fmt(loo[k])} |" for k in strata]

    # ---- placebo P1 and decomposition D1
    d1 = {s: jsonl(grid / "ts_qp_policy_through_dls" / "ts_qp" / s / "episodes.jsonl") for s in SEEDS
          if (grid / "ts_qp_policy_through_dls" / "ts_qp" / s / "episodes.jsonl").exists()}
    p1_lines, p1_pass = [], None
    if len(d1) == 3:
        diffs = total = 0
        for s in SEEDS:
            qp = {e["seed"]: e for e in base["ts_qp"][s]}
            for e in d1[s]:
                if e["n_obstacles"] == 0:
                    total += 1
                    q = qp[e["seed"]]
                    diffs += not (e["success"] == q["success"] and e["steps"] == q["steps"]
                                  and abs(e["final_dist"] - q["final_dist"]) < 1e-9)
        p1_pass = diffs == 0
        d1_succ = float(np.mean([e["success"] for s in SEEDS for e in d1[s]]))
        d1_coll = float(np.mean([e["collided"] for s in SEEDS for e in d1[s]]))
        p1_lines = ["", "## Placebo P1 (harness check)", "",
                    f"TS-QP policies driven through DLS instead of the QP, on the {total} zero-obstacle episodes "
                    f"(3 seeds): outcomes differing from the QP run in **{diffs}** episodes. "
                    f"P1 **{'PASSES' if p1_pass else 'FAILS'}** (pre-committed: pass only if identical).",
                    "", "## Decomposition D1 (exploratory, estimand-changing)", "",
                    f"Same TS-QP policies through DLS on all 200 base scenes: success {d1_succ:.3f}, contact-episode "
                    f"rate {d1_coll:.3f}; through the QP (campaign): success {table[0]['rates']['ts_qp']:.3f}, contact "
                    f"{table[0]['contact']['ts_qp']:.3f}. TS-DLS-trained policies through DLS: success "
                    f"{table[0]['rates']['ts_dls']:.3f}, contact {table[0]['contact']['ts_dls']:.3f}."]
    lines += p1_lines

    # ---- verdict against the pre-committed rules
    h1_support = h1_cells_ok and i1_ok and all(v["delta"] > 0 for v in loso.values()) and strata_ok
    lines += ["", "## Verdict against the pre-committed interpretation", "",
              f"- H1: **{'SUPPORTED' if h1_support else 'WEAKENED'}** — every contact-voids cell Δ > 0 with interval "
              f"excluding 0: {h1_cells_ok}; I1 intervals exclude 0 and every seed positive: {i1_ok}; no stratum or "
              f"left-out seed reverses or loses it: {strata_ok and all(v['delta'] > 0 for v in loso.values())}.",
              f"- H2: **{'SUPPORTED' if h2_ok else 'WEAKENED'}** — TS-QP contact below both arms with intervals excluding 0 "
              f"in every cell: {h2_ok}.",
              f"- P1: **{'PASS' if p1_pass else 'FAIL' if p1_pass is False else 'not run'}**.",
              "- Identifying assumption (tuning fairness): describe-and-cite only; not bounded here."]

    # ---- specification curve figure
    order = np.argsort(h1_vals)
    fig, ax = plt.subplots(figsize=(7.6, 4.0), facecolor=SURFACE)
    xs = np.arange(len(order))
    for x, i in zip(xs, order):
        v = voids[i]
        ax.plot([x, x], [v["lo"], v["hi"]], color=GRID, linewidth=3, solid_capstyle="round", zorder=1)
        ax.scatter([x], [v["delta"]], s=40, color=ORANGE if table[i]["cell"].startswith("base") else BLUE, zorder=2)
    ax.axhline(0, color=MUTED, linewidth=0.8)
    ax.set_xticks(xs, [table[i]["cell"] for i in order], rotation=55, ha="right", fontsize=7.5, color=MUTED)
    ax.set_ylabel("H1: TS-QP − E2E success", color=MUTED)
    ax.set_title("Specification curve, contact voids success (orange = preregistered baseline)", fontsize=10, color=INK, loc="left")
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(axis="y", color=GRID)
    ax.set_ylim(min(-0.05, min(v["lo"] for v in voids) - 0.05), 1.0)
    fig.tight_layout()
    fig.savefig(out / "spec_curve_h1.png", dpi=160)
    plt.close(fig)
    lines += ["", "![specification curve](spec_curve_h1.png)", ""]
    (out / "REPORT.md").write_text("\n".join(lines) + "\n")
    (out / "ledger.json").write_text(json.dumps(dict(cells=table, failed=failed, missing=missing, per_seed=per_seed,
                                                     loso=loso, strata={str(k): v for k, v in strat.items()},
                                                     p1_pass=p1_pass), indent=1, default=float))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
