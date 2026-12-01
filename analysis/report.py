"""Turn run directories into the tables and figures of the write-up.

    python analysis/report.py --campaign runs/campaign --out results/campaign
    python analysis/report.py --latency runs/latency/arm --scaling bench/results/<dir> --out results/latency

Reads only what the runners wrote (eval.jsonl, episodes.jsonl, ticks.npz, scaling.csv, meta.json).
Every table row names the directory it came from.
"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ARMS = ["e2e", "ts_dls", "ts_qp", "field_qp"]
LABEL = {"e2e": "E2E", "ts_dls": "TS-DLS", "ts_qp": "TS-QP", "field_qp": "Field-QP"}
COLOR = {"e2e": "#2a78d6", "ts_dls": "#eb6834", "ts_qp": "#1baf7a", "field_qp": "#eda100"}
SOLVER_COLOR = {"daqp": "#2a78d6", "quadprog": "#eb6834", "osqp": "#1baf7a"}
INK, MUTED, GRID, SURFACE = "#1f1f1e", "#6b6a63", "#e6e5df", "#fcfcfb"
THRESHOLDS = (0.50, 0.80)      # secondary measure: control ticks to reach each success level
BUDGETS_US = {"100 Hz": 10_000, "500 Hz": 2_000, "1 kHz": 1_000}


def jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def style(ax, xlabel, ylabel):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_xlabel(xlabel, color=MUTED, fontsize=10)
    ax.set_ylabel(ylabel, color=MUTED, fontsize=10)


def bootstrap_ci(per_seed, n=5000, seed=0):
    """95% CI of the mean of per-seed means, resampling episodes within each seed."""
    rng = np.random.default_rng(seed)
    means = [np.mean([rng.choice(v, len(v)).mean() for v in per_seed]) for _ in range(n)]
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


# --------------------------------------------------------------------------- learning
def learning(campaign: Path, out: Path, lines: list):
    curves = {}
    for arm in ARMS[:3]:
        for d in sorted((campaign / arm).glob("s*")):
            if (d / "eval.jsonl").exists():
                rows = jsonl(d / "eval.jsonl")
                repeat = json.loads((d / "meta.json").read_text())["config"].get("policy_repeat", 1)
                for r in rows:                      # budget is counted in 10 ms control ticks
                    r["t"] *= repeat
                if rows:
                    curves.setdefault(arm, {})[d.name] = rows
    if not curves:
        return
    fig, ax = plt.subplots(figsize=(7.2, 4.2), facecolor=SURFACE)
    ends = []
    lines += ["## Learning efficiency", "",
              "Secondary measure. Deterministic policy on 30 held-out scenes (seeds 50000+) every "
              "evaluation interval. Budgets are counted in control ticks (10 ms of robot time). Ticks to a "
              "success level is the first evaluation at or above it; a seed that never reaches it is "
              "censored at its budget. The primary measure is the paired end-of-training comparison above.", "",
              "| Arm | Seed | Budget (control ticks) | Ticks to 50% | Ticks to 80% | Final success | Source |",
              "|---|---|---|---|---|---|---|"]
    for arm, seeds in curves.items():
        for name, rows in seeds.items():
            t = np.array([r["t"] for r in rows])
            s = np.array([r["success"] for r in rows])
            ax.plot(t, s, color=COLOR[arm], linewidth=0.9, alpha=0.45)
            reached = []
            for level in THRESHOLDS:
                hit = np.flatnonzero(s >= level)
                reached.append(f"{t[hit[0]]:,}" if len(hit) else f"not reached (> {t[-1]:,})")
            lines.append(f"| {LABEL[arm]} | {name} | {t[-1]:,} | {reached[0]} | {reached[1]} | {s[-1]:.2f} | "
                         f"`{campaign / arm / name}` |")
        common = min(len(r) for r in seeds.values())
        t = np.array([r["t"] for r in next(iter(seeds.values()))[:common]])
        mean = np.mean([[r["success"] for r in rows[:common]] for rows in seeds.values()], axis=0)
        ax.plot(t, mean, color=COLOR[arm], linewidth=2, label=f"{LABEL[arm]} (n={len(seeds)})")
        ends.append((mean[-1], t[-1], LABEL[arm]))
    y_text = -1.0
    for y, x, name in sorted(ends):                 # end labels, pushed apart where curves meet
        y_text = max(y, y_text + 0.07)
        ax.annotate(name, (x, y), xytext=(x * 1.02, y_text), textcoords="data", va="center",
                    fontsize=9, color=INK)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left", labelcolor=INK)
    for level in THRESHOLDS:
        ax.axhline(level, color=MUTED, linewidth=0.8, linestyle=(0, (4, 3)))
    ax.set_ylim(-0.03, 1.05)
    ax.margins(x=0.14)
    style(ax, "control ticks of experience (10 ms each)", "success rate (held-out scenes)")
    ax.set_title("Success during training: mean (bold) and individual seeds (thin)", fontsize=10.5,
                 color=INK, loc="left")
    fig.tight_layout()
    fig.savefig(out / "learning_curves.png", dpi=160)
    plt.close(fig)
    lines += ["", "![learning curves](learning_curves.png)", ""]


# --------------------------------------------------------------------------- paired comparison
PAIRS = [("ts_qp", "e2e", "TS-QP vs E2E (H1 on success, H2 on collided)"),
         ("ts_qp", "ts_dls", "TS-QP vs TS-DLS (H2 on collided; E1 on success)"),
         ("ts_dls", "e2e", "TS-DLS vs E2E (E1, exploratory)"),
         ("ts_qp", "field_qp", "TS-QP vs straight-line Field-QP (H3 on traps; exploratory elsewhere)")]


def per_scene(phase_dir: Path, arm: str, key: str = "success"):
    """{scene key: outcome averaged over the arm's runs}; only scenes every run evaluated."""
    runs = sorted(d for d in (phase_dir / arm).glob("*") if (d / "episodes.jsonl").exists()) \
        if (phase_dir / arm).exists() else []
    if not runs:
        return {}
    tables = [{(e["seed"], e["episode"]): float(e[key]) for e in jsonl(d / "episodes.jsonl")} for d in runs]
    common = set.intersection(*(set(t) for t in tables))
    return {k: float(np.mean([t[k] for t in tables])) for k in sorted(common)}


def paired(phase_dir: Path, lines: list, title: str, key="success", n_boot=10000, seed=0):
    """Difference in an episode outcome (success, or collided) between two arms on the same
    scenes: per scene the outcome is averaged over an arm's runs; 95% percentile bootstrap
    over scenes, 10,000 resamples, generator seed 0."""
    rows = []
    for a, b, question in PAIRS:
        sa, sb = per_scene(phase_dir, a, key), per_scene(phase_dir, b, key)
        scenes = sorted(set(sa) & set(sb))
        if not scenes:
            continue
        d = np.array([sa[k] - sb[k] for k in scenes])
        boots = np.random.default_rng(seed).choice(d, (n_boot, len(d))).mean(axis=1)
        lo, hi = np.percentile(boots, [2.5, 97.5])
        rows.append(f"| {question} | {LABEL[a]} − {LABEL[b]} | {len(scenes)} | {d.mean():+.3f} | "
                    f"[{lo:+.3f}, {hi:+.3f}] | {int((d > 0).sum())} / {int((d < 0).sum())} |")
    if rows:
        lines += [f"## {title}", "",
                  f"Outcome `{key}`. For each scene it is averaged over an arm's seeds; the table gives the mean "
                  "difference over scenes and a 95% bootstrap interval over scenes. Better / worse counts "
                  "the scenes where the first arm did better or worse.", "",
                  "| Question | Difference | Scenes | Mean | 95% CI | Better / worse |", "|---|---|---|---|---|---|",
                  *rows, ""]


# --------------------------------------------------------------------------- final eval
def final_eval(final: Path, out: Path, lines: list, title="Final evaluation"):
    table = []
    for arm in ARMS:
        dirs = sorted(d for d in (final / arm).glob("*") if (d / "episodes.jsonl").exists()) \
            if (final / arm).exists() else []
        if not dirs:
            continue
        eps = [jsonl(d / "episodes.jsonl") for d in dirs]
        def col(key, f=float):
            return [np.array([f(e[key]) for e in run]) for run in eps]
        succ, coll = col("success"), col("collided")
        lo, hi = bootstrap_ci(succ)
        table.append((arm, len(dirs), len(eps[0]), np.mean([s.mean() for s in succ]), lo, hi,
                      " / ".join(f"{s.mean():.2f}" for s in succ),
                      np.mean([c.mean() for c in coll]),
                      np.mean([c.mean() for c in col("contact_steps")]),
                      np.mean([(c > 0).mean() for c in col("limit_steps")]),
                      sum(int(c.sum()) for c in col("slack_events")),
                      sum(int(c.sum()) for c in col("solver_fails")),
                      np.mean([c.mean() for c in col("mean_dist")]), final / arm))
    if not table:
        return
    lines += [f"## {title}", "",
              "Success = within 2 cm for 0.5 s with no robot-obstacle contact at any physics substep. "
              "The interval is a 95% bootstrap over episodes within seeds.", "",
              "| Arm | Runs | Episodes each | Success | 95% CI | Per run | Episodes with contact | "
              "Contact steps / episode | Episodes touching a joint limit | Slack events | Solver failures | "
              "Mean distance (m) | Source |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in table:
        lines.append(f"| {LABEL[r[0]]} | {r[1]} | {r[2]} | {r[3]:.3f} | [{r[4]:.3f}, {r[5]:.3f}] | {r[6]} | "
                     f"{r[7]:.3f} | {r[8]:.2f} | {r[9]:.3f} | {r[10]} | {r[11]} | {r[12]:.3f} | `{r[13]}` |")
    lines.append("")


# --------------------------------------------------------------------------- latency
def latency(root: Path, out: Path, lines: list):
    dirs = sorted(d for d in root.glob("*") if (d / "ticks.npz").exists())
    if not dirs:
        return
    lines += ["## Per-tick latency on rollouts", "",
              "Each row is every control tick of whole rollouts, failures included. `total` = policy + "
              "kinematics + QP build + QP solve, summed per tick. Times in microseconds.", "",
              "| Run | Ticks | Component | p50 | p99 | max | > 1 ms | > 2 ms | > 10 ms | Host |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    fig, ax = plt.subplots(figsize=(7.2, 0.9 + 0.5 * len(dirs)), facecolor=SURFACE)
    for i, d in enumerate(dirs):
        t = np.load(d / "ticks.npz")
        meta = json.loads((d / "meta.json").read_text())
        comp = {"policy": t["t_policy"], "kinematics": t["t_kin"], "QP build": t["t_build"],
                "QP solve": t["t_solve"], "total": t["t_policy"] + t["t_lower"]}
        for name, arr in comp.items():
            us = arr * 1e6
            if us.max() == 0:
                continue
            over = [f"{(us > b).mean() * 100:.3f}%" for b in (1000, 2000, 10000)]
            lines.append(f"| `{d.name}` | {len(us):,} | {name} | {np.percentile(us, 50):.0f} | "
                         f"{np.percentile(us, 99):.0f} | {us.max():.0f} | {over[0]} | {over[1]} | {over[2]} | "
                         f"{meta['cpu']} ({meta['machine']}) |")
        total = comp["total"] * 1e6
        p50, p99 = np.percentile(total, [50, 99])
        ax.plot([p50, p99], [i, i], color=GRID, linewidth=3, solid_capstyle="round", zorder=1)
        ax.scatter([p50], [i], s=46, color="#2a78d6", zorder=2, label="p50" if i == 0 else None)
        ax.scatter([p99], [i], s=46, color="#eb6834", zorder=2, label="p99" if i == 0 else None)
        ax.scatter([total.max()], [i], s=46, facecolor=SURFACE, edgecolor=INK, zorder=2,
                   label="max" if i == 0 else None)
    for name, b in BUDGETS_US.items():
        ax.axvline(b, color=MUTED, linewidth=0.8, linestyle=(0, (4, 3)))
        ax.annotate(name, (b, len(dirs) - 0.45), fontsize=8, color=MUTED, ha="center")
    ax.set_yticks(range(len(dirs)), [d.name for d in dirs])
    ax.set_ylim(-0.6, len(dirs) - 0.2)
    ax.set_xscale("log")
    style(ax, "time per control tick (µs, log scale)", "")
    ax.grid(axis="y", visible=False)
    ax.legend(frameon=False, fontsize=8, loc="upper right", bbox_to_anchor=(1.0, 1.16), ncols=3)
    ax.set_title("Whole control tick against loop-period budgets", fontsize=10.5, color=INK, loc="left")
    fig.tight_layout()
    fig.savefig(out / "tick_latency.png", dpi=160)
    plt.close(fig)
    lines += ["", "![tick latency](tick_latency.png)", ""]


def scaling(root: Path, out: Path, lines: list):
    rows = list(csv.DictReader(open(root / "scaling.csv")))
    meta = json.loads((root / "meta.json").read_text())
    sweep = meta["sweep"]
    for r in rows:
        for k, v in r.items():
            if k != "solver":
                r[k] = float(v)
    panels = [("dof", "rows", sweep["fixed_rows"], "degrees of freedom"),
              ("rows", "dof", sweep["fixed_dof"], "collision rows")]
    fig, axes = plt.subplots(2, 2, figsize=(8.6, 6.2), facecolor=SURFACE, sharey="row")
    for j, (x, fixed, value, xlabel) in enumerate(panels):
        for i, (metric, ylabel) in enumerate([("solve_p99", "QP solve p99 (µs)"),
                                              ("total_p99", "kinematics + build + solve p99 (µs)")]):
            ax = axes[i, j]
            ends = []
            for solver, color in SOLVER_COLOR.items():
                pts = sorted((r[x], r[metric]) for r in rows if r["solver"] == solver and r[fixed] == value)
                if not pts:
                    continue
                xs, ys = zip(*pts)
                ax.plot(xs, ys, color=color, linewidth=2, marker="o", markersize=5, label=solver)
                ends.append((ys[-1], xs[-1], solver))
            y_text = 0.0
            for y, x_end, solver in sorted(ends):         # end labels, pushed apart on the log axis
                y_text = max(y, y_text * 1.28)
                ax.annotate(solver, (x_end, y), xytext=(x_end * 1.04, y_text), textcoords="data",
                            va="center", fontsize=8.5, color=INK)
            for name, b in BUDGETS_US.items():
                ax.axhline(b, color=MUTED, linewidth=0.8, linestyle=(0, (4, 3)))
                if j == 1:
                    ax.annotate(name, (1.0, b), xycoords=("axes fraction", "data"), xytext=(-3, 2),
                                textcoords="offset points", ha="right", fontsize=7.5, color=MUTED)
            ax.set_yscale("log")
            ax.margins(x=0.22)
            if i == 0 and j == 0:
                fig.legend(*ax.get_legend_handles_labels(), frameon=False, fontsize=8.5, ncols=3,
                           loc="upper right", bbox_to_anchor=(0.98, 0.995), labelcolor=INK)
            style(ax, f"{xlabel} ({fixed} = {value:g})" if i == 1 else "", ylabel if j == 0 else "")
    fig.suptitle("QP layer cost on synthetic chains: one factor varied at a time", fontsize=10.5,
                 color=INK, x=0.02, ha="left")
    fig.tight_layout()
    fig.savefig(out / "qp_scaling.png", dpi=160)
    plt.close(fig)
    lines += ["## QP layer scaling (synthetic chains)", "",
              f"Source `{root}`, host {meta['cpu']} ({meta['machine']}), commit `{meta['git_sha'][:7]}`. "
              "Times in microseconds. The build step is Python.", "",
              "| DoF | Rows | Solver | Build p50 | Solve p50 | Solve p99 | Solve max | Total p99 | Failures |",
              "|---|---|---|---|---|---|---|---|---|"]
    for r in sorted(rows, key=lambda r: (r["dof"], r["rows"], r["solver"])):
        lines.append(f"| {r['dof']:.0f} | {r['rows']:.0f} | {r['solver']} | {r['build_p50']:.0f} | "
                     f"{r['solve_p50']:.0f} | {r['solve_p99']:.0f} | {r['solve_max']:.0f} | "
                     f"{r['total_p99']:.0f} | {r['fails']:.0f} |")
    lines += ["", "![qp scaling](qp_scaling.png)", ""]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--campaign", help="directory with <arm>/s<seed>/eval.jsonl and final/<arm>/...")
    ap.add_argument("--latency", help="directory of rollout dirs with ticks.npz")
    ap.add_argument("--scaling", help="directory with scaling.csv")
    ap.add_argument("--out", required=True)
    ap.add_argument("--title", default="Results")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    lines = [f"# {args.title}", ""]
    if args.campaign:
        camp = Path(args.campaign)
        paired(camp / "final", lines, "End-of-training success, paired by scene (primary measure)")
        paired(camp / "final", lines, "Episodes with robot-obstacle contact, paired by scene", key="collided")
        learning(camp, out, lines)
        final_eval(camp / "final", out, lines)
        final_eval(camp / "traps", out, lines, "Trap scenes (frozen set, static)")
        paired(camp / "traps", lines, "Trap scenes, paired by scene")
        for name, title in (("robust_push", "Robustness: 30 N push for 0.1 s"),
                            ("robust_fast", "Robustness: target at 0.3 m/s"),
                            ("robust_delay", "Robustness: 2-step actuator delay")):
            final_eval(camp / name, out, lines, title)
    if args.latency:
        latency(Path(args.latency), out, lines)
    if args.scaling:
        scaling(Path(args.scaling), out, lines)
    (out / "REPORT.md").write_text("\n".join(lines) + "\n")
    print(f"wrote {out / 'REPORT.md'}")


if __name__ == "__main__":
    main()
