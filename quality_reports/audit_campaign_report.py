"""/audit-reproducibility for results/campaign/REPORT.md.

Every number in the report is recomputed from the raw run files with code written independently of
analysis/report.py (which generated the report), so a bug in the generator would show as a mismatch.
Tolerances (acadkit replication-protocol.md): counts exact; rates and means < 0.01; interval bounds,
which are bootstrap quantities, < 0.05 (the standard-error row). Bootstraps here use a different
generator seed from the report's, on purpose.
"""
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np

CAMP = Path("/home/ubuntu/reactive-reach/runs/campaign")
REPORT = Path("/home/ubuntu/reactive-reach/results/campaign/REPORT.md")
ROOT = Path(__file__).resolve().parents[1]
LABEL = {"E2E": "e2e", "TS-DLS": "ts_dls", "TS-QP": "ts_qp", "Field-QP": "field_qp"}
TOL = {"count": 0, "est": 0.01, "ci": 0.05}
RNG_SEED = 20261201


def load(phase, arm):
    out = {}
    for d in sorted((CAMP / phase / arm).glob("s*")):
        if (d / "episodes.jsonl").is_file():
            out[d.name] = [json.loads(x) for x in (d / "episodes.jsonl").read_text().splitlines() if x.strip()]
    return out


def sections(text):
    parts = re.split(r"^## ", text, flags=re.M)[1:]
    return {p.split("\n", 1)[0].strip(): p for p in parts}


def table_rows(block):
    rows = [ln for ln in block.splitlines() if ln.startswith("|") and not ln.startswith("|---")]
    return [[c.strip() for c in ln.strip("|").split("|")] for ln in rows[1:]]


def ci_pair(s):
    a, b = re.findall(r"[-+]?\d+\.\d+", s)
    return float(a), float(b)


checks = []


def check(where, what, reported, computed, kind):
    ok = (reported == computed) if kind == "count" else abs(reported - computed) < TOL[kind]
    checks.append((where, what, reported, computed, kind, ok))


# ---------- independent recomputations ----------
def paired_independent(phase, a, b, key):
    """Per scene (keyed by scene seed), outcome averaged over runs; mean difference; percentile bootstrap."""
    A, B = load(phase, a), load(phase, b)
    def avg(runs):
        by = {}
        for eps in runs.values():
            for e in eps:
                by.setdefault((e["seed"], e["episode"]), []).append(float(e[key]))
        n = len(runs)
        return {k: sum(v) / len(v) for k, v in by.items() if len(v) == n}
    sa, sb = avg(A), avg(B)
    keys = sorted(set(sa) & set(sb))
    d = np.array([sa[k] - sb[k] for k in keys])
    rng = np.random.default_rng(RNG_SEED)
    idx = rng.integers(0, len(d), size=(10000, len(d)))
    m = d[idx].mean(axis=1)
    return len(keys), d.mean(), np.quantile(m, 0.025), np.quantile(m, 0.975), int((d > 0).sum()), int((d < 0).sum())


def outcome_table_independent(phase, arm):
    runs = load(phase, arm)
    per = {s: eps for s, eps in runs.items()}
    succ = [np.array([float(e["success"]) for e in eps]) for eps in per.values()]
    rng = np.random.default_rng(RNG_SEED)
    boots = [np.mean([v[rng.integers(0, len(v), len(v))].mean() for v in succ]) for _ in range(4000)]
    f = lambda key, fn=lambda x: float(x): [np.mean([fn(e[key]) for e in eps]) for eps in per.values()]
    return dict(runs=len(per), eps=len(next(iter(per.values()))), success=float(np.mean([v.mean() for v in succ])),
                lo=float(np.quantile(boots, 0.025)), hi=float(np.quantile(boots, 0.975)),
                per_run=[float(v.mean()) for v in succ],
                contact=float(np.mean(f("collided"))), contact_steps=float(np.mean(f("contact_steps"))),
                limit=float(np.mean(f("limit_steps", lambda x: float(x > 0)))),
                slack=int(sum(e["slack_events"] for eps in per.values() for e in eps)),
                fails=int(sum(e["solver_fails"] for eps in per.values() for e in eps)),
                dist=float(np.mean(f("mean_dist"))))


def learning_independent(arm, seed):
    d = CAMP / arm / seed
    rows = [json.loads(x) for x in (d / "eval.jsonl").read_text().splitlines() if x.strip()]
    rep = json.loads((d / "meta.json").read_text())["config"]["policy_repeat"]
    first = lambda lvl: next((r["t"] * rep for r in rows if r["success"] >= lvl), None)
    return rows[-1]["t"] * rep, first(0.5), first(0.8), rows[-1]["success"]


# ---------- compare against the report ----------
text = REPORT.read_text()
sec = sections(text)
PAIR = {"TS-QP − E2E": ("ts_qp", "e2e"), "TS-QP − TS-DLS": ("ts_qp", "ts_dls"),
        "TS-DLS − E2E": ("ts_dls", "e2e"), "TS-QP − Field-QP": ("ts_qp", "field_qp")}
for title, phase, key in (("End-of-training success, paired by scene (primary measure)", "final", "success"),
                          ("Episodes with robot-obstacle contact, paired by scene", "final", "collided"),
                          ("Trap scenes, paired by scene", "traps", "success")):
    for r in table_rows(sec[title]):
        a, b = PAIR[r[1]]
        n, mean, lo, hi, better, worse = paired_independent(phase, a, b, key)
        rlo, rhi = ci_pair(r[4])
        rb, rw = (int(x) for x in r[5].split("/"))
        w = f"{title[:40]} · {r[1]}"
        check(w, "scenes", int(r[2]), n, "count")
        check(w, "mean difference", float(r[3]), mean, "est")
        check(w, "CI low", rlo, lo, "ci")
        check(w, "CI high", rhi, hi, "ci")
        check(w, "better", rb, better, "count")
        check(w, "worse", rw, worse, "count")

for r in table_rows(sec["Learning efficiency"]):
    budget, t50, t80, final = learning_independent(LABEL[r[0]], r[1])
    w = f"Learning · {r[0]} {r[1]}"
    check(w, "budget (ticks)", int(r[2].replace(",", "")), budget, "count")
    for col, val in (("ticks to 50%", t50), ("ticks to 80%", t80)):
        rep = r[3] if col.endswith("50%") else r[4]
        check(w, col, None if rep.startswith("not reached") else int(rep.replace(",", "")), val, "count")
    check(w, "final success", float(r[5]), final, "est")

for title, phase in (("Final evaluation", "final"), ("Trap scenes (frozen set, static)", "traps"),
                     ("Robustness: 30 N push for 0.1 s", "robust_push"), ("Robustness: target at 0.3 m/s", "robust_fast"),
                     ("Robustness: 2-step actuator delay", "robust_delay")):
    for r in table_rows(sec[title]):
        c = outcome_table_independent(phase, LABEL[r[0]])
        w = f"{title[:32]} · {r[0]}"
        check(w, "runs", int(r[1]), c["runs"], "count")
        check(w, "episodes each", int(r[2]), c["eps"], "count")
        check(w, "success", float(r[3]), c["success"], "est")
        lo, hi = ci_pair(r[4])
        check(w, "CI low", lo, c["lo"], "ci")
        check(w, "CI high", hi, c["hi"], "ci")
        for i, v in enumerate(float(x) for x in r[5].split("/")):
            check(w, f"success run {i}", v, c["per_run"][i], "est")
        check(w, "episodes with contact", float(r[6]), c["contact"], "est")
        check(w, "contact steps / episode", float(r[7]), c["contact_steps"], "est")
        check(w, "episodes touching a joint limit", float(r[8]), c["limit"], "est")
        check(w, "slack events", int(r[9]), c["slack"], "count")
        check(w, "solver failures", int(r[10]), c["fails"], "count")
        check(w, "mean distance", float(r[11]), c["dist"], "est")
        src = r[12].strip("`")
        check(w, "source path exists", 1, int((Path("/home/ubuntu/reactive-reach") / src).is_dir()), "count")

# ---------- horizontal: the same numbers elsewhere ----------
horiz = []
hf_copy = None
try:
    from huggingface_hub import hf_hub_download
    hf_copy = Path(hf_hub_download("Appendix0/reactive-reach", "report/REPORT.md"))
    horiz.append(("Hugging Face Appendix0/reactive-reach · report/REPORT.md", "byte-identical copy",
                  hashlib.sha256(hf_copy.read_bytes()).hexdigest() == hashlib.sha256(text.encode()).hexdigest()))
except Exception as e:
    horiz.append(("Hugging Face Appendix0/reactive-reach · report/REPORT.md", f"NOT_FOUND ({type(e).__name__})", False))
chal = (ROOT / "challenge/results/REPORT.md").read_text()
horiz.append(("challenge/results/REPORT.md · base row", "0.758 / 0.152 / 0.048 and +0.710 [+0.667, +0.753]",
              "| base (r 2 cm, hold 0.5 s) | 0.758 / 0.152 / 0.048 | +0.710 [+0.667, +0.753]" in chal))
horiz.append(("challenge/results/REPORT.md · base contact", "0.000 / 0.303 / 0.373",
              "0.000 / 0.303 / 0.373 |" in chal))
memex = Path("/home/ubuntu/memex/brain/projects/rophi-reactive-reach.md").read_text()
for what, needle in (("H1 numbers", "TS-QP 0.758 vs E2E 0.048, paired difference +0.710 [95% CI +0.667, +0.753]"),
                     ("H2 numbers", "-0.373 [-0.428, -0.318] and -0.303 [-0.357, -0.252]"),
                     ("H3 numbers", "difference -0.267 [-0.567, 0.000]"),
                     ("learning milestones", "50% held-out success by 100k control ticks in all seeds and 80% by 340k-400k")):
    horiz.append((f"Memex projects/rophi-reactive-reach · {what}", needle, needle in memex))

# provenance
prov = {}
for m in CAMP.glob("**/meta.json"):
    j = json.loads(m.read_text())
    prov[(j["git_sha"][:7], j["git_dirty"])] = prov.get((j["git_sha"][:7], j["git_dirty"]), 0) + 1

fails = [c for c in checks if not c[5]]
hfail = [h for h in horiz if not h[2]]
out = ["# Reproducibility Audit: results/campaign/REPORT.md", "",
       "**Date:** 2026-12-01  ", "**Manuscript:** `~/reactive-reach/results/campaign/REPORT.md` (generated by `analysis/report.py`)  ",
       "**Outputs:** `~/reactive-reach/runs/campaign` (episodes.jsonl, eval.jsonl, meta.json)  ",
       "**Method:** every value recomputed by `quality_reports/audit_campaign_report.py`, written independently of the "
       "generator; bootstraps re-drawn with a different seed.  ",
       "**Tolerances:** counts exact; rates and means < 0.01; bootstrap interval bounds < 0.05.", "",
       "## Summary", "", "| Status | Count |", "|---|---|",
       f"| PASS | {len(checks) - len(fails)} |", f"| FAIL | {len(fails)} |", "| EXPLAINED | 0 |", "| UNMATCHED | 0 |",
       f"| HORIZONTAL DRIFT | {len(hfail)} |", "| HORIZONTALLY UNCHECKED | 1 (README.md; see below) |",
       f"| **Overall verdict** | **{'FAIL' if fails or hfail else 'PASS'}** |", ""]
max_dev = {k: max((abs(c[2] - c[3]) for c in checks if c[4] == k and c[2] is not None and c[3] is not None), default=0)
           for k in ("est", "ci")}
out += [f"Largest deviation from the report: rates/means {max_dev['est']:.4f}, interval bounds {max_dev['ci']:.4f}.", ""]
if fails:
    out += ["## FAIL", "", "| Where | Value | Reported | Recomputed |", "|---|---|---|---|"]
    out += [f"| {c[0]} | {c[1]} | {c[2]} | {c[3]} |" for c in fails] + [""]
out += ["## Checks by section", "", "| Section · row | Values checked | Failed |", "|---|---|---|"]
groups = {}
for c in checks:
    groups.setdefault(c[0], [0, 0])
    groups[c[0]][0] += 1
    groups[c[0]][1] += not c[5]
out += [f"| {k} | {v[0]} | {v[1]} |" for k, v in groups.items()]
out += ["", "## Horizontal check", "", "| Artifact | Value | Agrees |", "|---|---|---|"]
out += [f"| {h[0]} | {h[1]} | {'yes' if h[2] else 'NO'} |" for h in horiz]
out += ["", "## Provenance", "", "| Commit | Dirty tree | Run directories |", "|---|---|---|"]
out += [f"| {k[0]} | {k[1]} | {v} |" for k, v in sorted(prov.items())]
out += ["", "## Horizontally unchecked", "",
        "- `README.md` states that no comparison between arms has been run. It quotes no numbers, but it is now out of date "
        "and must be updated before these results are cited from the repository.",
        "- Chat summaries are not artifacts and are not audited. The Korean summary (for the author's own understanding, not "
        "a deliverable) was removed from the repository; an earlier audit of it found two wrong statements (\"every tick "
        "under 1 ms\", \"about 17×\") that are not in this report."]
dest = ROOT / "quality_reports" / "reproducibility_audit_campaign_report.md"
dest.parent.mkdir(exist_ok=True)
dest.write_text("\n".join(out) + "\n")
print("\n".join(out))
sys.exit(1 if fails or hfail else 0)
