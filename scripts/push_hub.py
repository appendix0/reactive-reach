"""Publish a campaign's learning process to the Hugging Face Hub as one model repository.

What goes up, per learned arm and seed (<arm>/s<seed>/):
    model.zip                 final SB3 SAC policy
    checkpoints/*.zip         SB3 CheckpointCallback snapshots during training
    tb/                       TensorBoard event files (the Hub shows them under "Training metrics")
    videos/*.mp4              each checkpoint rendered on two held-out scenes
    eval.jsonl, train_episodes.jsonl, meta.json, done.json, train.log
plus field_qp/ (the non-learned arm: evaluation results and videos; it has nothing to train),
evaluations/ (final, traps, robustness rollouts) and report/ (tables and figures).

    python scripts/push_hub.py --campaign runs/campaign --repo Appendix0/reactive-reach --dry-run
    python scripts/push_hub.py --campaign runs/campaign --repo Appendix0/reactive-reach          # private
    python scripts/push_hub.py --campaign runs/campaign --repo Appendix0/reactive-reach --public

Needs a Hugging Face login (`hf auth login`) unless --dry-run.
"""
import argparse
import json
import shutil
from pathlib import Path

from common import ROOT

ARMS = ("e2e", "ts_dls", "ts_qp")
RUN_FILES = ("model.zip", "eval.jsonl", "train_episodes.jsonl", "meta.json", "done.json", "train.log")
RUN_DIRS = ("checkpoints", "tb", "videos")
EVAL_PHASES = ("final", "traps", "robust_push", "robust_fast", "robust_delay")
GITHUB = "https://github.com/appendix0/reactive-reach"


def card(campaign: Path, runs: dict, phases: list) -> str:
    meta = {}
    for arm_runs in runs.values():
        for d in arm_runs:
            meta = json.loads((d / "meta.json").read_text())
            break
    seeds = ", ".join(sorted({d.name for arm_runs in runs.values() for d in arm_runs}))
    lines = [
        "---",
        "library_name: stable-baselines3",
        "pipeline_tag: reinforcement-learning",
        "tags:",
        *[f"- {t}" for t in ("reinforcement-learning", "robotics", "mujoco", "sac", "stable-baselines3",
                             "franka-panda", "quadratic-programming", "safe-rl")],
        "---",
        "",
        "# Structure vs End-to-End in Reactive Control: training runs",
        "",
        "The learning process of every arm in one controlled MuJoCo experiment: what a constraint layer "
        "between a learned policy and a robot's joints buys (learning speed, safety) and what it costs "
        f"(CPU time per control tick). Code, design and analysis: [{GITHUB}]({GITHUB}).",
        "",
        "A 7-DoF Franka Panda (MuJoCo Menagerie) follows a moving target to within 2 cm while up to two "
        "spheres, some moving, are in the way. Success = within 2 cm for 0.5 s with no robot-obstacle "
        "contact at any physics substep.",
        "",
        "| Arm | Policy outputs | Lower layer | Learns |",
        "|---|---|---|---|",
        "| `e2e` | 7 joint velocities | clip | SAC |",
        "| `ts_dls` | 3-D hand velocity | damped least squares | SAC |",
        "| `ts_qp` | 3-D hand velocity | joint-space QP (joint limits, speed limits, collision avoidance) | SAC |",
        "| `field_qp` | hand-designed straight-line field | the same QP | nothing to train |",
        "",
        "The three learned arms share observation, reward, network (256x256), hyper-parameters, budget, "
        "scenes and the PD low level. The policy decides at 25 Hz; the lower layer runs every 10 ms.",
        "",
        "## Layout",
        "",
        "```",
        "<arm>/s<seed>/model.zip            final policy (load with stable_baselines3.SAC.load)",
        "<arm>/s<seed>/checkpoints/         snapshots during training (sac_<decisions>_steps.zip)",
        "<arm>/s<seed>/tb/                  TensorBoard logs (see the Training metrics tab)",
        "<arm>/s<seed>/videos/              each checkpoint on two held-out scenes",
        "<arm>/s<seed>/eval.jsonl           learning curve on held-out scenes",
        "<arm>/s<seed>/train_episodes.jsonl every training episode",
        "<arm>/s<seed>/meta.json            commit, config, package versions, host",
        "field_qp/                          the non-learned arm",
        "evaluations/<phase>/<arm>/         final, trap and robustness rollouts (episodes.jsonl, summary.json)",
        "report/                            tables and figures",
        "```",
        "",
        f"Runs: {', '.join(f'`{a}` ({len(r)})' for a, r in runs.items())}; seeds {seeds}. "
        f"Evaluation phases included: {', '.join(phases) or 'none yet'}.",
        "",
    ]
    if meta:
        lines += [f"Code commit `{meta.get('git_sha', '?')[:7]}`, config digest `{meta.get('config_digest', '?')}`, "
                  f"versions: {', '.join(f'{k} {v}' for k, v in meta.get('versions', {}).items())}.", ""]
    lines += ["## Load a policy", "", "```python",
              "from huggingface_hub import hf_hub_download",
              "from stable_baselines3 import SAC",
              "path = hf_hub_download(repo_id=\"<this repo>\", filename=\"ts_qp/s0/model.zip\")",
              "model = SAC.load(path, device=\"cpu\")",
              "```", "",
              f"The environment is `envs.reach_env.ReachEnv` in [{GITHUB}]({GITHUB}); create it with the "
              "same arm and the config recorded in `meta.json`.", ""]
    return "\n".join(lines)


def stage(campaign: Path, report: Path, dest: Path) -> tuple[dict, list]:
    runs = {}
    for arm in ARMS:
        for d in sorted((campaign / arm).glob("s*")) if (campaign / arm).exists() else []:
            if not (d / "model.zip").exists():
                continue
            runs.setdefault(arm, []).append(d)
            target = dest / arm / d.name
            target.mkdir(parents=True, exist_ok=True)
            for f in RUN_FILES:
                if (d / f).exists():
                    shutil.copy2(d / f, target / f)
            for sub in RUN_DIRS:
                if (d / sub).exists():
                    shutil.copytree(d / sub, target / sub, dirs_exist_ok=True)
    phases = []
    for phase in EVAL_PHASES:
        src = campaign / phase
        if not src.exists():
            continue
        phases.append(phase)
        for summary in src.glob("*/*/summary.json"):
            run = summary.parent
            arm = run.parent.name
            to = (dest / "field_qp" / phase if arm == "field_qp" else dest / "evaluations" / phase / arm) / run.name
            to.mkdir(parents=True, exist_ok=True)
            for f in ("episodes.jsonl", "summary.json", "meta.json"):
                if (run / f).exists():
                    shutil.copy2(run / f, to / f)
    if (campaign / "field_qp" / "videos").exists():
        shutil.copytree(campaign / "field_qp" / "videos", dest / "field_qp" / "videos", dirs_exist_ok=True)
    if report.exists():
        shutil.copytree(report, dest / "report", dirs_exist_ok=True)
    (dest / "README.md").write_text(card(campaign, runs, phases))
    return runs, phases


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--campaign", required=True)
    ap.add_argument("--repo", required=True, help="e.g. Appendix0/reactive-reach")
    ap.add_argument("--report", help="report directory (default results/<campaign name>)")
    ap.add_argument("--public", action="store_true", help="create the repository public (default private)")
    ap.add_argument("--dry-run", action="store_true", help="stage locally and list, do not upload")
    ap.add_argument("--staging", default=None, help="staging directory (default runs/hub_staging/<campaign>)")
    args = ap.parse_args()

    campaign = Path(args.campaign)
    report = Path(args.report) if args.report else ROOT / "results" / campaign.name
    dest = Path(args.staging) if args.staging else ROOT / "runs" / "hub_staging" / campaign.name
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    runs, phases = stage(campaign, report, dest)
    files = [p for p in dest.rglob("*") if p.is_file()]
    size = sum(p.stat().st_size for p in files)
    print(f"staged {len(files)} files, {size / 1e6:.1f} MB in {dest}")
    print(f"learned runs: { {a: [d.name for d in r] for a, r in runs.items()} }; evaluation phases: {phases}")
    if args.dry_run:
        return

    from huggingface_hub import HfApi
    api = HfApi()
    print("logged in as", api.whoami()["name"])
    api.create_repo(args.repo, repo_type="model", private=not args.public, exist_ok=True)
    commit = api.upload_folder(repo_id=args.repo, repo_type="model", folder_path=str(dest),
                               commit_message=f"Upload {campaign.name}: {sum(len(r) for r in runs.values())} runs, "
                                              f"phases {', '.join(phases) or 'none'}")
    print(f"uploaded: {commit.commit_url}")


if __name__ == "__main__":
    main()
