"""Prepare four paired B.3 workers from the locked, parent-free B.2 w4 payload."""

from pathlib import Path
import shutil

from experiments.gemma.validate import read_json
from experiments.open_video.stage_b2_prepare import validate_inputs
from reelgpt.run import digest, write_json

SOURCE_SHA = "c4e84040c7f0a13a4711100aef87b6db52171a2214a2c7ec8e18fc915cde87ed"
EXPERIMENT = "gemma-open-video-stage-b3"


def arm_spec(arm):
    mlp = ["gate_proj", "up_proj", "down_proj"]
    projections, params = {
        "B5m": (mlp, 3317760),
        "B5u": (["q_proj", "o_proj", *mlp], 3956736),
    }[arm]
    modules = len(projections) * 20
    return dict(slug=f"upper20_{arm.lower()}_r4", layers=list(range(15, 35)),
                projections=projections, rank=4, alpha=8, dropout=0.0,
                modules_targeted=modules, adamw_slots=2 * modules,
                trainable_params=params, gradient_checkpointing=True,
                per_step_module_telemetry=False)


def make_manifest(source, theme, seed):
    if digest(source / "manifest.json") != SOURCE_SHA:
        raise ValueError("Expected locked B.2 w4 manifest")
    manifest = read_json(source / "manifest.json")
    for name in ("streams.json", "heldout.json"):
        if digest(source / name) != manifest["payload_files"][name]:
            raise ValueError(f"Changed B.2 input {name}")
    protocol = manifest["protocol"]
    if theme not in protocol["themes"] or seed not in protocol["seeds"]:
        raise ValueError("Unknown B.3 theme or seed")
    arms = ["B5m", "B5u"]
    if seed == 43:
        arms.reverse()
    runs = [dict(run_id=f"{theme}-{a.lower()}-s{seed}", arm=a, theme=theme,
                 seed=seed, start_mode="fresh") for a in arms]
    ids = [r["run_id"] for r in runs]
    worker = f"{theme}-s{seed}"
    plan = dict(runs=runs, modes=["train-all", "evaluate"], eval_base_mt=False,
                reused_step32_evals=[], fresh_step32_evals=ids, final_step64_evals=ids)
    for key in ("gate1", "gate2", "aws_budget"):
        del protocol[key]
    protocol.update(experiment=EXPERIMENT, arms={a: arm_spec(a) for a in arms},
                    workers={worker: plan}, allow_arm_numerical_instability_stop=[])
    manifest.update(experiment=EXPERIMENT, worker_id=worker, worker_plan=plan,
                    source_b2_manifest_sha256=SOURCE_SHA)
    return manifest


def validate_b3(payload, tokenizer):
    source = payload / "source"
    supplied = read_json(payload / "manifest.json")
    first = supplied["worker_plan"]["runs"][0]
    expected = make_manifest(source, first["theme"], first["seed"])
    if supplied != expected:
        raise ValueError("B.3 worker differs from locked design")
    return (expected, *validate_inputs(source, tokenizer)[1:])


def prepare(root):
    source = root / "stage-b2-payload-w4"
    for theme in ("food", "scitech"):
        for seed in (42, 43):
            manifest = make_manifest(source, theme, seed)
            dest = root / f"stage-b3-payload-{manifest['worker_id']}"
            dest.mkdir(mode=0o700)
            nested = dest / "source"
            (nested / "parent_checkpoints").mkdir(parents=True)
            for name in ("manifest.json", "streams.json", "heldout.json"):
                shutil.copyfile(source / name, nested / name)
            write_json(dest / "manifest.json", manifest)


if __name__ == "__main__":
    prepare(Path(".local/open-video"))
