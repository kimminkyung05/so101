"""Fine-tune OpenVLA-OFT with the official vla-scripts/finetune.py (LoRA, L1 regression, two cameras, robot state).

Each saved step keeps the LoRA adapter, action head, state projector and statistics; server.py merges the adapter on loading.
Run it again with the same arguments to resume (plushbench.resume); with --backup also from another machine. The official
`resume` option is not used: it needs the merged 15 GB model and starts with a new optimizer and learning-rate schedule.
"""
import argparse
import dataclasses
import json
import os
import shutil
import sys
from pathlib import Path

from official import CFG, HERE, base_weights, load_finetune, tiny_base

from plushbench.checkpoints import checkpoints, keep_and_backup, mark, model_dir, restore
from plushbench.modelside import gpu_memory
from plushbench.resume import TrainingState
from plushbench.rlds import NAME

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--backup", type=Path)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--tiny", action="store_true", help="random small network, only to check the code path")
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    ap.add_argument("--resume-check", type=Path, help="used by scripts/check_resume.py: [resume_check] settings, always the one batch stored in this file")
    a = ap.parse_args()
    a.data, a.run, a.backup, a.resume_check = (x and x.resolve() for x in (a.data, a.run, a.backup, a.resume_check))
    os.chdir(HERE / ".repo")                               # the official code copies its model files from ./prismatic
    t = {**CFG["train"], **(CFG["resume_check"] if a.resume_check else CFG["smoke"] if a.smoke else {})}
    kind = "tiny_random" if a.tiny else "finetuned_smoke" if a.smoke or a.resume_check else "finetuned"
    ck = a.run / "checkpoints"
    restore(ck, a.backup)
    if checkpoints(ck) and int(checkpoints(ck)[-1].name) >= t["steps"]:
        print(f"already trained: {checkpoints(ck)[-1]}")
        sys.exit()
    resume_from = checkpoints(ck)[-1] if checkpoints(ck) else None
    if resume_from:
        print(f"resuming from {resume_from}", flush=True)
    else:
        shutil.rmtree(a.run, ignore_errors=True)
    base = Path(tiny_base(a.run / "tiny_base") if a.tiny else base_weights()).resolve().as_posix()      # the official script splits this at "/"
    module = load_finetune(a.device)
    state = TrainingState(module, t, a.device == "cuda", resume_from, a.resume_check)
    save_official = module.save_training_checkpoint

    def save_and_keep(cfg, run_dir, log_step, **k):
        if not state.due():
            return
        save_official(cfg=cfg, run_dir=run_dir, log_step=log_step, **k)
        out = ck / f"{state.updates():06d}" / "pretrained_model"
        shutil.rmtree(out.parent, ignore_errors=True)
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(f"{run_dir}--{log_step}_chkpt", out)
        if a.tiny:
            (out / "base.txt").write_text(base, encoding="utf-8")
        state.save(out.parent)
        mark(out.parent, kind)
        keep_and_backup(ck, a.backup, keep=1)              # with the optimizer a checkpoint takes gigabytes

    module.save_training_checkpoint = save_and_keep
    config = module.FinetuneConfig(
        vla_path=base, data_root_dir=a.data, dataset_name=NAME, run_root_dir=a.run / "official", run_id_override="run",
        use_l1_regression=True, use_diffusion=False, use_film=False, num_images_in_input=2, use_proprio=True,
        batch_size=t["batch_size"], grad_accumulation_steps=t["grad_accumulation"], learning_rate=t["learning_rate"], max_steps=t["steps"],
        num_steps_before_decay=t["decay_after"], save_freq=t["save_every"], shuffle_buffer_size=t["shuffle_buffer"], image_aug=True,
        merge_lora_during_training=False)
    a.run.mkdir(parents=True, exist_ok=True)
    (a.run / "official_config.json").write_text(json.dumps(dataclasses.asdict(config), default=str, indent=1), encoding="utf-8")
    module.finetune.__wrapped__(config)                    # __wrapped__: without the official command-line parser
    (a.run / "gpu_memory.json").write_text(json.dumps(gpu_memory()), encoding="utf-8")
    print(f"saved {model_dir(checkpoints(ck)[-1])}")
