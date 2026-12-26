"""Fine-tune OpenVLA with the official vla-scripts/finetune.py (LoRA). Runs in the OpenVLA environment.

Each saved step keeps the LoRA adapter and the action statistics, not the merged 15 GB model; server.py merges on loading.
Run it again with the same arguments to resume (plushbench.resume); with --backup also from another machine.
"""
import argparse
import dataclasses
import json
import shutil
import sys
import types
from pathlib import Path

from official import CFG, base_weights, load_finetune, tiny_base

from peft import PeftModel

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
    save_adapter, load_base = PeftModel.save_pretrained, module.AutoModelForVision2Seq.from_pretrained

    def save_and_keep(self, folder, **k):                  # called by the official script at every saving step
        if not state.due():
            return
        save_adapter(self, folder, **k)
        out = ck / f"{state.updates():06d}" / "pretrained_model"
        shutil.rmtree(out.parent, ignore_errors=True)
        shutil.copytree(folder, out / "lora_adapter")
        shutil.copy(next((a.run / "official").glob("*/dataset_statistics.json")), out)
        if a.tiny:
            (out / "base.txt").write_text(base, encoding="utf-8")
        state.save(out.parent)
        mark(out.parent, kind)
        keep_and_backup(ck, a.backup, keep=1)              # with the optimizer a checkpoint takes gigabytes

    PeftModel.save_pretrained = save_and_keep
    # After saving, the script loads the base model again only to write a merged 15 GB copy. We keep the adapter, so that part does nothing.
    module.AutoModelForVision2Seq = types.SimpleNamespace(register=module.AutoModelForVision2Seq.register,
                                                          from_pretrained=lambda *x, **k: None if state.started else load_base(*x, **k))
    unmerged = types.SimpleNamespace(merge_and_unload=lambda: unmerged, save_pretrained=lambda folder: None)
    module.PeftModel = types.SimpleNamespace(from_pretrained=lambda *x: unmerged)
    config = module.FinetuneConfig(
        vla_path=base, data_root_dir=a.data, dataset_name=NAME, run_root_dir=a.run / "official", adapter_tmp_dir=a.run / "adapter",
        batch_size=t["batch_size"], grad_accumulation_steps=t["grad_accumulation"], learning_rate=t["learning_rate"], max_steps=t["steps"],
        save_steps=t["save_every"], shuffle_buffer_size=t["shuffle_buffer"], image_aug=True)
    a.run.mkdir(parents=True, exist_ok=True)
    (a.run / "official_config.json").write_text(json.dumps(dataclasses.asdict(config), default=str, indent=1), encoding="utf-8")
    module.finetune.__wrapped__(config)                    # __wrapped__: without the official command-line parser
    (a.run / "gpu_memory.json").write_text(json.dumps(gpu_memory()), encoding="utf-8")
    shutil.rmtree(a.run / "official", ignore_errors=True)  # processor files and statistics, already copied
    print(f"saved {model_dir(checkpoints(ck)[-1])}")
