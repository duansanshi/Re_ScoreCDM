import argparse
import datetime
from pathlib import Path

from _turbo_runner_common import (
    DATASETS,
    add_dataset_arg,
    build_config,
    device_num,
    import_from,
    load_state,
    patch_sample_patterns,
    repo_context,
    resolve_repo,
    result_payload,
    seed_everything,
    write_json,
)


def parse_args(description="CSDI TurboDTI Stage 2 student runner"):
    parser = argparse.ArgumentParser(description=description)
    add_dataset_arg(parser)
    parser.add_argument("--fit", action="store_true", help="Train student before test. Omitted means checkpoint test only.")
    parser.add_argument("--config", default=None)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--teacher_ckpt", default=None)
    parser.add_argument("--init_ckpt", default=None)
    parser.add_argument("--output_dir", default=None)
    parser.add_argument("--targetstrategy", choices=["hybrid", "random", "historical", "mix", "block"], default=None)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--num_workers", type=int, default=16)
    parser.add_argument("--num_samples", type=int, default=None)
    parser.add_argument("--data_type", choices=["DDPM", "CM", "hybrid", "ddpm", "cm"], default="DDPM")
    parser.add_argument("--ddpm_ratio", type=float, default=1.0)
    parser.add_argument("--ddpm_pattern", default=None)
    parser.add_argument("--cm_pattern", default=None)
    parser.add_argument("--alpha_kd", type=float, default=1.0)
    parser.add_argument("--alpha_gt", type=float, default=0.05)
    parser.add_argument("--huber_q", type=float, default=None)
    parser.add_argument("--is_initialized", dest="is_initialized", action="store_true", default=True)
    parser.add_argument("--no-is_initialized", dest="is_initialized", action="store_false")
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--max_steps", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=-1)
    parser.add_argument("--num_steps", type=int, default=None)
    parser.add_argument("--beta_start", type=float, default=None)
    parser.add_argument("--beta_end", type=float, default=None)
    parser.add_argument("--unconditional", action="store_true")
    return parser.parse_args()


def construct_student(student_class, args, meta, config):
    kwargs = {
        "config": config,
        "device": args.device,
        "target_dim": meta["target_dim"],
        "seq_len": meta["seq_len"],
        "alpha_gt": args.alpha_gt,
        "alpha_kd": args.alpha_kd,
        "is_init": args.is_initialized,
    }
    if args.huber_q is not None:
        kwargs["quantile"] = args.huber_q
    try:
        return student_class(**kwargs)
    except TypeError:
        kwargs.pop("quantile", None)
        return student_class(**kwargs)


def load_student_checkpoint(student_class, args, meta, config):
    if not args.checkpoint:
        return construct_student(student_class, args, meta, config)
    kwargs = {
        "config": config,
        "device": args.device,
        "target_dim": meta["target_dim"],
        "seq_len": meta["seq_len"],
        "alpha_gt": args.alpha_gt,
        "alpha_kd": args.alpha_kd,
    }
    try:
        return student_class.load_from_checkpoint(args.checkpoint, **kwargs)
    except TypeError:
        kwargs["is_init"] = args.is_initialized
        return student_class.load_from_checkpoint(args.checkpoint, **kwargs)


def run(backbone):
    label = "Score-CDM" if backbone == "score_cdm" else "CSDI"
    args = parse_args(f"{label} TurboDTI Stage 2 student runner")
    meta = DATASETS[args.dataset]
    args.config = args.config or meta["config"]
    args.targetstrategy = args.targetstrategy or meta["targetstrategy"]
    args.num_samples = args.num_samples or meta["s2_samples"]
    args.huber_q = args.huber_q if args.huber_q is not None else meta["huber_q"]
    args.max_steps = args.max_steps or meta["max_steps"]
    repo = resolve_repo(backbone)

    with repo_context(repo):
        import pytorch_lightning as pl
        from pytorch_lightning.callbacks import ModelCheckpoint

        seed_everything(args.seed)
        config = build_config(args, meta)
        student_class = import_from(f"{meta['student_pkg']}.{meta['student_module']}", meta["student_class"])
        dm_class = import_from(f"{meta['student_pkg']}.{meta['student_datamodule_module']}", meta["student_datamodule_class"])
        student = load_student_checkpoint(student_class, args, meta, config)
        if args.teacher_ckpt:
            load_state(student, "teacher", args.teacher_ckpt)
        if args.init_ckpt:
            load_state(student, "student", args.init_ckpt)

        dm = dm_class(
            batch_size=args.batch_size,
            device=args.device,
            num_workers=args.num_workers,
            data_type=args.data_type.upper() if args.data_type.lower() != "hybrid" else "hybrid",
            DDPM_ratio=args.ddpm_ratio,
            num_samples=args.num_samples,
        )
        patch_sample_patterns(dm, args.ddpm_pattern or meta["ddpm_pattern"], args.cm_pattern or meta["cm_pattern"], args.data_type, args.ddpm_ratio)

        output_dir = Path(args.output_dir or f"runs/reproduce/{backbone}_s2_{args.dataset}_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}")
        checkpoint_callback = ModelCheckpoint(dirpath=str(output_dir / "checkpoints"), save_last=True)
        trainer = pl.Trainer(
            devices=[device_num(args.device)] if args.device.startswith("cuda") else 1,
            accelerator="gpu" if args.device.startswith("cuda") else "cpu",
            max_steps=args.max_steps,
            max_epochs=args.epochs,
            callbacks=[checkpoint_callback] if args.fit else None,
        )
        if args.fit:
            trainer.fit(model=student, train_dataloaders=dm.train_dataloader())
        trainer.test(model=student, dataloaders=dm.test_dataloader())
        write_json(output_dir / "result.json", result_payload(student, args, config, {"backbone": backbone}))


if __name__ == "__main__":
    run("csdi")
