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
    parse_path,
    repo_context,
    resolve_repo,
    result_payload,
    seed_everything,
    uniform_descending_list,
    write_json,
)


def parse_args(description="CSDI TurboDTI Stage 1 fixed-path runner"):
    parser = argparse.ArgumentParser(description=description)
    add_dataset_arg(parser)
    parser.add_argument("--config", default=None)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--teacher_ckpt", "--checkpoint", dest="teacher_ckpt", default=None)
    parser.add_argument("--output_dir", default=None)
    parser.add_argument("--targetstrategy", choices=["hybrid", "random", "historical", "mix", "block"], default=None)
    parser.add_argument("--path", default=None, help="Comma-separated diffusion path, e.g. 99,85,83,47,44,40,13")
    parser.add_argument("--uniform_path_length", type=int, default=None)
    parser.add_argument("--nsample", type=int, default=None)
    parser.add_argument("--noise_mode", choices=["snr", "uniform"], default="snr")
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--num_workers", type=int, default=16)
    parser.add_argument("--num_steps", type=int, default=None)
    parser.add_argument("--beta_start", type=float, default=None)
    parser.add_argument("--beta_end", type=float, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--unconditional", action="store_true")
    return parser.parse_args()


def patch_noise_mode(model, noise_mode):
    if noise_mode != "uniform" or not hasattr(model, "CMimpute"):
        return
    original = model.CMimpute

    def uniform_cmimpute(observed_data, cond_mask, side_info, n_samples, itp_info, consis_flag, phased_flag, observed_mask=None):
        return original(observed_data, cond_mask, side_info, n_samples, itp_info, consis_flag, False, observed_mask)

    model.CMimpute = uniform_cmimpute


def run(backbone):
    label = "Score-CDM" if backbone == "score_cdm" else "CSDI"
    args = parse_args(f"{label} TurboDTI Stage 1 fixed-path runner")
    meta = DATASETS[args.dataset]
    args.config = args.config or meta["config"]
    args.targetstrategy = args.targetstrategy or meta["targetstrategy"]
    args.nsample = args.nsample or meta["s1_samples"]
    path = parse_path(args.path)
    if args.uniform_path_length is not None:
        path = uniform_descending_list(args.uniform_path_length, meta["steps"] - 1)
    path = path or list(meta["path"])
    checkpoint = args.teacher_ckpt or meta["checkpoint"]
    repo = resolve_repo(backbone)

    with repo_context(repo):
        import pytorch_lightning as pl

        seed_everything(args.seed)
        config = build_config(args, meta)
        model_class = import_from(f"{meta['datamaker_pkg']}.{meta['datamaker_module']}", meta["datamaker_class"])
        dm_class = import_from(f"{meta['datamaker_pkg']}.{meta['datamodule_module']}", meta["datamodule_class"])
        model = model_class(config=config, device=args.device, target_dim=meta["target_dim"], seq_len=meta["seq_len"])
        if checkpoint:
            load_state(model, "generator", checkpoint)
        model.list1 = list(path)
        model.n_samples = args.nsample
        patch_noise_mode(model, args.noise_mode)

        dm = dm_class()
        trainer = pl.Trainer(devices=[device_num(args.device)] if args.device.startswith("cuda") else 1, accelerator="gpu" if args.device.startswith("cuda") else "cpu")
        trainer.test(model=model, dataloaders=dm.test_dataloader())

        output_dir = Path(args.output_dir or f"runs/reproduce/{backbone}_s1_{args.dataset}_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}")
        write_json(output_dir / "result.json", result_payload(model, args, config, {"path": path, "checkpoint": checkpoint, "backbone": backbone}))


if __name__ == "__main__":
    run("csdi")
