from run_csdi_ddpm import parse_args
from _turbo_runner_common import DATASETS, build_config, import_from, resolve_repo, result_payload, seed_everything, write_json, repo_context
import datetime
import logging
from pathlib import Path


def main():
    args = parse_args("Score-CDM DDPM baseline runner")
    meta = DATASETS[args.dataset]
    args.config = args.config or meta["config"]
    args.targetstrategy = args.targetstrategy or meta["targetstrategy"]
    args.missing_pattern = args.missing_pattern or meta["missing_pattern"]
    args.nsample = args.nsample or meta["ddpm_samples"]
    checkpoint = args.checkpoint or meta["checkpoint"]
    repo = resolve_repo("score_cdm")

    with repo_context(repo):
        import torch
        from utils import evaluate, train

        seed_everything(args.seed)
        config = build_config(args, meta)
        output_dir = Path(args.output_dir or f"runs/reproduce/score_cdm_ddpm_{args.dataset}_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}")
        output_dir.mkdir(parents=True, exist_ok=True)
        write_json(output_dir / "config.json", config)
        get_dataloader = getattr(import_from(meta["dataset_module"]), "get_dataloader")
        train_loader, valid_loader, test_loader, scaler, mean_scaler = get_dataloader(
            config["train"]["batch_size"],
            device=args.device,
            val_len=0.1,
            is_interpolate=True,
            num_workers=args.num_workers,
            target_strategy=args.targetstrategy,
            mask_sensor=[],
        )
        model = import_from(meta["model_module"], meta["model_class"])(config, args.device).to(args.device)
        if args.mode == "train":
            train(model, config["train"], train_loader, valid_loader=valid_loader, foldername=str(output_dir) + "/")
        if checkpoint:
            model.load_state_dict(torch.load(checkpoint, map_location=args.device))
        logging.basicConfig(filename=str(output_dir / "test_model.log"), level=logging.DEBUG)
        evaluate(model, test_loader, nsample=args.nsample, scaler=scaler, mean_scaler=mean_scaler, foldername=str(output_dir) + "/")
        write_json(output_dir / "result.json", result_payload(model, args, config, {"checkpoint": checkpoint}))


if __name__ == "__main__":
    main()
