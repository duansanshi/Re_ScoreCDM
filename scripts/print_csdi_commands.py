import argparse


DATASETS = ["aqi", "pems04", "pems08"]


def main_commands(dataset, device):
    return [
        f"python scripts/run_csdi_ddpm.py --dataset {dataset} --mode test --device {device}",
        f"python scripts/run_csdi_s1.py --dataset {dataset} --device {device}",
        f"python scripts/run_csdi_s2.py --dataset {dataset} --checkpoint <student.ckpt> --device {device}",
    ]


def s2_ablation(dataset, device):
    cases = [
        ("main", 1.0, 0.05, True),
        ("no_warmup", 1.0, 0.05, False),
        ("kd_only", 1.0, 0.0, True),
        ("gt_only", 0.0, 1.0, True),
        ("equal", 1.0, 1.0, True),
        ("gt_dominant", 0.05, 1.0, True),
    ]
    lines = []
    for name, kd, gt, init in cases:
        init_flag = "--is_initialized" if init else "--no-is_initialized"
        lines.append(
            f"python scripts/run_csdi_s2.py --dataset {dataset} --fit --device {device} "
            f"--alpha_kd {kd} --alpha_gt {gt} {init_flag} --output_dir runs/reproduce/csdi_s2_{dataset}_{name}"
        )
    return lines


def huber_q(dataset, device):
    return [
        f"python scripts/run_csdi_s2.py --dataset {dataset} --fit --device {device} --huber_q {q:.1f} --output_dir runs/reproduce/csdi_huber_{dataset}_{q:.1f}"
        for q in [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    ]


def mixup(dataset, device):
    return [
        f"python scripts/run_csdi_s2.py --dataset {dataset} --fit --device {device} --data_type hybrid --ddpm_ratio {r:.1f} --output_dir runs/reproduce/csdi_mixup_{dataset}_{r:.1f}"
        for r in [1.0, 0.7, 0.5, 0.3, 0.0]
    ]


def s1_ablation(dataset, device):
    return [
        f"python scripts/run_csdi_s1.py --dataset {dataset} --device {device} --noise_mode snr",
        f"python scripts/run_csdi_s1.py --dataset {dataset} --device {device} --noise_mode uniform",
        f"python scripts/run_csdi_s1.py --dataset {dataset} --device {device} --uniform_path_length 4",
    ]


def s1_nsample(dataset, device):
    return [f"python scripts/run_csdi_s1.py --dataset {dataset} --device {device} --nsample {n}" for n in [1, 10, 20, 50, 100]]


EXPERIMENTS = {
    "main": main_commands,
    "s2_ablation": s2_ablation,
    "huber_q": huber_q,
    "mixup": mixup,
    "s1_ablation": s1_ablation,
    "s1_nsample": s1_nsample,
}


def main():
    parser = argparse.ArgumentParser(description="Print CSDI TurboDTI reproduction commands without running them")
    parser.add_argument("--experiment", choices=sorted(EXPERIMENTS), default="main")
    parser.add_argument("--dataset", choices=DATASETS + ["all"], default="aqi")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    datasets = DATASETS if args.dataset == "all" else [args.dataset]
    for dataset in datasets:
        for line in EXPERIMENTS[args.experiment](dataset, args.device):
            print(line)


if __name__ == "__main__":
    main()
