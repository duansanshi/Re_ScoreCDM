import argparse


DATASETS = ["aqi", "pems04", "pems08"]


def translate(line):
    return line.replace("run_csdi_", "run_score_cdm_").replace("csdi_", "score_cdm_")


def main():
    parser = argparse.ArgumentParser(description="Print Score-CDM TurboDTI reproduction commands without running them")
    parser.add_argument("--experiment", choices=["main", "s2_ablation", "huber_q", "mixup", "s1_ablation", "s1_nsample"], default="main")
    parser.add_argument("--dataset", choices=DATASETS + ["all"], default="aqi")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    from print_csdi_commands import EXPERIMENTS

    datasets = DATASETS if args.dataset == "all" else [args.dataset]
    for dataset in datasets:
        for line in EXPERIMENTS[args.experiment](dataset, args.device):
            print(translate(line))


if __name__ == "__main__":
    main()
