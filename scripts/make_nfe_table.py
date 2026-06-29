import argparse
import csv
import sys


NFE_CONFIG = {
    "pristi": {
        "aqi": {"steps": 100, "ddpm_samples": 100, "s1_length": 7, "s1_samples": 10},
        "pems04": {"steps": 50, "ddpm_samples": 100, "s1_length": 4, "s1_samples": 10},
        "pems08": {"steps": 50, "ddpm_samples": 100, "s1_length": 4, "s1_samples": 10},
    },
    "csdi": {
        "aqi": {"steps": 100, "ddpm_samples": 50, "s1_length": 7, "s1_samples": 10},
        "pems04": {"steps": 50, "ddpm_samples": 100, "s1_length": 4, "s1_samples": 10},
        "pems08": {"steps": 50, "ddpm_samples": 100, "s1_length": 4, "s1_samples": 10},
    },
    "score_cdm": {
        "aqi": {"steps": 100, "ddpm_samples": 20, "s1_length": 7, "s1_samples": 5},
        "pems04": {"steps": 50, "ddpm_samples": 20, "s1_length": 4, "s1_samples": 5},
        "pems08": {"steps": 50, "ddpm_samples": 20, "s1_length": 4, "s1_samples": 5},
    },
}


def rows(backbone):
    for dataset, cfg in NFE_CONFIG[backbone].items():
        yield {
            "backbone": backbone,
            "dataset": dataset,
            "ddpm_nfe": cfg["steps"] * cfg["ddpm_samples"],
            "s1_nfe": cfg["s1_length"] * cfg["s1_samples"],
            "s2_nfe": 1,
        }


def main():
    parser = argparse.ArgumentParser(description="Generate TurboDTI NFE table without loading torch")
    parser.add_argument("--backbone", choices=sorted(NFE_CONFIG), default="csdi")
    parser.add_argument("--format", choices=["markdown", "csv"], default="markdown")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    data = list(rows(args.backbone))
    out = open(args.output, "w", newline="") if args.output else sys.stdout
    try:
        if args.format == "csv":
            writer = csv.DictWriter(out, fieldnames=["backbone", "dataset", "ddpm_nfe", "s1_nfe", "s2_nfe"])
            writer.writeheader()
            writer.writerows(data)
        else:
            print("| Backbone | Dataset | DDPM NFE | S1 NFE | S2 NFE |", file=out)
            print("|---|---|---:|---:|---:|", file=out)
            for row in data:
                print(f"| {row['backbone']} | {row['dataset']} | {row['ddpm_nfe']} | {row['s1_nfe']} | {row['s2_nfe']} |", file=out)
    finally:
        if args.output:
            out.close()


if __name__ == "__main__":
    main()
