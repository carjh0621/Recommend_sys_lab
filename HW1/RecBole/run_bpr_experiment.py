import os
from pathlib import Path
import json
import pandas as pd
import matplotlib.pyplot as plt
import torch

# PyTorch 2.6+ weights_only=True 호환 처리
_orig_torch_load = torch.load
torch.load = lambda *args, **kwargs: _orig_torch_load(
    *args, **{**kwargs, "weights_only": False}
)

from recbole.quick_start import run_recbole

def main():
    print("=" * 65)
    print("Starting BPR Hyperparameter Tuning Experiments on ml-100k")
    print("=" * 65)

    # 과제 실험 조건
    # 실험 1: reg_lambda = 0.1 고정, embedding_size in {32, 64, 128, 256}
    # 실험 2: embedding_size = 64 고정, reg_lambda in {0.01, 0.1, 0.5}
    # 총 고유한 (embedding_size, reg_lambda) 조합은 6개
    experiment_configs = [
        {"embedding_size": 32,  "reg_lambda": 0.1,  "exp_type": "exp1_embedding_size"},
        {"embedding_size": 64,  "reg_lambda": 0.1,  "exp_type": "both"},  # 공통 조합
        {"embedding_size": 128, "reg_lambda": 0.1,  "exp_type": "exp1_embedding_size"},
        {"embedding_size": 256, "reg_lambda": 0.1,  "exp_type": "exp1_embedding_size"},
        {"embedding_size": 64,  "reg_lambda": 0.01, "exp_type": "exp2_reg_lambda"},
        {"embedding_size": 64,  "reg_lambda": 0.5,  "exp_type": "exp2_reg_lambda"},
    ]

    all_results = []

    for idx, cfg in enumerate(experiment_configs, 1):
        emb_size = cfg["embedding_size"]
        reg_val = cfg["reg_lambda"]
        print(f"\n[{idx}/6] Running BPR: embedding_size={emb_size}, reg_lambda(weight_decay)={reg_val} ...")

        # RecBole 실행
        res = run_recbole(
            model="BPR",
            dataset="ml-100k",
            config_dict={
                "embedding_size": emb_size,
                "weight_decay": reg_val,   # RecBole의 L2 정규화 파라미터
                "state": "INFO",
            }
        )

        test_res = res["test_result"]
        print(f"--> Test Result: {test_res}")

        row = {
            "embedding_size": emb_size,
            "reg_lambda": reg_val,
            "exp_type": cfg["exp_type"]
        }
        for metric, val in test_res.items():
            row[metric] = float(val)
        all_results.append(row)

    # 1. 결과 CSV & JSON 저장
    df = pd.DataFrame(all_results)
    csv_path = "bpr_experiment_results.csv"
    json_path = "bpr_experiment_results.json"
    df.to_csv(csv_path, index=False)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=4)

    print("\n" + "=" * 65)
    print("All BPR Experiments Completed!")
    print(f"Results saved to: {csv_path} & {json_path}")
    print("=" * 65)

    # 2. 결과 데이터 분리
    # 실험 (i): reg_lambda == 0.1 고정
    df_exp1 = df[df["reg_lambda"] == 0.1].sort_values("embedding_size")
    # 실험 (ii): embedding_size == 64 고정
    df_exp2 = df[df["embedding_size"] == 64].sort_values("reg_lambda")

    print("\n[Experiment (i): Varying Embedding Size (reg_lambda=0.1)]")
    print(df_exp1[["embedding_size", "reg_lambda", "ndcg@10", "recall@10", "mrr@10"]].to_string(index=False))

    print("\n[Experiment (ii): Varying Regularization Term (embedding_size=64)]")
    print(df_exp2[["embedding_size", "reg_lambda", "ndcg@10", "recall@10", "mrr@10"]].to_string(index=False))

    # 3. NDCG 플롯 생성 (2개 서브플롯)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Subplot 1: embedding_size vs NDCG@10
    ax1 = axes[0]
    ax1.plot(
        [str(x) for x in df_exp1["embedding_size"]],
        df_exp1["ndcg@10"],
        marker="o",
        linewidth=2.5,
        color="#1f77b4",
        markersize=8,
    )
    for x_val, y_val in zip([str(x) for x in df_exp1["embedding_size"]], df_exp1["ndcg@10"]):
        ax1.annotate(f"{y_val:.4f}", (x_val, y_val), textcoords="offset points", xytext=(0, 10), ha="center", fontsize=9, fontweight="bold")
    ax1.set_title("i) NDCG@10 by Embedding Size (reg_lambda=0.1)", fontsize=12, fontweight="bold")
    ax1.set_xlabel("Embedding Size", fontsize=11)
    ax1.set_ylabel("NDCG@10", fontsize=11)
    ax1.grid(True, linestyle="--", alpha=0.6)

    # Subplot 2: reg_lambda vs NDCG@10
    ax2 = axes[1]
    ax2.plot(
        [str(x) for x in df_exp2["reg_lambda"]],
        df_exp2["ndcg@10"],
        marker="s",
        linewidth=2.5,
        color="#d62728",
        markersize=8,
    )
    for x_val, y_val in zip([str(x) for x in df_exp2["reg_lambda"]], df_exp2["ndcg@10"]):
        ax2.annotate(f"{y_val:.4f}", (x_val, y_val), textcoords="offset points", xytext=(0, 10), ha="center", fontsize=9, fontweight="bold")
    ax2.set_title("ii) NDCG@10 by Regularization Term (embedding_size=64)", fontsize=12, fontweight="bold")
    ax2.set_xlabel("Regularization Term (reg_lambda / weight_decay)", fontsize=11)
    ax2.set_ylabel("NDCG@10", fontsize=11)
    ax2.grid(True, linestyle="--", alpha=0.6)

    plt.tight_layout()
    plot_path = "bpr_ndcg_plots.png"
    plt.savefig(plot_path, dpi=300)
    print(f"\nPlots successfully saved to: {plot_path}")

if __name__ == "__main__":
    os.chdir(Path(__file__).resolve().parent)
    main()
