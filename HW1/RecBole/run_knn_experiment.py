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
    k_values = [1, 5, 10, 100, 500]
    methods = ["item", "user"]
    
    results = []

    print("=" * 60)
    print("Starting ItemKNN & UserKNN Experiments on ml-100k")
    print(f"K search space: {k_values}")
    print("=" * 60)

    for method in methods:
        model_display_name = "ItemKNN" if method == "item" else "UserKNN"
        for k in k_values:
            print(f"\n>>> Running {model_display_name} with k={k} (knn_method='{method}') ...")
            
            # RecBole 실행 (ItemKNN 모델에 knn_method와 k 전달)
            res = run_recbole(
                model="ItemKNN",
                dataset="ml-100k",
                config_dict={
                    "k": k,
                    "knn_method": method,
                    "state": "INFO",  # 진행 로그 출력 레벨
                },
                saved=False,
            )
            
            test_res = res["test_result"]
            print(f"[{model_display_name} | k={k}] Test Results: {test_res}")
            
            row = {
                "model": model_display_name,
                "knn_method": method,
                "k": k,
            }
            # metric_name 예: 'recall@10', 'ndcg@10', 'mrr@10', 'hit@10', 'precision@10'
            for metric, val in test_res.items():
                row[metric] = float(val)
            results.append(row)

    # 1. 결과를 DataFrame으로 변환 및 CSV/JSON 저장
    df = pd.DataFrame(results)
    csv_path = "knn_experiment_results.csv"
    json_path = "knn_experiment_results.json"
    df.to_csv(csv_path, index=False)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=4)

    print("\n" + "=" * 60)
    print("All Experiments Completed!")
    print(f"Results saved to: {csv_path} & {json_path}")
    print("=" * 60)
    print("\n[Summary Table]")
    print(df.to_string(index=False))

    # 2. 결과 시각화 (Plot 생성)
    metrics_to_plot = [m for m in df.columns if "@" in m]
    if not metrics_to_plot:
        metrics_to_plot = ["recall@10", "ndcg@10", "mrr@10", "hit@10", "precision@10"]

    num_metrics = len(metrics_to_plot)
    fig, axes = plt.subplots(1, num_metrics, figsize=(5 * num_metrics, 4), sharex=True)
    if num_metrics == 1:
        axes = [axes]

    for idx, metric in enumerate(metrics_to_plot):
        ax = axes[idx]
        for method_name, group in df.groupby("model"):
            group_sorted = group.sort_values("k")
            ax.plot(
                range(len(group_sorted["k"])),
                group_sorted[metric],
                marker="o",
                label=method_name,
                linewidth=2
            )
        
        ax.set_title(metric.upper(), fontsize=12, fontweight="bold")
        ax.set_xlabel("k (Nearest Neighbors)", fontsize=10)
        ax.set_xticks(range(len(k_values)))
        ax.set_xticklabels([str(k) for k in k_values])
        ax.set_ylabel("Score", fontsize=10)
        ax.grid(True, linestyle="--", alpha=0.6)
        ax.legend()

    plt.tight_layout()
    plot_path = "knn_comparison_plots.png"
    plt.savefig(plot_path, dpi=300)
    print(f"\nPlots successfully saved to: {plot_path}")

if __name__ == "__main__":
    os.chdir(Path(__file__).resolve().parent)
    main()
