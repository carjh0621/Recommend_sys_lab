import os
from pathlib import Path
import sys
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

def render_table_image(df_clean, output_path="item_to_item_table.png"):
    """DataFrame을 고화질 표(Table) 이미지로 렌더링하여 저장"""
    fig, ax = plt.subplots(figsize=(10, 2.6))
    ax.axis("off")

    headers = ["Model", "Recall@10", "NDCG@10", "MRR@10", "Hit@10", "Precision@10"]
    table_data = []
    for _, r in df_clean.iterrows():
        row_vals = [
            r["model_name"],
            f"{r['recall@10']:.4f}",
            f"{r['ndcg@10']:.4f}",
            f"{r['mrr@10']:.4f}",
            f"{r['hit@10']:.4f}",
            f"{r['precision@10']:.4f}"
        ]
        table_data.append(row_vals)

    table = ax.table(
        cellText=table_data,
        colLabels=headers,
        cellLoc="center",
        loc="center"
    )
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1.2, 2.0)

    # 1. 헤더 스타일링 (짙은 네이비 배경, 흰색 볼드 텍스트)
    for col_idx in range(len(headers)):
        cell = table[(0, col_idx)]
        cell.set_facecolor("#2c3e50")
        cell.set_text_props(color="white", weight="bold")

    # 2. 최고 성능 행 (EASE) 연한 민트색 하이라이트
    ease_row_idx = len(table_data)  # 1-indexed (0은 헤더)
    for col_idx in range(len(headers)):
        cell = table[(ease_row_idx, col_idx)]
        cell.set_facecolor("#e8f8f5")
        cell.set_text_props(weight="bold")

    plt.title("Performance Comparison: ItemKNN vs SLIM vs EASE on ml-100k", fontsize=13, fontweight="bold", pad=15)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    print(f"\n[Success] Table image successfully saved to: {output_path}")

def main():
    print("=" * 65)
    print("Starting Item-to-Item CF Experiments (ItemKNN vs SLIM vs EASE)")
    print("Dataset: ml-100k")
    print("=" * 65)

    csv_path = "item_to_item_results.csv"
    json_path = "item_to_item_results.json"
    rerun = "--rerun" in sys.argv

    # 기존 실험 결과 파일이 이미 존재하면 바로 로드 (0.1초 만에 표 생성 가능)
    if os.path.exists(csv_path) and not rerun:
        print(f"\nExisting results found in '{csv_path}'.")
        print("Loading results directly... (Run with '--rerun' if you want to re-train)")
        df_clean = pd.read_csv(csv_path)
    else:
        results = []

        # 1. ItemKNN (k=100) 결과 로드 또는 실행
        knn_csv = "knn_experiment_results.csv"
        itemknn_found = False
        if os.path.exists(knn_csv):
            df_knn = pd.read_csv(knn_csv)
            itemknn_row = df_knn[(df_knn["model"] == "ItemKNN") & (df_knn["k"] == 100)]
            if not itemknn_row.empty:
                row_dict = itemknn_row.iloc[0].to_dict()
                row_dict["model_name"] = "ItemKNN (k=100)"
                results.append(row_dict)
                itemknn_found = True
                print("Loaded ItemKNN (k=100) results from previous experiment.")

        if not itemknn_found:
            print("\n>>> Running ItemKNN (k=100) ...")
            res_knn = run_recbole(
                model="ItemKNN",
                dataset="ml-100k",
                config_dict={"k": 100, "knn_method": "item", "state": "INFO"},
                saved=False
            )
            row = {"model_name": "ItemKNN (k=100)"}
            for metric, val in res_knn["test_result"].items():
                row[metric] = float(val)
            results.append(row)

        # 2. SLIM (SLIMElastic) 실행
        print("\n>>> Running SLIMElastic ...")
        res_slim = run_recbole(
            model="SLIMElastic",
            dataset="ml-100k",
            config_dict={"state": "INFO"},
            saved=False
        )
        row_slim = {"model_name": "SLIM (SLIMElastic)"}
        for metric, val in res_slim["test_result"].items():
            row_slim[metric] = float(val)
        results.append(row_slim)
        print(f"SLIMElastic Results: {res_slim['test_result']}")

        # 3. EASE 실행
        print("\n>>> Running EASE ...")
        res_ease = run_recbole(
            model="EASE",
            dataset="ml-100k",
            config_dict={"state": "INFO"},
            saved=False
        )
        row_ease = {"model_name": "EASE"}
        for metric, val in res_ease["test_result"].items():
            row_ease[metric] = float(val)
        results.append(row_ease)
        print(f"EASE Results: {res_ease['test_result']}")

        # 4. 결과 저장 (CSV & JSON)
        df = pd.DataFrame(results)
        cols = ["model_name", "recall@10", "ndcg@10", "mrr@10", "hit@10", "precision@10"]
        available_cols = [c for c in cols if c in df.columns]
        df_clean = df[available_cols]

        df_clean.to_csv(csv_path, index=False)
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=4)

    print("\n" + "=" * 65)
    print("All Item-to-Item Experiments Completed!")
    print(f"Results saved to: {csv_path} & {json_path}")
    print("=" * 65)
    print("\n[Performance Comparison Table]")
    print(df_clean.to_string(index=False))

    # 5. 막대그래프 대신 깔끔한 표(Table) 이미지로 저장
    render_table_image(df_clean, output_path="item_to_item_table.png")

if __name__ == "__main__":
    os.chdir(Path(__file__).resolve().parent)
    main()
