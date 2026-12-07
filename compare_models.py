"""Compare model results stored in results.csv beside this script.

Install dependencies: pip install pandas matplotlib
Run: python compare_models.py
"""
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

def main():
    script_dir = Path(__file__).resolve().parent
    csv_path = script_dir / "results.csv"
    if not csv_path.is_file():
        raise FileNotFoundError(
            f"{csv_path} was not found. Place results.csv beside compare_models.py."
        )

    df = pd.read_csv(csv_path)
    required_columns = [
        "Model", "Balancing Method", "Precision-Default", "Recall-Default",
        "F1-Default", "Precision-Tuned", "Recall-Tuned", "F1-Tuned",
        "PR-AUC", "Accuracy"
    ]
    missing = [column for column in required_columns if column not in df.columns]
    if missing:
        raise ValueError(f"results.csv is missing required columns: {missing}")
    output_dir = script_dir / "plots"
    output_dir.mkdir(exist_ok=True)
    df["Configuration"] = df["Model"] + "\n" + df["Balancing Method"]

    # Sort configurations consistently by model, then balancing method.
    model_order = ["RandomForest", "LogisticRegression", "LinearSVM", "AdaBoost"]
    balance_order = ["UnderSampling", "OverSampling", "SMOTE_NC", "ClassWeights"]
    df["Model"] = pd.Categorical(df["Model"], model_order, ordered=True)
    df["Balancing Method"] = pd.Categorical(
        df["Balancing Method"], balance_order, ordered=True
    )
    df = df.sort_values(["Model", "Balancing Method"]).reset_index(drop=True)
    labels = [f"{m}\n{b}" for m, b in zip(df["Model"], df["Balancing Method"])]

    # Figure 1: Compare default and tuned F1 for every model/balancing combination.
    fig, ax = plt.subplots(figsize=(15, 6))
    x = range(len(df))
    width = 0.38
    ax.bar([i - width / 2 for i in x], df["F1-Default"], width, label="Default threshold")
    ax.bar([i + width / 2 for i in x], df["F1-Tuned"], width, label="Tuned threshold")
    ax.set_title("F1 Score: Default vs Tuned Threshold")
    ax.set_ylabel("F1 Score")
    ax.set_xticks(list(x), labels, rotation=0, fontsize=8)
    ax.set_ylim(0, 0.55)
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "f1_default_vs_tuned.png", dpi=300)

    # Figure 2: Compare PR-AUC across all configurations.
    fig, ax = plt.subplots(figsize=(15, 6))
    bars = ax.bar(labels, df["PR-AUC"])
    ax.set_title("Precision-Recall AUC by Model and Balancing Method")
    ax.set_ylabel("PR-AUC")
    ax.set_ylim(0, max(df["PR-AUC"]) * 1.18)
    ax.tick_params(axis="x", labelsize=8)
    ax.grid(axis="y", alpha=0.25)
    for bar, value in zip(bars, df["PR-AUC"]):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 0.002,
                f"{value:.3f}", ha="center", va="bottom", fontsize=7)
    fig.tight_layout()
    fig.savefig(output_dir / "pr_auc_comparison.png", dpi=300)

    # Figure 3: Accuracy comparison. Interpret carefully with imbalanced data.
    fig, ax = plt.subplots(figsize=(15, 6))
    bars = ax.bar(labels, df["Accuracy"])
    ax.set_title("Accuracy by Model and Balancing Method")
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0, 1)
    ax.tick_params(axis="x", labelsize=8)
    ax.grid(axis="y", alpha=0.25)
    for bar, value in zip(bars, df["Accuracy"]):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 0.01,
                f"{value:.3f}", ha="center", va="bottom", fontsize=7)
    fig.tight_layout()
    fig.savefig(output_dir / "accuracy_comparison.png", dpi=300)

    # Figure 4: Precision vs recall, showing the threshold trade-off.
    fig, ax = plt.subplots(figsize=(9, 7))
    ax.scatter(df["Recall-Default"], df["Precision-Default"],
               marker="o", label="Default threshold")
    ax.scatter(df["Recall-Tuned"], df["Precision-Tuned"],
               marker="^", label="Tuned threshold")
    for _, row in df.iterrows():
        short_name = f'{row["Model"]}\n{row["Balancing Method"]}'
        ax.annotate(short_name,
                    (row["Recall-Tuned"], row["Precision-Tuned"]),
                    xytext=(4, 4), textcoords="offset points", fontsize=6)
    ax.set_title("Precision vs Recall: Default and Tuned Thresholds")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_xlim(0.45, 0.85)
    ax.set_ylim(0.20, 0.50)
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "precision_recall_comparison.png", dpi=300)

    # Print useful rankings in the terminal.
    print("\nTop 5 configurations by tuned F1:")
    print(df.nlargest(5, "F1-Tuned")[
        ["Model", "Balancing Method", "F1-Tuned", "Precision-Tuned", "Recall-Tuned"]
    ].to_string(index=False))

    print("\nTop 5 configurations by PR-AUC:")
    print(df.nlargest(5, "PR-AUC")[
        ["Model", "Balancing Method", "PR-AUC"]
    ].to_string(index=False))

    print("\nSaved plots:")
    print("  f1_default_vs_tuned.png")
    print("  pr_auc_comparison.png")
    print("  accuracy_comparison.png")
    print("  precision_recall_comparison.png")
    plt.show()

if __name__ == "__main__":
    main()

