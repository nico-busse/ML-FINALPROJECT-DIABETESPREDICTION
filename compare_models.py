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

    df = pd.read_csv(csv_path, keep_default_na=False)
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

    # Sort configurations consistently by model, then balancing method.
    model_order = ["RandomForest", "LogisticRegression", "LinearSVM", "AdaBoost"]
    balance_order = ["None", "UnderSampling", "OverSampling", "SMOTE_NC", "ClassWeights"]

    # We are not including the dummy model in the columns for the graph
    no_dummy = df[df["Model"] != "Dummy"]

    evaluation_methods = ["PR-AUC", "F1-Default", "F1-Tuned", "Precision-Default", "Precision-Tuned", "Recall-Default",
                          "Recall-Tuned", "Accuracy"]

    for eval in evaluation_methods:
        table = no_dummy.pivot(index="Model", columns="Balancing Method", values=eval)
        # Obtains the dummy row, so that we can use it
        dummy = df[df["Model"] == "Dummy"].iloc[0]
        # Reorders the rows and columns for readability
        table = table.loc[model_order, balance_order]
        # Plots the table
        ax = table.plot(kind="bar", figsize=(11, 6), width=0.8, rot=0)
        # Plots the dummy variable as a gray line
        ax.axhline(dummy[eval], linestyle="--", color="gray", label="Dummy baseline")
        ax.set_title(eval + " by model and balancing method")
        ax.set_ylabel(eval)
        ax.set_xlabel("")
        ax.legend(title="Balancing method", ncol=6, loc="upper center", bbox_to_anchor=(0.5, -0.08))
        plt.tight_layout()
        plt.savefig(output_dir / f"{eval}.png", dpi=200)
        print(f"Saved plots/{eval}.png")
        plt.close()

    # Print useful rankings in the terminal.
    print("\nTop 5 configurations by tuned F1:")
    print(df.nlargest(5, "F1-Tuned")[
        ["Model", "Balancing Method", "F1-Tuned", "Precision-Tuned", "Recall-Tuned"]
    ].to_string(index=False))

    print("\nTop 5 configurations by PR-AUC:")
    print(df.nlargest(5, "PR-AUC")[
        ["Model", "Balancing Method", "PR-AUC"]
    ].to_string(index=False))

    plt.show()

if __name__ == "__main__":
    main()

