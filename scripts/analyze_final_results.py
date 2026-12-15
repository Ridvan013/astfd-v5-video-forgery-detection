
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "detection_results"
OUT = RESULTS / "figures"
OUT.mkdir(parents=True, exist_ok=True)

COUNTS = ["tp", "fp", "fn", "tn"]

LABELS = {
    "ela": "ELA + Wavelet",
    "stc": "STC",
    "noise": "Noise Inconsistency",
    "ssim": "Local SSIM",
    "fusion": "Simple Fusion",
    "stc_bidir": "STC-Bidir",
    "astfd": "ASTFD V5 (Proposed)"
}

ABLATIONS = {
    "none": "Full ASTFD V5",
    "context": "Without context",
    "peak": "Without peak",
    "weights": "Without weights",
    "text": "Without text",
    "persistence": "Without persistence",
    "refine": "Without refinement",
    "quiet": "Without quietness"
}

plt.rcParams.update({
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 150
})


def read_csv(folder, filename):
    return pd.read_csv(
        RESULTS / folder / filename,
        dtype={"video": str}
    )


def divide(a, b):
    return a.div(b.replace(0, np.nan)).fillna(0)


def calculate_metrics(df):
    df = df.copy()

    tp = df["tp"]
    fp = df["fp"]
    fn = df["fn"]
    tn = df["tn"]

    df["precision"] = divide(tp, tp + fp)
    df["recall"] = divide(tp, tp + fn)
    df["f1"] = divide(2 * tp, 2 * tp + fp + fn)
    df["iou"] = divide(tp, tp + fp + fn)
    df["fpr"] = divide(fp, fp + tn)

    return df


def save_figure(name):
    plt.tight_layout()
    plt.savefig(OUT / f"{name}.png", dpi=300,
                bbox_inches="tight")
    plt.savefig(OUT / f"{name}.svg",
                bbox_inches="tight")
    plt.close()


def save_table(df, name):
    df.to_csv(OUT / f"{name}.csv", index=False)


def verify_runs(df, groups, ids):
    keys = groups + ["video", "source"]

    if df.duplicated(keys).any():
        raise ValueError("Duplicate experiment rows")

    expected = {
        (str(v), s)
        for v in ids
        for s in ("original", "manipulated")
    }

    for name, group in df.groupby(groups):
        actual = set(zip(group["video"], group["source"]))

        if actual != expected:
            raise ValueError(f"Incomplete experiment: {name}")

    if df[COUNTS].isna().any().any():
        raise ValueError("Missing confusion counts")

    if (df[COUNTS] < 0).any().any():
        raise ValueError("Negative confusion counts")


# -------------------------------------------------
# Load and verify experimental configurations
# -------------------------------------------------

test_dir = RESULTS / "final_test"
ablation_dir = RESULTS / "final_ablation"

test_config = json.loads(
    (test_dir / "experiment.json").read_text(
        encoding="utf-8"
    )
)

ablation_config = json.loads(
    (ablation_dir / "experiment.json").read_text(
        encoding="utf-8"
    )
)

splits = json.loads(
    (ROOT / "docs/splits.json").read_text(
        encoding="utf-8"
    )
)

assert test_config["split"] == "test"
assert ablation_config["split"] == "test"

for config in (test_config, ablation_config):
    assert config["calibrated"]
    assert config["max_samples"] == 0
    assert config["stride"] == 5
    assert config["max_side"] == 720
    assert set(config["ids"]) == set(splits["test"])

assert not set(splits["validation"]) & set(splits["test"])
assert not set(splits["development"]) & set(splits["test"])
assert not set(splits["development"]) & set(splits["validation"])

assert test_config["thresholds"] == ablation_config["thresholds"]

test = read_csv("final_test", "per_video_metrics.csv")
ablation = read_csv("final_ablation", "per_video_metrics.csv")

assert set(test["method"]) == set(LABELS)
assert set(ablation["ablation"]) == set(ABLATIONS)
assert set(ablation["method"]) == {"astfd"}

verify_runs(test, ["method"], splits["test"])
verify_runs(ablation, ["ablation"], splits["test"])


# -------------------------------------------------
# Micro-average and macro-average metrics
# -------------------------------------------------

metric_cols = ["precision", "recall", "f1", "iou", "fpr"]

test_micro = calculate_metrics(
    test.groupby("method")[COUNTS].sum()
).reset_index()

test_video = calculate_metrics(
    test.groupby(["method", "video"])[COUNTS].sum()
).reset_index()

test_macro = (
    test_video.groupby("method")[metric_cols]
    .mean()
    .reset_index()
)

save_table(test_micro, "test_micro_metrics")
save_table(test_macro, "test_macro_metrics")
save_table(test_video, "test_per_video_metrics")


# Verify calculated micro metrics against original CSV
stored = read_csv("final_test", "summary_metrics.csv")
stored = stored[stored["scope"] == "all"]

check = test_micro.merge(
    stored, on="method", suffixes=("_computed", "_stored"),
    validate="one_to_one"
)

assert len(check) == len(LABELS)

for col in COUNTS + metric_cols:
    np.testing.assert_allclose(
        check[f"{col}_computed"],
        check[f"{col}_stored"],
        rtol=1e-8, atol=1e-10
    )

print("[OK] Final test summary verified")


# -------------------------------------------------
# Independent ablation metrics
# -------------------------------------------------

ablation_micro = calculate_metrics(
    ablation.groupby("ablation")[COUNTS].sum()
).reset_index()

ablation_video = calculate_metrics(
    ablation.groupby(["ablation", "video"])[COUNTS].sum()
).reset_index()

ablation_macro = (
    ablation_video.groupby("ablation")[metric_cols]
    .mean()
    .reset_index()
)

stored_ablation = read_csv(
    "final_ablation", "summary_metrics.csv"
)

stored_ablation = stored_ablation[
    stored_ablation["scope"] == "all"
]

check = ablation_micro.merge(
    stored_ablation,
    on="ablation",
    suffixes=("_computed", "_stored"),
    validate="one_to_one"
)

assert len(check) == len(ABLATIONS)

for col in COUNTS + metric_cols:
    np.testing.assert_allclose(
        check[f"{col}_computed"],
        check[f"{col}_stored"],
        rtol=1e-8, atol=1e-10
    )

save_table(ablation_micro, "ablation_micro_metrics")
save_table(ablation_macro, "ablation_macro_metrics")
save_table(ablation_video, "ablation_per_video_metrics")

# Compare complete V5 results across both experiments
full_test = test[test["method"] == "astfd"]
full_ablation = ablation[ablation["ablation"] == "none"]

regression = full_test.merge(
    full_ablation,
    on=["video", "source"],
    suffixes=("_test", "_ablation"),
    validate="one_to_one"
)

for col in COUNTS:
    np.testing.assert_array_equal(
        regression[f"{col}_test"],
        regression[f"{col}_ablation"]
    )

print("[OK] Ablation summary verified")
print("[OK] Full V5 test/ablation counts match exactly")


# -------------------------------------------------
# Figure 1: Independent test F1 comparison
# -------------------------------------------------

df = test_micro.sort_values("f1")

plt.figure(figsize=(9, 5))
plt.barh(df["method"].map(LABELS), df["f1"] * 100)
plt.xlabel("F1-score (%)")
plt.title("Independent Test: Detection Method Comparison")
plt.xlim(0, max(df["f1"] * 100) * 1.18 + 0.1)

for i, value in enumerate(df["f1"] * 100):
    plt.text(value + 0.1, i, f"{value:.2f}%", va="center")

save_figure("01_test_f1_comparison")


# -------------------------------------------------
# Figure 2: Micro vs macro F1
# -------------------------------------------------

df = test_micro.merge(
    test_macro, on="method",
    suffixes=("_micro", "_macro")
).sort_values("f1_macro", ascending=False)

x = np.arange(len(df))

plt.figure(figsize=(11, 5))
plt.bar(x - 0.18, df["f1_micro"] * 100,
        width=0.36, label="Micro F1")
plt.bar(x + 0.18, df["f1_macro"] * 100,
        width=0.36, label="Macro F1")
plt.xticks(x, df["method"].map(LABELS),
           rotation=25, ha="right")
plt.ylabel("F1-score (%)")
plt.title("Micro vs. Macro-Averaged Performance")
plt.legend()

save_figure("02_micro_vs_macro")


# -------------------------------------------------
# Figure 3: Precision, Recall, F1 and IoU
# -------------------------------------------------

df = test_micro.sort_values("f1", ascending=False)
x = np.arange(len(df))

plt.figure(figsize=(12, 6))

for i, metric in enumerate(["precision", "recall", "f1", "iou"]):
    plt.bar(
        x + (i - 1.5) * 0.19,
        df[metric] * 100,
        width=0.19,
        label=metric.capitalize()
    )

plt.xticks(x, df["method"].map(LABELS),
           rotation=25, ha="right")
plt.ylabel("Score (%)")
plt.title("Independent Test: Pixel-Level Metrics")
plt.legend()

save_figure("03_detection_metrics")


# -------------------------------------------------
# Figure 4: Ablation contribution
# -------------------------------------------------

full_f1 = ablation_micro.loc[
    ablation_micro["ablation"] == "none", "f1"
].iloc[0]

df = ablation_micro[
    ablation_micro["ablation"] != "none"
].copy()

df["contribution_pp"] = (full_f1 - df["f1"]) * 100
df = df.sort_values("contribution_pp")

plt.figure(figsize=(9, 5))
plt.barh(
    df["ablation"].map(ABLATIONS),
    df["contribution_pp"]
)
plt.axvline(0, color="black", linewidth=0.8)
plt.xlabel("F1 contribution (percentage points)")
plt.title("Independent Ablation: Component Contribution")

save_figure("04_ablation_contribution")
save_table(df, "ablation_contributions")


# -------------------------------------------------
# Figure 5: ASTFD threshold sensitivity
# -------------------------------------------------

calibration = read_csv(
    "final_calibration", "calibration_grid.csv"
)

df = calibration[
    calibration["method"] == "astfd"
].sort_values("threshold")

plt.figure(figsize=(8, 5))

for metric in ["precision", "recall", "f1"]:
    plt.plot(
        df["threshold"],
        df[metric] * 100,
        marker="o",
        label=metric.capitalize()
    )

plt.axvline(
    test_config["thresholds"]["astfd"],
    linestyle="--",
    color="black",
    label="Selected threshold"
)

plt.xlabel("Threshold")
plt.ylabel("Score (%)")
plt.title("ASTFD V5: Validation Threshold Sensitivity")
plt.legend()
plt.grid(alpha=0.2)

save_figure("05_threshold_sensitivity")


# -------------------------------------------------
# Figure 6: Per-video ASTFD vs ELA
# -------------------------------------------------

df = test_video.pivot(
    index="video", columns="method", values="f1"
)

df = df.reindex(sorted(df.index, key=int))
x = np.arange(len(df))

plt.figure(figsize=(12, 5))
plt.bar(x - 0.2, df["ela"] * 100,
        width=0.4, label="ELA")
plt.bar(x + 0.2, df["astfd"] * 100,
        width=0.4, label="ASTFD V5")
plt.xticks(x, df.index)
plt.xlabel("Test video ID")
plt.ylabel("F1-score (%)")
plt.title("Per-Video Performance: ASTFD V5 vs. ELA")
plt.legend()

save_figure("06_per_video_comparison")


# -------------------------------------------------
# Figure 7: False-positive rate on original videos
# -------------------------------------------------

df = calculate_metrics(
    test[test["source"] == "original"]
    .groupby("method")[COUNTS].sum()
).reset_index().sort_values("fpr", ascending=False)

save_table(df, "original_video_metrics")

plt.figure(figsize=(9, 5))
plt.barh(df["method"].map(LABELS), df["fpr"] * 100)
plt.xlabel("False Positive Rate (%)")
plt.title("False Positives on Authentic Videos")

save_figure("07_original_video_fpr")


# -------------------------------------------------
# Figure 8: Micro vs macro ablation
# -------------------------------------------------

df = ablation_micro.merge(
    ablation_macro, on="ablation",
    suffixes=("_micro", "_macro")
)

df = df.set_index("ablation").loc[list(ABLATIONS)]
x = np.arange(len(df))

plt.figure(figsize=(12, 5))
plt.bar(x - 0.2, df["f1_micro"] * 100,
        width=0.4, label="Micro F1")
plt.bar(x + 0.2, df["f1_macro"] * 100,
        width=0.4, label="Macro F1")
plt.xticks(x, [ABLATIONS[k] for k in df.index],
           rotation=30, ha="right")
plt.ylabel("F1-score (%)")
plt.title("Independent Ablation: Micro and Macro F1")
plt.legend()

save_figure("08_ablation_micro_macro")


# -------------------------------------------------
# Print final results
# -------------------------------------------------

def print_metrics(title, df, key):
    table = df[[key] + metric_cols].copy()
    table[metric_cols] = (
        table[metric_cols] * 100
    ).round(2)

    print(f"\n=== {title} (%) ===")
    print(
        table.sort_values("f1", ascending=False)
        .to_string(index=False)
    )


print_metrics("FINAL TEST - MICRO", test_micro, "method")
print_metrics("FINAL TEST - MACRO", test_macro, "method")
print_metrics("ABLATION - MICRO", ablation_micro, "ablation")
print_metrics("ABLATION - MACRO", ablation_macro, "ablation")

wins = (df.index == "none").sum()  # no model selection

pairs = test_video.pivot(
    index="video", columns="method", values="f1"
)

delta = pairs["astfd"] - pairs["ela"]

print("\n=== ASTFD vs ELA ===")
print("ASTFD wins:", int((delta > 1e-12).sum()))
print("ELA wins:", int((delta < -1e-12).sum()))
print("Ties:", int((delta.abs() <= 1e-12).sum()))

print(f"\n[DONE] Results saved to: {OUT}")
