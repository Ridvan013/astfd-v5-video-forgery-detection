
from pathlib import Path
import json
import cv2
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "detection_results"


def read_image(path, mask=False):
    mode = cv2.IMREAD_GRAYSCALE if mask else cv2.IMREAD_COLOR
    image = cv2.imread(str(path), mode)

    if image is None:
        raise FileNotFoundError(path)

    return image if mask else cv2.cvtColor(
        image, cv2.COLOR_BGR2RGB
    )


for split in ["development", "validation"]:

    run = RESULTS / "extra_qualitative_runs" / split
    out = RESULTS / "figures" / f"qualitative_{split}"
    out.mkdir(parents=True, exist_ok=True)

    experiment = json.loads(
        (run / "experiment.json").read_text(encoding="utf-8")
    )

    for stem in experiment["ids"]:

        base = run / "none" / stem
        original = base / "original"
        manipulated = base / "manipulated"

        meta = json.loads(
            (manipulated / "run.json").read_text(
                encoding="utf-8"
            )
        )

        original_meta = json.loads(
            (original / "run.json").read_text(
                encoding="utf-8"
            )
        )

        index = meta["preview_frame"]

        if original_meta["preview_frame"] != index:
            raise ValueError(f"Frame mismatch: {stem}")

        images = [
            read_image(original / "input.png"),
            read_image(manipulated / "input.png"),
            read_image(manipulated / "ground_truth.png", True),
            read_image(manipulated / "astfd_heatmap.png"),
            read_image(manipulated / "astfd_predicted.png", True),
            read_image(manipulated / "astfd_overlay.png")
        ]

        truth = images[2] > 127
        predicted = images[4] > 127

        tp = np.count_nonzero(truth & predicted)
        denominator = (
            np.count_nonzero(truth)
            + np.count_nonzero(predicted)
        )

        f1 = (
            f"{200 * tp / denominator:.2f}%"
            if denominator else "N/A"
        )

        titles = [
            "Original",
            "Manipulated",
            "Ground Truth",
            "ASTFD Heatmap",
            "Predicted Mask",
            "Detection Overlay"
        ]

        fig, axes = plt.subplots(
            2, 3,
            figsize=(15, 9),
            constrained_layout=True
        )

        for i, ax in enumerate(axes.flat):
            if i in [2, 4]:
                ax.imshow(
                    images[i],
                    cmap="gray",
                    vmin=0,
                    vmax=255,
                    interpolation="nearest"
                )
            else:
                ax.imshow(images[i])

            ax.set_title(titles[i], fontsize=12)
            ax.axis("off")

        fig.suptitle(
            f"ASTFD V5 — {split.title()} Video {stem} | "
            f"Frame {index} | Frame F1: {f1}",
            fontsize=15,
            fontweight="bold"
        )

        for extension in ["png", "svg"]:
            target = out / f"{split}_{stem}.{extension}"

            if not target.exists():
                fig.savefig(
                    target,
                    dpi=200,
                    bbox_inches="tight",
                    facecolor="white"
                )

        plt.close(fig)

        print(f"[OK] {split}: {stem} | F1: {f1}")

print("[DONE] Additional qualitative boards generated.")
