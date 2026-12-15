
from pathlib import Path
import json
import cv2
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "detection_results"

DATASET_OUT = ROOT / "comparisons" / "dataset_boards"
DETECTION_OUT = RESULTS / "figures" / "qualitative"

DATASET_OUT.mkdir(parents=True, exist_ok=True)
DETECTION_OUT.mkdir(parents=True, exist_ok=True)


def read_frame(path, index):
    cap = cv2.VideoCapture(str(path))

    try:
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open {path}")

        cap.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, frame = cap.read()

        if not ok:
            raise RuntimeError(
                f"Cannot read frame {index}: {path}"
            )

        return frame
    finally:
        cap.release()


def read_image(path):
    image = cv2.imread(str(path))

    if image is None:
        raise RuntimeError(f"Cannot read {path}")

    return image


def rgb(image):
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def show(ax, image, title, mask=False):
    if mask:
        ax.imshow(
            image, cmap="gray",
            vmin=0, vmax=255,
            interpolation="nearest"
        )
    else:
        ax.imshow(rgb(image))

    ax.set_title(title, fontsize=12, fontweight="medium")
    ax.axis("off")


def save(fig, folder, name):
    fig.savefig(
        folder / f"{name}.png",
        dpi=200,
        bbox_inches="tight",
        facecolor="white"
    )

    fig.savefig(
        folder / f"{name}.svg",
        bbox_inches="tight",
        facecolor="white"
    )

    plt.close(fig)


def find_active_frame(mask_path):
    """Choose the middle frame of the active mask interval."""
    cap = cv2.VideoCapture(str(mask_path))
    active = []

    try:
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open {mask_path}")

        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        # Search for frames containing a manipulated region.
        for index in range(0, count, 5):
            cap.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, frame = cap.read()

            if not ok:
                continue

            if np.any(frame > 127):
                active.append(index)

        if not active:
            raise RuntimeError(f"No active mask: {mask_path}")

        return active[len(active) // 2]
    finally:
        cap.release()


def frame_f1(truth, predicted):
    truth = truth > 127
    predicted = predicted > 127

    if truth.shape != predicted.shape:
        raise ValueError("Mask dimensions do not match")

    tp = np.count_nonzero(truth & predicted)
    fp = np.count_nonzero(~truth & predicted)
    fn = np.count_nonzero(truth & ~predicted)

    denominator = 2 * tp + fp + fn

    return (
        2 * tp / denominator
        if denominator else None
    )


# -------------------------------------------
# Part 1: Dataset comparison boards
# -------------------------------------------

originals = sorted((ROOT / "originals").glob("*.mp4"))

for original_path in originals:
    stem = original_path.stem

    manipulated_path = (
        ROOT / "manipulated" / f"{stem}_manip.mp4"
    )

    mask_path = ROOT / "masks" / f"{stem}_mask.mkv"

    if not manipulated_path.exists() or not mask_path.exists():
        raise FileNotFoundError(f"Incomplete set: {stem}")

    index = find_active_frame(mask_path)

    original = read_frame(original_path, index)
    manipulated = read_frame(manipulated_path, index)

    mask = cv2.cvtColor(
        read_frame(mask_path, index),
        cv2.COLOR_BGR2GRAY
    )

    mask = np.where(mask > 127, 255, 0).astype(np.uint8)

    if original.shape != manipulated.shape:
        raise ValueError(f"Frame size mismatch: {stem}")

    if mask.shape != original.shape[:2]:
        raise ValueError(f"Mask size mismatch: {stem}")

    fig, axes = plt.subplots(
        1, 3, figsize=(15, 6),
        constrained_layout=True
    )

    show(axes[0], original, "Original")
    show(axes[1], manipulated, "Manipulated")
    show(axes[2], mask, "Ground Truth", mask=True)

    fig.suptitle(
        f"Dataset Sample — {stem} | Frame {index}",
        fontsize=15,
        fontweight="bold"
    )

    save(fig, DATASET_OUT, stem)

    print(f"[DATASET] {stem}: frame {index}", flush=True)


# -------------------------------------------
# Part 2: Independent detection boards
# -------------------------------------------

experiment = json.loads(
    (RESULTS / "final_test" / "experiment.json")
    .read_text(encoding="utf-8")
)

for stem in experiment["ids"]:

    base = RESULTS / "final_test" / "none" / stem

    original_dir = base / "original"
    manipulated_dir = base / "manipulated"

    original_meta = json.loads(
        (original_dir / "run.json")
        .read_text(encoding="utf-8")
    )

    manipulated_meta = json.loads(
        (manipulated_dir / "run.json")
        .read_text(encoding="utf-8")
    )

    index = manipulated_meta["preview_frame"]

    if original_meta["preview_frame"] == index:
        original = read_image(original_dir / "input.png")
    else:
        original = read_frame(
            ROOT / "originals" / f"{stem}.mp4",
            index
        )

    manipulated = read_image(
        manipulated_dir / "input.png"
    )

    truth = cv2.cvtColor(
        read_image(manipulated_dir / "ground_truth.png"),
        cv2.COLOR_BGR2GRAY
    )

    predicted = cv2.cvtColor(
        read_image(manipulated_dir / "astfd_predicted.png"),
        cv2.COLOR_BGR2GRAY
    )

    heatmap = read_image(
        manipulated_dir / "astfd_heatmap.png"
    )

    overlay = read_image(
        manipulated_dir / "astfd_overlay.png"
    )

    f1 = frame_f1(truth, predicted)

    fig, axes = plt.subplots(
        2, 3, figsize=(15, 9),
        constrained_layout=True
    )

    show(axes[0, 0], original, "Original")
    show(axes[0, 1], manipulated, "Manipulated")
    show(axes[0, 2], truth, "Ground Truth", mask=True)

    show(axes[1, 0], heatmap, "ASTFD Heatmap")
    show(axes[1, 1], predicted, "Predicted Mask", mask=True)
    show(axes[1, 2], overlay, "Detection Overlay")

    f1_label = (
        f"{f1 * 100:.2f}%"
        if f1 is not None else "N/A"
    )

    fig.suptitle(
        f"ASTFD V5 — Test Video {stem} | "
        f"Frame {index} | Frame F1: {f1_label}",
        fontsize=15,
        fontweight="bold"
    )

    save(fig, DETECTION_OUT, f"test_{stem}")

    print(
        f"[DETECTION] Video {stem}: "
        f"frame {index}, F1={f1_label}",
        flush=True
    )

print("\n[DONE] Qualitative boards generated.")
print("Dataset boards:", DATASET_OUT)
print("Detection boards:", DETECTION_OUT)
