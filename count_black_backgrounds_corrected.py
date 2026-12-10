"""
count_black_backgrounds.py

Counts original PlantVillage colour test images with predominantly black
borders, both in the full test set and in the EXACT subset selected by
background_analysis.py.

The subset selection reproduces background_analysis.py:
  1. Reconstruct the train/validation/test split.
  2. Match test images to segmented counterparts by filename stem, removing
     the suffix "_final_masked".
  3. Keep only test images with a segmented counterpart.
  4. Select up to --per_class images per class using NumPy seed 0.

The black-background criterion is based on the fraction of border pixels
whose grayscale value is below --dark.

Example:
python count_black_backgrounds.py \
    --data_dir tomato_dataset \
    --seg_dir PlantVillage-Dataset/raw/segmented \
    --pred_dir analysis_out \
    --out analysis_out
"""

import argparse
import csv
import json
import os

import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp")


def list_images(data_dir):
    """Same sorted class/file traversal used by the project's data loader."""
    class_names = sorted(
        d for d in os.listdir(data_dir)
        if os.path.isdir(os.path.join(data_dir, d))
    )

    paths, labels = [], []

    for idx, cls in enumerate(class_names):
        folder = os.path.join(data_dir, cls)

        for fname in sorted(os.listdir(folder)):
            if fname.lower().endswith(IMAGE_EXTS):
                paths.append(os.path.join(folder, fname))
                labels.append(idx)

    return np.array(paths), np.array(labels), class_names


def split_data(paths, labels, val_size=0.15, test_size=0.15, seed=42):
    """Reproduces the two-stage stratified split used in the project."""
    p_train, p_tmp, y_train, y_tmp = train_test_split(
        paths,
        labels,
        test_size=val_size + test_size,
        stratify=labels,
        random_state=seed,
    )

    rel_test = test_size / (val_size + test_size)

    p_val, p_test, y_val, y_test = train_test_split(
        p_tmp,
        y_tmp,
        test_size=rel_test,
        stratify=y_tmp,
        random_state=seed,
    )

    return (p_train, y_train), (p_val, y_val), (p_test, y_test)


def stem(filename):
    """Match the filename convention used by background_analysis.py."""
    value = os.path.splitext(filename)[0].lower()
    return value.replace("_final_masked", "")


def build_segmented_index(seg_dir):
    """Index segmented images by normalized filename stem."""
    seg_index = {}

    for root, _, files in os.walk(seg_dir):
        for filename in files:
            if filename.lower().endswith(IMAGE_EXTS):
                seg_index[stem(filename)] = os.path.join(root, filename)

    return seg_index


def main():
    parser = argparse.ArgumentParser(
        description="Count black-background images in the full test set "
                    "and the exact background_analysis.py subset."
    )

    parser.add_argument("--data_dir", required=True,
                        help="Folder containing the 10 original colour class folders.")
    parser.add_argument("--seg_dir", required=True,
                        help="Folder containing segmented PlantVillage images.")
    parser.add_argument("--pred_dir", default="analysis_out",
                        help="Folder containing predictions_<model>.npz files.")
    parser.add_argument("--models", nargs="+",
                        default=["vgg16", "resnet50"])
    parser.add_argument("--split_seed", type=int, default=42)
    parser.add_argument("--per_class", type=int, default=100,
                        help="Same as background_analysis.py; use 0 for all matched test images.")
    parser.add_argument("--frame", type=int, default=8,
                        help="Border width in pixels after resizing to 224x224.")
    parser.add_argument("--dark", type=int, default=25,
                        help="A border pixel is dark if grayscale value is below this.")
    parser.add_argument("--frac", type=float, default=0.95,
                        help="Image is counted as black-background if at least this fraction of border pixels is dark.")
    parser.add_argument("--out", default="analysis_out")
    args = parser.parse_args()

    if not os.path.isdir(args.data_dir):
        raise SystemExit(f"Dataset folder not found: {args.data_dir}")
    if not os.path.isdir(args.seg_dir):
        raise SystemExit(f"Segmented-image folder not found: {args.seg_dir}")
    if not 0 <= args.frac <= 1:
        raise SystemExit("--frac must be between 0 and 1.")
    if not 0 <= args.dark <= 255:
        raise SystemExit("--dark must be between 0 and 255.")
    if args.frame <= 0 or args.frame * 2 >= 224:
        raise SystemExit("--frame must be positive and smaller than 112.")

    os.makedirs(args.out, exist_ok=True)

    # Reconstruct exactly the same test split.
    paths, labels, class_names = list_images(args.data_dir)
    _, _, (p_test, y_test) = split_data(
        paths, labels, seed=args.split_seed
    )

    # Match segmented counterparts exactly as background_analysis.py does.
    seg_index = build_segmented_index(args.seg_dir)
    matched_seg_paths = [
        seg_index.get(stem(os.path.basename(path)))
        for path in p_test
    ]
    has_segmented = np.array(
        [path is not None for path in matched_seg_paths],
        dtype=bool
    )

    matched_count = int(has_segmented.sum())
    if matched_count == 0:
        raise SystemExit(
            "No segmented counterparts matched. Check --seg_dir and filenames."
        )

    # Reproduce background_analysis.py's exact per-class subset selection.
    rng0 = np.random.default_rng(0)
    subset_indices = []

    for class_index in range(len(class_names)):
        class_indices = np.where(
            has_segmented & (y_test == class_index)
        )[0]

        if args.per_class and len(class_indices) > args.per_class:
            class_indices = np.sort(
                rng0.choice(class_indices, args.per_class, replace=False)
            )

        subset_indices.extend(class_indices.tolist())

    subset_indices = np.asarray(subset_indices, dtype=int)

    in_subset = np.zeros(len(p_test), dtype=bool)
    in_subset[subset_indices] = True

    # Measure black-border fraction for every original colour test image.
    dark_fraction = np.zeros(len(p_test), dtype=float)

    for i, image_path in enumerate(p_test):
        gray = np.asarray(
            Image.open(image_path).convert("L").resize(
                (224, 224), Image.BILINEAR
            )
        )

        border_mask = np.ones(gray.shape, dtype=bool)
        border_mask[args.frame:-args.frame, args.frame:-args.frame] = False

        dark_fraction[i] = float(
            (gray[border_mask] < args.dark).mean()
        )

    is_black_background = dark_fraction >= args.frac

    short_names = [
        name.replace("Tomato___", "").replace("_", " ")
        for name in class_names
    ]

    full_black = int(is_black_background.sum())
    subset_black = int((is_black_background & in_subset).sum())

    print("\n--- Black-background count ---")
    print(f"Test images: {len(p_test)}")
    print(f"Images with segmented counterparts: {matched_count}")
    print(f"Exact background-analysis subset: {len(subset_indices)}")
    print(
        f"Criterion: >= {args.frac:.0%} of border pixels have grayscale "
        f"value < {args.dark} (224x224 image, frame={args.frame}px)"
    )
    print(
        f"Black-background images in full test set: {full_black}/{len(p_test)} "
        f"({full_black / len(p_test):.2%})"
    )
    print(
        f"Black-background images in exact background subset: "
        f"{subset_black}/{len(subset_indices)} "
        f"({subset_black / len(subset_indices):.2%})"
    )

    print("\nClass-wise counts:")
    print(
        f"{'Class':28s} {'All test':>9s} {'Black':>7s} "
        f"{'In subset':>10s} {'Black subset':>14s}"
    )

    class_summary = {}

    for class_index, class_name in enumerate(short_names):
        class_mask = y_test == class_index
        class_subset = class_mask & in_subset

        total_class = int(class_mask.sum())
        black_class = int((class_mask & is_black_background).sum())
        subset_class = int(class_subset.sum())
        black_subset_class = int(
            (class_subset & is_black_background).sum()
        )

        print(
            f"{class_name:28s} {total_class:9d} {black_class:7d} "
            f"{subset_class:10d} {black_subset_class:14d}"
        )

        class_summary[class_name] = {
            "all_test": total_class,
            "black_background_all_test": black_class,
            "background_subset": subset_class,
            "black_background_in_subset": black_subset_class,
        }

    # Sensitivity check for the chosen border-darkness fraction.
    sensitivity = {
        f"{fraction:.2f}": int((dark_fraction >= fraction).sum())
        for fraction in (0.50, 0.80, 0.90, 0.95, 0.99, 1.00)
    }

    print("\nSensitivity to the border fraction criterion (full test set):")
    print(sensitivity)

    # If existing predictions are available, report accuracy on black vs other
    # images in both the full test set and the exact subset.
    prediction_summary = {}

    for model_name in args.models:
        prediction_file = os.path.join(
            args.pred_dir, f"predictions_{model_name}.npz"
        )

        if not os.path.exists(prediction_file):
            print(f"\nNo prediction file found for {model_name}: "
                  f"{prediction_file} (skipping accuracy breakdown)")
            continue

        predictions = np.load(prediction_file, allow_pickle=True)

        if "y_true" not in predictions or "y_pred" not in predictions:
            print(f"\n{prediction_file} lacks y_true or y_pred; skipping.")
            continue

        y_true_saved = predictions["y_true"]
        y_pred = predictions["y_pred"]

        if len(y_true_saved) != len(y_test) or not np.array_equal(
            y_true_saved, y_test
        ):
            raise ValueError(
                f"{prediction_file}: saved y_true does not exactly match "
                "the reconstructed test split/order. Do not use this "
                "prediction file for the accuracy breakdown."
            )

        correct = y_pred == y_test
        prediction_summary[model_name] = {}

        for tag, selection in (
            ("full_test", np.ones(len(p_test), dtype=bool)),
            ("background_subset", in_subset),
        ):
            black_selection = selection & is_black_background
            other_selection = selection & ~is_black_background

            black_n = int(black_selection.sum())
            other_n = int(other_selection.sum())

            black_accuracy = (
                float(correct[black_selection].mean()) if black_n else None
            )
            other_accuracy = (
                float(correct[other_selection].mean()) if other_n else None
            )

            prediction_summary[model_name][tag] = {
                "black_n": black_n,
                "black_correct": int(correct[black_selection].sum()),
                "black_accuracy": black_accuracy,
                "other_n": other_n,
                "other_accuracy": other_accuracy,
            }

            print(
                f"\n[{model_name}] {tag}: "
                f"black {black_n} images, "
                f"accuracy {black_accuracy}; "
                f"other {other_n} images, "
                f"accuracy {other_accuracy}"
            )

    # CSV contains all test images, including their exact subset membership.
    csv_path = os.path.join(args.out, "black_background_test_images.csv")

    with open(csv_path, "w", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow([
            "image",
            "class",
            "border_dark_fraction",
            "black_background",
            "has_segmented_counterpart",
            "in_background_analysis_subset",
        ])

        for i in range(len(p_test)):
            writer.writerow([
                p_test[i],
                short_names[y_test[i]],
                round(float(dark_fraction[i]), 4),
                bool(is_black_background[i]),
                bool(has_segmented[i]),
                bool(in_subset[i]),
            ])

    # Save a machine-readable summary as well.
    summary = {
        "split_seed": args.split_seed,
        "per_class": args.per_class,
        "subset_selection": (
            "Matched segmented counterparts only; up to per_class images "
            "per class; NumPy default_rng(0); same logic as "
            "background_analysis.py."
        ),
        "criterion": {
            "resize": "224x224",
            "frame_pixels": args.frame,
            "dark_threshold_exclusive": args.dark,
            "required_dark_border_fraction": args.frac,
        },
        "test_images": int(len(p_test)),
        "matched_segmented_images": matched_count,
        "background_subset_images": int(len(subset_indices)),
        "black_background_all_test": full_black,
        "black_background_in_subset": subset_black,
        "sensitivity_full_test": sensitivity,
        "class_counts": class_summary,
        "prediction_accuracy": prediction_summary,
    }

    json_path = os.path.join(args.out, "black_background_summary.json")
    with open(json_path, "w", encoding="utf-8") as json_file:
        json.dump(summary, json_file, indent=2)

    print(f"\nSaved: {csv_path}")
    print(f"Saved: {json_path}")


if __name__ == "__main__":
    main()
