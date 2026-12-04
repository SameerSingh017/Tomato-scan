# Laboratory-to-field generalization of VGG16 and ResNet50 for tomato leaf disease detection

Code, partition lists and per-image predictions for the paper of the same name (Ali, Singh, Yadav).
ImageNet-pretrained VGG16 and ResNet50 with an identical head (global average pooling, Dense(256), Dropout(0.4), softmax)
are fine-tuned on the 18,160-image tomato subset of PlantVillage (10 classes, stratified 70/15/15, seed 42) and then
examined for paired differences, error structure, near-duplicates and field images (PlantDoc).

## Headline numbers (baseline run, 2,724 test images)
| | VGG16 | ResNet50 |
|---|---|---|
| Accuracy / macro F1 | 0.9637 / 0.9552 | 0.9361 / 0.9269 |
| Diseased leaves labelled healthy | 8 | 54 |
| PlantDoc field images (69, 8 classes) | 0.2319 | 0.2899 |

Exact paired McNemar test: only VGG16 correct 119, only ResNet50 correct 44, p = 3.6e-9. Both models were trained **once**
with unmatched fine-tuning, so the difference is between two trained models, not between the architectures
(see the paper, Sections 3.5 and 5.1; the matched five-seed run is `train_evaluate.py ... --seeds 1 2 3 4 5`).

## Repository layout
| Path | Content |
|---|---|
| `data.py`, `models.py`, `stats_utils.py` | pipeline, models (unfreezing schemes), paired statistics, hashing |
| `train_evaluate.py` | training: head stage, fine-tuning, learning-rate search, seeds (writes `outputs_v2/`) |
| `analysis.py` | confusion matrices, FN/FP, McNemar + bootstrap, parameter counts, size |
| `leakage_check.py`, `near_duplicates_v2.py` | near-duplicate checks (hash; embedding; flips/rotations, several thresholds, example pairs) |
| `gradcam.py`, `background_analysis.py` | Grad-CAM figure; off-leaf Grad-CAM share and accuracy on segmented images |
| `field_eval.py`, `field_eval_v2.py` | PlantDoc evaluation (v2: several folders, file lists, crops, intervals, McNemar) |
| `latency.py`, `make_manifests.py`, `export_predictions.py`, `sample_test.py`, `predict.py`, `aggregate_seeds.py` | timing, partition lists, predictions CSV, 30-image check, single image, seed summary |
| `splits/` | `split_manifest_seed42.csv` (train/val/test file lists) |
| `results/` | per-image test predictions (both models), near-duplicate lists, confusion matrices, field confusion matrices, class mapping, summaries |
| `figures/` | figures of the paper |

## Setup
```
python -m venv venv
venv\Scripts\activate            # Linux/macOS: source venv/bin/activate
pip install -r requirements.txt
```

## Data (not included)
* PlantVillage: keep only the ten `Tomato___*` class folders (colour version) in `tomato_dataset/`.
  Source: https://github.com/spMohanty/PlantVillage-Dataset
* PlantDoc: https://github.com/pratikkayal/PlantDoc-Dataset (`train/` and `test/` folders).
* The segmented PlantVillage version (needed by `background_analysis.py`) is in the PlantVillage repository (`raw/segmented`).
Check the licence of each dataset; only file lists are redistributed here.

## Reproduce
1. `python make_manifests.py --data_dir tomato_dataset --seed 42`   (partition lists; counts 12712 / 2724 / 2724)
2. `python analysis.py --data_dir tomato_dataset --models_dir outputs --batch_size 8`   (run without `--skip_latency` to measure inference time too)
3. `python leakage_check.py --data_dir tomato_dataset --models_dir outputs --embed`
4. `python gradcam.py --data_dir tomato_dataset --models_dir outputs --model vgg16` and `--model resnet50`
5. `python sample_test.py --data_dir tomato_dataset --per_class 3`
6. `python latency.py --models_dir outputs`
7. `python near_duplicates_v2.py --data_dir tomato_dataset --pred_dir analysis_out`
8. `python field_eval_v2.py --field_dir PlantDoc/train PlantDoc/test --models_dir outputs`
9. `python background_analysis.py --data_dir tomato_dataset --seg_dir <segmented tomato folder> --models_dir outputs`
10. `python train_evaluate.py --data_dir tomato_dataset --model both --seeds 1 2 3 4 5 --vary_split --lr_grid 1e-5 3e-5 1e-4` then `python aggregate_seeds.py --outputs outputs_v2`

`results/test_predictions_seed42.csv` lets you recompute every number of the baseline tables without running a model.
Trained models (`*.keras`, 117 MB and 217 MB) are not stored in git; see the archive linked below.

## Status
Steps 7 to 10 write new results that are reported in the paper only after they have been run; scripts for steps 7 to 9 were
written after the baseline analyses and are marked as such in the paper.

## Citation
See `CITATION.cff`.   DOI : https://doi.org/10.5281/zenodo.24820058
