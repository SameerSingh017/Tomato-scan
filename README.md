# Tomato-scan: background sensitivity and a field check of VGG16 and ResNet50 on PlantVillage tomato leaves
 
Code, partition lists, per-image predictions and analysis outputs for the paper
 
> **Background Sensitivity and a Field Check of VGG16 and ResNet50 Trained on PlantVillage Tomato Leaves**
> Shabir Ali, Sameer Singh, Nishant Yadav (Galgotias University)
 
Two ImageNet-pretrained backbones (VGG16, ResNet50) with an identical head (global average pooling, Dense(256, ReLU),
Dropout(0.4), softmax) are fine-tuned on the 18,160-image tomato subset of PlantVillage (10 classes, stratified 70/15/15
split, seed 42), evaluated once on the 2,724 test images, and then examined for paired differences, error structure,
near-duplicates between train and test, sensitivity to the image background, and a small PlantDoc field check.
 
## Citation and archives
 
| What | Where |
|---|---|
| This code, release **v1.1.0** (used by the paper) | Zenodo version DOI [10.5281/zenodo.24917468](https://doi.org/10.5281/zenodo.24917468) |
| All versions of the code archive (concept DOI) | [10.5281/zenodo.24820057](https://doi.org/10.5281/zenodo.24820057) |
| Trained float32 weights of both models (CC BY 4.0) | [10.5281/zenodo.24917757](https://doi.org/10.5281/zenodo.24917757) |
 
Please cite the paper and the archive(s) you use; see `CITATION.cff`. Release v1.0.0
(10.5281/zenodo.24820894) is an earlier snapshot that does **not** contain the analyses reported in the paper.
 
## Main results (baseline run, 2,724 test images)
 
| | VGG16 | ResNet50 |
|---|---|---|
| Accuracy / macro F1 | 0.9637 / 0.9552 | 0.9361 / 0.9269 |
| Correctly classified | 2,625 | 2,550 |
| Diseased test leaves labelled healthy | 8 | 54 |
| Accuracy on a 956-image subset: original / background removed / leaf on grey | 0.946 / 0.301 / 0.365 | 0.920 / 0.144 / 0.519 |
| PlantDoc field images (69 images, 8 classes) | 0.232 | 0.290 |
 
The exact McNemar test (119 images only VGG16 correct, 44 only ResNet50 correct, p = 3.6e-9) compares **two trained
models**, not the two architectures: each model was trained once and the fine-tuning was not matched. Removing
near-duplicates found by hash or embedding searches changes the accuracy by at most 0.2 point.
 
## Repository layout
 
| Path | Content |
|---|---|
| `data.py`, `models.py`, `stats_utils.py` | image listing and split, class weights, tf.data pipeline; model builder (`build_model`), unfreezing schemes; McNemar test, paired bootstrap, difference hash |
| `train_evaluate.py` | training: head stage, then fine-tuning (writes `outputs*/<model>/...`) |
| `analysis.py` | test-set evaluation, confusion matrices, FN/FP per class, McNemar and bootstrap, parameter counts |
| `leakage_check.py` | hash near-duplicates (distance <= 5) and embedding near-duplicates (cosine >= 0.98) |
| `near_duplicates_v2.py` | hash search over 8 flipped/rotated variants, thresholds 0-8, example pairs |
| `gradcam.py` | Grad-CAM figures for early blight, target spot and healthy leaves |
| `background_analysis.py` | accuracy on original / segmented / grey-background images and the off-leaf share of the Grad-CAM mass |
| `field_eval_v2.py` | PlantDoc evaluation (several folders, file lists, Wilson intervals, McNemar test; optional leaf crops) |
| `field_eval.py` | first version of the field evaluation (TensorFlow image decoding), kept for reference |
| `latency.py` | CPU inference time and float32 size |
| `make_manifests.py`, `export_predictions.py` | partition lists; per-image predictions as CSV |
| `predict.py` | classify one image with a saved `.keras` model |
| `aggregate_seeds.py` | summary over seeds written by `train_evaluate.py` (**no result reported in the paper**) |
| `splits/` | `split_manifest_seed42.csv`: partition (train/val/test), class and file of every image |
| `results/` | per-image predictions, near-duplicate lists, confusion matrices, field files and predictions, off-leaf shares, timings |
| `figures/` | figures of the paper |
| `extras/` | scripts and outputs that are not used for any result of the paper |
 
## Which script produces which table or figure
 
| Paper | Script | Output files |
|---|---|---|
| Tables II, III (class counts, weights) | `data.py` (`get_class_weights`), `make_manifests.py` | `splits/split_manifest_seed42.csv` |
| Fig. 1 (training curves) | redrawn from the Colab training logs (not scripted) | `figures/` |
| Tables VII-X, Fig. 2, paired test | `analysis.py` | `results/confusion_*.csv`, `results/analysis_summary.json`, `results/classification_report_*.txt`, `results/test_predictions_seed42.csv` |
| Figs. 3, 4 | `gradcam.py` | `figures/gradcam_*.png` |
| Tables XI, XIII (hash and embedding rows) | `leakage_check.py` | `results/near_duplicates_hash.csv`, `results/near_duplicate_threshold_sensitivity.csv` |
| Tables XII, XIII (variants), Fig. 5 | `near_duplicates_v2.py` | `results/near_duplicates_v2.csv`, `results/near_duplicates_thresholds.csv` |
| Tables XIV, XV | `background_analysis.py --per_class 100` | `results/background_accuracy.json`, `results/gradcam_offleaf.csv` |
| Tables VI, XVI, XVII | `field_eval_v2.py` | `results/field_files_whole.csv`, `results/field_predictions_*_whole.csv`, `results/field_confusion_*_whole.csv`, `results/plantdoc_class_mapping.csv` |
| Table XVIII | `latency.py` (times, mean/SD/median/IQR of 30 timed calls; `results/latency.json` is the earlier session), Colab training log (training minutes) | `analysis_out/latency_v2.json` |
| Section IV-G (black-background count) | `count_black_backgrounds_corrected.py` | `analysis_out/black_background_summary.json`, `analysis_out/black_background_test_images.csv` |
| `count_black_backgrounds_corrected.py` | colour test images that already have a black background (border criterion) |
 
`results/test_predictions_seed42.csv` lets you recompute every baseline table without running a model.
 
## Setup
 
Python 3.11 was used (Windows, CPU-only for all analyses; training ran on a Colab Tesla T4).
 
```
python -m venv venv
venv\Scripts\activate            # Linux/macOS: source venv/bin/activate
pip install -r requirements.txt
```
 
Analysis environment of the paper: TensorFlow 2.21.0, Keras 3.15.1, scikit-learn 1.9.1, NumPy 2.4.6. The package
versions of the Colab training session were not recorded.
 
## Data (not included)
 
* **PlantVillage**, colour version: keep the ten `Tomato___*` class folders in `tomato_dataset/` (18,160 images).
  Source: https://github.com/spMohanty/PlantVillage-Dataset
* **PlantVillage, segmented version** (only for `background_analysis.py`): the same repository, folder `raw/segmented`;
  file names end in `_final_masked`.
* **PlantDoc**: https://github.com/pratikkayal/PlantDoc-Dataset (CC BY 4.0), folders `train/` and `test/`.
  The paper used the `test` folder only (69 tomato images, no spider mites): the copy used (downloaded 2 December 2026)
  had no tomato class folders in `train/`, so it was probably incomplete. Check that your copy has the nine tomato
  folders in both `train/` and `test/` before relying on it.
 
Only file lists are redistributed here. Check the licence of each dataset.
 
## Reproduce the analyses
 
Run from the repository root with the dataset folders in place and the trained models in `outputs/<model>/`.
 
```
python make_manifests.py --data_dir tomato_dataset --seed 42
python analysis.py --data_dir tomato_dataset --models_dir outputs --batch_size 8 --skip_latency
python leakage_check.py --data_dir tomato_dataset --models_dir outputs --embed
python near_duplicates_v2.py --data_dir tomato_dataset --pred_dir analysis_out --out analysis_out
python gradcam.py --data_dir tomato_dataset --models_dir outputs --model vgg16
python gradcam.py --data_dir tomato_dataset --models_dir outputs --model resnet50
python background_analysis.py --data_dir tomato_dataset --seg_dir <PlantVillage>/raw/segmented --models_dir outputs --per_class 100
python field_eval_v2.py --field_dir <PlantDoc>/test --models_dir outputs
python latency.py --models_dir outputs
```
 
`analysis.py` should print 2,625 and 2,550 correct test images; if not, the split seed or the dataset folder differs
from training. Some commands take tens of minutes on a CPU; with 7 GB of memory close other programs first.
 
Training (not needed to reproduce the tables, which use the saved models):
 
```
python train_evaluate.py --data_dir tomato_dataset --model both --seeds 42
```
 
The baseline of the paper used the first version of this script (VGG16: last 4 layers unfrozen, ResNet50: last 30,
stage 2 at 1e-5, up to 10 epochs, patience 4). The current `train_evaluate.py` adds a matched protocol, a learning-rate
search and several seeds (`--seeds`, `--vary_split`, `--lr_grid`, `--unfreeze stages`); no result from it is reported.
 
## Trained weights
 
The weights are HDF5 files (`vgg16_tomato.float32.weights.h5`, 59.5 MB; `resnet50_tomato.float32.weights.h5`, 96.9 MB),
float32, without optimizer state, archived at 10.5281/zenodo.24917757. Load them with the model builder of this repository:
 
```python
import numpy as np, tensorflow as tf
from models import build_model, get_preprocess_fn
 
name = "vgg16"                                   # or "resnet50"
model, _ = build_model(name, 10, weights=None)
model.load_weights("vgg16_tomato.float32.weights.h5")
 
img = tf.keras.utils.load_img("leaf.jpg", target_size=(224, 224))
x = get_preprocess_fn(name)(np.expand_dims(tf.keras.utils.img_to_array(img), 0))
probs = model.predict(x, verbose=0)[0]           # class order: see results/class_names.json
```
 
On four random inputs the outputs of the saved weights and of the evaluated models differ by at most 1.4e-7.
 
## Limitations (see the paper)
 
Each model was trained once on one random image-level split, with unmatched fine-tuning; the field check uses 69 images
from one folder; the background test uses a 956-image subset analysed once; inference times come from one CPU session and the
ResNet50 batch-32 value is probably memory-bound. The searches for near-duplicates cannot find different photographs of the
same leaf.
 
## Licences
 
Code: MIT (`LICENSE`). Trained weights: CC BY 4.0 (Zenodo record). PlantVillage and PlantDoc keep their own licences.
 
