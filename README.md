# Separate supervision of semantic features in vision–language learning for lung nodules on computed tomography

This repository provides the code and trained model weights for a vision–language model for pulmonary nodules on CT, in which each radiologic finding is supervised separately with its own class prompts.

The paper is under review at *Computer Methods and Programs in Biomedicine*.

## Install

Python 3.11 and [uv](https://docs.astral.sh/uv/) are required. PyTorch is pinned to the CUDA 12.1 build used for the experiments (`torch==2.5.1`, `torchvision==0.20.1`).

```bash
git clone https://github.com/kento1109/pnvlm-separate-supervision.git
cd pnvlm-separate-supervision
uv sync
```

No experiment tracker is required. Training and evaluation write checkpoints and metrics only on the local machine.

## Data you need to prepare

This repository does not include CT-to-patch extraction. Start from nodule patches that have already been resampled and cropped.

Each patch is a float32 volume of shape `(100, 100, 100)` with intensities roughly in `[0, 1]`. The file is not a stack of nine views. The loader builds nine views from that volume:

1. the center axial, coronal, and sagittal slices
2. six more center slices taken after rotating the volume by 45 degrees with `scipy.ndimage.rotate` (`reshape=False`, default interpolation)

Each view is cropped to 50×50 pixels (random shift of ±5 pixels during training, center crop at validation and test), stacked to three channels, resized to 224×224, and normalized with the ImageNet mean `(0.485, 0.456, 0.406)` and standard deviation `(0.229, 0.224, 0.225)`.

Expected file names are `LIDC-IDRI-<id>_<scan>_nodule_<k>.npy` and `LUNGx-CT<id>_nodule<k>.npy`. The metadata CSV must contain `case_id` and either `file_name` or `file_path`, plus `{name}_label`, `{name}_score`, and `{name}_soft_label` for each name in `configs/proposed.yaml` (`outputs`: seven findings and malignancy). A missing label is stored as NaN; the loader turns that into `-1`, and the loss ignores it.

`fold_id` and `fold_0` through `fold_4`, if present, are not used for splitting.

### Labels

For subtlety, lobulation, sphericity, margin, spiculation, texture, and malignancy, the soft label is `(score - 1) / 4`.

Calcification is different. Build it from the reader scores before training:

- score 6 (absent) becomes label 0 and soft label 0
- readers who all chose a non-6 value become label 1 and soft label 1
- readers who disagree become a missing label (NaN, then `-1` in the loader)

The calcification soft label is that hard 0/1 value, not `(score - 1) / 4`.

If sphericity labels are only 1 and 2, with no 0, the loader subtracts 1 so the classes match the two prompts.

### Splits

Training uses `GroupKFold` (5 folds) on `case_id`. Unique case ids are shuffled with `numpy.random.RandomState(42)` before the split, because `GroupKFold` itself does not shuffle. The same case never appears in both the training and validation side of a fold. The patient-level bootstrap uses a different generator, `numpy.random.default_rng(42)`. Run all five folds in one process. Fold 0 is the only fold whose initialization matches a freshly seeded process.

LIDC-IDRI has 1880 nodules from 796 patients. LUNGx has 73 nodules from 60 patients and provides a malignancy label only.

The institutional dataset is not released.

## Train

Edit `configs/proposed.yaml` or pass paths on the command line. The committed file uses example paths only.

```bash
uv run python -m pnvlm.train \
  --config configs/proposed.yaml \
  --csv /path/to/lidc/metadata.csv \
  --patch-dir /path/to/lidc/patches \
  --checkpoint-dir checkpoints/proposed
```

The values in `configs/proposed.yaml` are the training setup. AdamW uses weight decay 0.05. The head learning rate is `1e-5` (`train.lr`). The last six vision blocks and the CLIP text transformer use `1e-6` (`backbone_lr_scale` and `text_encoder_lr_scale` of 0.1). The schedule is OneCycleLR with `onecycle_pct_start` 0.1 and cosine annealing. The batch size is 32 and training runs for 20 epochs. The malignancy loss weight is 2 (`malignancy_loss_weight`) and each of the seven findings has weight 1 (`finding_loss_weight`). For each batch, the loss is the weighted sum over malignancy and the findings that have at least one labeled nodule in that batch, divided by the sum of those same weights. A finding with no labeled nodule in the batch, such as calcification when every nodule in the batch is missing that label, is left out of both the sum and the denominator. The denominator is therefore not fixed at 2 + 7. Batches are drawn with a `WeightedRandomSampler` on malignancy scores rounded to bins 1–5, weight `1/sqrt(n_b)`, and twice as many draws as training nodules (`sampler_num_samples_multiplier`).

The checkpoint with the best validation malignancy AUROC is `fold_<k>/checkpoint_best_malignancy.pth`. Area under the precision–recall curve breaks ties. A separate file stores the best validation loss. Run all five folds in one process. `--fold` trains that fold alone, from the seed, so its random stream is not the stream that fold has after the earlier folds of a five-fold run. Fold 0 is unchanged, because it is the first fold.

## Evaluate

Each external nodule is scored by all five folds. For each fold, a beta calibrator (`betacal`, parameters `abm`) is fit on that fold's LIDC validation nodules and applied only to that fold's external probabilities. The five calibrated probabilities are averaged. The patient score is the maximum nodule score, and the patient label is the maximum nodule label. AUROC and AUPRC use a patient-level bootstrap: 1000 resamples with `numpy.random.default_rng(42)`, unstratified, percentile 2.5 and 97.5. Resamples that contain a single class are skipped.

```bash
uv run python -m pnvlm.evaluate \
  --config configs/proposed.yaml \
  --checkpoint-root checkpoints/proposed \
  --lidc-csv /path/to/lidc/metadata.csv \
  --lidc-patch-dir /path/to/lidc/patches \
  --target-csv /path/to/lungx/metadata.csv \
  --target-patch-dir /path/to/lungx/patches
```

## Weights

The trained weights are released on Zenodo: URL https://doi.org/10.5281/zenodo.24523362, DOI 10.5281/zenodo.24523362. Download these five files into one directory and pass that directory as `--checkpoint-root`:

- `pnvlm_fold0.pth`
- `pnvlm_fold1.pth`
- `pnvlm_fold2.pth`
- `pnvlm_fold3.pth`
- `pnvlm_fold4.pth`

Each file is a dictionary of tensors and can be read with `torch.load(..., weights_only=True)`. It contains the model `state_dict` and the trained text-transformer tensors under the prefix `text_encoder.`. The text transformer is not part of the image model's `state_dict`, and the published probabilities use it. The files do not contain optimizer state, configuration, metrics, or paths.

SHA-256 (`SHA256SUMS`):

```
3a71e2bb6cc4f53ddc92edcfc7344b7ffb9033755c0e47e4b955630b10ef72c2  pnvlm_fold0.pth
6cb977807c02c8c07a25bd3bbb13df47d64a97a16008a4aad91efc4ce7df6e10  pnvlm_fold1.pth
db04e6319a9b3bf34b2e2d218c8275004cddda98da2194df4f5b9052ee3ccb30  pnvlm_fold2.pth
a4a5cba26e086d8acecb103058283d5e00114d992fb5cc93aefdf7a00751bdb9  pnvlm_fold3.pth
1d05ff33fad33a20d26861ef4e20b908616832643a95977c5d618bc9edd7bbd6  pnvlm_fold4.pth
```

## License

The code is released under the MIT License. The trained weights are released under CC BY 4.0. The weights were trained on LIDC-IDRI, which is distributed under CC BY 3.0. If you use the weights, also include the data citation and acknowledgements in this README.

## Third-party licenses

This code uses OpenCLIP (MIT License) to load the OpenAI CLIP ViT-B/16 weights. The weights published with this repository were fine-tuned from those weights.

OpenAI CLIP: Copyright (c) 2021 OpenAI. MIT License (https://github.com/openai/CLIP/blob/main/LICENSE).

OpenCLIP (`open_clip_torch`), from the license file installed with that package:

```
Copyright (c) 2012-2021 Gabriel Ilharco, Mitchell Wortsman, 
Nicholas Carlini, Rohan Taori, Achal Dave, Vaishaal Shankar, 
John Miller, Hongseok Namkoong, Hannaneh Hajishirzi, Ali Farhadi, 
Ludwig Schmidt
```

MIT License.

Dependencies, including `huggingface_hub`, `timm`, and `ftfy`, are used under their own licenses. They are not bundled in this repository.

## Model

The code builds two OpenCLIP models. The image tower is OpenAI CLIP ViT-B/16 (`force_quick_gelu`). The text tower is a second OpenAI CLIP ViT-B/16; only its transformer is trained, and the token embedding and text projection stay at the pretrained values. Nine view embeddings are projected and combined by attention-based MIL pooling. A shared vector passes through a fusion layer (linear, layer norm, dropout 0.1) and is L2-normalized, then compared with every finding's class prompts at temperature 0.07. The temperature is fixed (`loss.temperature`). The loss is a multiclass asymmetric loss. Per-finding class weights and gammas are `loss.<finding>` in `configs/proposed.yaml`. The malignancy probability is the softmax probability of the malignant class prompt.

The checkpoint still contains a positional encoding (`pos_enc`), a text-to-vision map (`text_to_vision`), learnable queries (`learnable_random_queries`), and a two-layer decoder (`decoder`). They are kept so that published checkpoints load and so that a from-scratch initialization draws weights in the same order as the training run. The forward pass does not use them.

## Citation

If you use the LIDC-IDRI or LUNGx patches, cite the collections and The Cancer Imaging Archive:

- Armato SG III, McLennan G, Bidaut L, et al. The Lung Image Database Consortium (LIDC) and Image Database Resource Initiative (IDRI): a completed reference database of lung nodules on CT scans. *Medical Physics*. 2011;38(2):915–931.
- Armato SG III, McLennan G, Bidaut L, et al. Data from LIDC-IDRI. The Cancer Imaging Archive. 2015. https://doi.org/10.7937/K9/TCIA.2015.LO9QL9SX
- Armato SG III, Hadjiiski L, Tourassi GD, et al. SPIE-AAPM-NCI Lung Nodule Classification Challenge Dataset (LUNGx). The Cancer Imaging Archive. 2015. https://doi.org/10.7937/K9/TCIA.2015.UZLSU3FL — the challenge was organized with SPIE, the National Cancer Institute, the American Association of Physicists in Medicine, and the University of Chicago.
- Clark K, Vendt B, Smith K, et al. The Cancer Imaging Archive (TCIA): Maintaining and Operating a Public Information Repository. *Journal of Digital Imaging*. 2013;26(6):1045–1057.
