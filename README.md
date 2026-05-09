# MSN-HSI: Masked Siamese Networks for Hyperspectral Imagery

Self-supervised pre-training of Vision Transformers on hyperspectral imagery (HSI) using the Masked Siamese Network (MSN) framework, with downstream evaluation via XGBoost regression on soil-property prediction.

## Repository layout

```
.
├── src/                    # core library (importable as `src.*`)
│   ├── hsi_msn.py          # MSN model wrapper (student / target / prototypes)
│   ├── vit_hsi.py          # 3D ViT encoder for HSI cubes
│   ├── vit_spec.py         # spectral ViT encoder
│   ├── vit_vanilla.py      # vanilla 2D ViT encoder
│   ├── pos_embed.py        # positional embeddings
│   ├── dataset.py          # HSI dataset, augmentations, dataloaders
│   ├── loss.py             # MSN loss (with optional Sinkhorn)
│   ├── utils.py            # AverageMeter, warmup-cosine LR / WD schedules
│   └── utils_vit.py        # ViT helpers (drop path, MLP, attention blocks)
│
├── configs/
│   ├── vanilla/            # paper configs (patch15, embed dim 32 / 64 / 128)
│   └── ablations/          # alternative encoders & datasets (HPW1, HSI-11k, etc.)
│
├── scripts/                # CLI entrypoints
│   ├── train.py            # MSN pre-training
│   ├── extract_embeddings.py
│   ├── visualize.py        # t-SNE / UMAP / histograms
│   ├── regression.py       # XGBoost downstream evaluation
│   └── compare_models.py
│
├── preprocessing/          # data preparation pipeline
│   ├── pca_hpw1.py
│   ├── processing_hpw1.py
│   └── notebooks/          # exploratory preprocessing notebooks
│
└── notebooks/              # paper experiments & analyses
    └── experiment_hpw2.ipynb
```

## Installation

```bash
git clone <repo-url> msn-hsi
cd msn-hsi
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Tested on Python 3.10 with CUDA-enabled PyTorch.

## Data

Pre-processed HSI cubes are expected at the path given by `data_root` in each config (default: `./hsi_airborne/pca_0/`). Use the scripts in `preprocessing/` to prepare your own data:

- `pca_hpw1.py` — apply PCA dimensionality reduction to HyperView-1
- `processing_hpw1.py` — crop, mask, and serialize cubes
- `preprocessing/notebooks/tif_to_npy.ipynb` — convert raw GeoTIFF to NumPy

## Quickstart

### Pre-train MSN

```bash
python scripts/train.py --config configs/vanilla/config_p15_d64.yaml
```

Each config controls model size, mask ratio, prototype count, augmentation strength, and dataset path. See `configs/vanilla/` for the main paper variants and `configs/ablations/` for ablation runs.

### Extract embeddings

```bash
python scripts/extract_embeddings.py --model proto15_embed64_encoder_vanilla_mr_75_depth12_nH16
```

### Downstream evaluation

```bash
# t-SNE / UMAP / histograms
python scripts/visualize.py --model <model_name>

# XGBoost regression on soil properties (B, Cu, Fe, Mn, S, Zn)
python scripts/regression.py --model <model_name>

# Aggregate metrics across models
python scripts/compare_models.py
```

Each script also accepts `--all` to iterate over every trained model.

## Configuration

Configs are YAML files mapped to `SimpleNamespace` at runtime. Key fields:

| Field            | Meaning                                         |
| ---------------- | ----------------------------------------------- |
| `encoder_type`   | `vanilla`, `hsi`, or `spec`                     |
| `rand_size`      | full-view input shape `[H, W, C]`               |
| `focal_size`     | focal-view input shape                          |
| `patch_size`     | tokenizer patch shape                           |
| `embed_dim`      | transformer width                               |
| `depth`          | transformer depth                               |
| `mask_ratio`     | fraction of patches masked on the anchor view   |
| `num_prototipos` | number of MSN prototypes                        |
| `use_sinkhorn`   | apply Sinkhorn normalization to target assignments |

## Citation

```bibtex
@misc{msnhsi,
  author = {Alcindo, J.},
  title  = {MSN-HSI: Masked Siamese Networks for Hyperspectral Imagery},
  year   = {2026}
}
```

## License

MIT — see [LICENSE](./LICENSE).
