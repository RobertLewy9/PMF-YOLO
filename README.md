# PMF-YOLO

An interface-compatible backbone replacement for underwater marine-debris perception in autonomous marine operations.

PMF-YOLO replaces only the internal body of the P4/16 C3k2 stage of YOLO11n with a Pooled Multi-scale Fusion (PMF) block, leaving the outer stage projections, neck, detection heads, loss and training pipeline unchanged. Over five seeds, it improves held-out test mAP50-95 by +1.43 pp on SeaClear and +1.19 pp on TrashCan while using 1.0% fewer parameters and 1.5% fewer Conv/Linear MACs.

## Contents

- `pmf_variants.py` - the PMF block and its reviewer-response variants (full-only, 4x4-only, 8x8-only, alpha-initialization, padding/activation controls, same-position alternatives, and placement variants). Importing this module registers the custom classes in the Ultralytics model parser.
- `make_model_yamls.py` - generates the model YAML by editing only backbone layer index 6 (P4/16) of the official YOLO11 YAML.
- `split_lists/` - exact image-level train/validation/test split file-name lists for SeaClear and TrashCan-1.0.

## Requirements

- Python 3.8+
- PyTorch 2.1.2+cu118
- Ultralytics 8.3.0

## Usage

1. Import `pmf_variants.py` before building a model so that the custom classes are registered.
2. Generate the model YAML with `make_model_yamls.py` (or use a pre-generated PMF YAML).
3. Train with the controlled recipe used in the paper:
   - COCO-pretrained initialization, 300 epochs (patience 50), batch size 64, 640x640 input, AMP enabled.
   - SGD: lr0 0.01, lrf 0.01, momentum 0.9, weight decay 5e-4.
   - Seeds 42-46 for the main YOLO11n vs PMF-YOLO comparison; seeds 42-44 for the ablations.
4. Use `split_lists/` to reproduce the exact fixed image-level partition (train/validation/test file names).

## Data

- SeaClear (publicly available from its original provider).
- TrashCan-1.0 (publicly available from its original provider).

The datasets are not redistributed here; download them from their original providers.

## Note

Trained weights/checkpoints are not included in this repository.
