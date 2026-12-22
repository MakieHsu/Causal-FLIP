# Causal-FLIP · Research code

[Project overview](../README.md) · [Interactive illustration](https://makiehsu.github.io/Causal-FLIP/) · [License](LICENSE)

This directory contains the two-stage PyTorch implementation for *On the Causality of Generative Model Fingerprints: From Source Attribution to Intervention*. It includes training, source attribution, paired editing and post-processing evaluation. The browser demonstration runs independently.

## Where to start

| Task | Entry point |
| --- | --- |
| Training and class splits | [main.py](main.py), [two-stage configuration](configs/paper_protocol.yaml) |
| Fingerprint encoder and losses | [models/fingerprint.py](models/fingerprint.py), [models/losses.py](models/losses.py) |
| Conditional flow and the shared network | [models/flow.py](models/flow.py), [models/networks.py](models/networks.py) |
| Training losses and intervention assignment | [train_protocol.py](train_protocol.py) |
| Training prototypes and the balanced centroid | [utils/protocol.py](utils/protocol.py) |
| Encoder diagnostics | [evaluate_encoder_official.py](evaluate_encoder_official.py) |
| Paired edits and perceptual metrics | [evaluate_counterfactual.py](evaluate_counterfactual.py) |
| Post-processing evaluation | [test_robustness.py](test_robustness.py) |

## Setup

Run the following from a local clone. Use Python 3.11 or 3.12 and a compatible PyTorch and torchvision build. The small protocol tests run on CPU with synthetic inputs and do not download pretrained weights. Full training is designed for a CUDA GPU.

```bash
cd code
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

Training uses the ImageNet-pretrained ResNet-18 from torchvision. Perceptual evaluation also uses LPIPS with VGG and, by default, CLIP ViT-B/32. These libraries can download public dependencies on first use. For offline runs, populate the relevant caches in advance and set `CLIP_MODEL_PATH` to an existing CLIP model directory. Use `--skip_clip` with the counterfactual evaluator to omit that metric.

## Prepare your own images

Supply a flat directory for each class. The default loader accepts PNG, JPEG and JPG files. The real-image filter accepts names starting with `n` followed by digits, such as `n01440764_10026.JPEG`. For another naming convention, set `data.official_real_filter` to `false` in a separate configuration and record the change.

```text
data/
├── biggan/
├── glide/
├── progan/
├── real/
└── sd/
```

The split is stratified by source and saved in the run directory. Keep the same file names and class mapping for evaluation. Use a fresh output directory when changing the dataset or split. Datasets, previously generated images, experiment records and checkpoints are excluded from this release.

## Train and evaluate

```bash
python main.py --config configs/paper_protocol.yaml --data_root ./data --seed 0
```

The default configuration uses 25 epochs per stage. Stage one learns the fingerprint encoder and attribution head with source supervision, crop consistency and CLUB. Stage two freezes the encoders and head and trains the flow. It uses four differentiable steps for the intervention loss and 20 Euler steps for evaluation. The content code and initial noise are shared between each edit and its paired reconstruction.

The following example uses the checkpoint and split from the same run.

```bash
RUN=checkpoints/paper_protocol/seed_0
python evaluate_counterfactual.py \
  --config configs/paper_protocol.yaml --data_root ./data --seed 0 \
  --checkpoint "$RUN/checkpoints/model_final.pth" --split_file "$RUN/split.json" \
  --solver euler --sample_steps 20 --num_samples 100 \
  --out_csv results/edits.csv
```

For all three evaluation scripts, run `SEED=0 bash run_all_evals.sh` from this directory. The wrapper accepts `DATA_ROOT`, `CONFIG`, `CKPT`, `SPLIT` and `OUT_DIR`. The counterfactual evaluator caps inputs per direction. The robustness evaluator uses a pooled cap and divides the manipulation budget across source pairs. Small caps can omit some sources. Inspect class coverage before aggregating.

| Operation | Edit condition | Evaluation |
| --- | --- | --- |
| Fingerprint injection | Target prototype estimated on synthetic training images | Target hit rate |
| Source anonymization | Equal mean of the four synthetic prototypes, excluding the real-image class | Original-source exposure rate |
| Source manipulation | Fingerprint from another synthetic source’s reference image | Target hit rate |

The source manipulation operation retains the legacy name `tampering` in several identifiers and output fields. An edited-image decision alone does not establish exact fingerprint recovery. The optional external verifier accepts `--external_entry module:factory` or a TorchScript checkpoint via `--external_checkpoint`. Provide only trusted code and checkpoints. An external model must use the same class order and input convention. The separate FusionDetect model is not bundled.

## Implementation scope

This release documents the supplied P0 research snapshot. The configuration name `paper_protocol` identifies its two-stage path. Exact reproduction of the manuscript tables has not been verified with this snapshot.

- The spatial encoder pools consecutive scales and applies channel gates. It concatenates the resulting vector with frequency features before projection. The manuscript describes parallel spatial branches and joint self-attention in Eq. (4).
- The CLUB implementation uses all within-batch pairs for the product term. The manuscript describes shuffled pairs. The controlled study with paired synthetic targets in Table V is a separate experiment.
- The legacy joint-training configuration [flow_club.yaml](configs/flow_club.yaml), proxy comparison networks and diagnostic scripts are auxiliary tools. Proxy models do not reproduce published baselines. The optional baseline trainer expects separately supplied architectures in `baselines.models`.
- For portability, this release replaces host-specific launchers with [run.sh](run.sh) and [run_all_evals.sh](run_all_evals.sh). It preserves CSV columns across training stages and resume, fixes external module loading, and stops on unreadable inputs or unavailable backbone weights. A batch with no other synthetic source uses the balanced condition instead of an invalid reference for those samples.

The supplied research code retains its [original copyright notice and CC BY-NC-SA 4.0 terms](LICENSE). For the paper citation, see [citation.bib](../citation.bib).
