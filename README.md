# LiRA in PyTorch for malware image datasets

This is a fork of [orientino/lira-pytorch](https://github.com/orientino/lira-pytorch), a PyTorch implementation of the Likelihood Ratio Attack (LiRA) from Carlini et al., [*Membership Inference Attacks From First Principles*](https://arxiv.org/abs/2112.03570) (IEEE S&P 2022). The attack code, the CIFAR-10 setup and the CIFAR-10 figures come from upstream.

I adapted it to two malware image datasets, MalImg and MalNet, as part of an undergraduate research project on membership inference in federated malware classifiers at Koç University (June–November 2026, supervisor Asst. Prof. Emre Gürsoy).

## What I changed

- **Datasets.** `train.py`, `inference.py` and `score.py` take `--dataset {cifar10,malimg,malnet}` and an optional `--dataset_path`. MalImg and MalNet are read with `ImageFolder`, and the number of classes is taken from the data instead of being fixed at 10.
- **Data loading.** `dataset_utils.py` resolves every dataset under `data/` and downloads MalNet (`malnet_resized_32x256`, from Google Drive via `gdown`) on first use.
- **Pipeline.** `run.sh` is one script for all three datasets: it prepares the data, trains the shadow models, then runs inference, scoring and plotting.
- **Outputs.** Results are saved per dataset (`exp/<dataset>/`, `fprtpr_<dataset>.png`).
- **Environment.** `env.yml` moved to Python 3.10, added `gdown`, and pins `setuptools` to avoid a `pkg_resources` error. Training falls back to CPU when neither CUDA nor MPS is available.

The `federated-learning` branch adds FedAvg shadow training (`train.py --federated`, `run_federated.sh`).

## Setup

```bash
conda env create -f env.yml
conda activate lira_env
```

`env.yml` is set up for Apple Silicon. On an NVIDIA machine, add the `nvidia` channel and `pytorch-cuda=11.8` as noted in the file.

Data locations:

| Dataset  | Folder                         | How to get it |
|----------|--------------------------------|---------------|
| CIFAR-10 | `data/cifar`                   | downloaded by torchvision |
| MalImg   | `data/malimg/train`, `data/malimg/test` | place it yourself, one folder per malware family |
| MalNet   | `data/malnet_resized_32x256`   | downloaded on first run |

## Running

Set `DATASET` (`cifar10`, `malimg` or `malnet`), `EPOCHS`, `N_SHADOWS` and `N_QUERIES` at the top of `run.sh`, then:

```bash
./run.sh
```

The steps can also be run one by one, for example for MalImg:

```bash
python train.py --dataset malimg --epochs 100 --shadow_id 0 --n_shadows 16   # repeat for shadow_id 0..15
python inference.py --dataset malimg --n_queries 2
python score.py --dataset malimg
python plot.py --dataset malimg
```

Each shadow model is saved in `exp/<dataset>/<shadow_id>/` (`model.pt`, `keep.npy`, then `logits.npy` and `scores.npy`). `plot.py` prints AUC, accuracy and TPR at 0.1% FPR for each attack variant and saves the log-scale ROC curve as `fprtpr_<dataset>.png`.

## Results

ResNet18, 16 shadow models. AUC values are in the legends.

On MalNet the online LiRA attack reaches an AUC of 0.724; on MalImg it stays close to chance (0.555).

**MalImg** (100 epochs, images resized to 32×32; the code now resizes MalImg to 224×224):

![MalImg ROC](figures/fprtpr_resnet18_malimg.png)

**MalNet** (`malnet_resized_32x256` resized to 32×32, 50 epochs, 2 queries):

![MalNet ROC](figures/fprtpr_malnet.png)

The CIFAR-10 figures in `figures/` (`fprtpr_resnet18.png`, `fprtpr_wideresnet.png`) are from upstream.

The MalImg and MalNet transforms have no random augmentation, so the queries in `inference.py` are identical; `--n_queries` only adds augmentation for CIFAR-10.

## License

Apache 2.0, as in upstream.
