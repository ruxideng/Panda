# Panda

[AAAI 2026] Panda: Test-Time Adaptation with Negative Data Augmentation. Ruxi Deng, Wenxuan Bao, Tianxin Wei, Jingrui He

[[Paper]](https://ojs.aaai.org/index.php/AAAI/article/view/37353)
[[Arxiv]](https://arxiv.org/abs/2511.10481)

Panda cuts the images of a test batch into patches and recombines them into a few *negative augmentations*, which keep the
corruption but lose the object. Subtracting their mean embedding from the image embeddings reduces the prediction bias
caused by the corruption. Panda only changes the forward pass, so it can be combined with most test-time adaptation (TTA)
methods, at less than 10% extra running time.

## Log

- 2025/12/14: Core code of Panda
- 2026/12/29: Datasets, configs, scripts, and embedding caching

## Key packages

```
torch          2.0.1
torchvision    0.15.2
clip           1.0
einops
```

`clip` is the [official implementation](https://github.com/openai/CLIP).

## Datasets

1. Download data from the [corruption benchmark](https://github.com/hendrycks/robustness) (CIFAR-10-C, CIFAR-100-C, and
   ImageNet-C) and extract them.
2. Download `classnames.txt` from [this link](https://drive.google.com/file/d/1-61f_ol79pViBFDG_IDlUQSwoLcn2XXF/view).
3. The directory structure should look like

```
${data_root}/corruption
│
├── CIFAR-10-C
│   ├── brightness.npy
│   ├── ...
│   ├── pixelate.npy
│   └── labels.npy
│
├── CIFAR-100-C
│   ├── brightness.npy
│   ├── ...
│   ├── pixelate.npy
│   └── labels.npy
│
└── ImageNet-C
    ├── brightness
    │   ├── 1
    │   ├── ...
    │   └── 5
    │       ├── n01440764
    │       │   ├── ILSVRC2012_val_00000293.JPEG
    │       │   ├── ...
    │       │   └── ILSVRC2012_val_00048969.JPEG
    │       ├── ...
    │       └── n07579787
    ├── ...
    ├── pixelate
    └── classnames.txt
```

The default `${data_root}` is `~/data`. Use `--data_root` to change it.

For ImageNet-C, we use the 5,000 images per corruption selected by
[RobustBench](https://github.com/RobustBench/robustbench) (`--dataset ImageNetC5K`).

## Experiments

We combine Panda with CLIP, Tent, ETA, SAR, DeYO, DMN-ZS, BAT, TPT, TPS, and Zero. The hyperparameters of each method are in
`cfg/${dataset}/${algo}.yaml`, where `beta` is the offset ratio of Panda.

To run CLIP, Tent, ETA, SAR, DeYO, DMN-ZS, and BAT:

```shell
cd ./shell
bash run_panda.sh          # baseline + Panda
bash run_panda.sh default  # baseline only
```

TPT, TPS, and Zero use 63 AugMix views for each test image. Cache the embeddings of these views first, then run the
experiments:

```shell
cd ./shell
bash cache_emb.sh
bash run_panda_pda.sh          # baseline + Panda
bash run_panda_pda.sh default  # baseline only
```

The cache is saved to `${data_root}/corruption_cache`. In half precision, it takes about 10 GB for each of CIFAR-10-C and
CIFAR-100-C, and 5 GB for ImageNet-C. Each file is loaded into memory as a whole.

The accuracy on each corruption type is saved to `./log`.

## Citation

```bibtex
@inproceedings{deng2026panda,
  title     = {Panda: Test-Time Adaptation with Negative Data Augmentation},
  author    = {Deng, Ruxi and Bao, Wenxuan and Wei, Tianxin and He, Jingrui},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  volume    = {40},
  number    = {5},
  pages     = {3551--3559},
  year      = {2026}
}
```
