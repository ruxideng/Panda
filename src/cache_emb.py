"""
Cache the CLIP image embeddings of AugMix views.

TPT, TPS, and Zero use positive data augmentation: each test image is augmented 63 times with AugMix, giving 64 views
together with the original image. The embeddings of these views do not change during adaptation, so we compute them once.

Output: ${data_root}/corruption_cache/${dataset}/${model}.pkl, a list with one (features, labels) tuple per corruption,
where features has shape (num_samples, 64, feat_dim). It is loaded by main.py with "--tta_mode cache".
"""
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import transforms

import clip
import numpy as np
import random
import argparse
import os
from tqdm import tqdm

from datasets import get_dataset_class
from datasets.augmix import AugMixAugmenter
from utils import pickle_save


@torch.no_grad()
def encode_image(clip_model, dataset, args):
    all_features, all_labels = [], []

    # Do not shuffle: the order must match the image dataset
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    for views, labels in tqdm(dataloader):
        views = torch.stack(views, dim=1)  # batch_size * num_views * 3 * 224 * 224
        batch_size, num_views = views.shape[:2]

        features = clip_model.encode_image(views.flatten(0, 1).to(args.device))
        features = F.normalize(features, dim=1).cpu()

        all_features.append(features.view(batch_size, num_views, -1))
        all_labels.append(labels)

    return torch.cat(all_features, dim=0), torch.cat(all_labels, dim=0)


def main(args):
    print("Loading model...")
    clip_model, preprocess = clip.load(args.model, device=args.device)
    clip_model.eval()

    base_transform = transforms.Compose(preprocess.transforms[:3])  # resize, center crop, to rgb
    preprocess = transforms.Compose(preprocess.transforms[3:])  # to tensor, normalize
    transform = AugMixAugmenter(base_transform, preprocess, n_views=args.n_views, augmix=True)

    print("Loading datasets...")
    datasets = get_dataset_class(args.dataset)(root=args.data_root, transform=transform)

    cache = []
    for i in range(len(datasets)):
        print(f"Encoding {datasets.environments[i]}...")
        cache.append(encode_image(clip_model, datasets[i], args))

    pickle_save(cache, args.save_to, mode='wb')
    print(f"Saved embeddings to {args.save_to}")


def args_parser():
    parser = argparse.ArgumentParser()

    parser.add_argument('--dataset', type=str, default='CIFAR10C')

    parser.add_argument('--data_root', type=str, default='~/data')

    parser.add_argument('--model', type=str, default='ViT-B/32',
                        help='model name, a version of CLIP listed by clip.available_models()')

    parser.add_argument('--n_views', type=int, default=63,
                        help='number of AugMix views for each image, not including the original image')

    parser.add_argument('--batch_size', type=int, default=4,
                        help='number of images in each mini-batch, each image has (n_views + 1) views')

    parser.add_argument('--num_workers', type=int, default=0,
                        help='number of workers for dataloader')

    parser.add_argument('--num_threads', type=int, default=4,
                        help='Number of threads')

    parser.add_argument('--seed', type=int, default=0)

    parser.add_argument('--cuda', action='store_true', default=False,
                        help='whether use cuda')

    args = parser.parse_args()

    args.data_root = os.path.expanduser(args.data_root)

    args.device = torch.device('cuda') if torch.cuda.is_available() and args.cuda else torch.device('cpu')

    args.save_to = os.path.join(args.data_root, 'corruption_cache', args.dataset,
                                f"{args.model.replace('/', '-')}.pkl")

    return args


def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)


if __name__ == '__main__':
    args = args_parser()
    setup_seed(args.seed)
    torch.set_num_threads(args.num_threads)
    main(args)
