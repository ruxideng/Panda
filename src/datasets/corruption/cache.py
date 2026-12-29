from torch.utils.data import TensorDataset
from utils import pickle_load


class CachedFeatLabelDataset:

    def __init__(self, data_file):
        self.datasets = []

        datasets = pickle_load(data_file)

        for feat, label in datasets:
            dataset = TensorDataset(feat, label)
            self.datasets.append(dataset)

    def __getitem__(self, idx):
        return self.datasets[idx]

    def __len__(self):
        return len(self.datasets)


class ImageFeatDataset:

    def __init__(self, image_dataset, feat_dataset):
        assert len(image_dataset) == len(feat_dataset)

        self.image_dataset = image_dataset
        self.feat_dataset = feat_dataset

    def __getitem__(self, idx):
        return self.image_dataset[idx][0], self.feat_dataset[idx][0], self.feat_dataset[idx][1]

    def __len__(self):
        return len(self.image_dataset)


class MultipleImageFeatDataset:

    def __init__(self, image_datasets, feat_datasets):
        assert len(image_datasets) == len(feat_datasets)

        self.datasets = [ImageFeatDataset(image_dataset, feat_dataset) for (image_dataset, feat_dataset) in
                         zip(image_datasets, feat_datasets)]

        self.environments = image_datasets.environments
        self.num_classes = image_datasets.num_classes
        self.classes = image_datasets.classes

    def __getitem__(self, idx):
        return self.datasets[idx]

    def __len__(self):
        return len(self.datasets)
