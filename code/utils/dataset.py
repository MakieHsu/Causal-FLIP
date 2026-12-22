import os
import random
import torch
import numpy as np
from PIL import Image, ImageFile
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from sklearn.cluster import KMeans, MiniBatchKMeans
from sklearn.mixture import GaussianMixture

ImageFile.LOAD_TRUNCATED_IMAGES = True


def _safe_open_rgb(path: str) -> Image.Image:
    img = Image.open(path)
    return img.convert("RGB")


class GenImageDataset(Dataset):
    def __init__(
        self,
        root,
        models,
        size=256,
        return_content_label=False,
        num_content_classes=10,
        clustering_method='kmeans',
        sort_files=True,
        official_real_filter=False,
        samples=None,
    ):
        self.samples = []
        self.models = models
        self.return_content_label = return_content_label
        self.num_content_classes = num_content_classes
        self.num_content = num_content_classes
        self.clustering_method = clustering_method.lower()
        self.sort_files = bool(sort_files)
        self.official_real_filter = bool(official_real_filter)
        self.root = root

        if samples is not None:
            self.samples = [(os.path.normpath(p), int(y)) for p, y in samples]
            if self.sort_files:
                self.samples.sort(key=lambda t: t[0])
        else:
            from utils.protocol import collect_samples
            self.samples, self.dropped_real_extras = collect_samples(
                root, models, official_real_filter=self.official_real_filter
            )
            if self.sort_files:
                self.samples.sort(key=lambda t: t[0])

        self.tf = transforms.Compose([
            transforms.Resize((size, size)),
            transforms.ToTensor()
        ])

        self.content_labels = {}
        if self.return_content_label and len(self.samples) > 0:
            self._generate_content_labels(root)

    def _generate_content_labels(self, root):
        # Check cache
        cache_name = f"content_labels_{self.clustering_method}_k{self.num_content_classes}.pt"
        cache_path = os.path.join(root, cache_name)

        if os.path.exists(cache_path):
            print(f"Loading cached content labels from {cache_path}")
            try:
                self.content_labels = torch.load(cache_path)
                if len(self.content_labels) == len(self.samples):
                    return
                print("Cache size mismatch, regenerating...")
            except Exception as e:
                print(f"Error loading cache: {e}, regenerating...")

        print(f"Generating content labels via ResNet18 + {self.clustering_method.upper()}...")
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        try:
            resnet = models.resnet18(pretrained=True).to(device)
            resnet.fc = torch.nn.Identity() # Remove classification head
            resnet.eval()
        except Exception as e:
            print(f"Failed to load ResNet: {e}. Falling back to random labels.")
            for path, _ in self.samples:
                self.content_labels[path] = random.randint(0, self.num_content_classes - 1)
            return

        tf_res = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

        features = []

        class PathDataset(Dataset):
            def __init__(self, samples, transform):
                self.samples = samples
                self.transform = transform
            def __len__(self): return len(self.samples)
            def __getitem__(self, i):
                for _ in range(10):
                    path, _ = self.samples[i]
                    try:
                        img = _safe_open_rgb(path)
                        return self.transform(img)
                    except Exception:
                        i = random.randint(0, len(self.samples) - 1)
                img = Image.new("RGB", (224, 224), (0, 0, 0))
                return self.transform(img)

        temp_loader = DataLoader(
            PathDataset(self.samples, tf_res),
            batch_size=32,
            num_workers=4,
            shuffle=False
        )

        print("Extracting features...")
        with torch.no_grad():
            for x in temp_loader:
                x = x.to(device)
                feat = resnet(x)
                features.append(feat.cpu().numpy())

        if len(features) > 0:
            features = np.concatenate(features, axis=0)
            print(f"Clustering {features.shape[0]} images into {self.num_content_classes} classes using {self.clustering_method}...")

            if self.clustering_method == 'kmeans':
                model = KMeans(n_clusters=self.num_content_classes, random_state=42, n_init=10)
                labels = model.fit_predict(features)
            elif self.clustering_method == 'gmm':
                model = GaussianMixture(n_components=self.num_content_classes, random_state=42)
                labels = model.fit_predict(features)
            elif self.clustering_method == 'minibatch_kmeans':
                model = MiniBatchKMeans(n_clusters=self.num_content_classes, random_state=42, n_init=10)
                labels = model.fit_predict(features)
            else:
                model = KMeans(n_clusters=self.num_content_classes, random_state=42, n_init=10)
                labels = model.fit_predict(features)

            for i, (path, _) in enumerate(self.samples):
                self.content_labels[path] = int(labels[i])

            torch.save(self.content_labels, cache_path)
            print("Content labels generated and cached.")
        else:
            print("No features extracted.")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        # Never substitute another image, which could cross a persisted split.
        path, model_label = self.samples[idx]
        try:
            x = self.tf(_safe_open_rgb(path))
        except OSError as exc:
            raise OSError(f"Cannot read image {path}") from exc

        if self.return_content_label:
            if path in self.content_labels:
                content_label = self.content_labels[path]
            else:
                content_label = random.randint(0, self.num_content_classes - 1)
            return x, model_label, content_label

        return x, model_label
