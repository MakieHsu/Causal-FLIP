"""Release checks with temporary files and synthetic tensors only."""
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import torch
from PIL import Image

from main import SeedLogger
from models.networks import ContentEncoder
from train_protocol import _assign_interventions
from utils.dataset import GenImageDataset
from utils.external_validator import _load_entry
from utils.protocol import OFFICIAL_MODELS, real_index, synthetic_indices


class ReleaseTests(TestCase):
    def test_metrics_survive_stage_changes_and_resume(self):
        with TemporaryDirectory() as folder:
            log = SeedLogger(folder)
            try:
                log.log_metrics(1, {"stage": 1, "loss_cls": 3})
                log.log_metrics(2, {"stage": 2, "loss_pix": 4, "n_tamp": 1})
            finally:
                log.close()
            resumed = SeedLogger(folder)
            try:
                resumed.log_metrics(3, {"stage": 2, "loss_pix": 2})
            finally:
                resumed.close()
            with (Path(folder) / "metrics.csv").open(newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual([row["epoch"] for row in rows], ["1", "2", "3"])
            self.assertEqual([row["loss_pix"] for row in rows], ["", "4", "2"])
            self.assertEqual(rows[0]["loss_cls"], "3")
            self.assertEqual(rows[1]["n_tamp"], "1")

    def test_two_stage_cpu_smoke(self):
        """One synthetic batch. A small network and local initialization avoid downloads."""
        from torchvision.models import resnet18
        from torch.utils.data import TensorDataset
        from utils.config_utils import load_config
        from utils.protocol import build_model_from_config, compute_class_prototypes
        from utils.protocol import anonymization_centroid, official_generate
        from train_protocol import train_one_epoch_stage1, train_one_epoch_stage2

        torch.manual_seed(1)
        config = load_config(str(Path(__file__).resolve().parents[1] / "configs/paper_protocol.yaml"))
        config["flow"].update(image_size=64, base_ch=8)
        cpu = torch.device("cpu")
        with patch("models.networks.resnet18", return_value=resnet18(weights=None)):
            model = build_model_from_config(config, 5, cpu)
        x = torch.rand(5, 3, 64, 64)
        y = torch.arange(5)
        encoder = torch.optim.Adam(list(model.E_f.parameters()) + list(model.D_fp.parameters()))
        club = torch.optim.Adam(model.club.parameters())
        generator = torch.optim.Adam(model.G.parameters())
        first = train_one_epoch_stage1([(x, y)], model, encoder, club, cpu, config["loss_weights"])
        self.assertGreater(first["loss_cls"], 0)
        means = compute_class_prototypes(model, TensorDataset(x, y), cpu, 5)
        center = anonymization_centroid(means, OFFICIAL_MODELS)
        second = train_one_epoch_stage2(
            [(x, y)], model, generator, cpu, config["loss_weights"], means,
            center, real_index(OFFICIAL_MODELS), OFFICIAL_MODELS, cf_sample_steps=2,
            micro_batch=2, amp=None
        )
        self.assertGreater(second["loss_G_total"], 0)
        self.assertFalse(any(p.requires_grad for p in model.E_f.parameters()))
        model.eval()
        with torch.no_grad():
            content = model.E_c(x[:1])
            noise = torch.randn_like(x[:1])
            out = official_generate(model, content, center[None], noise, steps=20)
        self.assertEqual(out.shape, x[:1].shape)
        self.assertTrue(torch.isfinite(out).all().item())

    def test_missing_backbone_does_not_silently_change_the_experiment(self):
        with patch("models.networks.resnet18", side_effect=OSError("offline")):
            with self.assertRaises(OSError):
                ContentEncoder()

    def test_external_module_lookup(self):
        self.assertIs(_load_entry("torch.nn:Identity"), torch.nn.Identity)

    def test_corrupt_image_cannot_substitute_a_different_split(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            Image.new("RGB", (8, 8)).save(root / "valid.png")
            samples = [(str(root / "bad.png"), 0), (str(root / "valid.png"), 1)]
            dataset = GenImageDataset(folder, OFFICIAL_MODELS, samples=samples)
            with self.assertRaisesRegex(OSError, "bad.png"):
                dataset[0]

    def test_no_different_synthetic_reference(self):
        syn = synthetic_indices(OFFICIAL_MODELS)
        real = real_index(OFFICIAL_MODELS)
        labels = torch.tensor([syn[0], syn[0], real])
        centroid = torch.tensor([2.0])
        codes, targets, mask, ops = _assign_interventions(
            labels, torch.ones(3, 1), {i: torch.tensor([float(i)]) for i in syn},
            centroid, real, syn
        )
        self.assertEqual(ops.tolist(), [2, 2, 1])
        self.assertEqual(mask.tolist(), [0, 0, 1])
        self.assertEqual(targets[:2].tolist(), [-1, -1])
        torch.testing.assert_close(codes[:2], centroid.expand(2, 1))
