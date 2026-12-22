"""CPU checks for the two-stage protocol. No files or pretrained weights needed."""

import os
import unittest
from unittest.mock import patch

import torch
from torch import nn
from torch.utils.data import Subset, TensorDataset

from models.flow import ConditionalFlowMatcher
from train_protocol import _assign_interventions
from utils.protocol import (
    OFFICIAL_MODELS,
    anonymization_centroid,
    compute_class_prototypes,
    real_index,
    stratified_split,
    synthetic_indices,
)


class ProtocolTests(unittest.TestCase):
    def test_stratified_split(self):
        samples = [
            (os.path.join("data", name, f"{j}.jpg"), i)
            for i, name in enumerate(OFFICIAL_MODELS)
            for j in range(10)
        ]
        split = stratified_split(samples, "data", OFFICIAL_MODELS, seed=7)
        self.assertEqual(split, stratified_split(samples[::-1], "data", OFFICIAL_MODELS, seed=7))
        train, test = set(split["train"]), set(split["test"])
        self.assertTrue(train.isdisjoint(test))
        self.assertEqual(train | test, {f"{name}/{j}.jpg" for name in OFFICIAL_MODELS for j in range(10)})
        for name in OFFICIAL_MODELS:
            self.assertEqual(sum(p.startswith(name + "/") for p in train), 8)
            self.assertEqual(sum(p.startswith(name + "/") for p in test), 2)

    def test_training_prototypes_and_balanced_centroid(self):
        model = nn.Module()
        model.E_f = nn.Identity()
        # Unequal source sizes, a large real value, and a held-out outlier.
        codes = torch.tensor([0., 2., 3., 5., 999., 7., 5000.]).unsqueeze(1)
        data = TensorDataset(codes, torch.tensor([0, 0, 1, 2, 3, 4, 0]))
        train = Subset(data, range(6))
        means = compute_class_prototypes(model, train, torch.device("cpu"), 5, batch_size=2)
        for label, expected in {0: 1., 1: 3., 2: 5., 4: 7.}.items():
            torch.testing.assert_close(means[label], torch.tensor([expected]))
        centroid = anonymization_centroid(means, OFFICIAL_MODELS)
        torch.testing.assert_close(centroid, torch.tensor([4.]))

    def test_intervention_conditions_and_target_mask(self):
        labels = torch.arange(5)
        real = real_index(OFFICIAL_MODELS)
        synthetic = synthetic_indices(OFFICIAL_MODELS)
        refs = torch.arange(10, dtype=torch.float32).reshape(5, 2)
        means = {i: refs[i] + 100 for i in synthetic}
        centroid = anonymization_centroid(means, OFFICIAL_MODELS)
        codes, targets, mask, ops = _assign_interventions(
            labels, refs, means, centroid, real, synthetic
        )
        self.assertEqual(sorted(ops.tolist()), [1, 2, 2, 3, 3])
        self.assertEqual(ops[real].item(), 1)
        for i, op in enumerate(ops.tolist()):
            target = targets[i].item()
            self.assertEqual(mask[i].item(), float(op != 2))
            if op == 2:
                self.assertEqual(target, -1)
                torch.testing.assert_close(codes[i], centroid)
            else:
                self.assertIn(target, synthetic)
                self.assertNotEqual(target, i)
                expected = means[target] if op == 1 else refs[target]
                torch.testing.assert_close(codes[i], expected)

    def test_euler_uses_given_noise_and_twenty_left_endpoints(self):
        times = []
        content, fingerprint = torch.zeros(1, 1, 1, 1), torch.zeros(1, 2)

        def velocity(x, t, zc, zf):
            self.assertIs(zc, content)
            self.assertIs(zf, fingerprint)
            times.append(t.item())
            return torch.ones_like(x) * (t.item() / 20)

        with patch("models.flow.ConditionalEpsUNet", return_value=velocity):
            flow = ConditionalFlowMatcher(num_timesteps=21)
        noise = torch.full((1, 3, 2, 2), 0.125)
        result = flow.sample(content, fingerprint, steps=20, xi_obs=noise, solver="euler")
        torch.testing.assert_close(torch.tensor(times), torch.arange(20, dtype=torch.float32))
        # Integral of v(t) = t by left Euler is 19/40, plus initial noise.
        torch.testing.assert_close(result, torch.full_like(noise, 0.600))


if __name__ == "__main__":
    unittest.main()
