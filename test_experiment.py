import json
import unittest
from pathlib import Path

import torch
from experiment import images, network


class Trial(unittest.TestCase):
    def test_background_only(self):
        a, y = images(32, 17, "matched")
        b, z = images(32, 17, "reversed")
        self.assertTrue(torch.equal(y, z))
        self.assertEqual(int(y.sum()), 16)
        delta = (a - b).abs()
        self.assertTrue(torch.allclose(delta[:, :, 0, 0], torch.full((32, 1), 0.46)))
        self.assertEqual(delta[:, :, 12, 12].max().item(), 0)

    def test_forward(self):
        x, _ = images(4, 3, "randomised")
        self.assertEqual(network()(x).shape, (4, 2))

    def test_recorded_metrics(self):
        results = json.loads(Path("results.json").read_text())["training"]
        for model in results.values():
            for run in model["runs"].values():
                for split in run.values():
                    (a, b), (c, d) = split["confusion"]
                    self.assertEqual(a + b + c + d, 512)
                    self.assertEqual((a + d) / 512, split["accuracy"])
