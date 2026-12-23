"""Exercise optimizer updates on CPU without fetching a pretrained model."""

import unittest
from unittest.mock import patch

import torch
from torch.utils.data import DataLoader

from miniblackpearl.config import Config
from miniblackpearl.training import _train_epoch


def squared_error(model, batch, cfg):
    return (model.weight - batch["labels"]).square().mean()


class TrainingTests(unittest.TestCase):
    def test_uneven_batches_and_mid_epoch_resume(self):
        # Seven examples make windows of four and three. In the second window,
        # the final example must count once, just like the first two.
        labels = torch.tensor([0.1, 0.2, 0.1, 0.2, 0.1, 0.1, 0.4])
        batches = DataLoader([{"labels": value} for value in labels], batch_size=2)
        config = Config(batch=2, accum=2)

        def train(initial_weight, start_batch):
            model = torch.nn.Linear(1, 1, bias=False)
            torch.nn.init.constant_(model.weight, initial_weight)
            optimizer = torch.optim.SGD(model.parameters(), lr=0.5)
            scheduler = torch.optim.lr_scheduler.ConstantLR(optimizer, factor=1.0)
            with patch("miniblackpearl.training._batch_loss", squared_error):
                updates = _train_epoch(
                    model, batches, optimizer, scheduler, config, start_batch
                )
                return [(index, count, model.weight.item()) for index, count in updates]

        first, last = train(initial_weight=0.0, start_batch=0)
        self.assertEqual(first[:2], (2, 4))
        self.assertEqual(last[:2], (4, 3))
        # At this learning rate a squared-error step lands on the window mean.
        self.assertAlmostEqual(first[2], labels[:4].mean().item())
        self.assertAlmostEqual(last[2], labels[4:].mean().item())
        self.assertEqual(train(initial_weight=first[2], start_batch=first[0]), [last])
