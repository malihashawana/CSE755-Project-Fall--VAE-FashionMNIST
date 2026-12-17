"""Integration checks on the official training split only."""

import unittest

import torch

from src.data import train_val_loaders


class DataPipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train, cls.val = train_val_loaders()

    def test_split_covers_training_data_once(self):
        train = self.train.dataset
        val = self.val.dataset
        self.assertIs(train.dataset, val.dataset)
        self.assertTrue(train.dataset.train)
        self.assertEqual((len(train), len(val)), (55_000, 5_000))
        self.assertEqual(sorted(train.indices + val.indices), list(range(60_000)))

    def test_seed_controls_split_and_training_order(self):
        train, val = train_val_loaders(seed=1002)
        self.assertEqual(val.dataset.indices, self.val.dataset.indices)
        self.assertEqual(train.dataset.indices, self.train.dataset.indices)
        order = list(self.train.sampler)
        self.assertEqual(order, list(train.sampler))
        self.assertNotEqual(order, list(self.train.sampler))
        _, other_val = train_val_loaders(seed=1003)
        self.assertNotEqual(set(val.dataset.indices), set(other_val.dataset.indices))

    def test_validation_batch_matches_original_pixels_and_labels(self):
        images, labels = next(iter(self.val))
        subset = self.val.dataset
        indices = subset.indices[:128]
        self.assertEqual(tuple(images.shape), (128, 1, 28, 28))
        self.assertEqual(images.dtype, torch.float32)
        expected = subset.dataset.data[indices].float() / 255
        torch.testing.assert_close(images[:, 0], expected)
        torch.testing.assert_close(labels, subset.dataset.targets[indices])
