"""Focused checks for leakage barriers and portable offset inference."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from build_dataset import to_headline
from expand_dataset import HoldoutIndex
from language_models import ConditionalLM, crossfit
from portable_runtime import tree_margin, portable_logit, portable_sigmoid
from stylometric_features import FEATURE_NAMES, extract


class PipelineTests(unittest.TestCase):
    def test_official_reduction_and_metadata_invariance(self):
        fox = "https://www.foxnews.com/world/some-new-headline-rcna123"
        nbc = "https://www.nbcnews.com/video/some-new-headline-rcna123"
        self.assertEqual(to_headline(fox), to_headline(nbc))
        self.assertEqual(extract(to_headline(fox)), extract(to_headline(nbc)))
        self.assertTrue(50 <= len(FEATURE_NAMES) <= 150)

    def test_near_duplicate_holdout_exclusion(self):
        index = HoldoutIndex(["president addresses nation on new border policy today"])
        self.assertTrue(index.overlaps("president addresses nation on new border policy today"))
        self.assertTrue(index.overlaps("president addresses nation on new border policy"))
        self.assertFalse(index.overlaps("best recipes for a summer dinner party"))

    def test_unseen_language_models_are_finite(self):
        texts = ["fox alpha", "fox beta", "nbc gamma", "nbc delta"]
        labels = np.array([0, 0, 1, 1])
        features = crossfit(texts, labels, folds=2)
        self.assertEqual(features.shape, (4, 18))
        self.assertTrue(np.isfinite(features).all())
        full = ConditionalLM().fit(texts, labels)
        self.assertTrue(np.isfinite(full.transform(["completely unseen phrase"])).all())

    def test_margin_is_added_once(self):
        trees = [{"left": [1, -1, -1], "right": [2, -1, -1],
                  "feature": [0, 0, 0], "condition": [1.0, 0.25, -0.25],
                  "default_left": [1, 0, 0]}]
        base = portable_logit(0.8)
        self.assertAlmostEqual(portable_sigmoid(tree_margin([0.0], trees, base)),
                               portable_sigmoid(base + 0.25))
        self.assertAlmostEqual(portable_sigmoid(tree_margin([2.0], trees, base)),
                               portable_sigmoid(base - 0.25))


if __name__ == "__main__":
    unittest.main()
