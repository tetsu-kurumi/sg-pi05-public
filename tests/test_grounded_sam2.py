"""Tests for GroundedSAM2 detector (mock-based, no GPU required)."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch

from sg_pi05.perception.grounded_sam2 import Detection, GroundedSAM2Detector


class TestDetection:
    """Tests for the Detection dataclass."""

    def test_detection_fields(self) -> None:
        """All Detection fields should be stored and accessible."""
        det = Detection(
            mask=np.ones((480, 640), dtype=bool),
            bbox_xyxy=np.array([10, 20, 100, 200]),
            confidence=0.95,
            label="bowl",
            clip_embedding=torch.randn(512),
        )
        assert det.mask.shape == (480, 640)
        assert det.bbox_xyxy.shape == (4,)
        assert det.confidence == 0.95
        assert det.label == "bowl"
        assert det.clip_embedding.shape == (512,)

    def test_detection_stores_arbitrary_shapes(self) -> None:
        """Detection should work with different image resolutions."""
        det = Detection(
            mask=np.zeros((720, 1280), dtype=bool),
            bbox_xyxy=np.array([0, 0, 1280, 720]),
            confidence=0.42,
            label="cup",
            clip_embedding=torch.zeros(512),
        )
        assert det.mask.shape == (720, 1280)
        assert det.label == "cup"


class TestGroundedSAM2Detector:
    """Tests for the detector pipeline."""

    @staticmethod
    def _make_detector(**kwargs: object) -> GroundedSAM2Detector:
        """Create a detector instance without loading real models."""
        detector = GroundedSAM2Detector.__new__(GroundedSAM2Detector)
        detector.gdino_config = "fake_config.py"
        detector.gdino_checkpoint = "fake_weights.pth"
        detector.sam2_config = "fake_sam2.yaml"
        detector.sam2_checkpoint = "fake_sam2.pth"
        detector.clip_model_name = "ViT-B/32"
        detector.conf_threshold = kwargs.get("conf_threshold", 0.35)
        detector.text_threshold = 0.25
        detector.device = "cpu"
        detector._models_loaded = True
        detector.gdino_model = MagicMock()
        detector.sam2_predictor = MagicMock()
        detector.clip_model = MagicMock()
        detector.clip_preprocess = MagicMock()
        return detector

    def test_confidence_filtering(self) -> None:
        """Detections below conf_threshold should be filtered out."""
        detector = self._make_detector(conf_threshold=0.5)

        h, w = 480, 640
        image = np.random.randint(0, 255, (h, w, 3), dtype=np.uint8)

        # GroundingDINO returns 3 detections: confidences 0.9, 0.4, 0.7
        # Only 0.9 and 0.7 pass the 0.5 threshold.
        boxes_cxcywh = torch.tensor(
            [
                [0.3, 0.3, 0.1, 0.1],
                [0.5, 0.5, 0.2, 0.2],
                [0.7, 0.7, 0.15, 0.15],
            ]
        )
        logits = torch.tensor([0.9, 0.4, 0.7])
        phrases = ["bowl", "cup", "plate"]

        detector._run_grounding_dino = MagicMock(return_value=(boxes_cxcywh, logits, phrases))
        detector._run_sam2 = MagicMock(return_value=np.ones((2, h, w), dtype=bool))

        # CLIP returns (N, 512) normalised features.
        fake_clip_out = torch.randn(2, 512)
        fake_clip_out = torch.nn.functional.normalize(fake_clip_out, p=2, dim=-1)
        detector.compute_clip_embeddings = MagicMock(return_value=fake_clip_out)

        detections = detector.detect(image, "bowl . cup . plate")

        assert len(detections) == 2
        assert all(d.confidence >= 0.5 for d in detections)
        # Cup (0.4) should have been filtered out.
        labels = {d.label for d in detections}
        assert "cup" not in labels

    def test_clip_embedding_shape_and_normalization(self) -> None:
        """CLIP embeddings should be (N, 512) and L2-normalized."""
        detector = self._make_detector()

        h, w = 100, 100
        image = np.random.randint(0, 255, (h, w, 3), dtype=np.uint8)

        masks = [np.ones((h, w), dtype=bool), np.ones((h, w), dtype=bool)]
        boxes = [np.array([10, 10, 90, 90]), np.array([5, 5, 50, 50])]

        # Mock CLIP to return something that looks like real embeddings.
        raw_features = torch.randn(2, 512)
        detector.clip_model.encode_image = MagicMock(return_value=raw_features)

        features = detector.compute_clip_embeddings(image, masks, boxes)

        assert features.shape == (2, 512)
        assert features.dtype == torch.float32
        # Check L2 normalisation: each row should have unit norm.
        norms = features.norm(p=2, dim=-1)
        np.testing.assert_allclose(norms.numpy(), np.ones(2), atol=1e-5)

    def test_clip_embedding_empty_input(self) -> None:
        """Empty mask/box lists should return an empty (0, 512) tensor."""
        detector = self._make_detector()
        image = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
        features = detector.compute_clip_embeddings(image, [], [])
        assert features.shape == (0, 512)

    def test_vocabulary_building(self) -> None:
        """Vocabulary should combine base vocab with instruction nouns."""
        detector = self._make_detector()
        vocab = detector._build_vocabulary("pick up the red bowl and place it near the blue cup")
        assert "bowl" in vocab
        assert "cup" in vocab
        # Should be dot-separated.
        assert " . " in vocab

    def test_vocabulary_building_includes_base(self) -> None:
        """Base vocabulary items should always be present."""
        detector = self._make_detector()
        vocab = detector._build_vocabulary("move the widget to the gizmo")
        # Base vocab items should be present.
        assert "plate" in vocab
        assert "bottle" in vocab

    def test_vocabulary_building_custom_base(self) -> None:
        """A custom base vocab should replace the default one."""
        detector = self._make_detector()
        vocab = detector._build_vocabulary("pick up the bowl", base_vocab=["apple", "banana"])
        assert "apple" in vocab
        assert "banana" in vocab
        # Default base items should NOT be present (unless also in instruction).
        assert "plate" not in vocab

    def test_detect_returns_sorted_by_confidence(self) -> None:
        """Detections should be returned in descending confidence order."""
        detector = self._make_detector(conf_threshold=0.1)

        h, w = 200, 300
        image = np.random.randint(0, 255, (h, w, 3), dtype=np.uint8)

        # 4 detections with shuffled confidences.
        boxes_cxcywh = torch.tensor(
            [
                [0.2, 0.2, 0.1, 0.1],
                [0.4, 0.4, 0.1, 0.1],
                [0.6, 0.6, 0.1, 0.1],
                [0.8, 0.8, 0.1, 0.1],
            ]
        )
        logits = torch.tensor([0.3, 0.9, 0.5, 0.7])
        phrases = ["a", "b", "c", "d"]

        detector._run_grounding_dino = MagicMock(return_value=(boxes_cxcywh, logits, phrases))
        detector._run_sam2 = MagicMock(return_value=np.ones((4, h, w), dtype=bool))

        fake_clip_out = torch.nn.functional.normalize(torch.randn(4, 512), p=2, dim=-1)
        detector.compute_clip_embeddings = MagicMock(return_value=fake_clip_out)

        detections = detector.detect(image, "a . b . c . d")

        assert len(detections) == 4
        confidences = [d.confidence for d in detections]
        assert confidences == sorted(confidences, reverse=True)
        # Highest confidence should be "b" at 0.9.
        assert detections[0].label == "b"

    def test_detect_returns_empty_on_no_detections(self) -> None:
        """When GroundingDINO finds nothing, detect() returns an empty list."""
        detector = self._make_detector()
        image = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)

        detector._run_grounding_dino = MagicMock(
            return_value=(torch.zeros(0, 4), torch.tensor([]), [])
        )

        detections = detector.detect(image, "bowl . cup")
        assert detections == []

    def test_cxcywh_to_xyxy_conversion(self) -> None:
        """Normalised cxcywh should convert correctly to pixel xyxy."""
        # Box centred at (0.5, 0.5) with width=0.4, height=0.6
        # on a 100x200 (WxH) image.
        boxes = torch.tensor([[0.5, 0.5, 0.4, 0.6]])
        result = GroundedSAM2Detector._cxcywh_norm_to_xyxy_pixel(boxes, width=100, height=200)

        expected = np.array([[30.0, 40.0, 70.0, 160.0]])
        np.testing.assert_allclose(result, expected, atol=1e-4)

    def test_lazy_loading_flag(self) -> None:
        """Models should not be loaded at construction time."""
        with (
            patch("sg_pi05.perception.grounded_sam2.GroundedSAM2Detector._ensure_models_loaded"),
        ):
            detector = GroundedSAM2Detector(
                gdino_config="c",
                gdino_checkpoint="w",
                sam2_config="sc",
                sam2_checkpoint="sw",
                device="cpu",
            )
            assert detector._models_loaded is False
            assert detector.gdino_model is None
            assert detector.sam2_predictor is None
            assert detector.clip_model is None
