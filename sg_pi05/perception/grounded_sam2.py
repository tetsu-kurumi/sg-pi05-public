"""GroundedSAM2 wrapper for instance segmentation with CLIP region features.

Combines GroundingDINO (text-prompted object detection) with SAM2
(segmentation) and CLIP ViT-B/32 (region feature extraction) into a
single detection pipeline for scene graph construction.

This module runs offline on V100 GPUs during the scene graph construction
phase. It is NOT used during training (scene graphs are pre-cached).
"""

from __future__ import annotations

import dataclasses
import logging
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

logger = logging.getLogger(__name__)

# Common tabletop objects used as base vocabulary for GroundingDINO.
_BASE_VOCAB: list[str] = [
    "bowl",
    "cup",
    "plate",
    "bottle",
    "block",
    "box",
    "mug",
    "can",
    "lid",
    "drawer",
    "cabinet",
    "shelf",
]

# CLIP ViT-B/32 normalization constants.
_CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
_CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


@dataclasses.dataclass
class Detection:
    """A single detected object instance.

    Attributes:
        mask: (H, W) boolean mask of the detected region.
        bbox_xyxy: (4,) bounding box in [x1, y1, x2, y2] pixel coordinates.
        confidence: Detection confidence score from GroundingDINO.
        label: Text label matched by GroundingDINO.
        clip_embedding: (512,) L2-normalized CLIP ViT-B/32 feature vector.
    """

    mask: np.ndarray
    bbox_xyxy: np.ndarray
    confidence: float
    label: str
    clip_embedding: torch.Tensor


class GroundedSAM2Detector:
    """GroundingDINO + SAM2 + CLIP pipeline for instance segmentation.

    Models are lazy-loaded on first ``detect()`` call so that the module can
    be imported without a GPU present.

    Usage::

        detector = GroundedSAM2Detector(
            gdino_config="path/to/config.py",
            gdino_checkpoint="path/to/weights.pth",
            sam2_config="path/to/sam2_config.yaml",
            sam2_checkpoint="path/to/sam2.pth",
        )
        detections = detector.detect(image, "bottle . bowl . cup")
    """

    def __init__(
        self,
        gdino_config: str,
        gdino_checkpoint: str,
        sam2_config: str,
        sam2_checkpoint: str,
        clip_model_name: str = "ViT-B/32",
        conf_threshold: float = 0.35,
        text_threshold: float = 0.25,
        device: str = "cuda",
    ) -> None:
        self.gdino_config = gdino_config
        self.gdino_checkpoint = gdino_checkpoint
        self.sam2_config = sam2_config
        self.sam2_checkpoint = sam2_checkpoint
        self.clip_model_name = clip_model_name
        self.conf_threshold = conf_threshold
        self.text_threshold = text_threshold
        self.device = device

        # Models are loaded lazily on first detect() call.
        self._models_loaded = False
        self.gdino_model: Any = None
        self.sam2_predictor: Any = None
        self.clip_model: Any = None
        self.clip_preprocess: Any = None

    # ------------------------------------------------------------------
    # Lazy model loading
    # ------------------------------------------------------------------

    def _ensure_models_loaded(self) -> None:
        """Load all three models if not already loaded."""
        if self._models_loaded:
            return

        logger.info("Loading GroundingDINO from %s", self.gdino_checkpoint)
        from groundingdino.util.inference import load_model  # type: ignore[import-untyped]

        self.gdino_model = load_model(self.gdino_config, self.gdino_checkpoint, device=self.device)

        logger.info("Loading SAM2 from %s", self.sam2_checkpoint)
        from sam2.build_sam import build_sam2  # type: ignore[import-untyped]
        from sam2.sam2_image_predictor import SAM2ImagePredictor  # type: ignore[import-untyped]

        sam2_model = build_sam2(self.sam2_config, self.sam2_checkpoint, device=self.device)
        self.sam2_predictor = SAM2ImagePredictor(sam2_model)

        logger.info("Loading CLIP %s", self.clip_model_name)
        import clip  # type: ignore[import-untyped]

        self.clip_model, self.clip_preprocess = clip.load(self.clip_model_name, device=self.device)

        self._models_loaded = True
        logger.info("All perception models loaded on %s", self.device)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @torch.no_grad()
    def detect(self, image: np.ndarray, text_prompt: str) -> list[Detection]:
        """Run full detection pipeline on a single RGB image.

        Args:
            image: (H, W, 3) uint8 numpy array.
            text_prompt: Dot-separated vocabulary, e.g. ``"bottle . bowl . cup"``.

        Returns:
            List of Detection objects, sorted by confidence descending.
        """
        self._ensure_models_loaded()

        h, w = image.shape[:2]

        # 1. GroundingDINO detection.
        boxes_cxcywh_norm, logits, phrases = self._run_grounding_dino(image, text_prompt)

        if len(logits) == 0:
            return []

        # 2. Filter by confidence threshold.
        keep = logits >= self.conf_threshold
        boxes_cxcywh_norm = boxes_cxcywh_norm[keep]
        logits = logits[keep]
        phrases = [p for p, k in zip(phrases, keep.tolist()) if k]

        if len(logits) == 0:
            return []

        # 3. Convert from cxcywh normalised to xyxy pixel coordinates.
        boxes_xyxy = self._cxcywh_norm_to_xyxy_pixel(boxes_cxcywh_norm, w, h)

        # 4. SAM2 segmentation.
        masks = self._run_sam2(image, boxes_xyxy)

        # 5. CLIP region features.
        clip_features = self.compute_clip_embeddings(image, list(masks), list(boxes_xyxy))

        # 6. Build Detection objects.
        detections: list[Detection] = []
        for i in range(len(logits)):
            det = Detection(
                mask=masks[i],
                bbox_xyxy=boxes_xyxy[i] if isinstance(boxes_xyxy[i], np.ndarray) else boxes_xyxy[i].cpu().numpy(),
                confidence=float(logits[i]),
                label=phrases[i],
                clip_embedding=clip_features[i],
            )
            detections.append(det)

        # Sort descending by confidence.
        detections.sort(key=lambda d: d.confidence, reverse=True)
        return detections

    @torch.no_grad()
    def compute_clip_embeddings(
        self,
        image: np.ndarray,
        masks: list[np.ndarray],
        boxes: list[np.ndarray],
    ) -> torch.Tensor:
        """Extract CLIP ViT-B/32 region features via crop-and-resize.

        For each detection, crops the region from the image using the bounding
        box, masks the background to zero, resizes to 224x224, and encodes
        with CLIP.

        Args:
            image: (H, W, 3) uint8 numpy array.
            masks: List of (H, W) boolean masks.
            boxes: List of (4,) xyxy bounding boxes (pixel coordinates).

        Returns:
            (N, 512) float32 L2-normalized CLIP features.
        """
        if len(masks) == 0:
            return torch.zeros(0, 512, dtype=torch.float32, device=self.device)

        crops: list[torch.Tensor] = []
        for mask, box in zip(masks, boxes):
            x1, y1, x2, y2 = int(box[0]), int(box[1]), int(box[2]), int(box[3])
            # Clamp to image bounds.
            x1, y1 = max(x1, 0), max(y1, 0)
            x2, y2 = min(x2, image.shape[1]), min(y2, image.shape[0])

            crop = image[y1:y2, x1:x2].copy()
            crop_mask = mask[y1:y2, x1:x2]
            # Zero out background.
            crop[~crop_mask] = 0

            # Convert to float tensor (C, H, W) in [0, 1].
            crop_t = torch.from_numpy(crop).float().permute(2, 0, 1) / 255.0
            # Resize to 224x224.
            crop_t = F.interpolate(crop_t.unsqueeze(0), size=(224, 224), mode="bilinear", align_corners=False)[0]

            # Apply CLIP normalisation.
            mean = torch.tensor(_CLIP_MEAN, device=crop_t.device).view(3, 1, 1)
            std = torch.tensor(_CLIP_STD, device=crop_t.device).view(3, 1, 1)
            crop_t = (crop_t - mean) / std

            crops.append(crop_t)

        batch = torch.stack(crops, dim=0).to(self.device)
        features = self.clip_model.encode_image(batch)  # (N, 512)
        features = features.float()
        features = F.normalize(features, p=2, dim=-1)
        return features

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _run_grounding_dino(
        self,
        image: np.ndarray,
        text_prompt: str,
    ) -> tuple[torch.Tensor, torch.Tensor, list[str]]:
        """Run GroundingDINO detection.

        Args:
            image: (H, W, 3) uint8 numpy array.
            text_prompt: Dot-separated vocabulary string.

        Returns:
            Tuple of (boxes_cxcywh_norm, logits, phrases) where boxes are
            centre-x/y/w/h normalised to [0, 1], logits are confidence
            scores, and phrases are matched text labels.
        """
        import groundingdino.datasets.transforms as T  # type: ignore[import-untyped]
        from groundingdino.util.inference import predict  # type: ignore[import-untyped]
        from PIL import Image

        # GroundingDINO expects a transformed PIL image.
        pil_image = Image.fromarray(image)
        transform = T.Compose(
            [
                T.RandomResize([800], max_size=1333),
                T.ToTensor(),
                T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ]
        )
        image_tensor, _ = transform(pil_image, None)

        boxes, logits, phrases = predict(
            model=self.gdino_model,
            image=image_tensor,
            caption=text_prompt,
            box_threshold=self.conf_threshold,
            text_threshold=self.text_threshold,
            device=self.device,
        )
        return boxes, logits, phrases

    def _run_sam2(self, image: np.ndarray, boxes_xyxy: np.ndarray) -> np.ndarray:
        """Run SAM2 segmentation from box prompts.

        Args:
            image: (H, W, 3) uint8 numpy array.
            boxes_xyxy: (N, 4) bounding boxes in xyxy pixel coordinates.

        Returns:
            (N, H, W) boolean masks.
        """
        self.sam2_predictor.set_image(image)

        if isinstance(boxes_xyxy, torch.Tensor):
            input_boxes = boxes_xyxy.cpu().numpy()
        else:
            input_boxes = np.asarray(boxes_xyxy)

        all_masks: list[np.ndarray] = []
        for box in input_boxes:
            masks_pred, _, _ = self.sam2_predictor.predict(
                box=box,
                multimask_output=False,
            )
            # masks_pred shape: (1, H, W) -- take the single mask.
            all_masks.append(masks_pred[0].astype(bool))

        return np.stack(all_masks, axis=0)

    def _build_vocabulary(
        self,
        instruction: str,
        base_vocab: list[str] | None = None,
    ) -> str:
        """Build dot-separated vocabulary from instruction nouns + base vocab.

        Extracts candidate nouns from the instruction via simple heuristics
        (falls back to spaCy if available) and combines them with a base
        vocabulary of common tabletop objects.

        Args:
            instruction: Natural-language instruction, e.g.
                ``"pick up the red bowl and place it near the blue cup"``.
            base_vocab: Override for the default base vocabulary list.

        Returns:
            Dot-separated text prompt for GroundingDINO,
            e.g. ``"bowl . cup . plate . bottle . ..."``.
        """
        vocab = set(base_vocab or _BASE_VOCAB)

        # Try spaCy for robust noun extraction; fall back to heuristics.
        try:
            import spacy  # type: ignore[import-untyped]

            try:
                nlp = spacy.load("en_core_web_sm")
            except OSError:
                nlp = None
        except ImportError:
            nlp = None

        if nlp is not None:
            doc = nlp(instruction)
            for token in doc:
                if token.pos_ in ("NOUN", "PROPN") and len(token.text) > 1:
                    vocab.add(token.text.lower())
        else:
            # Simple heuristic: split by whitespace, strip punctuation, keep
            # words that are not common stop-words and longer than 2 chars.
            _stop = {
                "the",
                "a",
                "an",
                "and",
                "or",
                "to",
                "in",
                "on",
                "at",
                "of",
                "it",
                "is",
                "up",
                "near",
                "next",
                "left",
                "right",
                "above",
                "below",
                "behind",
                "front",
                "between",
                "from",
                "into",
                "with",
                "pick",
                "place",
                "put",
                "move",
                "push",
                "pull",
                "slide",
                "grasp",
                "grab",
                "drop",
                "lift",
                "hold",
                "red",
                "blue",
                "green",
                "yellow",
                "white",
                "black",
                "small",
                "large",
                "big",
            }
            for word in instruction.lower().split():
                word = word.strip(".,;:!?\"'()[]")
                if word and word not in _stop and len(word) > 2:
                    vocab.add(word)

        sorted_vocab = sorted(vocab)
        return " . ".join(sorted_vocab)

    # ------------------------------------------------------------------
    # Coordinate utilities
    # ------------------------------------------------------------------

    @staticmethod
    def _cxcywh_norm_to_xyxy_pixel(
        boxes_cxcywh: torch.Tensor,
        width: int,
        height: int,
    ) -> np.ndarray:
        """Convert normalised centre-x/y/w/h boxes to pixel xyxy format.

        Args:
            boxes_cxcywh: (N, 4) tensor with values in [0, 1].
            width: Image width in pixels.
            height: Image height in pixels.

        Returns:
            (N, 4) numpy array of [x1, y1, x2, y2] in pixel coordinates.
        """
        boxes = boxes_cxcywh.clone()
        # cx, cy, w, h -> x1, y1, x2, y2
        boxes[:, 0] = (boxes_cxcywh[:, 0] - boxes_cxcywh[:, 2] / 2) * width
        boxes[:, 1] = (boxes_cxcywh[:, 1] - boxes_cxcywh[:, 3] / 2) * height
        boxes[:, 2] = (boxes_cxcywh[:, 0] + boxes_cxcywh[:, 2] / 2) * width
        boxes[:, 3] = (boxes_cxcywh[:, 1] + boxes_cxcywh[:, 3] / 2) * height
        return boxes.cpu().numpy()
