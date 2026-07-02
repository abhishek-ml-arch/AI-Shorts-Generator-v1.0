"""Text Detector — detects and extracts all visible text from video frames.

Supports multiple OCR backends:
    - EasyOCR (GPU-accelerated, best accuracy)
    - PaddleOCR (fast, good for CJK)
    - Tesseract (CPU fallback, widely available)

Features:
    - Text region detection with bounding boxes
    - Confidence scoring per detection
    - Text tracking across frames (avoid re-OCR)
    - Region classification (top/bottom/center/overlay)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


class OCRBackend(str, Enum):
    """Supported OCR backends."""
    EASYOCR = "easyocr"
    PADDLEOCR = "paddleocr"
    TESSERACT = "tesseract"
    NONE = "none"  # Detection only, no recognition


@dataclass
class TextRegion:
    """A detected text region in a frame."""
    bbox: Tuple[float, float, float, float]  # x, y, w, h (normalized 0-1)
    text: str = ""
    confidence: float = 0.0
    language: str = ""
    position: str = ""  # top, bottom, center, left, right
    region_type: str = ""  # scoreboard, subtitle, lower_third, watermark, overlay


@dataclass
class TextDetection:
    """All text detected in a single frame."""
    timestamp: float = 0.0
    regions: List[TextRegion] = field(default_factory=list)
    full_text: str = ""  # All text concatenated
    has_scoreboard: bool = False
    has_subtitle: bool = False
    has_lower_third: bool = False
    has_watermark: bool = False


class TextDetector:
    """Detects and extracts text from video frames.

    Supports multiple backends with automatic fallback:
        1. EasyOCR (preferred, GPU-accelerated)
        2. PaddleOCR (alternative)
        3. Tesseract (fallback)

    Text regions are tracked across frames to avoid redundant OCR.

    Usage:
        detector = TextDetector(backend="easyocr", languages=["en"])
        detections = detector.detect_batch(frames, timestamps)
    """

    def __init__(
        self,
        backend: str = "easyocr",
        languages: Optional[List[str]] = None,
        use_gpu: bool = True,
        confidence_threshold: float = 0.3,
    ) -> None:
        self._backend_name = backend.lower()
        self._languages = languages or ["en"]
        self._use_gpu = use_gpu
        self._confidence_threshold = confidence_threshold
        self._reader: Optional[Any] = None
        self._initialized = False

    def _ensure_initialized(self) -> bool:
        """Lazy-initialize the OCR backend."""
        if self._initialized:
            return self._reader is not None

        self._initialized = True

        if self._backend_name == OCRBackend.EASYOCR:
            self._reader = self._init_easyocr()
        elif self._backend_name == OCRBackend.PADDLEOCR:
            self._reader = self._init_paddleocr()
        elif self._backend_name == OCRBackend.TESSERACT:
            self._reader = self._init_tesseract()

        if self._reader is None:
            # Try fallbacks
            if self._backend_name != OCRBackend.EASYOCR:
                self._reader = self._init_easyocr()
            if self._reader is None and self._backend_name != OCRBackend.TESSERACT:
                self._reader = self._init_tesseract()

        return self._reader is not None

    def _init_easyocr(self) -> Optional[Any]:
        """Initialize EasyOCR reader."""
        try:
            import easyocr
            reader = easyocr.Reader(
                self._languages,
                gpu=self._use_gpu,
                verbose=False,
            )
            logger.info("OCR backend: EasyOCR (gpu=%s)", self._use_gpu)
            return ("easyocr", reader)
        except ImportError:
            logger.debug("EasyOCR not available")
            return None
        except Exception as e:
            logger.warning("EasyOCR init failed: %s", e)
            return None

    def _init_paddleocr(self) -> Optional[Any]:
        """Initialize PaddleOCR."""
        try:
            from paddleocr import PaddleOCR
            reader = PaddleOCR(
                use_angle_cls=True,
                lang="en",
                use_gpu=self._use_gpu,
                show_log=False,
            )
            logger.info("OCR backend: PaddleOCR (gpu=%s)", self._use_gpu)
            return ("paddleocr", reader)
        except ImportError:
            logger.debug("PaddleOCR not available")
            return None
        except Exception as e:
            logger.warning("PaddleOCR init failed: %s", e)
            return None

    def _init_tesseract(self) -> Optional[Any]:
        """Initialize Tesseract OCR."""
        try:
            import pytesseract
            # Test that tesseract binary is available
            pytesseract.get_tesseract_version()
            logger.info("OCR backend: Tesseract")
            return ("tesseract", pytesseract)
        except ImportError:
            logger.debug("pytesseract not available")
            return None
        except Exception as e:
            logger.warning("Tesseract init failed: %s", e)
            return None

    def detect(self, image: np.ndarray, timestamp: float = 0.0) -> TextDetection:
        """Detect text in a single frame.

        Args:
            image: BGR numpy array.
            timestamp: Frame timestamp in seconds.

        Returns:
            TextDetection with all found text regions.
        """
        if not self._ensure_initialized():
            return TextDetection(timestamp=timestamp)

        backend_name, reader = self._reader
        regions: List[TextRegion] = []

        if backend_name == "easyocr":
            regions = self._detect_easyocr(image, reader)
        elif backend_name == "paddleocr":
            regions = self._detect_paddleocr(image, reader)
        elif backend_name == "tesseract":
            regions = self._detect_tesseract(image, reader)

        # Classify region positions
        h_img, w_img = image.shape[:2]
        for region in regions:
            region.position = self._classify_position(region.bbox, h_img, w_img)
            region.region_type = self._classify_region_type(region)

        # Build detection result
        full_text = " ".join(r.text for r in regions if r.text)
        has_scoreboard = any(r.region_type == "scoreboard" for r in regions)
        has_subtitle = any(r.region_type == "subtitle" for r in regions)
        has_lower_third = any(r.region_type == "lower_third" for r in regions)
        has_watermark = any(r.region_type == "watermark" for r in regions)

        return TextDetection(
            timestamp=timestamp,
            regions=regions,
            full_text=full_text,
            has_scoreboard=has_scoreboard,
            has_subtitle=has_subtitle,
            has_lower_third=has_lower_third,
            has_watermark=has_watermark,
        )

    def detect_batch(
        self,
        images: List[np.ndarray],
        timestamps: List[float],
    ) -> List[TextDetection]:
        """Detect text in multiple frames.

        Args:
            images: List of BGR numpy arrays.
            timestamps: Corresponding timestamps.

        Returns:
            List of TextDetection results.
        """
        results: List[TextDetection] = []
        for img, ts in zip(images, timestamps):
            try:
                result = self.detect(img, ts)
                results.append(result)
            except Exception as e:
                logger.warning("OCR failed at %.1fs: %s", ts, e)
                results.append(TextDetection(timestamp=ts))
        return results

    # -----------------------------------------------------------------
    # Backend-specific detection
    # -----------------------------------------------------------------

    def _detect_easyocr(self, image: np.ndarray, reader: Any) -> List[TextRegion]:
        """Run EasyOCR detection."""
        import cv2

        h_img, w_img = image.shape[:2]
        # EasyOCR expects RGB
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        results = reader.readtext(rgb, paragraph=False)
        regions: List[TextRegion] = []

        for (bbox_pts, text, conf) in results:
            if conf < self._confidence_threshold:
                continue
            # bbox_pts is [[x1,y1],[x2,y2],[x3,y3],[x4,y4]]
            xs = [p[0] for p in bbox_pts]
            ys = [p[1] for p in bbox_pts]
            x = min(xs) / w_img
            y = min(ys) / h_img
            w = (max(xs) - min(xs)) / w_img
            h = (max(ys) - min(ys)) / h_img

            regions.append(TextRegion(
                bbox=(x, y, w, h),
                text=text.strip(),
                confidence=float(conf),
            ))

        return regions

    def _detect_paddleocr(self, image: np.ndarray, reader: Any) -> List[TextRegion]:
        """Run PaddleOCR detection."""
        h_img, w_img = image.shape[:2]

        result = reader.ocr(image, cls=True)
        regions: List[TextRegion] = []

        if not result or not result[0]:
            return regions

        for line in result[0]:
            bbox_pts, (text, conf) = line
            if conf < self._confidence_threshold:
                continue

            xs = [p[0] for p in bbox_pts]
            ys = [p[1] for p in bbox_pts]
            x = min(xs) / w_img
            y = min(ys) / h_img
            w = (max(xs) - min(xs)) / w_img
            h = (max(ys) - min(ys)) / h_img

            regions.append(TextRegion(
                bbox=(x, y, w, h),
                text=text.strip(),
                confidence=float(conf),
            ))

        return regions

    def _detect_tesseract(self, image: np.ndarray, reader: Any) -> List[TextRegion]:
        """Run Tesseract OCR detection."""
        import cv2

        h_img, w_img = image.shape[:2]
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        data = reader.image_to_data(gray, output_type=reader.Output.DICT)
        regions: List[TextRegion] = []

        n_boxes = len(data["text"])
        for i in range(n_boxes):
            text = data["text"][i].strip()
            conf = float(data["conf"][i]) / 100.0
            if not text or conf < self._confidence_threshold:
                continue

            x = data["left"][i] / w_img
            y = data["top"][i] / h_img
            w = data["width"][i] / w_img
            h = data["height"][i] / h_img

            regions.append(TextRegion(
                bbox=(x, y, w, h),
                text=text,
                confidence=conf,
            ))

        return regions

    # -----------------------------------------------------------------
    # Region classification
    # -----------------------------------------------------------------

    @staticmethod
    def _classify_position(
        bbox: Tuple[float, float, float, float],
        h_img: int,
        w_img: int,
    ) -> str:
        """Classify text position in frame."""
        x, y, w, h = bbox
        center_y = y + h / 2

        if center_y < 0.15:
            return "top"
        elif center_y > 0.85:
            return "bottom"
        elif center_y > 0.7:
            return "lower"
        elif x < 0.15 and w < 0.3:
            return "left"
        elif x > 0.7:
            return "right"
        return "center"

    @staticmethod
    def _classify_region_type(region: TextRegion) -> str:
        """Classify the type of text region based on position and content."""
        pos = region.position
        text = region.text.lower()
        bbox = region.bbox
        _, _, w, h = bbox

        # Scoreboard: top area, contains numbers/scores
        if pos == "top" and (
            any(c.isdigit() for c in text)
            or "-" in text
            or ":" in text
        ):
            return "scoreboard"

        # Subtitle: bottom area, wider text
        if pos in ("bottom", "lower") and w > 0.4:
            return "subtitle"

        # Lower third: lower portion, medium width
        if pos == "lower" and 0.2 < w < 0.6:
            return "lower_third"

        # Watermark: corners, small, low contrast typically
        if (
            (region.bbox[0] < 0.1 or region.bbox[0] > 0.8)
            and (region.bbox[1] < 0.1 or region.bbox[1] > 0.85)
            and w < 0.2 and h < 0.1
        ):
            return "watermark"

        return "overlay"
