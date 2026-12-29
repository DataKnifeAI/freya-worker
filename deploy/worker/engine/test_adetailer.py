"""ADetailer param parse, box expand, skip — no torch."""

from __future__ import annotations

import unittest

from adetailer import apply_adetailer, detector_kind, expand_box, parse_adetailer, paste_refined_crop


class ParseAdetailerTests(unittest.TestCase):
    def test_reads_a1111_face_keys(self) -> None:
        got = parse_adetailer(
            {
                "ADetailer model": "face_yolov8n.pt",
                "ADetailer confidence": "0.3",
                "ADetailer denoising strength": "0.4",
                "ADetailer mask blur": "4",
                "ADetailer dilate erode": "4",
                "ADetailer inpaint padding": "32",
                "ADetailer inpaint only masked": "True",
            }
        )
        self.assertEqual(got["model"], "face_yolov8n.pt")
        self.assertAlmostEqual(got["confidence"], 0.3)
        self.assertAlmostEqual(got["denoising"], 0.4)
        self.assertEqual(got["mask_blur"], 4)
        self.assertEqual(got["padding"], 32)
        self.assertTrue(got["only_masked"])

    def test_skips_missing_or_none_model(self) -> None:
        self.assertIsNone(parse_adetailer({}))
        self.assertIsNone(parse_adetailer({"ADetailer model": "None"}))
        self.assertIsNone(parse_adetailer({"ADetailer model": ""}))


class ExpandBoxTests(unittest.TestCase):
    def test_pads_and_clamps_to_image(self) -> None:
        box = expand_box((10, 10, 30, 30), padding=8, width=40, height=40)
        self.assertEqual(box, (2, 2, 38, 38))

    def test_skips_degenerate_box(self) -> None:
        self.assertIsNone(expand_box((10, 10, 10, 10), padding=0, width=40, height=40))



class _Pix:
    def __init__(self, w, h, fill=(0, 0, 0)):
        self.size = (w, h)
        self.px = [[fill] * w for _ in range(h)]

    def copy(self):
        other = _Pix(*self.size)
        other.px = [row[:] for row in self.px]
        return other

    def resize(self, size):
        w, h = size
        fill = self.px[0][0] if self.px and self.px[0] else (0, 0, 0)
        return _Pix(w, h, fill)

    def crop(self, box):
        x1, y1, x2, y2 = box
        w, h = max(1, x2 - x1), max(1, y2 - y1)
        out = _Pix(w, h, (0, 0, 0))
        for j in range(h):
            for i in range(w):
                out.px[j][i] = self.px[y1 + j][x1 + i]
        return out

    def paste(self, crop, xy):
        x, y = xy
        cw, ch = crop.size
        for j in range(ch):
            for i in range(cw):
                self.px[y + j][x + i] = crop.px[j][i]

    def getpixel(self, xy):
        x, y = xy
        return self.px[y][x]


class PasteRefinedCropTests(unittest.TestCase):
    def test_pastes_crop_into_box(self) -> None:
        canvas = _Pix(8, 8, (0, 0, 0))
        crop = _Pix(2, 2, (255, 0, 0))
        out = paste_refined_crop(canvas, crop, (3, 3, 5, 5))
        self.assertEqual(out.getpixel((3, 3)), (255, 0, 0))
        self.assertEqual(out.getpixel((0, 0)), (0, 0, 0))


class ApplyAdetailerTests(unittest.TestCase):
    def test_refines_each_detected_box(self) -> None:
        canvas = _Pix(8, 8, (0, 0, 0))
        params = parse_adetailer({"ADetailer model": "face_yolov8n.pt", "ADetailer inpaint padding": "0"})
        calls = []

        def detect(image, p):
            return [(2, 2, 4, 4)]

        def refine(crop, p):
            calls.append(crop.size)
            return _Pix(crop.size[0], crop.size[1], (1, 2, 3))

        out, n = apply_adetailer(canvas, params, detect, refine)
        self.assertEqual(n, 1)
        self.assertEqual(calls, [(2, 2)])
        self.assertEqual(out.getpixel((2, 2)), (1, 2, 3))


class DetectorKindTests(unittest.TestCase):
    def test_yolo_filename_is_yolo(self) -> None:
        self.assertEqual(detector_kind("face_yolov8n.pt"), "yolo")

    def test_other_names_are_haar(self) -> None:
        self.assertEqual(detector_kind("mediapipe_face_full"), "haar")


class DetectFacesContractTests(unittest.TestCase):
    def test_missing_yolo_weights_do_not_haar_fallback(self) -> None:
        calls = []

        def fake_yolo(image, params):
            calls.append("yolo")
            return None

        def fake_haar(image, params):
            calls.append("haar")
            return [(1, 1, 2, 2)]

        import adetailer as m
        orig_y, orig_h = m._detect_faces_yolo, m._detect_faces_haar
        m._detect_faces_yolo, m._detect_faces_haar = fake_yolo, fake_haar
        try:
            boxes = m.detect_faces(object(), {"model": "face_yolov8n.pt"})
        finally:
            m._detect_faces_yolo, m._detect_faces_haar = orig_y, orig_h
        self.assertEqual(boxes, [])
        self.assertEqual(calls, ["yolo"])

    def test_haar_min_neighbors_follows_confidence(self) -> None:
        import adetailer as m
        self.assertEqual(m.haar_min_neighbors(0.3), 4)
        self.assertGreater(m.haar_min_neighbors(0.8), m.haar_min_neighbors(0.3))


if __name__ == "__main__":
    unittest.main()
