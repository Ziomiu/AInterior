from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.models.detection import filter_and_nms_detections, normalize_detected_label
from app.models.geometry import (
    analyze_object_geometry,
    estimate_product_dimensions_cm,
    evaluate_furniture_fit,
)


class DetectionAndGeometryTests(unittest.TestCase):
    def test_normalize_detected_label_maps_furniture_variants(self):
        self.assertEqual(normalize_detected_label("armchair"), "chair")
        self.assertEqual(normalize_detected_label("floor lamp"), "lamp")
        self.assertEqual(normalize_detected_label("coffee table"), "table")
        self.assertEqual(normalize_detected_label("bookshelf"), "shelf")
        self.assertEqual(normalize_detected_label("wardrobe"), "cabinet")
        self.assertEqual(normalize_detected_label("person"), "unknown")

    def test_nms_removes_overlapping_boxes_and_sorts_left_to_right(self):
        dets = [
            {"bbox": (400, 200, 600, 500), "score": 0.85, "raw_label": "floor lamp"},
            {"bbox": (50, 250, 250, 520), "score": 0.90, "raw_label": "armchair"},
            {"bbox": (55, 255, 248, 515), "score": 0.72, "raw_label": "chair"},
            {"bbox": (0, 0, 10, 10), "score": 0.95, "raw_label": "chair"},  # too tiny
        ]
        kept = filter_and_nms_detections(dets, (800, 600))
        self.assertEqual(len(kept), 2)
        self.assertEqual([item["category"] for item in kept], ["chair", "lamp"])

    def test_ikea_dimension_parser_handles_1d_2d_3d_and_priors(self):
        billy = estimate_product_dimensions_cm("BILLY Bookcase - white 80x28x202 cm", "shelf")
        self.assertEqual((billy["width_cm"], billy["depth_cm"], billy["height_cm"]), (80.0, 28.0, 202.0))
        self.assertEqual(billy["source"], "catalog_parsed")

        hauga = estimate_product_dimensions_cm("HAUGA High cabinet with 2 doors - white 70x199 cm", "cabinet")
        self.assertEqual((hauga["width_cm"], hauga["height_cm"]), (70.0, 199.0))

        lack = estimate_product_dimensions_cm("LACK Coffee table - black-brown 90x55 cm", "table")
        self.assertEqual((lack["width_cm"], lack["depth_cm"]), (90.0, 55.0))

        barlast = estimate_product_dimensions_cm("BARLAST Floor lamp - black/white 150 cm", "lamp")
        self.assertEqual(barlast["height_cm"], 150.0)

        sofa = estimate_product_dimensions_cm("EKTORP 3-seat sofa - Mångbyn", "sofa")
        self.assertGreaterEqual(sofa["width_cm"], 200.0)

    def test_depth_clearance_and_fit_check_detect_oversized_wardrobe_and_sofa(self):
        # 600x400 room with an armchair at x=[200..360], y=[180..360]
        mask = np.zeros((400, 600), dtype=np.uint8)
        mask[180:360, 200:360] = 1

        # Depth map: chair at 0.55; foreground obstacles at x < 160 and x > 410 (z=0.85),
        # and low shelf/window overhang above y < 120 (z=0.85)
        depth = np.full((400, 600), 0.35, dtype=np.float32)
        depth[180:360, 200:360] = 0.55
        depth[:, :160] = 0.85
        depth[:, 410:] = 0.85
        depth[:120, :] = 0.85

        geom = analyze_object_geometry(mask, depth, category="chair")
        self.assertTrue(geom["depth_used"])
        self.assertLess(geom["available_cm"]["width_cm"], 140.0)
        self.assertLess(geom["available_cm"]["height_cm"], 140.0)

        # Similar armchair should FIT
        armchair_dims = estimate_product_dimensions_cm("EKENÄSET Armchair", "chair")
        chair_fit = evaluate_furniture_fit(geom, armchair_dims, "EKENÄSET Armchair", "chair")
        self.assertEqual(chair_fit["verdict"], "fits")
        self.assertTrue(chair_fit["fits"])

        # Huge 202 cm bookcase should be flagged TOO_LARGE
        billy_dims = estimate_product_dimensions_cm("BILLY Bookcase - white 80x28x202 cm", "shelf")
        billy_fit = evaluate_furniture_fit(geom, billy_dims, "BILLY Bookcase", "chair")
        self.assertEqual(billy_fit["verdict"], "too_large")
        self.assertFalse(billy_fit["fits"])

        # Wide 218 cm 3-seat sofa should also be flagged TOO_LARGE
        sofa_dims = estimate_product_dimensions_cm("EKTORP 3-seat sofa", "sofa")
        sofa_fit = evaluate_furniture_fit(geom, sofa_dims, "EKTORP 3-seat sofa", "chair")
        self.assertEqual(sofa_fit["verdict"], "too_large")
        self.assertFalse(sofa_fit["fits"])


if __name__ == "__main__":
    unittest.main()
