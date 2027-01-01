import unittest
import numpy as np
from PIL import Image

from utils.flux2 import (
    FLUX2_CLIP,
    FLUX2_UNET,
    FLUX2_VAE,
    blend_context_replacement,
    build_flux2_edit_workflow,
    build_flux2_txt2img_workflow,
    build_furniture_replace_prompt,
    composite_masked_replacement,
    compute_context_crop,
    describe_mask_location,
    fit_flux2_dimensions,
    round_to_16,
)


class Flux2UtilsTests(unittest.TestCase):
    def test_round_to_16_and_fit_dimensions(self):
        self.assertEqual(round_to_16(515), 512)
        self.assertEqual(round_to_16(10), 64)
        self.assertEqual(round_to_16(2048), 1024)
        self.assertEqual(fit_flux2_dimensions(1600, 1200, max_side=768), (768, 576))

    def test_txt2img_workflow_uses_official_flux2_klein_nodes(self):
        wf = build_flux2_txt2img_workflow("modern living room", 1024, 768, seed=123)
        self.assertEqual(wf["1"]["inputs"]["unet_name"], FLUX2_UNET)
        self.assertEqual(wf["2"]["inputs"]["clip_name"], FLUX2_CLIP)
        self.assertEqual(wf["2"]["inputs"]["type"], "flux2")
        self.assertEqual(wf["3"]["inputs"]["vae_name"], FLUX2_VAE)
        self.assertEqual(wf["6"]["inputs"]["width"], 1024)
        self.assertEqual(wf["6"]["inputs"]["height"], 768)
        self.assertEqual(wf["7"]["inputs"]["steps"], 4)
        self.assertEqual(wf["10"]["inputs"]["noise_seed"], 123)

    def test_edit_workflow_supports_single_and_multi_reference(self):
        wf_prompt = build_flux2_edit_workflow("room.png", "replace chair", 768, 768, seed=7)
        self.assertEqual(wf_prompt["9"]["inputs"]["positive"], ["22", 0])
        self.assertNotIn("30", wf_prompt)

        wf_ref = build_flux2_edit_workflow("room.png", "replace chair", 768, 768, seed=7, ref_image_name="ref.png")
        self.assertEqual(wf_ref["30"]["inputs"]["image"], "ref.png")
        self.assertEqual(wf_ref["9"]["inputs"]["positive"], ["32", 0])
        self.assertEqual(wf_ref["9"]["inputs"]["negative"], ["33", 0])

    def test_context_crop_and_spatial_description(self):
        mask = Image.new("L", (1000, 800), 0)
        for x in range(100, 300):
            for y in range(450, 700):
                mask.putpixel((x, y), 255)
        crop = compute_context_crop((1000, 800), mask, expand=2.2)
        self.assertEqual(crop[0], 0)
        self.assertLess(crop[2], 1000)
        self.assertGreater(crop[2] - crop[0], 400)

        full_loc = describe_mask_location((1000, 800), mask)
        self.assertEqual(full_loc, "in the left foreground")
        crop_mask = mask.crop(crop)
        crop_loc = describe_mask_location((crop[2] - crop[0], crop[3] - crop[1]), crop_mask)
        self.assertIn("in the ", crop_loc)

    def test_furniture_prompt_includes_metadata_and_category(self):
        prompt = build_furniture_replace_prompt(
            mode="reference",
            location="in the left foreground",
            target_category="chair",
            user_prompt="angle slightly right",
            product_meta={"name": "STRANDMON Wing chair", "color": "beige/brown", "material": "fabric"},
        )
        self.assertIn("the chair located in the left foreground", prompt)
        self.assertIn("STRANDMON Wing chair (beige/brown, fabric)", prompt)
        self.assertIn("angle slightly right", prompt)

    def test_furniture_prompt_supports_erased_plate_and_scale_guidance(self):
        prompt = build_furniture_replace_prompt(
            mode="reference",
            location="in the center midground",
            target_category="chair",
            product_meta={"name": "EKENÄSET Armchair"},
            scale_guidance="Render at ~78 cm wide and ~88 cm tall.",
            erased_plate=True,
        )
        self.assertIn("into the open cleared floor area", prompt)
        self.assertIn("Render at ~78 cm wide and ~88 cm tall.", prompt)

    def test_blend_context_preserves_background_and_taller_silhouette(self):
        orig = Image.new("RGB", (200, 200), (20, 30, 40))
        mask = Image.new("L", (200, 200), 0)
        for x in range(70, 130):
            for y in range(100, 160):
                mask.putpixel((x, y), 255)

        crop_box = (20, 20, 180, 190)
        gen_crop = Image.new("RGB", (160, 170), (20, 30, 40))
        # Paint a taller chair inside the crop (extends 15px above the original SAM mask!)
        for x in range(50, 110):
            for y in range(65, 140):
                gen_crop.putpixel((x, y), (210, 180, 90))
        # Also simulate unwanted distant drift at top-left corner of crop
        for x in range(0, 10):
            for y in range(0, 10):
                gen_crop.putpixel((x, y), (255, 0, 0))

        out = blend_context_replacement(orig, gen_crop, crop_box, mask, mask_growth=4, feather=2, harmonize_lighting=False)
        arr = np.array(out)
        # Pixel outside crop is 100% untouched
        self.assertTrue((arr[5, 5] == [20, 30, 40]).all())
        # Distant drift inside crop outside allowed zone is suppressed
        self.assertTrue((arr[22, 22] == [20, 30, 40]).all())
        # Inside original SAM mask is replaced
        self.assertGreater(int(arr[130, 100, 0]), 190)
        # Taller headrest 10px above SAM mask (y=90 in full image -> y=70 in crop) IS preserved!
        self.assertGreater(int(arr[90, 100, 0]), 180)

    def test_blend_harmonization_and_contact_shadow_preservation(self):
        orig = Image.new("RGB", (200, 200), (140, 140, 140))
        mask = Image.new("L", (200, 200), 0)
        for x in range(70, 130):
            for y in range(80, 140):
                mask.putpixel((x, y), 255)
        crop_box = (10, 10, 190, 190)
        gen_crop = Image.new("RGB", (180, 180), (140, 140, 140))
        # Subtle floor contact shadow (delta=12, below diff_threshold=18) below the chair
        for x in range(60, 120):
            for y in range(132, 148):
                gen_crop.putpixel((x, y), (125, 125, 125))
        out = blend_context_replacement(orig, gen_crop, crop_box, mask, mask_growth=0, feather=1, diff_threshold=18.0, harmonize_lighting=True)
        arr = np.array(out)
        # Contact shadow pixel (y=150 in full image -> y=140 in crop) is darkened relative to 140
        self.assertLess(int(arr[150, 100, 0]), 135)

    def test_composite_preserves_unmasked_pixels_byte_for_byte(self):
        orig = Image.new("RGB", (32, 32), (10, 20, 30))
        gen = Image.new("RGB", (32, 32), (200, 210, 220))
        mask = Image.new("L", (32, 32), 0)
        for x in range(12, 20):
            for y in range(12, 20):
                mask.putpixel((x, y), 255)
        out = composite_masked_replacement(orig, gen, mask, mask_growth=0, edge_blend=0)
        arr = np.array(out)
        self.assertTrue((arr[0, 0] == [10, 20, 30]).all())
        self.assertTrue((arr[15, 15] == [200, 210, 220]).all())
