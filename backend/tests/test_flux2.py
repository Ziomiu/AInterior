import unittest
import numpy as np
from PIL import Image

from utils.flux2 import (
    FLUX2_CLIP,
    FLUX2_UNET,
    FLUX2_VAE,
    build_flux2_edit_workflow,
    build_flux2_txt2img_workflow,
    composite_masked_replacement,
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
