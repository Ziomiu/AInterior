import asyncio
import unittest
from unittest.mock import AsyncMock, patch

import numpy as np
from PIL import Image

from schemas.furniture import FurnitureFlux2ReplaceRequest
from utils import gpu_handover
from utils.sota_replace import (
    ACE_CLIP_L,
    ACE_FILL_UNET,
    ACE_SUBJECT_LORA,
    ACE_T5_CLIP,
    ACE_VAE,
    BRUSHNET_SDXL_CKPT,
    BRUSHNET_SDXL_MODEL,
    ICLIGHT_BASE_CKPT,
    ICLIGHT_FBC_MODEL,
    SDXL_CLIP_VISION,
    SDXL_IPADAPTER_MODEL,
    apply_iclight_frequency_transfer,
    build_ace_plus_prompt,
    build_ace_plus_workflow,
    build_brushnet_sdxl_workflow,
    build_iclight_relight_workflow,
    composite_ace_plus_result,
    composite_strict_mask,
    prepare_ace_plus_inputs,
    prepare_iclight_inputs,
)


class SotaReplaceUtilsTests(unittest.TestCase):
    def test_iclight_inputs_workflow_and_frequency_transfer(self):
        orig = Image.new("RGB", (200, 200), (40, 50, 60))
        replaced = Image.new("RGB", (200, 200), (40, 50, 60))
        # High-frequency checkered chair inside mask
        arr = np.array(replaced)
        for y in range(70, 140):
            for x in range(70, 130):
                arr[y, x] = (200, 180, 160) if ((x + y) % 2 == 0) else (120, 100, 80)
        replaced = Image.fromarray(arr, "RGB")

        mask = Image.new("L", (200, 200), 0)
        for y in range(70, 140):
            for x in range(70, 130):
                mask.putpixel((x, y), 255)

        fg_small, bg_small, crop_box, mask_crop = prepare_iclight_inputs(orig, replaced, mask, mask_growth=4, max_side=256)
        self.assertEqual(fg_small.size, bg_small.size)
        self.assertEqual(fg_small.width % 8, 0)
        self.assertEqual(fg_small.height % 8, 0)

        wf = build_iclight_relight_workflow("fg.png", "bg.png", "wooden chair", seed=17)
        self.assertEqual(wf["1"]["inputs"]["ckpt_name"], ICLIGHT_BASE_CKPT)
        self.assertEqual(wf["2"]["inputs"]["model_path"], ICLIGHT_FBC_MODEL)
        self.assertEqual(wf["3"]["inputs"]["image"], "fg.png")
        self.assertEqual(wf["4"]["inputs"]["image"], "bg.png")
        self.assertEqual(wf["10"]["inputs"]["seed"], 17)

        # Simulate darker ambient relit output from IC-Light (smooth lighting shift)
        relit_crop = Image.new("RGB", (crop_box[2] - crop_box[0], crop_box[3] - crop_box[1]), (100, 90, 80))
        out = apply_iclight_frequency_transfer(replaced, relit_crop, crop_box, mask_crop, strength=0.5, feather=2)
        out_arr = np.array(out)
        # Untouched background stays identical
        self.assertTrue((out_arr[5, 5] == [40, 50, 60]).all())
        # High-frequency checkerboard contrast inside mask is preserved (sharpness kept!)
        diff_checker = abs(int(out_arr[100, 100, 0]) - int(out_arr[100, 101, 0]))
        self.assertGreater(diff_checker, 60)
        # Mean luminance inside mask shifted downward toward the darker relit field
        self.assertLess(float(out_arr[80:130, 80:120, 0].mean()), float(arr[80:130, 80:120, 0].mean()))

    def test_ace_plus_reference_diptych_and_prompt_modes(self):
        orig = Image.new("RGB", (400, 300), (30, 40, 50))
        mask = Image.new("L", (400, 300), 0)
        for y in range(120, 240):
            for x in range(140, 260):
                mask.putpixel((x, y), 255)
        ref = Image.new("RGB", (200, 200), (220, 120, 40))

        dip, dip_mask, crop_box, lw, (rw, rh) = prepare_ace_plus_inputs(orig, mask, ref_image=ref, mask_growth=8)
        self.assertGreater(lw, 0)
        self.assertEqual(dip.size, (lw + rw, rh))
        self.assertEqual(dip_mask.size, (lw + rw, rh))
        # Left panel of diptych mask must be completely black (unmasked reference)
        self.assertEqual(int(np.array(dip_mask)[:, :lw].max()), 0)
        self.assertGreater(int(np.array(dip_mask)[:, lw:].max()), 200)

        wf_ref = build_ace_plus_workflow("dip.png", "msk.png", "side-by-side prompt", seed=99, use_subject_lora=True)
        self.assertEqual(wf_ref["1"]["inputs"]["unet_name"], ACE_FILL_UNET)
        self.assertEqual(wf_ref["2"]["inputs"]["lora_name"], ACE_SUBJECT_LORA)
        self.assertEqual(wf_ref["3"]["inputs"]["clip_name1"], ACE_T5_CLIP)
        self.assertEqual(wf_ref["3"]["inputs"]["clip_name2"], ACE_CLIP_L)
        self.assertEqual(wf_ref["4"]["inputs"]["vae_name"], ACE_VAE)
        self.assertEqual(wf_ref["12"]["inputs"]["model"], ["2", 0])
        self.assertEqual(wf_ref["12"]["inputs"]["seed"], 99)

        # Prompt mode (no reference): left_width == 0 and no LoRA node
        canvas_p, mask_p, _, lw_p, _ = prepare_ace_plus_inputs(orig, mask, ref_image=None, mask_growth=8)
        self.assertEqual(lw_p, 0)
        self.assertEqual(canvas_p.size, mask_p.size)
        wf_prompt = build_ace_plus_workflow("room.png", "msk.png", "green velvet sofa", seed=12, use_subject_lora=False)
        self.assertNotIn("2", wf_prompt)
        self.assertEqual(wf_prompt["12"]["inputs"]["model"], ["1", 0])

        # Composite extracts only right panel and keeps outside-mask background exact
        gen_dip = Image.new("RGB", (lw + rw, rh), (10, 10, 10))
        gen_dip.paste(Image.new("RGB", (rw, rh), (210, 130, 50)), (lw, 0))
        out = composite_ace_plus_result(orig, gen_dip, crop_box, mask, lw, (rw, rh), mask_growth=0, edge_blend=0)
        out_arr = np.array(out)
        self.assertTrue((out_arr[5, 5] == [30, 40, 50]).all())
        self.assertTrue((out_arr[180, 200] == [210, 130, 50]).all())

        prompt_ref = build_ace_plus_prompt("reference", "chair", "turn left", {"name": "DYVLINGE", "color": "orange"})
        self.assertIn("side-by-side comparison", prompt_ref)
        self.assertIn("DYVLINGE (orange)", prompt_ref)
        self.assertIn("turn left", prompt_ref)

    def test_brushnet_sdxl_prompt_and_reference_workflows(self):
        wf_prompt = build_brushnet_sdxl_workflow("plate.png", "mask.png", "beige armchair", seed=7, steps=20, cfg=6.5)
        self.assertEqual(wf_prompt["1"]["inputs"]["ckpt_name"], BRUSHNET_SDXL_CKPT)
        self.assertEqual(wf_prompt["2"]["inputs"]["brushnet"], BRUSHNET_SDXL_MODEL)
        self.assertEqual(wf_prompt["8"]["inputs"]["model"], ["1", 0])
        self.assertNotIn("20", wf_prompt)
        self.assertEqual(wf_prompt["9"]["inputs"]["steps"], 20)

        wf_ref = build_brushnet_sdxl_workflow(
            "plate.png", "mask.png", "beige armchair", ref_image_name="ref.png", seed=8, ip_scale=0.82
        )
        self.assertEqual(wf_ref["20"]["inputs"]["ipadapter_file"], SDXL_IPADAPTER_MODEL)
        self.assertEqual(wf_ref["21"]["inputs"]["clip_name"], SDXL_CLIP_VISION)
        self.assertEqual(wf_ref["23"]["inputs"]["weight"], 0.82)
        self.assertEqual(wf_ref["8"]["inputs"]["model"], ["23", 0])
        self.assertEqual(wf_ref["8"]["inputs"]["scale"], 0.95)

    def test_composite_strict_mask_is_pixel_exact_outside_mask(self):
        orig = Image.new("RGB", (64, 64), (15, 25, 35))
        gen = Image.new("RGB", (64, 64), (240, 200, 160))
        mask = Image.new("L", (64, 64), 0)
        for y in range(20, 44):
            for x in range(20, 44):
                mask.putpixel((x, y), 255)
        out = composite_strict_mask(orig, gen, mask, mask_growth=0, edge_blend=0)
        arr = np.array(out)
        self.assertTrue((arr[0, 0] == [15, 25, 35]).all())
        self.assertTrue((arr[32, 32] == [240, 200, 160]).all())

    def test_request_schema_resolves_engines_and_backwards_compatibility(self):
        base = {"image": "abc", "mask_job_id": "11111111-1111-1111-1111-111111111111", "mode": "prompt", "prompt": "chair"}
        self.assertEqual(FurnitureFlux2ReplaceRequest(**base).resolved_engine(), "flux2")
        self.assertEqual(FurnitureFlux2ReplaceRequest(**base, erase_first=True).resolved_engine(), "lama_flux2")
        self.assertEqual(FurnitureFlux2ReplaceRequest(**base, relight_iclight=True).resolved_engine(), "flux2_iclight")
        self.assertEqual(FurnitureFlux2ReplaceRequest(**base, engine="ace_plus").resolved_engine(), "ace_plus")
        self.assertEqual(FurnitureFlux2ReplaceRequest(**base, engine="brushnet_sdxl").resolved_engine(), "brushnet_sdxl")

    def test_prepare_comfy_family_frees_ram_only_on_heavy_switch(self):
        gpu_handover._last_comfy_family = None
        free_mock = AsyncMock(return_value=True)
        with patch.object(gpu_handover, "free_comfyui_vram", free_mock):
            # First request after boot clears any unknown stale ComfyUI cache
            asyncio.run(gpu_handover.prepare_comfy_family("flux2"))
            free_mock.assert_awaited_once_with(free_ram=True)
            free_mock.reset_mock()

            # IC-Light frees VRAM only, keeping FLUX.2 in CPU RAM
            asyncio.run(gpu_handover.prepare_comfy_family("iclight"))
            free_mock.assert_awaited_once_with(free_ram=False)
            self.assertEqual(gpu_handover._last_comfy_family, "flux2")

            # Another FLUX.2 call stays warm (no free_ram)
            free_mock.reset_mock()
            asyncio.run(gpu_handover.prepare_comfy_family("flux2"))
            free_mock.assert_not_awaited()

            # Switching to ACE++ flushes CPU RAM cleanly
            asyncio.run(gpu_handover.prepare_comfy_family("ace_plus"))
            free_mock.assert_awaited_once_with(free_ram=True)
            self.assertEqual(gpu_handover._last_comfy_family, "ace_plus")


if __name__ == "__main__":
    unittest.main()
