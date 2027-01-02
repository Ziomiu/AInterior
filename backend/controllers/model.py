import os
import json
import asyncio
import contextlib
import logging
import uuid
import httpx
from PIL import Image, ImageOps
from dotenv import load_dotenv

from fastapi import APIRouter, Depends
from fastapi.responses import JSONResponse
from fastapi import HTTPException
from huggingface_hub import login

from utils.auth_helpers import get_current_user
from utils import gpu_queue
from utils.gpu_handover import prepare_gpu_for
from utils.flux2 import (
    FLUX2_MODEL_ID,
    build_flux2_edit_workflow,
    build_flux2_txt2img_workflow,
    fit_flux2_dimensions,
)
from utils.panorama import PANORAMA_MODELS, PANORAMA_UPSCALER, available_panorama_models, build_panorama_workflow
from utils.saving_images_helpers import image_to_string, string_to_image, save_image_record
from schemas.generation import PanoramaRequest, TextToImageRequest, Img2ImgRequest, ControlNetRequest, Inpainting, Outpainting

models= APIRouter()
logger = logging.getLogger(__name__)

COMFYUI_URL = os.getenv("COMFYUI_URL", "http://comfyui:8188").rstrip("/")
COMFYUI_QUEUE_TIMEOUT_SECONDS = 20.0
COMFYUI_REQUEST_TIMEOUT_SECONDS = 10.0
COMFYUI_GENERATION_TIMEOUT_SECONDS = 900.0
COMFYUI_RECONCILE_POLL_SECONDS = 5.0

model_versions = {
    '1.5' : 'stable-diffusion-1-5.safetensors',
    '1.5-inpainting' : 'sd-v1-5-inpainting.safetensors',
    '2.0-inpainting' : '512-inpainting-ema.safetensors',
    '2.1' : 'stable-diffusion-2-1.ckpt',
    '3.0' : 'stable-diffusion-3-medium.safetensors',
    'xl' : 'stable-diffusion-xl.safetensors',
    'xl-inpainting' : 'sd_xl_base_1.0_inpainting_0.1.safetensors',
    'controlnet' : 'dreamCreationVirtual3DECommerce_v10.safetensors',
    'juggernaut-inpainting' : 'juggernaut-inpainting.safetensors',
}

model_version_to_input_size = {
    '1.5' : (512,512),
    '1.5-inpainting' : (512,512),
    '2.0-inpainting' : (512,512),
    '2.1' : (768,768),
    '3.0' : (1024,1024),
    'xl' : (1024,1024),
    'xl-inpainting' : (1024,1024),
    'controlnet' : (512,512),
    'juggernaut-inpainting' : (1024,1024),
}

model_version_to_megapixels = {
    '1.5': 0.262,
    '2.1': 0.589,
    '3.0': 1.048,
    'xl': 1.048,
    '1.5-inpainting' :  0.262,
    '2.0-inpainting' :  0.589,
    'xl-inpainting' : 1.048,
    'controlnet': 0.262,
}


class ComfyUIExecutionUncertain(Exception):
    def __init__(self, message, prompt_id=None):
        super().__init__(message)
        self.prompt_id = prompt_id


async def _get_comfyui_image(prompt_json, generation_timeout=None):
    queue_payload = {'prompt': prompt_json}

    async with httpx.AsyncClient(
        timeout=httpx.Timeout(COMFYUI_REQUEST_TIMEOUT_SECONDS, connect=3.0)
    ) as client:
        try:
            queue_response = await asyncio.wait_for(
                client.post(f'{COMFYUI_URL}/prompt', json=queue_payload),
                timeout=COMFYUI_QUEUE_TIMEOUT_SECONDS,
            )
        except asyncio.TimeoutError as error:
            raise ComfyUIExecutionUncertain('Timed out queueing prompt.') from error
        except httpx.RequestError as error:
            raise ComfyUIExecutionUncertain('Unable to determine whether ComfyUI accepted the prompt.') from error

        if not queue_response.is_success:
            if queue_response.status_code >= 500:
                raise ComfyUIExecutionUncertain('ComfyUI returned an uncertain queueing error.')
            raise HTTPException(status_code=502, detail='Error queueing prompt')

        try:
            queue_response_json = queue_response.json()
        except ValueError as error:
            raise ComfyUIExecutionUncertain('ComfyUI returned an invalid queue response.') from error

        if 'prompt_id' not in queue_response_json:
            raise ComfyUIExecutionUncertain('ComfyUI response did not include a prompt_id.')

        prompt_id = queue_response_json['prompt_id']
        loop = asyncio.get_running_loop()
        deadline = loop.time() + (generation_timeout or COMFYUI_GENERATION_TIMEOUT_SECONDS)

        image_response_json = None
        polls = 0
        missing_from_queue = 0
        while loop.time() < deadline:
            remaining = deadline - loop.time()
            polls += 1
            try:
                image_response = await asyncio.wait_for(
                    client.get(f'{COMFYUI_URL}/history/{prompt_id}'),
                    timeout=min(COMFYUI_REQUEST_TIMEOUT_SECONDS, remaining),
                )
            except asyncio.TimeoutError:
                continue
            except httpx.RequestError:
                await asyncio.sleep(min(1.0, max(0.0, deadline - loop.time())))
                continue

            if image_response.is_success:
                try:
                    image_response_json = image_response.json()
                except ValueError:
                    image_response_json = None
                if prompt_id in (image_response_json or {}):
                    break
                # Detect lost jobs quickly if ComfyUI restarted mid-execution.
                if polls % 5 == 0:
                    try:
                        q_resp = await asyncio.wait_for(
                            client.get(f'{COMFYUI_URL}/queue'),
                            timeout=min(COMFYUI_REQUEST_TIMEOUT_SECONDS, max(1.0, deadline - loop.time())),
                        )
                        if q_resp.is_success:
                            q_data = q_resp.json()
                            active_items = (q_data.get('queue_running') or []) + (q_data.get('queue_pending') or [])
                            still_queued = any(
                                isinstance(item, list) and len(item) >= 2 and item[1] == prompt_id
                                for item in active_items
                            )
                            if still_queued:
                                missing_from_queue = 0
                            else:
                                missing_from_queue += 1
                                if missing_from_queue >= 3:
                                    # Re-check history once before failing in case it finished between calls
                                    recheck = await client.get(f'{COMFYUI_URL}/history/{prompt_id}')
                                    if recheck.is_success and prompt_id in (recheck.json() or {}):
                                        image_response_json = recheck.json()
                                        break
                                    raise HTTPException(
                                        status_code=502,
                                        detail='ComfyUI job disappeared before completion (ComfyUI may have restarted)',
                                    )
                    except HTTPException:
                        raise
                    except Exception:
                        pass
            await asyncio.sleep(min(1.0, max(0.0, deadline - loop.time())))
        else:
            raise ComfyUIExecutionUncertain(
                'Timed out waiting for ComfyUI; GPU slot remains blocked until completion is confirmed.',
                prompt_id=prompt_id,
            )

        execution_entry = image_response_json[prompt_id]
        if execution_entry.get('status', {}).get('status_str') == 'error':
            raise HTTPException(status_code=502, detail='ComfyUI workflow execution failed')
        outputs = execution_entry.get('outputs', {})
        if not outputs:
            raise HTTPException(status_code=404, detail='No outputs found in workflow response')

        filename = None
        for node_output in outputs.values():
            if 'images' in node_output and len(node_output['images']) > 0:
                filename = node_output['images'][0]['filename']
                break

        if not filename:
            raise HTTPException(status_code=404, detail='No image output found in workflow response')
    
        image_path = os.path.join('output_images', filename)
    
        if not os.path.exists(image_path):
            raise HTTPException(status_code=404, detail=f"Image file {image_path} not found")

        def encode_image():
            with Image.open(image_path) as image:
                return image_to_string(image)

        return await asyncio.to_thread(encode_image)


_background_generations: set[asyncio.Task] = set()


async def _reconcile_comfyui_execution(ticket_id: str, claim_id: str, prompt_id: str):
    async with httpx.AsyncClient(
        timeout=httpx.Timeout(COMFYUI_REQUEST_TIMEOUT_SECONDS, connect=3.0)
    ) as client:
        while True:
            await asyncio.sleep(COMFYUI_RECONCILE_POLL_SECONDS)
            try:
                current = await gpu_queue.status(ticket_id)
                if not current or current.get("claim_id") != claim_id or current.get("status") != "stalled":
                    return
                history_response = await client.get(f"{COMFYUI_URL}/history/{prompt_id}")
                history_response.raise_for_status()
                execution = history_response.json().get(prompt_id, {})
                execution_status = execution.get("status", {})
                terminal = execution_status.get("completed") is True or (
                    execution_status.get("status_str") == "error"
                    and any(event[0] == "execution_error" for event in execution_status.get("messages", []))
                )
                if not terminal:
                    continue
                queue_response = await client.get(f"{COMFYUI_URL}/queue")
                queue_response.raise_for_status()
                queue = queue_response.json()
                running = queue["queue_running"]
                pending = queue["queue_pending"]
                if not isinstance(running, list) or not isinstance(pending, list):
                    continue
                if any(
                    not isinstance(item, list) or len(item) < 2 or not isinstance(item[1], str)
                    for item in running + pending
                ):
                    continue
                if any(item[1] == prompt_id for item in running + pending):
                    continue
                await gpu_queue.release(ticket_id, claim_id, "failed")
                logger.info("Released timed-out GPU ticket %s after ComfyUI completion", ticket_id)
                return
            except Exception:
                logger.warning("Could not reconcile timed-out GPU ticket %s; keeping GPU slot reserved", ticket_id)


async def _generate_with_gpu_slot(prompt_json, user_id: str, operation: str, generation_timeout=None):
    try:
        ticket_id = await gpu_queue.enqueue(user_id, f"comfyui:{operation}")
    except gpu_queue.QueueFullError as error:
        raise HTTPException(status_code=429, detail=str(error), headers={"Retry-After": "30"}) from error

    claim_id = uuid.uuid4().hex
    try:
        await gpu_queue.acquire(ticket_id, claim_id)
    except asyncio.CancelledError:
        await _abandon_gpu_ticket(ticket_id, claim_id, "request cancelled while waiting")
        raise
    except TimeoutError as error:
        await gpu_queue.cancel(ticket_id, "queue_wait_timeout")
        raise HTTPException(status_code=504, detail="Timed out waiting for the shared GPU queue") from error
    except Exception as error:
        await gpu_queue.cancel(ticket_id, "queue_acquire_failed")
        raise HTTPException(status_code=503, detail="Shared GPU queue is unavailable") from error

    heartbeat_task = asyncio.create_task(_gpu_heartbeat(ticket_id, claim_id))
    try:
        await prepare_gpu_for(f"comfyui:{operation}")
        if generation_timeout is None:
            image = await _get_comfyui_image(prompt_json)
        else:
            image = await _get_comfyui_image(prompt_json, generation_timeout=generation_timeout)
    except ComfyUIExecutionUncertain as error:
        try:
            await gpu_queue.mark_stalled(ticket_id, claim_id, str(error))
            if error.prompt_id:
                reconciliation = asyncio.create_task(
                    _reconcile_comfyui_execution(ticket_id, claim_id, error.prompt_id)
                )
                _background_generations.add(reconciliation)
                reconciliation.add_done_callback(_background_generations.discard)
        except Exception:
            logger.exception("Could not mark uncertain ComfyUI job as stalled")
        raise HTTPException(status_code=504, detail=str(error)) from error
    except asyncio.CancelledError:
        await _abandon_gpu_ticket(ticket_id, claim_id, "request cancelled during ComfyUI inference")
        raise
    except Exception:
        await gpu_queue.release(ticket_id, claim_id, "failed")
        raise
    finally:
        heartbeat_task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await heartbeat_task

    await gpu_queue.release(ticket_id, claim_id, "done")
    return image


async def _gpu_heartbeat(ticket_id: str, claim_id: str):
    while True:
        await asyncio.sleep(5)
        try:
            await gpu_queue.heartbeat(ticket_id, claim_id)
        except Exception:
            logger.exception("GPU queue heartbeat failed for ticket %s", ticket_id)


async def _abandon_gpu_ticket(ticket_id: str, claim_id: str, reason: str):
    try:
        current = await gpu_queue.status(ticket_id)
        if current and current.get("claim_id") == claim_id:
            await gpu_queue.mark_stalled(ticket_id, claim_id, reason)
        else:
            await gpu_queue.cancel(ticket_id, "request_cancelled")
    except Exception:
        logger.exception("Could not safely clean up GPU ticket %s", ticket_id)


async def get_image(prompt_json, user_id=None, operation="generation", generation_timeout=None):
    if user_id is None:
        try:
            if generation_timeout is None:
                return await _get_comfyui_image(prompt_json)
            return await _get_comfyui_image(prompt_json, generation_timeout=generation_timeout)
        except ComfyUIExecutionUncertain as error:
            raise HTTPException(status_code=504, detail=str(error)) from error

    task = asyncio.create_task(_generate_with_gpu_slot(
        prompt_json, str(user_id), operation, generation_timeout=generation_timeout
    ))
    _background_generations.add(task)
    task.add_done_callback(_background_generations.discard)
    return await asyncio.shield(task)

async def _panorama_inventory():
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            response = await client.get(f"{COMFYUI_URL}/object_info/CheckpointLoaderSimple")
            response.raise_for_status()
            checkpoints = response.json()["CheckpointLoaderSimple"]["input"]["required"]["ckpt_name"][0]
            if not isinstance(checkpoints, list) or not all(isinstance(name, str) for name in checkpoints):
                raise ValueError("Invalid checkpoint inventory")
    except (httpx.HTTPError, ValueError, KeyError, TypeError, IndexError) as error:
        raise HTTPException(status_code=503, detail="Panorama model inventory is unavailable") from error
    return available_panorama_models(checkpoints)


async def _panorama_high_available():
    required_nodes = {
        "AInteriorPanoramaSeam", "AInteriorPanoramaWrap", "AInteriorPanoramaUnpad",
        "VAEEncodeForInpaint", "ImageUpscaleWithModel", "UpscaleModelLoader", "ImageScale",
    }
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            response = await client.get(f"{COMFYUI_URL}/object_info")
            response.raise_for_status()
            nodes = response.json()
        if not required_nodes.issubset(nodes):
            return False
        model_input = nodes["UpscaleModelLoader"]["input"]["required"]["model_name"]
        options = model_input[0] if isinstance(model_input[0], list) else model_input[1]["options"]
        return PANORAMA_UPSCALER in options
    except (httpx.HTTPError, ValueError, KeyError, TypeError, IndexError):
        return False


@models.get('/panorama/models')
async def panorama_models(current_user: dict = Depends(get_current_user)):
    inventory = await _panorama_inventory()
    qualities = ["draft", "high"] if await _panorama_high_available() else ["draft"]
    return {"models": inventory, "qualities": qualities}


@models.post('/generate/panorama')
async def generate_panorama(request: PanoramaRequest, current_user: dict = Depends(get_current_user)):
    if request.model_id not in PANORAMA_MODELS:
        raise HTTPException(status_code=422, detail="Unknown panorama model")
    inventory = await _panorama_inventory()
    if request.model_id not in {profile["id"] for profile in inventory}:
        raise HTTPException(status_code=503, detail="The selected panorama checkpoint is not installed")
    if request.quality == "high" and not await _panorama_high_available():
        raise HTTPException(status_code=503, detail="High / 4K panorama processing is not installed on the server")
    with open(os.path.join('workflows_api', 'txt2img.json')) as workflow_file:
        workflow = build_panorama_workflow(
            json.load(workflow_file), request.model_id, request.brief, request.negative_prompt,
            request.seed, request.quality,
        )
    if request.quality == "high":
        image = await get_image(workflow, current_user["_id"], "panorama", generation_timeout=900.0)
    else:
        image = await get_image(workflow, current_user["_id"], "panorama")
    await save_image_record(
        user_id=str(current_user["_id"]), image_base64=image,
        metadata={
            "model": request.model_id, "mode": "panorama", "prompt": request.brief,
            "negative_prompt": request.negative_prompt, "seed": request.seed,
            "width": 4096 if request.quality == "high" else workflow["5"]["inputs"]["width"],
            "height": 2048 if request.quality == "high" else workflow["5"]["inputs"]["height"], "steps": 32,
            "quality": request.quality,
            "base_width": workflow["5"]["inputs"]["width"],
            "base_height": workflow["5"]["inputs"]["height"],
            "upscaler": PANORAMA_UPSCALER if request.quality == "high" else None,
            "seam_repair": request.quality == "high",
            "guidance_scale": PANORAMA_MODELS[request.model_id]["guidance_scale"],
            "sampler": "dpmpp_2m", "scheduler": "karras",
        },
    )
    return {"image": image}


@models.post('/generate/text-to-image')
async def text_to_image(textToImageRequest: TextToImageRequest, current_user: dict = Depends(get_current_user)):
    if textToImageRequest.model_version == FLUX2_MODEL_ID:
        prompt_json = build_flux2_txt2img_workflow(
            prompt=textToImageRequest.prompt,
            width=textToImageRequest.width,
            height=textToImageRequest.height,
            seed=textToImageRequest.seed,
        )
        image_base64 = await get_image(prompt_json, current_user["_id"], "text-to-image-flux2")
        await save_image_record(
            user_id=str(current_user["_id"]),
            image_base64=image_base64,
            metadata={
                "model": FLUX2_MODEL_ID,
                "mode": "text2img",
                "prompt": textToImageRequest.prompt,
                "negative_prompt": textToImageRequest.negative_prompt,
                "guidance_scale": 1.0,
                "width": textToImageRequest.width,
                "height": textToImageRequest.height,
                "seed": textToImageRequest.seed,
            },
        )
        return JSONResponse(content={"image": image_base64})

    if textToImageRequest.model_version not in model_versions:
        raise HTTPException(status_code=404, detail='Model version does not exist.')
    
    txt2img_path = os.path.join('workflows_api', 'txt2img.json')
    
    if not os.path.exists(txt2img_path):
        raise HTTPException(status_code=404, detail='File not found')

    prompt_json = {}
    
    with open(txt2img_path, 'r') as f:
        prompt_json = json.load(f)
    
    prompt_json['4']['inputs']['ckpt_name'] = model_versions[textToImageRequest.model_version]
    
    prompt_json['3']['inputs']['seed'] = textToImageRequest.seed
    prompt_json['3']['inputs']['steps'] = 30
    prompt_json['3']['inputs']['cfg'] = textToImageRequest.guidance_scale
    
    prompt_json['5']['inputs']['width'] = textToImageRequest.width
    prompt_json['5']['inputs']['height'] = textToImageRequest.height    
    prompt_json['5']['inputs']['barch_size'] = 1
    
    prompt_json['6']['inputs']['text'] = textToImageRequest.prompt
    prompt_json['7']['inputs']['text'] = textToImageRequest.negative_prompt    
    
    image_base64 = await get_image(prompt_json, current_user["_id"], "text-to-image")
            
    await save_image_record(
        user_id=str(current_user["_id"]),
        image_base64=image_base64,
        metadata={
            "model": textToImageRequest.model_version,
            "mode": "text2img",
            "prompt": textToImageRequest.prompt,
            "negative_prompt": textToImageRequest.negative_prompt,
            "guidance_scale": textToImageRequest.guidance_scale,
            "width": textToImageRequest.width,
            "height": textToImageRequest.height,
            "seed": textToImageRequest.seed
        }
    )

    return JSONResponse(content={"image": image_base64})
    
    
@models.post('/generate/image-to-image')
async def edit_image(img2ImgRequest: Img2ImgRequest, current_user: dict = Depends(get_current_user)):
    if img2ImgRequest.model_version == FLUX2_MODEL_ID:
        image = string_to_image(img2ImgRequest.image)
        image_width, image_height = image.size
        work_w, work_h = fit_flux2_dimensions(image_width, image_height, max_side=1024)
        image_name = f'{uuid.uuid4()}.png'
        image.resize((work_w, work_h), Image.LANCZOS).save(os.path.join('input_images', image_name))
        prompt_json = build_flux2_edit_workflow(
            room_image_name=image_name,
            prompt=img2ImgRequest.prompt,
            width=work_w,
            height=work_h,
            seed=img2ImgRequest.seed,
        )
        image_base64 = await get_image(prompt_json, current_user["_id"], "image-to-image-flux2")
        await save_image_record(
            user_id=str(current_user["_id"]),
            image_base64=image_base64,
            metadata={
                "model": FLUX2_MODEL_ID,
                "mode": "img2img",
                "prompt": img2ImgRequest.prompt,
                "negative_prompt": img2ImgRequest.negative_prompt,
                "guidance_scale": 1.0,
                "width": work_w,
                "height": work_h,
                "seed": img2ImgRequest.seed,
                "scaling_mode": img2ImgRequest.scaling_mode,
            },
        )
        return JSONResponse(content={"image": image_base64})

    if img2ImgRequest.model_version not in model_versions:
        raise HTTPException(status_code=404, detail='Model version does not exist.')
    
    img2img_path = os.path.join('workflows_api', 'img2img.json')
    
    if not os.path.exists(img2img_path):
        raise HTTPException(status_code=404, detail='File not found')
    
    prompt_json = {}
    
    with open(img2img_path, 'r') as f:
        prompt_json = json.load(f)
        
    image = string_to_image(img2ImgRequest.image)
    image_width, image_height = image.size
    image_name = f'{uuid.uuid4()}.png'
    image.save(os.path.join('input_images', image_name))
    
    prompt_json['14']['inputs']['ckpt_name'] = model_versions[img2ImgRequest.model_version]
    
    prompt_json['10']['inputs']['image'] = image_name
    
    if img2ImgRequest.scaling_mode == 'resize_and_pad':
        prompt_json['20']['inputs']['target_width'] = model_version_to_input_size[img2ImgRequest.model_version][0]
        prompt_json['20']['inputs']['target_height'] = model_version_to_input_size[img2ImgRequest.model_version][1]
        prompt_json['12']['inputs']['pixels'][0]='20'
    elif img2ImgRequest.scaling_mode == 'scale_to_megapixels':
        prompt_json['21']['inputs']['megapixels'] = model_version_to_megapixels[img2ImgRequest.model_version]
        prompt_json['12']['inputs']['pixels'][0]='21'
    else:
        prompt_json['12']['inputs']['pixels'][0]='10'

    prompt_json['3']['inputs']['seed'] = img2ImgRequest.seed
    prompt_json['3']['inputs']['steps'] = 30
    prompt_json['3']['inputs']['cfg'] = img2ImgRequest.guidance_scale
    
    prompt_json['6']['inputs']['text'] = img2ImgRequest.prompt
    prompt_json['7']['inputs']['text'] = img2ImgRequest.negative_prompt    
    
    image_base64 = await get_image(prompt_json, current_user["_id"], "image-to-image")

    await save_image_record(
        user_id=str(current_user["_id"]),
        image_base64=image_base64,
        metadata={
            "model": img2ImgRequest.model_version,
            "mode": "text2img",
            "prompt": img2ImgRequest.prompt,
            "negative_prompt": img2ImgRequest.negative_prompt,
            "guidance_scale": img2ImgRequest.guidance_scale,
            "width": image_width,
            "height": image_height,
            "seed": img2ImgRequest.seed,
            "scaling_mode": img2ImgRequest.scaling_mode,
        }
    )

    return JSONResponse(content={"image": image_base64})
    

@models.post('/generate/control-net')
async def control_net(controlNetRequest: ControlNetRequest, current_user: dict = Depends(get_current_user)):
    if controlNetRequest.model_version not in model_versions:
        raise HTTPException(status_code=404, detail='Model version does not exist.')
    
    img2img_path = os.path.join('workflows_api', 'controlnet.json')
    
    if not os.path.exists(img2img_path):
        raise HTTPException(status_code=404, detail='File not found')
    
    prompt_json = {}
    
    with open(img2img_path, 'r') as f:
        prompt_json = json.load(f)
        
    image = string_to_image(controlNetRequest.image)
    image_width, image_height = image.size
    image_name = f'{uuid.uuid4()}.png'
    image.save(os.path.join('input_images', image_name))
        
    prompt_json['14']['inputs']['ckpt_name'] = model_versions[controlNetRequest.model_version]
    
    prompt_json['40']['inputs']['image'] = image_name
    
    if controlNetRequest.scaling_mode == 'resize_and_pad':
        prompt_json['33']['inputs']['target_width'] = model_version_to_input_size[controlNetRequest.model_version][0]
        prompt_json['33']['inputs']['target_height'] = model_version_to_input_size[controlNetRequest.model_version][1]
        prompt_json['35']['inputs']['image'][0]='33'
    elif controlNetRequest.scaling_mode == 'scale_to_megapixels':
        prompt_json['37']['inputs']['megapixels'] = model_version_to_megapixels[controlNetRequest.model_version]
        prompt_json['35']['inputs']['image'][0]='37'
    else:
        prompt_json['35']['inputs']['image'][0]='11'
    
    prompt_json['35']['inputs']['low_threshold'] = controlNetRequest.cannyLowThreshold
    prompt_json['35']['inputs']['high_threshold'] = controlNetRequest.cannyHighThreshold
    
    prompt_json['3']['inputs']['seed'] = controlNetRequest.seed
    prompt_json['3']['inputs']['steps'] = 30
    prompt_json['3']['inputs']['cfg'] = controlNetRequest.guidance_scale
    
    prompt_json['6']['inputs']['text'] = controlNetRequest.prompt
    prompt_json['7']['inputs']['text'] = controlNetRequest.negative_prompt    
    
    image_base64 = await get_image(prompt_json, current_user["_id"], "control-net")

    await save_image_record(
        user_id=str(current_user["_id"]),
        image_base64=image_base64,
        metadata={
            "model": controlNetRequest.model_version,
            "mode": "controlnet",
            "prompt": controlNetRequest.prompt,
            "negative_prompt": controlNetRequest.negative_prompt,
            "guidance_scale": controlNetRequest.guidance_scale,
            "canny_low_threshold": controlNetRequest.cannyLowThreshold,
            "canny_high_threshold": controlNetRequest.cannyHighThreshold,
            "width": image_width,
            "height": image_height,
            "seed": controlNetRequest.seed,
            "scaling_mode": controlNetRequest.scaling_mode,
        }
    )

    return JSONResponse(content={"image": image_base64})
    
    
@models.post('/generate/inpainting')
async def image_inpainting(inpainting: Inpainting, current_user: dict = Depends(get_current_user)):
    if inpainting.model_version not in model_versions:
        raise HTTPException(status_code=404, detail='Model version does not exist.')
    
    inpainting_path = os.path.join('workflows_api', 'inpainting.json')
    
    if not os.path.exists(inpainting_path):
        raise HTTPException(status_code=404, detail='File not found')
    
    prompt_json = {}
    
    with open(inpainting_path, 'r') as f:
        prompt_json = json.load(f)
        
    image = string_to_image(inpainting.image)
    mask = string_to_image(inpainting.mask_image)
    
    mask = mask.crop((0, 0, image.width, image.height))
    
    if image.size != mask.size:
        raise HTTPException(status_code=404, detail="Image size and mask size don't match!")
    
    image_width, image_height = image.size
    
    image_name = f'{uuid.uuid4()}.png'
    mask_name = f'{uuid.uuid4()}.png'
    
    image.save(os.path.join('input_images', image_name))
    mask.save(os.path.join('input_images', mask_name))

    prompt_json['29']['inputs']['ckpt_name'] = model_versions[inpainting.model_version]
    
    prompt_json['20']['inputs']['image'] = image_name
    prompt_json['37']['inputs']['image'] = mask_name
    
    prompt_json['66']['inputs']['output_target_width'] = model_version_to_input_size[inpainting.model_version][0]
    prompt_json['66']['inputs']['output_target_height'] = model_version_to_input_size[inpainting.model_version][1]
    
    prompt_json['3']['inputs']['seed'] = inpainting.seed
    prompt_json['3']['inputs']['cfg'] = inpainting.guidance_scale
    
    prompt_json['6']['inputs']['text'] = inpainting.prompt
    prompt_json['7']['inputs']['text'] = inpainting.negative_prompt
    
    image_base64 = await get_image(prompt_json, current_user["_id"], "inpainting")
    
    try:
        await save_image_record(
            user_id=str(current_user["_id"]),
            image_base64=image_base64,
            metadata={
                "model": inpainting.model_version,
                "mode": "inpainting",
                "prompt": inpainting.prompt,
                "negative_prompt": inpainting.negative_prompt,
                "guidance_scale": inpainting.guidance_scale,
                "seed": inpainting.seed,
                "width": image_width,
                "height": image_height,
            }
        )
        print("Image record saved successfully")
    except Exception as e:
        print("Error saving image record:", e)
        raise HTTPException(status_code=500, detail=f"Failed to save image record: {e}")

    return JSONResponse(content={"image": image_base64})


@models.post('/generate/outpainting')
async def image_outpainting(outpainting: Outpainting, current_user: dict = Depends(get_current_user)):
    if outpainting.model_version not in model_versions:
        raise HTTPException(status_code=404, detail='Model version does not exist.')
    
    outpainting_path = os.path.join('workflows_api', 'outpainting.json')
    
    if not os.path.exists(outpainting_path):
        raise HTTPException(status_code=404, detail='File not found')
    
    prompt_json = {}
    
    with open(outpainting_path, 'r') as f:
        prompt_json = json.load(f)
        
    image = string_to_image(outpainting.image)
    
    image_width, image_height = image.size
    
    image_name = f'{uuid.uuid4()}.png'
    
    image.save(os.path.join('input_images', image_name))

    prompt_json['29']['inputs']['ckpt_name'] = model_versions[outpainting.model_version]

    prompt_json['20']['inputs']['image'] = image_name

    if outpainting.scaling_mode == 'resize_and_pad':
        prompt_json['40']['inputs']['target_width'] = model_version_to_input_size[outpainting.model_version][0]
        prompt_json['40']['inputs']['target_height'] = model_version_to_input_size[outpainting.model_version][1]
        prompt_json['30']['inputs']['image'][0] = '40'
    elif outpainting.scaling_mode == 'scale_to_megapixels':
        prompt_json['41']['inputs']['megapixels'] = model_version_to_megapixels[outpainting.model_version]
        prompt_json['30']['inputs']['image'][0] = '41'
    else:
        prompt_json['30']['inputs']['image'][0] = '20'
    
    prompt_json['3']['inputs']['seed'] = outpainting.seed
    prompt_json['3']['inputs']['cfg'] = outpainting.guidance_scale
    
    prompt_json['30']['inputs']['left'] = outpainting.pad_left
    prompt_json['30']['inputs']['right'] = outpainting.pad_right
    prompt_json['30']['inputs']['top'] = outpainting.pad_top
    prompt_json['30']['inputs']['bottom'] = outpainting.pad_bottom
    
    prompt_json['6']['inputs']['text'] = outpainting.prompt
    prompt_json['7']['inputs']['text'] = outpainting.negative_prompt
    
    image_base64 = await get_image(prompt_json, current_user["_id"], "outpainting")
    
    try:
        await save_image_record(
            user_id=str(current_user["_id"]),
            image_base64=image_base64,
            metadata={
                "model": outpainting.model_version,
                "mode": "outpainting",
                "prompt": outpainting.prompt,
                "negative_prompt": outpainting.negative_prompt,
                "guidance_scale": outpainting.guidance_scale,
                "seed": outpainting.seed,
                'pad_right': outpainting.pad_right,
                'pad_left': outpainting.pad_left,
                'pad_top': outpainting.pad_top,
                'pad_bottom': outpainting.pad_bottom,
                "width": image_width,
                "height": image_height,
                "scaling_mode": outpainting.scaling_mode,
            }
        )
        print("Image record saved successfully")
    except Exception as e:
        print("Error saving image record:", e)
        raise HTTPException(status_code=500, detail=f"Failed to save image record: {e}")

    return JSONResponse(content={"image": image_base64})