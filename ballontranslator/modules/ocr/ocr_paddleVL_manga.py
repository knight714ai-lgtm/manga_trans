import gc
import inspect
from pathlib import Path
from typing import List, Optional

from transformers import AutoProcessor, PaddleOCRVLForConditionalGeneration
import numpy as np
import torch

from ..base import soft_empty_cache
from ..exceptions import LLMRequestStopped
from .base import OCRBase, register_OCR, DEFAULT_DEVICE, DEVICE_SELECTOR, TextBlock

MODEL_PATH = 'data/models/PaddleOCR-VL-For-Manga'
MODEL_DIR = Path(MODEL_PATH)


@register_OCR('PaddleOCRVLManga')
class PaddleOCRVLManga(OCRBase):
    dependencies = ['torch', 'torchvision', 'transformers>=5.1,<6', 'einops']

    params = {
        'device': DEVICE_SELECTOR(),
        'batch size': {
            'type': 'selector',
            'options': [1, 2, 4, 8, 16],
            'value': 1,
            'description': 'Number of text block crops processed per inference batch. Higher values speed up GPU OCR at the cost of more VRAM.',
            'display_name': 'Batch Size',
        },
        "max_new_tokens": {
            "value": 512,
            "description": "Max generation tokens",
            "display_name": "Max New Tokens"
        }
    }
    device = DEFAULT_DEVICE

    download_file_list = [{
        'url': 'https://huggingface.co/jzhang533/PaddleOCR-VL-For-Manga/resolve/main/',
        'save_dir': 'data/models/PaddleOCR-VL-For-Manga',
        'files': [
            'generation_config.json',
            'modeling_paddleocr_vl.py',
            'model.safetensors',
            'preprocessor_config.json',
            'tokenizer_config.json',
            'added_tokens.json',
            'image_processing.py',
            'tokenizer.model',
            'special_tokens_map.json',
            'tokenizer.json',
            'processor_config.json',
            'chat_template.jinja',
            'configuration_paddleocr_vl.py',
            'config.json',
            'processing_paddleocr_vl.py',
            'README.md'
        ],
        'sha256_pre_calculated': [
            'cf202f984e003e92dceaa27e749b60b4e6e1b566a1df8486b5b41adf1d016cea',
            '351269f534882b2df200192adc3af6117910e9a7446caf0d6706366b1ed45d9f',
            '71fcee0e3618582d4c8acc705242aa79b471b6134e7023bf3820642ba638b602',
            'f417a7f977820dfe6828f3ec2e461c027fdb0662f25cae4e841ec1028e0b988a',
            '67c651ba09c22151a1fff31e8773a24f7607aef1541aa2f200b48552ed30e894',
            'f59f889088e0fe21c523e7cf121bb6dca3b0bb148cb7159fbb4572c74dfc5644',
            '242b36a14461d81fba2913a2e736d9f7a26422c6f2cdf484a5e5a17037f78147',
            '34ef7db83df785924fb83d7b887b6e822a031c56e15cff40aaf9b982988180df',
            '215bf3a1b155fafe3497f8790bedf280af92d29c2f0286c2f87a5c78baff8f7c',
            'f90f04fd8e5eb6dfa380f37d10c87392de8438dccb6768a2486b5a96ee76dba6',
            '1568858960a9760c54431dae693a6152e601ff55cdf6d2eab97a4a99958faea0',
            '344fea8b69546526a00996468f86f583fd65441582a36f2fa4abc794aa94094c',
            '753dd93654c3a9c8c85a3eaee1e3092dd12591b0f2dce0305e1abfb7a41ff160',
            '928aaf78567a273cb73ede3671253ec4e38eb60c27a30e945bcd13b4131a0147',
            'e29cb1e5f275f2bd3ce051bd5c9983a33894e693b2823a0e13d4c07c8c4f9e13',
            None
        ],
        'concatenate_url_filename': 1
    }]
    _load_model_keys = {'model', 'processor'}

    def __init__(self, **params) -> None:
        super().__init__(**params)
        self.device = self.params['device']['value']
        self.model = None
        self.processor = None
        self._uses_mm_token_type_ids: Optional[bool] = None
        self.stop_event = None

    def set_stop_event(self, stop_event) -> None:
        self.stop_event = stop_event

    @staticmethod
    def _dtype_for_device(device: str) -> torch.dtype:
        """Return inference dtype appropriate for the target device."""
        return torch.float16 if device == "cuda" else torch.float32

    @staticmethod
    def _prepare_crop(img: np.ndarray) -> np.ndarray:
        """Scale down oversized crops to avoid VRAM spikes."""
        rh, rw = img.shape[:2]
        max_dim = max(rh, rw)
        if max_dim > 1024:
            scale = 1024.0 / max_dim
            import cv2
            img = cv2.resize(
                img,
                (int(round(rw * scale)), int(round(rh * scale))),
                interpolation=cv2.INTER_AREA,
            )
        return img

    def _needs_mm_token_type_ids(self) -> bool:
        """Cache whether model.forward expects multimodal token type IDs."""
        if self._uses_mm_token_type_ids is None and self.model is not None:
            self._uses_mm_token_type_ids = (
                'mm_token_type_ids' in inspect.signature(self.model.forward).parameters
            )
        return bool(self._uses_mm_token_type_ids)

    def _ocr_crops_batch(self, imgs: List[np.ndarray]) -> List[List[str]]:
        """Run single or batched OCR generation on cropped images."""
        prepared = [self._prepare_crop(img) for img in imgs]
        texts = []
        for crop in prepared:
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": crop},
                        {"type": "text", "text": "OCR:"},
                    ],
                }
            ]
            texts.append(
                self.processor.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
            )

        processor_kwargs = {"text": texts, "images": prepared, "return_tensors": "pt"}
        if len(prepared) > 1:
            tokenizer = getattr(self.processor, 'tokenizer', None)
            if tokenizer is not None and getattr(tokenizer, 'padding_side', None) != 'left':
                tokenizer.padding_side = 'left'
            processor_kwargs["padding"] = True

        inputs = self.processor(**processor_kwargs)
        target_device = getattr(self.model, 'device', self.device)
        inputs = {
            k: (v.to(target_device) if isinstance(v, torch.Tensor) else v)
            for k, v in inputs.items()
        }
        # Newer native models need modality IDs to preserve the image's spatial positions.
        if self._needs_mm_token_type_ids():
            inputs['mm_token_type_ids'] = (
                inputs['input_ids'] == self.model.config.image_token_id
            ).long()

        with torch.inference_mode():
            generated = self.model.generate(
                **inputs,
                max_new_tokens=self.get_param_value('max_new_tokens'),
                do_sample=False,
                use_cache=True,
            )

        input_length = inputs["input_ids"].shape[1]
        generated_tokens = generated[:, input_length:]
        answers = self.processor.batch_decode(
            generated_tokens, skip_special_tokens=True
        )
        return [answer.split('\n') for answer in answers]

    def _run_batches_with_oom_fallback(
        self, crops: List[np.ndarray], batch_size: int
    ) -> List[List[str]]:
        """Process crops in batches, halving batch size down to 1 on OOM."""
        results: List[List[str]] = []
        idx = 0
        current_batch_size = max(1, int(batch_size))
        total = len(crops)

        while idx < total:
            if self.stop_event is not None and self.stop_event.is_set():
                raise LLMRequestStopped()
            end = min(idx + current_batch_size, total)
            chunk = crops[idx:end]
            oom_error: Optional[torch.OutOfMemoryError] = None
            try:
                results.extend(self._ocr_crops_batch(chunk))
                idx = end
                continue
            except torch.OutOfMemoryError as exc:
                oom_error = exc
            # Exit except scope and clear traceback references so GPU tensors release before empty_cache().
            if oom_error is not None:
                oom_error.__traceback__ = None
                gc.collect()
                torch.cuda.empty_cache()
                if len(chunk) <= 1:
                    raise oom_error
                next_batch_size = max(1, len(chunk) // 2)
                self.logger.warning(
                    f'PaddleOCRVLManga CUDA OOM at batch size {len(chunk)}; '
                    f'retrying with batch size {next_batch_size}.'
                )
                current_batch_size = next_batch_size

        return results

    def ocr_img(self, img: np.ndarray, **kwargs) -> list[str]:
        return self._ocr_crops_batch([img])[0]

    def _ocr_blk_list(
        self,
        img: np.ndarray,
        blk_list: List[TextBlock],
        *args,
        **kwargs,
    ) -> Optional[List[TextBlock]]:
        batch_size = max(1, int(self.get_param_value('batch size') or 1))
        if batch_size == 1:
            return super()._ocr_blk_list(img, blk_list, *args, **kwargs)

        im_h, im_w = img.shape[:2]
        valid_indices: List[int] = []
        crops: List[np.ndarray] = []

        for i, blk in enumerate(blk_list):
            if self.debug_mode > 1:
                self.logger.debug(
                    f"Processing block {i+1}/{len(blk_list)}: ({tuple(blk.xyxy)})"
                )
            clipped = self._clip_block_box(blk.xyxy, im_h, im_w)
            if clipped is not None:
                x1c, y1c, x2c, y2c = clipped
                crops.append(img[y1c:y2c, x1c:x2c])
                valid_indices.append(i)
            else:
                blk.text = ""

        if crops:
            if len(crops) > batch_size:
                # Bucket crops of similar pixel area into each GPU batch to reduce padding waste.
                order = sorted(
                    range(len(crops)),
                    key=lambda pos: (crops[pos].shape[0] * crops[pos].shape[1], pos),
                )
                ordered_crops = [crops[pos] for pos in order]
                ordered_texts = self._run_batches_with_oom_fallback(ordered_crops, batch_size)
                for pos, text in zip(order, ordered_texts):
                    blk_list[valid_indices[pos]].text = text
            else:
                texts = self._run_batches_with_oom_fallback(crops, batch_size)
                for blk_idx, text in zip(valid_indices, texts):
                    blk_list[blk_idx].text = text

        return None

    def _load_model(self) -> None:
        if self.model is None:
            # Use the native model; the checkpoint's custom model uses removed v4 APIs.
            model = PaddleOCRVLForConditionalGeneration.from_pretrained(
                MODEL_PATH,
                # This checkpoint keeps its output head separate from token embeddings.
                tie_word_embeddings=False,
                dtype=self._dtype_for_device(self.device),
            ).to(self.device).eval()
            # Newer Transformers changed the checkpoint's position interpolation default.
            model.model.visual.vision_model.embeddings.interpolation_align_corners = False

            # sentencepiece 0.2.1 on Windows appears sensitive to being first loaded/used from a PyQt QThread
            # setting add_prefix_space to None bypasses the sentencepiece loading completely
            processor = AutoProcessor.from_pretrained(
                MODEL_PATH, trust_remote_code=True, use_fast=True,
                add_prefix_space=None,
            )
            if getattr(processor, 'tokenizer', None) is not None:
                processor.tokenizer.padding_side = 'left'

            # Set pad_token_id to avoid warning during generation
            if model.generation_config.pad_token_id is None:
                model.generation_config.pad_token_id = processor.tokenizer.eos_token_id

            self.model = model
            self.processor = processor
            self._uses_mm_token_type_ids = (
                'mm_token_type_ids' in inspect.signature(model.forward).parameters
            )

    def updateParam(self, param_key: str, param_content) -> None:
        if param_key == 'device':
            previous_device = self.device
            super().updateParam(param_key, param_content)
            device = self.params['device']['value']
            if previous_device != device and self.model is not None:
                try:
                    self.model.to(device=device, dtype=self._dtype_for_device(device))
                except Exception:
                    self.params['device']['value'] = previous_device
                    self.device = previous_device
                    raise
                if device == 'cpu' and previous_device in {'cuda', 'xpu', 'mps'}:
                    soft_empty_cache()
            self.device = device
        else:
            super().updateParam(param_key, param_content)
