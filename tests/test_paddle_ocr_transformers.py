import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
from safetensors.torch import save_file
import torch
from transformers import PaddleOCRVLConfig, PaddleOCRVLForConditionalGeneration

from ballontranslator.modules.ocr import ocr_paddleVL_manga
from ballontranslator.modules.ocr.base import OCRBase
from ballontranslator.utils.textblock import TextBlock


class PaddleOCRTransformersTests(unittest.TestCase):
    def test_legacy_checkpoint_preserves_weights_and_position_embeddings(self) -> None:
        # The downloaded checkpoint has flat text config and independent output weights.
        config = {
            'model_type': 'paddleocr_vl', 'tie_word_embeddings': False,
            'vocab_size': 16, 'hidden_size': 32, 'intermediate_size': 64,
            'num_hidden_layers': 1, 'num_attention_heads': 4,
            'num_key_value_heads': 2, 'head_dim': 8,
            'image_token_id': 13, 'vision_start_token_id': 12, 'vision_end_token_id': 14,
            'rope_scaling': {'rope_type': 'default', 'mrope_section': [1, 1, 2]},
            'vision_config': {
                'model_type': 'paddleocr_vl', 'hidden_size': 32,
                'intermediate_size': 64, 'num_hidden_layers': 1,
                'num_attention_heads': 4, 'image_size': 8, 'patch_size': 2,
            },
        }
        native_config = PaddleOCRVLConfig(**copy.deepcopy(config))
        native_config.tie_word_embeddings = False
        original = PaddleOCRVLForConditionalGeneration(native_config)
        embeddings = original.model.visual.vision_model.embeddings
        with torch.no_grad():
            original.get_input_embeddings().weight.fill_(1)
            original.get_output_embeddings().weight.fill_(2)
            embeddings.patch_embedding.weight.zero_()
            embeddings.patch_embedding.bias.zero_()
            positions = torch.arange(16 * 32, dtype=torch.float32).reshape(16, 32).square() / 512
            embeddings.position_embedding.weight.copy_(positions)
        legacy_weights = {
            key.replace('model.visual.', 'visual.')
               .replace('model.projector.', 'mlp_AR.')
               .replace('model.language_model.', 'model.'): tensor
            for key, tensor in original.state_dict().items()
        }
        processor = Mock(return_value={
            'input_ids': torch.tensor([[1, 12, 13, 13, 13, 13, 14, 2]]),
            'attention_mask': torch.ones(1, 8, dtype=torch.long),
            'pixel_values': torch.zeros(16, 3, 2, 2),
            'image_grid_thw': torch.tensor([[1, 4, 4]]),
        })
        processor.tokenizer.eos_token_id = 2
        processor.batch_decode.return_value = ['recognized']
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, 'config.json').write_text(json.dumps(config), encoding='utf-8')
            save_file(legacy_weights, str(Path(tmp, 'model.safetensors')))
            with patch.object(ocr_paddleVL_manga, 'MODEL_PATH', tmp), \
                    patch.object(ocr_paddleVL_manga.AutoProcessor, 'from_pretrained', return_value=processor):
                ocr = ocr_paddleVL_manga.PaddleOCRVLManga(device='cpu', max_new_tokens=2)
                self.addCleanup(ocr.unload_model)
                ocr.load_model()

        self.assertFalse(ocr.model.training)
        self.assertEqual(ocr.model.dtype, torch.float32)
        self.assertIsNot(ocr.model.get_input_embeddings().weight, ocr.model.get_output_embeddings().weight)
        loaded_weights = ocr.model.state_dict()
        for key, expected in original.state_dict().items():
            torch.testing.assert_close(loaded_weights[key], expected, rtol=0, atol=0)
        # A non-square image grid must retain the legacy bilinear interpolation.
        actual = ocr.model.model.visual.vision_model.embeddings(
            torch.zeros(1, 6, 3, 2, 2), torch.tensor([[1, 2, 3]]),
        )
        expected = torch.nn.functional.interpolate(
            positions.T.reshape(1, 32, 4, 4), size=(2, 3), mode='bilinear', align_corners=False,
        ).flatten(2).squeeze(0).T
        torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-5)

        captured_positions = []

        def capture_positions(module: torch.nn.Module, args: tuple, kwargs: dict) -> None:
            captured_positions.append(kwargs['position_ids'].clone())

        hook = ocr.model.model.language_model.register_forward_pre_hook(capture_positions, with_kwargs=True)
        self.addCleanup(hook.remove)
        self.assertEqual(ocr.ocr_img(np.zeros((8, 8, 3), dtype=np.uint8)), ['recognized'])
        # Four image tokens occupy a 2x2 spatial grid, not four successive text positions.
        expected_positions = torch.tensor([
            [[0, 1, 2, 3, 4, 5, 6, 7]],
            [[0, 1, 2, 2, 2, 2, 4, 5]],
            [[0, 1, 2, 2, 3, 3, 4, 5]],
            [[0, 1, 2, 3, 2, 3, 4, 5]],
        ])
        torch.testing.assert_close(captured_positions[0], expected_positions)
        torch.testing.assert_close(captured_positions[1], torch.tensor([[[8]], [[6]], [[6]], [[6]]]))

    def test_update_param_device_moves_model_with_matching_dtype(self) -> None:
        ocr = ocr_paddleVL_manga.PaddleOCRVLManga(device='cuda')
        mock_model = Mock()
        ocr.model = mock_model

        ocr.updateParam('device', 'cpu')
        self.assertEqual(ocr.device, 'cpu')
        mock_model.to.assert_called_once_with(device='cpu', dtype=torch.float32)

        mock_model.reset_mock()
        ocr.updateParam('device', 'cuda')
        self.assertEqual(ocr.device, 'cuda')
        mock_model.to.assert_called_once_with(device='cuda', dtype=torch.float16)

        mock_model.reset_mock()
        ocr.updateParam('batch size', 4)
        mock_model.to.assert_not_called()

        unloaded = ocr_paddleVL_manga.PaddleOCRVLManga(device='cuda')
        unloaded.updateParam('device', 'cpu')
        self.assertEqual(unloaded.device, 'cpu')
        self.assertIsNone(unloaded.model)

    def test_batch_size_one_delegates_to_base_single_crop_loop(self) -> None:
        ocr = ocr_paddleVL_manga.PaddleOCRVLManga(device='cpu', **{'batch size': 1})
        img = np.zeros((20, 20, 3), dtype=np.uint8)
        blks = [TextBlock(xyxy=[0, 0, 10, 10])]
        with patch.object(OCRBase, '_ocr_blk_list', return_value=None) as base_loop:
            ocr._ocr_blk_list(img, blks)
        base_loop.assert_called_once()

    def test_batched_ocr_uses_left_padding_skips_empty_boxes_and_preserves_order(self) -> None:
        ocr = ocr_paddleVL_manga.PaddleOCRVLManga(device='cpu', **{'batch size': 2})

        class FakeModel:
            def __init__(self) -> None:
                self.device = torch.device('cpu')
                self.config = type('Cfg', (), {'image_token_id': 13})()
                self.generate_calls = []

            def forward(self, input_ids=None, mm_token_type_ids=None):
                return None

            def generate(self, **kwargs):
                self.generate_calls.append(kwargs)
                batch = kwargs['input_ids'].shape[0]
                prompt_len = kwargs['input_ids'].shape[1]
                return torch.zeros((batch, prompt_len + 2), dtype=torch.long)

        fake_model = FakeModel()
        observed_processor_calls = []

        class FakeTokenizer:
            padding_side = 'right'

        class FakeProcessor:
            tokenizer = FakeTokenizer()

            @staticmethod
            def apply_chat_template(messages, tokenize=False, add_generation_prompt=True):
                return 'prompt'

            def __call__(self, **kwargs):
                observed_processor_calls.append(
                    (kwargs.get('padding'), self.tokenizer.padding_side, len(kwargs['images']))
                )
                return {
                    'input_ids': torch.tensor([[0, 13, 2], [1, 13, 2]], dtype=torch.long),
                    'attention_mask': torch.tensor([[0, 1, 1], [1, 1, 1]], dtype=torch.long),
                }

            @staticmethod
            def batch_decode(generated_tokens, skip_special_tokens=True):
                return ['line1\nline2', 'second']

        ocr.model = fake_model
        ocr.processor = FakeProcessor()

        img = np.zeros((20, 20, 3), dtype=np.uint8)
        blk_valid_1 = TextBlock(xyxy=[0, 0, 8, 8])
        blk_empty = TextBlock(xyxy=[10, 10, 10, 15])
        blk_valid_2 = TextBlock(xyxy=[5, 5, 18, 18])

        ocr._ocr_blk_list(img, [blk_valid_1, blk_empty, blk_valid_2])

        self.assertEqual(observed_processor_calls, [(True, 'left', 2)])
        self.assertEqual(len(fake_model.generate_calls), 1)
        gen_kwargs = fake_model.generate_calls[0]
        self.assertIn('attention_mask', gen_kwargs)
        self.assertIn('mm_token_type_ids', gen_kwargs)
        torch.testing.assert_close(
            gen_kwargs['mm_token_type_ids'],
            torch.tensor([[0, 1, 0], [0, 1, 0]], dtype=torch.long),
        )
        self.assertEqual(blk_valid_1.text, ['line1', 'line2'])
        self.assertEqual(blk_empty.text, '')
        self.assertEqual(blk_valid_2.text, ['second'])

        # Oversized crops must still be scaled down to max_dim <= 1024 before OCR.
        huge = np.zeros((2048, 1024, 3), dtype=np.uint8)
        resized = ocr._prepare_crop(huge)
        self.assertLessEqual(max(resized.shape[:2]), 1024)

    def test_batched_ocr_halves_batch_on_oom_and_reraises_at_size_one(self) -> None:
        ocr = ocr_paddleVL_manga.PaddleOCRVLManga(device='cuda', **{'batch size': 8})
        img = np.zeros((30, 30, 3), dtype=np.uint8)
        blks = [TextBlock(xyxy=[i, i, i + 5, i + 5]) for i in range(5)]
        call_sizes = []

        def fake_batch(crops):
            call_sizes.append(len(crops))
            if len(crops) > 2:
                raise torch.OutOfMemoryError('CUDA out of memory')
            return [[f'text_{c.shape[0]}_{idx}'] for idx, c in enumerate(crops)]

        with patch.object(ocr, '_ocr_crops_batch', side_effect=fake_batch), \
                patch.object(torch.cuda, 'empty_cache') as empty_cache, \
                patch.object(ocr.logger, 'warning') as log_warning:
            ocr._ocr_blk_list(img, blks)

        self.assertEqual(call_sizes, [5, 2, 2, 1])
        empty_cache.assert_called_once()
        log_warning.assert_called_once()
        self.assertEqual([b.text for b in blks], [['text_5_0'], ['text_5_1'], ['text_5_0'], ['text_5_1'], ['text_5_0']])

        with patch.object(ocr, '_ocr_crops_batch', side_effect=torch.OutOfMemoryError('oom at 1')), \
                patch.object(torch.cuda, 'empty_cache') as empty_cache_single:
            with self.assertRaises(torch.OutOfMemoryError):
                ocr._run_batches_with_oom_fallback([np.zeros((8, 8, 3), dtype=np.uint8)], 4)
        empty_cache_single.assert_called_once()

    def test_update_param_device_rolls_back_on_error_and_clears_cache_on_cpu_switch(self) -> None:
        ocr = ocr_paddleVL_manga.PaddleOCRVLManga(device='cuda')
        mock_model = Mock()
        ocr.model = mock_model

        with patch.object(ocr_paddleVL_manga, 'soft_empty_cache') as clear_cache:
            ocr.updateParam('device', 'cpu')
        clear_cache.assert_called_once()
        self.assertEqual(ocr.device, 'cpu')

        mock_model.to.side_effect = RuntimeError('cuda move failed')
        with self.assertRaisesRegex(RuntimeError, 'cuda move failed'):
            ocr.updateParam('device', 'cuda')
        self.assertEqual(ocr.device, 'cpu')
        self.assertEqual(ocr.params['device']['value'], 'cpu')

    def test_batched_ocr_sorts_by_area_preserves_order_and_respects_stop_event(self) -> None:
        import threading
        from ballontranslator.modules.exceptions import LLMRequestStopped

        ocr = ocr_paddleVL_manga.PaddleOCRVLManga(device='cpu', **{'batch size': 2})
        img = np.zeros((40, 40, 3), dtype=np.uint8)
        blks = [
            TextBlock(xyxy=[0, 0, 20, 20]),  # area 400
            TextBlock(xyxy=[0, 0, 4, 4]),    # area 16
            TextBlock(xyxy=[0, 0, 5, 5]),    # area 25
        ]
        batch_shapes = []

        def fake_batch(crops):
            batch_shapes.append([c.shape[:2] for c in crops])
            return [[f'{c.shape[0]}x{c.shape[1]}'] for c in crops]

        with patch.object(ocr, '_ocr_crops_batch', side_effect=fake_batch):
            ocr._ocr_blk_list(img, blks)

        # Small crops (4x4, 5x5) bucket together before large 20x20, while output keeps block order.
        self.assertEqual(batch_shapes, [[(4, 4), (5, 5)], [(20, 20)]])
        self.assertEqual([b.text for b in blks], [['20x20'], ['4x4'], ['5x5']])

        stop_event = threading.Event()
        stop_event.set()
        ocr.set_stop_event(stop_event)
        with self.assertRaises(LLMRequestStopped):
            ocr._ocr_blk_list(img, blks)


if __name__ == '__main__':
    unittest.main()
