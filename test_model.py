import unittest

import torch

from config import Config
from model import Model


class PackedAttentionTest(unittest.TestCase):
    @torch.inference_mode()
    def test_padding_preserves_document_boundaries(self):
        cfg = Config(vocab_size=16, d_model=8, n_layers=2, n_heads=2, n_kv_heads=1,
                     d_ff=16, max_seq_len=8, sliding_window=2, global_attention_every=2,
                     use_mtp=False, grad_checkpointing=False)
        model = Model(cfg).eval()
        masks = {}

        def capture(layer, args, kwargs):
            masks[layer.local] = kwargs["attn_mask"][0, 0]

        for layer in model.layers:
            layer.register_forward_pre_hook(capture, with_kwargs=True)

        # The first 1 ends a document. The second 1 is padding.
        tokens = torch.tensor([[2, 1, 4, 5, 6, 1, 7]])
        valid = torch.tensor([[True, True, True, True, True, False, True]])
        model(tokens, eos_token_id=1, key_padding_mask=valid)

        for local in (True, False):
            mask = masks[local]
            self.assertFalse(mask[2, 1].item())
            self.assertTrue(mask[3, 2].item())
            self.assertEqual(mask[4, 2].item(), not local)
            self.assertFalse(mask[2, 3].item())
            self.assertTrue(mask[5, 5].item())
            self.assertFalse(mask[6, 5].item())
            self.assertEqual(mask[6, 4].item(), not local)
