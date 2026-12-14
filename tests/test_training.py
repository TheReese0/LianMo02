"""Offline integration tests. Real PyTorch/PEFT, random tiny net, no model download."""
import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import check_environment
import studio
from test_core import Tokenizer, model_input


@unittest.skipIf(studio.dispatch("info", {})["missing"], "ML dependencies are not installed")
class TrainingTests(unittest.TestCase):
    def test_device_check(self):
        result = check_environment.self_test("cpu")
        self.assertTrue(result["base_unchanged"])
        self.assertTrue(result["adapter_reload"])
        self.assertGreater(result["max_logit_delta"], 0)

    def test_shared_training_and_compare(self):
        import torch
        from transformers import Qwen2Config, Qwen2ForCausalLM

        def tiny(config):
            # Do not invoke the loader for pretrained weights in this test.
            torch.manual_seed(23)
            cfg = Qwen2Config(vocab_size=64, hidden_size=32, intermediate_size=48,
                              num_hidden_layers=1, num_attention_heads=4,
                              num_key_value_heads=2, max_position_embeddings=512,
                              bos_token_id=1, eos_token_id=2, pad_token_id=0)
            cfg._attn_implementation = "eager"
            return Tokenizer(), Qwen2ForCausalLM(cfg), "cpu"

        data = model_input("--device", "cpu", "--epochs", "2", "--batch", "2")
        data["train"] = data["train"][:3]
        data["valid"] = data["valid"][:1]
        data["tests"] = data["tests"][:1]
        studio.stop.clear()
        self.addCleanup(studio.clear)
        with tempfile.TemporaryDirectory() as folder, \
                patch.object(studio, "RUNS", Path(folder)), \
                patch.object(studio, "base_model", side_effect=tiny) as loader:
            key = studio.train(data)
            studio.clear()
            version = studio.version(key)
            path = Path(folder)/key
            self.assertEqual(version["steps"], 4)
            self.assertIn(version["bestEpoch"], [1, 2])
            self.assertGreater(version["adapter_max_delta"], 0)
            self.assertGreater(version["max_grad_norm"], 0)
            self.assertTrue((path/"adapter/adapter_model.safetensors").is_file())
            with (path/"loss.csv").open(newline="", encoding="utf-8") as f:
                self.assertEqual(len(list(csv.DictReader(f))), 3)
            lines = (path/"train.jsonl").read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), 3)
            self.assertEqual(json.loads(lines[0])["messages"][-1]["role"], "assistant")
            req = {"id": key, "device": "cpu", "items": data["tests"], "max_new_tokens": 3}
            pairs = studio.compare(req)
            self.assertEqual(len(pairs[0]), 2)
            self.assertTrue(all(pairs[0]))
            self.assertEqual(loader.call_count, 2)
            studio.clear()
            self.assertEqual(studio.compare(req), pairs)
            studio.clear()
