"""新增三卡功能CPU测试；不启动CUDA、torchrun或访问服务器。"""
import importlib.util
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from check_model_3090 import validate_rows, worker_environment


class EnvironmentTests(unittest.TestCase):
    def test_result_ids_and_device_mapping(self):
        plan = {"probes": [{"id": 0, "benchmark": "a", "index": 7, "positions": [0]}]}
        row = {"probe_id": 0, "benchmark": "a", "index": 7, "response_positions": [0],
               "physical_gpu": 5, "finite_and_normalized": True, "actor_sp4_comparison": "not_tested"}
        self.assertEqual(validate_rows(plan, [{"rows": [row]}]), [row])
        with self.assertRaises(ValueError):
            validate_rows(plan, [{"rows": [{**row, "probe_id": 9}]}])
        with self.assertRaises(ValueError):
            validate_rows(plan, [{"rows": [{**row, "physical_gpu": 0}]}])

    def test_device_mapping_preserved_and_ray_flags_removed(self):
        values = {"CUDA_VISIBLE_DEVICES": "5,6,7", "WG_PREFIX": "old",
                  "DIST_INIT_METHOD": "old-address", "RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES": "1"}
        with patch.dict(os.environ, values):
            env = worker_environment(Path("project"))
        self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "5,6,7")
        self.assertNotIn("WG_PREFIX", env)
        self.assertNotIn("DIST_INIT_METHOD", env)
        self.assertNotIn("RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES", env)
        self.assertEqual(env["HF_HUB_OFFLINE"], "1")


@unittest.skipUnless(importlib.util.find_spec("torch"), "需要CPU torch")
class TensorTests(unittest.TestCase):
    def test_expected_bf16_rounding_matches(self):
        import torch
        from weights_cpu import compare_piece
        source = torch.tensor([[.123456, -.75391], [1e-9, 2.45678]], dtype=torch.float32)
        result = compare_piece(source, source.bfloat16())
        self.assertEqual(result["mismatch_after_bf16_cast"], 0)
        self.assertGreater(result["max_abs_error_before_cast"], 0)

    def test_corrupted_weight_detected(self):
        import torch
        from weights_cpu import compare_piece
        source = torch.ones((8, 2), dtype=torch.float32)
        exported = source.bfloat16(); exported[4, 0] = 2
        self.assertEqual(compare_piece(source, exported)["mismatch_after_bf16_cast"], 1)

    def test_shape_and_dtype_not_silently_relaxed(self):
        import torch
        from weights_cpu import compare_piece
        with self.assertRaises(ValueError): compare_piece(torch.ones(3, 2), torch.ones(2, 2).bfloat16())
        with self.assertRaises(ValueError): compare_piece(torch.ones(3, 2), torch.ones(3, 2).half())

    def test_nonfinite_weights_refused(self):
        import torch
        from weights_cpu import compare_piece
        source = torch.tensor([[float("nan")]])
        with self.assertRaises(ValueError): compare_piece(source, source.bfloat16())

    def test_large_piece_chunking_and_empty_last_shard(self):
        import torch
        from weights_cpu import compare_piece
        source = torch.ones(2050, 1)
        exported = source.bfloat16(); exported[-1] = 2
        self.assertEqual(compare_piece(source, exported)["mismatch_after_bf16_cast"], 1)
        self.assertEqual(compare_piece(source[:0], exported[:0])["elements"], 0)

    def test_hf_probability_and_entropy(self):
        import torch
        from hf_worker_3090 import summarize_logits
        result = summarize_logits(torch.zeros(2, 4), [0, 3])
        self.assertTrue(result["finite_and_normalized"])
        self.assertEqual(result["target_probability"], [.25, .25])
        self.assertAlmostEqual(result["entropy"][0], 1.38629436, places=5)

    def test_nonfinite_logits_refused(self):
        import torch
        from hf_worker_3090 import summarize_logits
        with self.assertRaises(ValueError): summarize_logits(torch.tensor([[float("inf"), 0.0]]), [0])

    def test_finite_logits_with_overflowed_logp_refused(self):
        import torch
        from hf_worker_3090 import summarize_logits
        with self.assertRaises(ValueError): summarize_logits(torch.tensor([[3e38, -3e38]]), [0])


@unittest.skipUnless(importlib.util.find_spec("safetensors") and importlib.util.find_spec("torch"),
                     "需要CPU safetensors/torch")
class IndexTests(unittest.TestCase):
    def test_duplicate_hf_tensor_names_refused(self):
        import torch
        from safetensors.torch import save_file
        from weights_cpu import hf_index
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as tmp:
            root = Path(tmp)
            save_file({"a": torch.zeros(1).bfloat16()}, str(root / "part1.safetensors"))
            self.assertEqual(set(hf_index(root)), {"a"})
            save_file({"a": torch.zeros(1).bfloat16()}, str(root / "part2.safetensors"))
            with self.assertRaises(ValueError): hf_index(root)


if __name__ == "__main__":
    unittest.main()
