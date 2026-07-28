import unittest

import router_server


class RouterModelResolutionTests(unittest.TestCase):
    def test_resolve_model_keeps_available_model(self):
        available_models = ["phi4-mini", "qwen2.5-coder", "llama3.1"]
        self.assertEqual(router_server.resolve_model_for_request("qwen2.5-coder", available_models), "qwen2.5-coder")

    def test_resolve_model_falls_back_when_missing(self):
        available_models = ["phi4-mini", "llama3.1"]
        self.assertEqual(router_server.resolve_model_for_request("deepseek-r1", available_models), "llama3.1")

    def test_resolve_model_uses_priority_fallback_by_intent(self):
        available_models = ["phi4-mini", "qwen2.5", "llama3.1"]
        self.assertEqual(router_server.resolve_model_for_request("deepseek-r1", available_models, "Reasoning"), "qwen2.5")


if __name__ == "__main__":
    unittest.main()
