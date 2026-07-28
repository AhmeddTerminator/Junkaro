import unittest

from main import AssistantBackend, _import_name_from_requirement, extract_last_user_message, extract_response_content, get_target_model


class MainHelpersTests(unittest.TestCase):
    def test_extract_last_user_message_returns_latest_user_content(self):
        messages = [
            {"role": "system", "content": "You are helpful"},
            {"role": "user", "content": "Hello there"},
            {"role": "assistant", "content": "Hi"},
            {"role": "user", "content": "How are you?"},
        ]

        self.assertEqual(extract_last_user_message(messages), "How are you?")

    def test_extract_last_user_message_returns_empty_string_when_missing(self):
        self.assertEqual(extract_last_user_message([]), "")

    def test_get_target_model_uses_mapping_and_default(self):
        self.assertEqual(get_target_model("Coding"), "qwen2.5-coder")
        self.assertEqual(get_target_model("Unknown"), "llama3.1")

    def test_import_name_from_requirement_converts_hyphen_to_underscore(self):
        self.assertEqual(_import_name_from_requirement("faster-whisper>=1.0.0"), "faster_whisper")

    def test_backend_available_models_returns_list(self):
        backend = AssistantBackend()
        models = backend.refresh_model_list()
        self.assertIsInstance(models, list)

    def test_extract_response_content_handles_dict_response(self):
        response = {"message": {"content": "Hello world"}}
        self.assertEqual(extract_response_content(response), "Hello world")

    def test_extract_response_content_handles_object_response(self):
        class Message:
            def __init__(self, content):
                self.content = content

        class ResponseObject:
            def __init__(self, message):
                self.message = message

        response = ResponseObject(Message("Hello object"))
        self.assertEqual(extract_response_content(response), "Hello object")


if __name__ == "__main__":
    unittest.main()
