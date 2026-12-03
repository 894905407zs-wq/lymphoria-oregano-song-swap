"""Offline integration of the production analysis cache."""
import contextlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import analyze_video_gemini as gemini


class GeminiCacheTests(unittest.TestCase):
    def test_identical_complete_result_reuses_without_network_and_image_change_invalidates(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            video, image, output = root/'source.mp4', root/'image.png', root/'result.json'
            video.write_bytes(b'test-video')
            image.write_bytes(b'first-image')
            prompt = root/'request.txt'; prompt.write_text('Reconstruct the current shot.')
            argv = ['analyze', str(video), '--stage', 'reverse', '--product-form', 'sachet',
                    '--prompt-file', str(prompt), '--image', str(image), '--output', str(output),
                    '--response-json', '--reuse-verified', '--allow-upload']
            response = {'candidates': [{'finishReason': 'STOP', 'content': {'parts': [{'text': '{"ok":true}'}]}}]}
            with patch.dict(os.environ, {'AIBERM_API_KEY': 'test-key'}, clear=True), patch.object(sys, 'argv', argv), \
                 patch.object(gemini.urllib.request, 'urlopen', return_value=io.BytesIO(json.dumps(response).encode())), \
                 contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(gemini.main(), 0)
            with patch.object(sys, 'argv', argv), patch.object(gemini, 'obtain_key') as key, \
                 patch.object(gemini.urllib.request, 'urlopen') as network, contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(gemini.main(), 0)
                key.assert_not_called()
                network.assert_not_called()
                image.write_bytes(b'different-image')
                with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                    gemini.main()
                network.assert_not_called()


if __name__ == '__main__':
    unittest.main()
