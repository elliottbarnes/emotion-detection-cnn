"""Check every displayed feature and score against the Keras model in inference mode."""
import contextlib
import hashlib
import io
from pathlib import Path
import subprocess
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = ROOT / "out/emotion_model.h5"
sys.path.insert(0, str(ROOT / "src"))


def synthetic_images():
    row, col = np.indices((48, 48))
    return np.stack([
        np.zeros((48, 48)),
        np.full((48, 48), 255),
        (row * 17 + col * 31 + row * col) % 256,
        ((row // 4 + col // 7) % 2) * 255,
        np.random.default_rng(2021).uniform(0, 255, (48, 48)),
    ]).astype("<f4")


def browser_predictions(images):
    # Exchange float32 buffers over stdio. No server, user input, or test data on disk.
    runner = """
      import {readFileSync} from 'node:fs';
      import {createModel} from './demo/inference.js';
      const predict = createModel(Uint8Array.from(readFileSync('demo/weights.bin')).buffer);
      const input = new Float32Array(Uint8Array.from(readFileSync(0)).buffer);
      for (let start = 0; start < input.length; start += 2304) {
        const {scores, maps} = predict(input.subarray(start, start + 2304));
        for (const arr of [Float32Array.from(scores), ...maps.map(m => m.values)]) {
          process.stdout.write(Buffer.from(arr.buffer, arr.byteOffset, arr.byteLength));
        }
      }
    """
    output = subprocess.run(["node", "--input-type=module", "-e", runner], cwd=ROOT,
                            input=images.tobytes(), stdout=subprocess.PIPE, check=True, timeout=60)
    return np.frombuffer(output.stdout, dtype="<f4").reshape(len(images), -1)


class BrowserParityTests(unittest.TestCase):
    def test_scores_and_all_four_pooled_maps(self):
        import tensorflow as tf
        from model import EmotionDetectionModel

        self.assertEqual(hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest(),
                         "d18b1e7259d2dc7dc012ec1fd19e743ce3f17268d4ac5c321df492ead26f5e0c")
        # Rebuild from reviewed source. Only the learned weights are loaded.
        with contextlib.redirect_stdout(io.StringIO()):
            model = EmotionDetectionModel({}, 2).create_sequential_model()
        model.load_weights(CHECKPOINT)
        pools = [layer.output for layer in model.layers if isinstance(layer, tf.keras.layers.MaxPooling2D)]
        self.assertEqual(len(pools), 4)
        reference = tf.keras.Model(inputs=model.inputs[0], outputs=[model.outputs[0], *pools])
        images = synthetic_images()
        actual = browser_predictions(images)
        start = 0
        for i, tensor in enumerate(reference(images[..., None] / 255.0, training=False)):
            expected = tensor.numpy().reshape(len(images), -1)
            stop = start + expected.shape[1]
            with self.subTest(output=i):
                # Kernel reductions differ across platforms and CPU instruction sets.
                np.testing.assert_allclose(actual[:, start:stop], expected, rtol=2e-4,
                                           atol=1e-5 if i == 0 else 1e-4)
            start = stop
        self.assertEqual(actual.shape[1], start)


if __name__ == "__main__":
    unittest.main()
