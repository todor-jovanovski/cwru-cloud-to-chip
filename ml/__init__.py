"""ml package.

TF 2.16 ships Keras 3 by default, but tensorflow-model-optimization (0.8.0) requires the
legacy Keras 2 API exposed by the `tf_keras` package. Setting this env var *before* TensorFlow
is imported makes `tf.keras` resolve to tf_keras everywhere in the project, so pruning/QAT and
the TFLite converter all see a consistent Keras. Must be set before the first `import tensorflow`.
"""

import os

os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")
# Quieter TF logs: 0=all, 1=no INFO, 2=no WARNING, 3=no ERROR.
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "1")
