# Copyright 2023 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Testes for tree_lib.py with JAX dependency present."""

from absl.testing import absltest
from grain._src.core import tree_lib
from grain._src.core import tree_lib_test
import jax
from jax import numpy as jnp
import numpy as np


class MyTree:

  def __init__(self, a, b):
    self.a = a
    self.b = b

  def __eq__(self, other):
    return self.a == other.a and self.b == other.b


class TreeJaxTest(tree_lib_test.TreeTest):

  def test_map_custom_tree(self):
    jax.tree_util.register_pytree_node(
        MyTree, lambda t: ((t.a, t.b), None), lambda _, args: MyTree(*args)
    )
    self.assertEqual(
        tree_lib.map_structure(lambda x: x + 1, MyTree(1, 2)), MyTree(2, 3)
    )

  def test_estimate_byte_size_counts_jax_arrays(self):
    structure = {
        "a": jnp.ones((2, 3), dtype=jnp.float32),
        "b": [jnp.ones(5, dtype=jnp.bfloat16), np.ones(4, dtype=np.int8)],
        "c": b"abc",
        "d": 1,
    }
    self.assertEqual(
        tree_lib.estimate_byte_size(structure), 2 * 3 * 4 + 5 * 2 + 4 + 3
    )

  def test_estimate_byte_size_counts_single_jax_array(self):
    self.assertEqual(
        tree_lib.estimate_byte_size(jnp.zeros((4, 4), dtype=jnp.int32)),
        4 * 4 * 4,
    )


if __name__ == "__main__":
  absltest.main()
