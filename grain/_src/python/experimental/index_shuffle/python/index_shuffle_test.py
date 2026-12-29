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
"""Minimal unit test for the Python wrapper of index_shuffle."""

from absl.testing import absltest
from absl.testing import parameterized
from grain._src.python.experimental.index_shuffle.python import index_shuffle_module as index_shuffle


class IndexShuffleTest(parameterized.TestCase):

  def test_index_shuffle(self):
    max_index = 46_204
    seen = set()
    for x in range(max_index + 1):
      y = index_shuffle.index_shuffle(x, max_index, seed=52, rounds=4)
      self.assertBetween(y, 0, max_index)
      seen.add(y)
    self.assertLen(seen, max_index + 1)

  def test_index_shuffle_huge_number(self):
    max_index = 1_234_567_891
    seen = set()
    for x in range(10_000):
      y = index_shuffle.index_shuffle(x, max_index, seed=27, rounds=4)
      self.assertBetween(y, 0, max_index)
      seen.add(y)
    self.assertLen(seen, 10_000)

  def test_index_shuffle_is_bijective_at_even_power_of_two_boundary(self):
    max_index = 2**16
    seen = {
        index_shuffle.index_shuffle(x, max_index, seed=0, rounds=4)
        for x in range(max_index + 1)
    }
    self.assertLen(seen, max_index + 1)

  def test_index_shuffle_single_record(self):
    self.assertEqual(
        0, index_shuffle.index_shuffle(index=0, max_index=0, seed=0, rounds=4)
    )

  def test_index_shuffle_invalid_rounds(self):
    regex = r'rounds must be an even integer between 4 and 1024'
    with self.assertRaisesRegex(ValueError, regex):
      index_shuffle.index_shuffle(index=0, max_index=8, seed=33, rounds=2)
    with self.assertRaisesRegex(ValueError, regex):
      index_shuffle.index_shuffle(index=0, max_index=8, seed=33, rounds=1025)
    with self.assertRaisesRegex(ValueError, regex):
      index_shuffle.index_shuffle(index=0, max_index=8, seed=76, rounds=5)

  def test_index_shuffle_rounds_too_large(self):
    regex = r'rounds must be an even integer between 4 and 1024'
    with self.assertRaisesRegex(ValueError, regex):
      index_shuffle.index_shuffle(
          index=0, max_index=1, seed=0, rounds=4294967294
      )

  def test_index_shuffle_invalid_index(self):
    regex = r'index must be in \[0, max_index\]'
    with self.assertRaisesRegex(ValueError, regex):
      index_shuffle.index_shuffle(index=-1, max_index=8, seed=33, rounds=4)
    with self.assertRaisesRegex(ValueError, regex):
      index_shuffle.index_shuffle(index=9, max_index=8, seed=76, rounds=4)


if __name__ == '__main__':
  absltest.main()
