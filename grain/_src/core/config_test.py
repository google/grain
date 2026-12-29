"""Tests for Grain configuration."""

from unittest import mock

from absl import flags
from absl.testing import absltest
from grain._src.core import config


class ConfigTest(absltest.TestCase):

  def test_update_before_flag_parsing(self):
    unparsed = flags.FlagValues()
    flags.DEFINE_bool('grain_py_debug_mode', False, '', flag_values=unparsed)
    with mock.patch.object(flags, 'FLAGS', unparsed):
      self.assertFalse(config.config.get_or_default('py_debug_mode'))
      config.config.update('py_debug_mode', True)
      self.assertTrue(config.config.get_or_default('py_debug_mode'))
      self.assertFalse(unparsed.is_parsed())


if __name__ == '__main__':
  absltest.main()
