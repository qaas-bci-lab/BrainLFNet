import unittest
import numpy as np

from brainlfnet.synthesis import synthesize_tes, synthesize_ti, ti_envelope


class SynthesisTest(unittest.TestCase):
    names = ("C3", "Fp2", "P8")
    field = np.array([[[1., 0., 0.], [0., 1., 0.], [0., 0., 2.]]])

    def test_reference_return(self):
        y = synthesize_tes(self.field, {"C3": 2, "Iz": -2}, self.names)
        np.testing.assert_array_equal(y, [[2, 0, 0]])

    def test_signed_superposition(self):
        y = synthesize_tes(self.field, {"C3": 1, "P8": -.5, "Fp2": -.5}, self.names)
        np.testing.assert_array_equal(y, [[1, -.5, -1]])

    def test_invalid_currents(self):
        for m in [{"C3": 1}, {"C3": np.nan}, {"Cz": 1, "Iz": -1}, {"C3": "2"}, {}]:
            self.assertRaises(ValueError, synthesize_tes, self.field, m, self.names)
        self.assertRaises(ValueError, synthesize_tes, self.field, {"Iz": 0})

    def test_ti_limits(self):
        a = np.array([[1, 0, 0], [2, 0, 0], [1, 0, 0], [0, 0, 0], [3, 1, 0]])
        b = np.array([[0, 1, 0], [-1, 0, 0], [1, 0, 0], [1, 2, 3], [1, 0, 0]])
        expected = [np.sqrt(2), 2, 2, 0, 2]
        np.testing.assert_allclose(ti_envelope(a, b), expected)
        np.testing.assert_allclose(ti_envelope(-b, a), expected)

    def test_ti_carriers(self):
        x = synthesize_ti(self.field, {"C3": 1, "Iz": -1}, {"Fp2": 1, "Iz": -1}, self.names)
        np.testing.assert_allclose(x, [np.sqrt(2)])
        self.assertRaises(ValueError, synthesize_ti, self.field, {"C3": 1}, {"P8": -1}, self.names)
