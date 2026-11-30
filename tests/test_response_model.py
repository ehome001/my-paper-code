import unittest

import numpy as np

from sno2_chgnet.response_model import (
    ResponseParameters,
    campbell_sellers_adsorption_entropy,
    normalized_response,
)


class ResponseModelTests(unittest.TestCase):
    def test_manuscript_temperature_points(self):
        result = normalized_response([300, 400, 500, 600, 700])
        np.testing.assert_allclose(
            result["response_normalized"],
            [0.18527819, 0.78909051, 1.0, 0.97285052, 0.90255492],
            rtol=1e-7,
        )
        self.assertEqual(result["temperature_K"][np.argmax(result["response"])], 500)
        self.assertAlmostEqual(result["theta_CO"][0], 0.252150111, places=7)
        self.assertAlmostEqual(result["theta_O"][0], 0.91618281, places=7)

    def test_pressure_scan_peak_on_manuscript_grid(self):
        for ppm in [1, 10, 100, 1000, 10000]:
            result = normalized_response([300, 400, 500, 600, 700], p_co=ppm * 1e-6)
            self.assertEqual(result["temperature_K"][np.argmax(result["response"])], 500)
            self.assertAlmostEqual(np.max(result["response_normalized"]), 1.0)

    def test_campbell_sellers_co_value(self):
        s_gas_ev = 197.7 / 96485.33212
        delta_s = campbell_sellers_adsorption_entropy(s_gas_ev)
        self.assertAlmostEqual(float(delta_s), -0.00090, places=5)


if __name__ == "__main__":
    unittest.main()
