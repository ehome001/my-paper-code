import unittest

from sno2_chgnet.calculations import (
    adsorption_energy,
    coverage_adsorption_energy,
    interaction_energy,
    thermal_correction,
)


class CalculationTests(unittest.TestCase):
    def test_energy_definitions(self):
        self.assertAlmostEqual(adsorption_energy(-105, -90, -14), -1)
        self.assertAlmostEqual(coverage_adsorption_energy(-118, -90, -14, 2), 0.0)
        self.assertAlmostEqual(interaction_energy(-106, -96, -95, -90), -5)

    def test_thermal_correction_uses_actual_adsorbate_atom_count(self):
        value = thermal_correction(
            e_ads_0k=-0.40,
            e_system_0k=-1000.0,
            potential_per_atom=[-10.0, -10.0, -9.9, -9.9],
            n_total=100,
            n_adsorbate_atoms=3,
        )
        self.assertAlmostEqual(value, -0.10)

    def test_invalid_atom_count_is_rejected(self):
        with self.assertRaises(ValueError):
            thermal_correction(-0.4, -1000, [-10, -10], 100, 0)


if __name__ == "__main__":
    unittest.main()
