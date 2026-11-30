"""Pure numerical implementation of manuscript Eqs. (5)-(11).

Energies use eV, entropies use eV/K, temperatures use K, and partial pressures
are dimensionless after division by the 1 atm standard pressure.
"""

from dataclasses import dataclass

import numpy as np

K_B_EV_PER_K = 8.617333262e-5
R_EV_PER_MOL_K = 8.617333262e-5


@dataclass(frozen=True)
class ResponseParameters:
    e_ads_co: float = -0.48
    e_ads_o: float = -0.22
    delta_s_co: float = -0.90e-3
    delta_s_o: float = -0.46e-3
    activation_energy: float = 0.65
    p_co: float = 1.0e-4
    p_o2: float = 0.21
    beta: float = 0.5


def campbell_sellers_adsorption_entropy(s_gas):
    """Eq. (11): Delta S_ads = -0.30 S_gas - 3.3 R.

    Both input and output use eV/K per mole. The response calculation uses the
    rounded Table 1 entropy parameters directly rather than refitting them.
    """
    return -0.30 * np.asarray(s_gas, dtype=float) - 3.3 * R_EV_PER_MOL_K


def equilibrium_constant(temperature, e_ads, delta_s):
    """Eqs. (7) and (9): entropy-prefactored Langmuir equilibrium constant."""
    temperature = np.asarray(temperature, dtype=float)
    if np.any(temperature <= 0):
        raise ValueError("Temperature must be positive")
    return np.exp(delta_s / K_B_EV_PER_K) * np.exp(
        -e_ads / (K_B_EV_PER_K * temperature)
    )


def langmuir_coverage(equilibrium, pressure, exponent=1.0):
    """Evaluate Eq. (6) or the dissociative form in Eq. (8)."""
    pressure = np.asarray(pressure, dtype=float)
    if np.any(pressure < 0):
        raise ValueError("Partial pressure cannot be negative")
    term = equilibrium * pressure**exponent
    return term / (1.0 + term)


def response(temperature, parameters=ResponseParameters(), p_co=None):
    """Return coverages, Arrhenius factor, and unnormalized Eq. (5) response."""
    parameters = parameters if isinstance(parameters, ResponseParameters) else ResponseParameters(**parameters)
    p_co = parameters.p_co if p_co is None else p_co
    k_co = equilibrium_constant(
        temperature, parameters.e_ads_co, parameters.delta_s_co
    )
    k_o = equilibrium_constant(
        temperature, parameters.e_ads_o, parameters.delta_s_o
    )
    theta_co = langmuir_coverage(k_co, p_co)
    theta_o = langmuir_coverage(k_o, parameters.p_o2, parameters.beta)
    arrhenius = np.exp(
        -parameters.activation_energy
        / (K_B_EV_PER_K * np.asarray(temperature, dtype=float))
    )
    return {
        "temperature_K": np.asarray(temperature, dtype=float),
        "p_co": np.asarray(p_co, dtype=float),
        "theta_CO": theta_co,
        "theta_O": theta_o,
        "arrhenius": arrhenius,
        "response": theta_co * theta_o * arrhenius,
    }


def normalized_response(temperature, parameters=ResponseParameters(), p_co=None):
    """Normalize each evaluated curve to its maximum on the supplied T grid."""
    result = response(temperature, parameters=parameters, p_co=p_co)
    maximum = np.max(result["response"], axis=-1, keepdims=True)
    if np.any(maximum == 0):
        raise ValueError("Cannot normalize a response curve that is identically zero")
    result["response_normalized"] = result["response"] / maximum
    return result
