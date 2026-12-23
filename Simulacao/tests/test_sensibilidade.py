import math

import pytest

import sensibilidade as sens
import simulador_ioe as sim


def test_crossover_matches_simulator_power():
    d = sens.crossover(**sens.PROCESSING)
    assert d == pytest.approx(1750.0)
    assert sim.infrastructure_power_kw("proposta", 1749) > sim.infrastructure_power_kw("referencia", 1749)
    assert sim.infrastructure_power_kw("proposta", 1751) < sim.infrastructure_power_kw("referencia", 1751)
    assert math.isnan(sens.crossover(0.75, 0.0003, 1.10, 0.00035))


def test_analytic_p95_close_to_campaign():
    # Valores médios de C08 na campanha: 423,01 e 133,57 ms.
    assert sens.p95_cloud(2500) == pytest.approx(423.01, rel=0.01)
    assert sens.p95_fog(2500) == pytest.approx(133.57, rel=0.01)
