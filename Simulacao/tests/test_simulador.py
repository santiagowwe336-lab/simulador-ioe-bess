import numpy as np
import pandas as pd

from simulador_ioe import (
    BatteryConfig,
    ExperimentConfig,
    PRIMARY_RESULT_SPECS,
    SCENARIO_CODES,
    SCENARIOS,
    apply_scenario,
    compute_metrics,
    experiment_pairs,
    generate_base_profile,
    simulate,
    strategies_for_scenario,
    validate_scenario_definitions,
)


def setup_case(code: str, strategy: str):
    config = ExperimentConfig(days=7, replications=1, seed=1234)
    battery = BatteryConfig()
    base = generate_base_profile(config, config.seed)
    profile = apply_scenario(base, SCENARIOS[code], config)
    result = simulate(profile, SCENARIOS[code], strategy, config, battery, config.seed)
    return config, battery, result


def test_scenario_codes_are_complete_unique_and_ordered():
    validate_scenario_definitions()
    expected = tuple(f"C{index:02d}" for index in range(1, 9))
    assert SCENARIO_CODES == expected
    assert tuple(SCENARIOS) == expected
    assert tuple(scenario.code for scenario in SCENARIOS.values()) == expected
    assert tuple(specification[0] for specification in PRIMARY_RESULT_SPECS) == expected
    # C01 é uma linha de base isolada; somente C02--C08 possuem pares.
    assert tuple(experiment_pairs()) == expected[1:]


def test_base_profile_is_deterministic_and_valid():
    config = ExperimentConfig(days=2, replications=1, seed=77)
    first = generate_base_profile(config, 77)
    second = generate_base_profile(config, 77)
    pd.testing.assert_frame_equal(first, second)
    assert len(first) == 192
    assert (first["demand_user_kw"] > 0).all()
    assert (first["pv_potential_kw"] >= 0).all()


def test_energy_balance_and_soc_limits_all_controlled_scenarios():
    for code in SCENARIO_CODES:
        for strategy in strategies_for_scenario(code):
            _, battery, result = setup_case(code, strategy)
            assert result["power_balance_error_kw"].max() < 1e-8
            if strategy != "sem_bess":
                assert result["soc_pct"].min() >= battery.soc_min * 100 - 1e-8
                assert result["soc_pct"].max() <= battery.soc_max * 100 + 1e-8
            assert (result["grid_import_kw"] >= 0).all()


def test_grid_import_is_zero_during_outage():
    _, _, result = setup_case("C05", "proposta")
    outage = ~result["grid_available"]
    assert outage.any()
    assert np.allclose(result.loc[outage, "grid_import_kw"], 0.0)


def test_proposed_controller_reduces_variable_tariff_cost():
    config, battery, reference = setup_case("C03", "referencia")
    _, _, proposed = setup_case("C03", "proposta")
    ref_metrics = compute_metrics(reference, config, battery)
    prop_metrics = compute_metrics(proposed, config, battery)
    assert prop_metrics["energy_cost_brl"] < ref_metrics["energy_cost_brl"]
    assert prop_metrics["peak_period_grid_kwh"] < ref_metrics["peak_period_grid_kwh"]


def test_proposed_controller_shaves_peak():
    config, battery, reference = setup_case("C04", "referencia")
    _, _, proposed = setup_case("C04", "proposta")
    ref_metrics = compute_metrics(reference, config, battery)
    prop_metrics = compute_metrics(proposed, config, battery)
    assert prop_metrics["peak_grid_kw"] < ref_metrics["peak_grid_kw"]


def test_priority_improves_critical_load_availability():
    config, battery, reference = setup_case("C05", "referencia")
    _, _, proposed = setup_case("C05", "proposta")
    ref_metrics = compute_metrics(reference, config, battery)
    prop_metrics = compute_metrics(proposed, config, battery)
    assert prop_metrics["unserved_critical_kwh"] < ref_metrics["unserved_critical_kwh"]
    assert prop_metrics["critical_availability_pct"] > ref_metrics["critical_availability_pct"]


def test_proposed_controller_uses_more_local_generation():
    config, battery, reference = setup_case("C06", "referencia")
    _, _, proposed = setup_case("C06", "proposta")
    ref_metrics = compute_metrics(reference, config, battery)
    prop_metrics = compute_metrics(proposed, config, battery)
    assert prop_metrics["pv_utilization_pct"] > ref_metrics["pv_utilization_pct"]


def test_soc_update_matches_soc_equation():
    """Equação do SoC no TCC: SoC(t+1) = SoC(t) + [eta_c*E_carga - E_desc/eta_d] / E_cap (em %)."""
    for code in SCENARIO_CODES:
        for strategy in strategies_for_scenario(code):
            if strategy == "sem_bess":
                continue
            config, battery, result = setup_case(code, strategy)
            dt = config.step_hours
            charge_kwh = result["battery_charge_kw"] * dt
            discharge_kwh = result["battery_discharge_kw"] * dt
            expected = result["soc_before_pct"] + 100.0 * (
                battery.charge_efficiency * charge_kwh - discharge_kwh / battery.discharge_efficiency
            ) / battery.capacity_kwh
            assert np.allclose(result["soc_pct"], expected, rtol=0.0, atol=1e-9)
            # Continuidade: o estado inicial de cada intervalo é o final do anterior.
            assert np.allclose(
                result["soc_before_pct"].iloc[1:].to_numpy(),
                result["soc_pct"].iloc[:-1].to_numpy(),
                rtol=0.0,
                atol=1e-12,
            )


def test_soc_min_metrics_distinguish_initial_state():
    config, battery, reference = setup_case("C07", "referencia")
    _, _, proposed = setup_case("C07", "proposta")
    ref_metrics = compute_metrics(reference, config, battery)
    prop_metrics = compute_metrics(proposed, config, battery)
    initial_pct = SCENARIOS["C07"].initial_soc * 100.0
    assert np.isclose(proposed["soc_before_pct"].iloc[0], initial_pct)
    # O mínimo convencional (incluindo t0) não pode superar o estado inicial.
    assert prop_metrics["soc_min_incl_initial_pct"] <= initial_pct + 1e-9
    assert np.isclose(prop_metrics["soc_min_incl_initial_pct"], min(initial_pct, prop_metrics["soc_min_pct"]))
    # A proposta recompõe a reserva já no primeiro intervalo; por isso o mínimo
    # calculado apenas após as decisões (k >= 1) supera o estado inicial.
    assert prop_metrics["soc_min_pct"] > initial_pct
    # A referência atinge o limite inferior do BESS nas duas definições.
    assert np.isclose(ref_metrics["soc_min_pct"], battery.soc_min * 100.0)
    assert np.isclose(ref_metrics["soc_min_incl_initial_pct"], battery.soc_min * 100.0)
