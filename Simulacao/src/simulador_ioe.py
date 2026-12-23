"""Experimento reproduzível para uma arquitetura IoE com BESS.

O modelo é energético, em tempo discreto, e não pretende representar transitórios
elétricos ou a dinâmica interna de conversores. Seu objetivo é comparar políticas
de gerenciamento sob exatamente as mesmas séries de entrada.
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import sqlite3
import sys
import time
from contextlib import closing
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
SIM_DIR = ROOT / "Simulacao"
DATA_DIR = SIM_DIR / "dados"
RESULTS_DIR = SIM_DIR / "resultados"
FIGURES_DIR = ROOT / "Figuras" / "Resultados"

STRATEGY_LABELS = {
    "sem_bess": "Sem BESS",
    "referencia": "Arquitetura de referência",
    "proposta": "Arquitetura proposta",
}


@dataclass(frozen=True)
class BatteryConfig:
    capacity_kwh: float = 240.0
    soc_min: float = 0.20
    soc_max: float = 0.90
    max_charge_kw: float = 90.0
    max_discharge_kw: float = 90.0
    charge_efficiency: float = 0.95
    discharge_efficiency: float = 0.95
    soh: float = 0.95


@dataclass(frozen=True)
class ExperimentConfig:
    start: str = "2026-03-02 06:00:00"
    days: int = 7
    step_hours: float = 0.25
    replications: int = 30
    seed: int = 20260811
    base_devices: int = 250
    demand_limit_kw: float = 135.0
    grid_charge_limit_kw: float = 110.0
    normal_reserve_soc: float = 0.30
    emergency_reserve_soc: float = 0.40
    target_soc: float = 0.85

    @property
    def periods(self) -> int:
        return int(self.days * 24 / self.step_hours)


@dataclass(frozen=True)
class Scenario:
    code: str
    name: str
    tariff_mode: str = "dynamic"
    pv_enabled: bool = False
    initial_soc: float = 0.60
    devices: int = 250
    peak_event: bool = False
    outage_event: bool = False


SCENARIOS: dict[str, Scenario] = {
    "C01": Scenario("C01", "Operação sem BESS", tariff_mode="constant"),
    "C02": Scenario("C02", "BESS com controle por horário fixo", tariff_mode="constant"),
    "C03": Scenario("C03", "Tarifa variável com horário de ponta"),
    "C04": Scenario("C04", "Pico extraordinário de demanda", peak_event=True),
    "C05": Scenario("C05", "Falha temporária da rede", outage_event=True),
    "C06": Scenario("C06", "Geração fotovoltaica", pv_enabled=True),
    "C07": Scenario("C07", "Bateria com baixo SoC", initial_soc=0.22),
    "C08": Scenario("C08", "Expansão da infraestrutura IoE", devices=2500),
}

SCENARIO_CODES = tuple(f"C{index:02d}" for index in range(1, 9))

# Um único indicador principal por cenário. C01 é uma linha de base isolada;
# C02 compara a operação sem BESS com o controle fixo; C03--C08 comparam a
# arquitetura de referência com a proposta. Em C07, o indicador principal é o
# SoC mínimo no horizonte INCLUINDO o estado inicial t0 (ver compute_metrics).
PRIMARY_RESULT_SPECS = (
    ("C01", "energy_cost_brl", "C01 — custo semanal sem BESS\n(linha de base)", "baseline"),
    ("C02", "energy_cost_brl", "C02 — custo semanal, tarifa constante\n(base: sem BESS)", "reduction_pct"),
    ("C03", "peak_period_grid_kwh", "C03 — energia importada na ponta\n(base: referência)", "reduction_pct"),
    ("C04", "peak_grid_kw", "C04 — pico de importação\n(base: referência)", "reduction_pct"),
    (
        "C05",
        "unserved_critical_kwh",
        "C05 — energia crítica não atendida\n(base: referência)",
        "reduction_pct",
    ),
    ("C06", "energy_cost_brl", "C06 — custo semanal com geração FV\n(base: referência)", "reduction_pct"),
    (
        "C07",
        "soc_min_incl_initial_pct",
        "C07 — SoC mínimo no horizonte, incluindo t0\n(base: referência)",
        "increase_pp",
    ),
    (
        "C08",
        "p95_latency_ms",
        "C08 — latência p95 com 2.500 dispositivos\n(modelo paramétrico; base: referência)",
        "reduction_pct",
    ),
)

# Unidades usadas nos rótulos das figuras (prefixo, sufixo). O cifrão é escapado
# porque o Matplotlib interpreta pares de "$" como notação matemática.
METRIC_UNITS = {
    "energy_cost_brl": ("R\\$ ", ""),
    "peak_period_grid_kwh": ("", " kWh"),
    "peak_grid_kw": ("", " kW"),
    "unserved_critical_kwh": ("", " kWh"),
    "p95_latency_ms": ("", " ms"),
    "soc_min_pct": ("", "%"),
    "soc_min_incl_initial_pct": ("", "%"),
}


def validate_scenario_definitions() -> None:
    """Impede códigos ausentes, repetidos ou fora da ordem C01--C08."""
    registry_codes = tuple(SCENARIOS)
    embedded_codes = tuple(scenario.code for scenario in SCENARIOS.values())
    primary_codes = tuple(specification[0] for specification in PRIMARY_RESULT_SPECS)
    if registry_codes != SCENARIO_CODES:
        raise ValueError(
            f"Cadastro de cenários inválido: esperado {SCENARIO_CODES}, obtido {registry_codes}"
        )
    if embedded_codes != SCENARIO_CODES or len(set(embedded_codes)) != len(embedded_codes):
        raise ValueError("Os códigos internos dos cenários devem ser únicos e seguir C01--C08")
    if primary_codes != SCENARIO_CODES:
        raise ValueError("A síntese deve conter exatamente um indicador para cada cenário C01--C08")


def gaussian(hour: np.ndarray, center: float, width: float) -> np.ndarray:
    return np.exp(-0.5 * ((hour - center) / width) ** 2)


def generate_base_profile(config: ExperimentConfig, seed: int) -> pd.DataFrame:
    """Gera sete dias de dados sintéticos em intervalos de 15 minutos."""
    rng = np.random.default_rng(seed)
    timestamps = pd.date_range(
        config.start,
        periods=config.periods,
        freq=pd.Timedelta(hours=config.step_hours),
    )
    hour = timestamps.hour.to_numpy() + timestamps.minute.to_numpy() / 60.0
    weekday = timestamps.day_of_week.to_numpy()
    weekend_factor = np.where(weekday >= 5, 0.78, 1.0)

    demand = (
        30.0
        + 27.0 * gaussian(hour, 8.5, 1.8)
        + 58.0 * gaussian(hour, 13.2, 3.0)
        + 78.0 * gaussian(hour, 19.0, 2.1)
    )
    demand = demand * weekend_factor + rng.normal(0.0, 3.2, len(timestamps))
    demand = np.clip(demand, 24.0, None)

    # A fração crítica cresce levemente no período noturno, quando iluminação,
    # segurança e serviços permanentes representam maior parcela da carga.
    critical_ratio = np.where((hour >= 18.0) | (hour < 6.0), 0.46, 0.40)
    critical = demand * critical_ratio
    noncritical = demand - critical

    solar_base = np.clip(np.sin(np.pi * (hour - 6.0) / 12.0), 0.0, None)
    solar_shape = solar_base**1.65
    unique_days = pd.Index(timestamps.normalize().unique())
    daily_cloud = pd.Series(
        rng.uniform(0.72, 1.00, len(unique_days)), index=unique_days
    )
    cloud_factor = timestamps.normalize().map(daily_cloud).to_numpy(dtype=float)
    pv_potential = 185.0 * solar_shape * cloud_factor
    pv_potential *= np.clip(rng.normal(1.0, 0.025, len(timestamps)), 0.90, 1.05)

    tariff = np.full(len(timestamps), 0.82)
    tariff[(hour >= 22.0) | (hour < 6.0)] = 0.55
    tariff[(hour >= 17.5) & (hour < 20.5)] = 1.38

    frame = pd.DataFrame(
        {
            "timestamp": timestamps,
            "demand_user_kw": demand,
            "critical_user_kw": critical,
            "noncritical_user_kw": noncritical,
            "pv_potential_kw": np.clip(pv_potential, 0.0, None),
            "tariff_dynamic_brl_kwh": tariff,
        }
    )
    # Previsão de persistência suavizada: média dos quatro intervalos anteriores.
    frame["demand_forecast_kw"] = (
        frame["demand_user_kw"].shift(1).rolling(4, min_periods=1).mean()
    )
    frame.loc[0, "demand_forecast_kw"] = frame.loc[0, "demand_user_kw"]
    return frame


def apply_scenario(
    base: pd.DataFrame, scenario: Scenario, config: ExperimentConfig
) -> pd.DataFrame:
    frame = base.copy()
    frame["scenario"] = scenario.code
    frame["grid_available"] = True
    frame["pv_kw"] = frame["pv_potential_kw"] if scenario.pv_enabled else 0.0
    if scenario.tariff_mode == "constant":
        frame["tariff_brl_kwh"] = 0.75
    else:
        frame["tariff_brl_kwh"] = frame["tariff_dynamic_brl_kwh"]

    start_day = pd.Timestamp(config.start).normalize()
    if scenario.peak_event:
        event_start = start_day + pd.Timedelta(days=2, hours=14)
        event_end = event_start + pd.Timedelta(hours=2)
        event = frame["timestamp"].between(event_start, event_end, inclusive="left")
        frame.loc[event, "demand_user_kw"] += 90.0
        frame.loc[event, "critical_user_kw"] += 18.0
        frame.loc[event, "noncritical_user_kw"] += 72.0

    if scenario.outage_event:
        outage_start = start_day + pd.Timedelta(days=3, hours=17, minutes=30)
        outage_end = outage_start + pd.Timedelta(hours=3)
        outage = frame["timestamp"].between(outage_start, outage_end, inclusive="left")
        frame.loc[outage, "grid_available"] = False

    frame["demand_forecast_kw"] = (
        frame["demand_user_kw"].shift(1).rolling(4, min_periods=1).mean()
    )
    frame.loc[0, "demand_forecast_kw"] = frame.loc[0, "demand_user_kw"]
    return frame


def infrastructure_power_kw(strategy: str, devices: int) -> float:
    """Consumo dos sensores, gateways e processamento distribuído/central."""
    gateways = math.ceil(devices / 125)
    sensing_kw = devices * 0.0015
    communication_kw = gateways * 0.035
    if strategy == "proposta":
        processing_kw = 1.10 + devices * 0.00035
    else:
        processing_kw = 0.75 + devices * 0.00055
    return sensing_kw + communication_kw + processing_kw


def available_charge_power(stored_kwh: float, battery: BatteryConfig, dt: float) -> float:
    room = battery.soc_max * battery.capacity_kwh - stored_kwh
    return max(0.0, min(battery.max_charge_kw, room / (battery.charge_efficiency * dt)))


def available_discharge_power(stored_kwh: float, battery: BatteryConfig, dt: float) -> float:
    available = stored_kwh - battery.soc_min * battery.capacity_kwh
    return max(0.0, min(battery.max_discharge_kw, available * battery.discharge_efficiency / dt))


def latency_ms(strategy: str, devices: int, layer: str, rng: np.random.Generator) -> float:
    """Modelo explícito de latência fim a fim, incluindo comunicação e fila."""
    if strategy != "proposta":
        mean = 165.0 + 0.085 * devices
        sigma = 18.0 + 0.004 * devices
    elif layer == "Edge":
        mean = 14.0 + 0.012 * devices
        sigma = 3.0 + 0.0015 * devices
    else:
        mean = 42.0 + 0.028 * devices
        sigma = 7.0 + 0.0025 * devices
    return float(max(1.0, rng.normal(mean, sigma)))


def simulate(
    profile: pd.DataFrame,
    scenario: Scenario,
    strategy: str,
    config: ExperimentConfig,
    battery: BatteryConfig,
    seed: int,
) -> pd.DataFrame:
    """Executa uma política mantendo balanço de potência em cada intervalo."""
    if strategy not in STRATEGY_LABELS:
        raise ValueError(f"Estratégia desconhecida: {strategy}")

    rng = np.random.default_rng(seed + {"sem_bess": 1, "referencia": 2, "proposta": 3}[strategy])
    dt = config.step_hours
    enabled = strategy != "sem_bess"
    stored_kwh = scenario.initial_soc * battery.capacity_kwh if enabled else 0.0
    infra_kw = infrastructure_power_kw(strategy, scenario.devices)
    previous_conditions: set[str] = set()
    records: list[dict[str, object]] = []

    for row in profile.itertuples(index=False):
        timestamp = pd.Timestamp(row.timestamp)
        hour = timestamp.hour + timestamp.minute / 60.0
        critical_kw = float(row.critical_user_kw) + infra_kw
        noncritical_kw = float(row.noncritical_user_kw)
        requested_kw = critical_kw + noncritical_kw
        pv_kw = float(row.pv_kw)
        grid_available = bool(row.grid_available)
        tariff = float(row.tariff_brl_kwh)
        soc_before = stored_kwh / battery.capacity_kwh if enabled else 0.0

        shed_kw = 0.0
        layer = "Cloud"
        action = "monitorar"
        decision_reason = "sem atuação sobre o BESS"

        if strategy == "proposta" and not grid_available:
            # Regra Edge: em contingência, retira primeiro toda carga não crítica.
            shed_kw = noncritical_kw
            layer = "Edge"
            action = "priorizar_cargas_criticas"
            decision_reason = "falha da rede"
        elif strategy == "proposta" and grid_available:
            potential_discharge = available_discharge_power(stored_kwh, battery, dt)
            residual_before_battery = max(0.0, requested_kw - pv_kw)
            excess = max(
                0.0,
                residual_before_battery - potential_discharge - config.demand_limit_kw,
            )
            # Resposta à demanda limitada a 25% das cargas deslocáveis.
            shed_kw = min(excess, 0.25 * noncritical_kw)

        load_after_shed_kw = requested_kw - shed_kw
        pv_to_load_kw = min(pv_kw, load_after_shed_kw)
        residual_load_kw = load_after_shed_kw - pv_to_load_kw
        pv_surplus_kw = max(0.0, pv_kw - pv_to_load_kw)

        desired_charge_kw = 0.0
        desired_discharge_kw = 0.0
        grid_charge_allowed = False
        event_handled = ""

        if enabled and strategy == "referencia":
            if not grid_available:
                desired_discharge_kw = residual_load_kw
                action = "backup_nao_priorizado"
                decision_reason = "atuação local convencional"
                layer = "Edge"
                event_handled = "falha_rede"
            elif 0.0 <= hour < 5.0 and soc_before < 0.85:
                desired_charge_kw = 35.0
                grid_charge_allowed = True
                action = "carregar_horario_fixo"
                decision_reason = "programação horária"
            elif 18.0 <= hour < 21.0 and soc_before > battery.soc_min:
                desired_discharge_kw = min(35.0, residual_load_kw)
                action = "descarregar_horario_fixo"
                decision_reason = "programação horária"
                event_handled = "janela_fixa"

        elif enabled and strategy == "proposta":
            layer = "Fog"
            if not grid_available:
                desired_discharge_kw = residual_load_kw
                layer = "Edge"
                action = "descarregar_para_criticas"
                decision_reason = "continuidade das cargas críticas"
                event_handled = "falha_rede"
            elif pv_surplus_kw > 0.0 and soc_before < battery.soc_max:
                desired_charge_kw = min(battery.max_charge_kw, pv_surplus_kw)
                action = "armazenar_excedente_fv"
                decision_reason = "excedente de geração local"
                event_handled = "excedente_fv"
            elif soc_before < config.emergency_reserve_soc:
                # A segurança da bateria tem prioridade, mas a recomposição não
                # pode criar um novo pico nem ocorrer durante a tarifa máxima.
                if tariff < 1.20:
                    desired_charge_kw = min(
                        60.0,
                        max(0.0, config.grid_charge_limit_kw - residual_load_kw),
                    )
                    grid_charge_allowed = True
                    action = "recompor_reserva"
                else:
                    action = "preservar_reserva"
                decision_reason = "SoC abaixo da reserva de contingência"
                event_handled = "soc_baixo"
            elif (
                tariff >= 1.20
                or residual_load_kw > config.demand_limit_kw
                or float(row.demand_forecast_kw) + infra_kw > config.demand_limit_kw
            ) and soc_before > config.normal_reserve_soc:
                if tariff >= 1.20:
                    desired_discharge_kw = min(battery.max_discharge_kw, residual_load_kw)
                    decision_reason = "tarifa de ponta"
                    event_handled = "tarifa_alta"
                else:
                    desired_discharge_kw = min(
                        battery.max_discharge_kw,
                        max(0.0, residual_load_kw - config.demand_limit_kw),
                    )
                    decision_reason = "limitação do pico de demanda"
                    event_handled = "pico_demanda"
                action = "descarregar_bess"
            elif tariff <= 0.60 and soc_before < config.target_soc:
                desired_charge_kw = 55.0
                grid_charge_allowed = True
                action = "carregar_fora_ponta"
                decision_reason = "tarifa reduzida"
                event_handled = "tarifa_baixa"
            elif shed_kw > 0.0:
                action = "reduzir_carga"
                decision_reason = "demanda acima do limite"
                event_handled = "resposta_demanda"
            else:
                action = "preservar"
                decision_reason = "nenhuma condição prioritária"

        charge_limit_kw = available_charge_power(stored_kwh, battery, dt) if enabled else 0.0
        discharge_limit_kw = available_discharge_power(stored_kwh, battery, dt) if enabled else 0.0
        charge_input_kw = min(desired_charge_kw, charge_limit_kw)
        discharge_kw = min(desired_discharge_kw, discharge_limit_kw, residual_load_kw)

        pv_to_charge_kw = 0.0
        grid_to_charge_kw = 0.0
        if charge_input_kw > 0.0:
            if strategy == "proposta":
                pv_to_charge_kw = min(pv_surplus_kw, charge_input_kw)
            remaining_charge = charge_input_kw - pv_to_charge_kw
            if grid_available and grid_charge_allowed:
                prospective_grid_to_load_kw = max(0.0, residual_load_kw - discharge_kw)
                grid_to_charge_kw = min(
                    remaining_charge,
                    max(0.0, config.grid_charge_limit_kw - prospective_grid_to_load_kw),
                )
                charge_input_kw = pv_to_charge_kw + grid_to_charge_kw
            else:
                charge_input_kw = pv_to_charge_kw

        stored_kwh += battery.charge_efficiency * charge_input_kw * dt
        stored_kwh -= discharge_kw * dt / battery.discharge_efficiency
        if enabled:
            stored_kwh = float(
                np.clip(
                    stored_kwh,
                    battery.soc_min * battery.capacity_kwh,
                    battery.soc_max * battery.capacity_kwh,
                )
            )
        soc_after = stored_kwh / battery.capacity_kwh if enabled else 0.0

        grid_to_load_kw = max(0.0, residual_load_kw - discharge_kw) if grid_available else 0.0
        grid_import_kw = grid_to_load_kw + grid_to_charge_kw
        unserved_kw = 0.0 if grid_available else max(0.0, residual_load_kw - discharge_kw)

        if not grid_available and requested_kw > 0.0:
            if strategy == "proposta":
                unserved_critical_kw = min(unserved_kw, critical_kw)
                unserved_noncritical_kw = shed_kw + max(0.0, unserved_kw - critical_kw)
            else:
                unserved_critical_kw = unserved_kw * critical_kw / requested_kw
                unserved_noncritical_kw = unserved_kw - unserved_critical_kw
        else:
            unserved_critical_kw = 0.0
            unserved_noncritical_kw = shed_kw

        pv_curtailed_kw = max(0.0, pv_kw - pv_to_load_kw - pv_to_charge_kw)
        served_after_shed_kw = load_after_shed_kw - unserved_kw
        power_balance_error_kw = abs(
            pv_to_load_kw + grid_to_load_kw + discharge_kw - served_after_shed_kw
        ) + abs(pv_kw - pv_to_load_kw - pv_to_charge_kw - pv_curtailed_kw)

        active_conditions: set[str] = set()
        if not grid_available:
            active_conditions.add("falha_rede")
        if enabled and min(soc_before, soc_after) <= battery.soc_min + 0.03:
            active_conditions.add("soc_critico")
        if unserved_critical_kw > 1e-9:
            active_conditions.add("carga_critica_nao_atendida")
        if requested_kw > config.demand_limit_kw:
            active_conditions.add("demanda_elevada")
        new_alerts = active_conditions - previous_conditions
        previous_conditions = active_conditions

        response_layer = layer if strategy == "proposta" else ("Edge" if not grid_available else "Cloud")
        latency = latency_ms(strategy, scenario.devices, response_layer, rng)

        records.append(
            {
                "timestamp": timestamp,
                "scenario": scenario.code,
                "strategy": strategy,
                "devices": scenario.devices,
                "demand_user_kw": float(row.demand_user_kw),
                "infrastructure_kw": infra_kw,
                "requested_load_kw": requested_kw,
                "critical_load_kw": critical_kw,
                "noncritical_load_kw": noncritical_kw,
                "demand_forecast_kw": float(row.demand_forecast_kw) + infra_kw,
                "tariff_brl_kwh": tariff,
                "grid_available": grid_available,
                "pv_available_kw": pv_kw,
                "pv_to_load_kw": pv_to_load_kw,
                "pv_to_charge_kw": pv_to_charge_kw,
                "pv_curtailed_kw": pv_curtailed_kw,
                "grid_to_load_kw": grid_to_load_kw,
                "grid_to_charge_kw": grid_to_charge_kw,
                "grid_import_kw": grid_import_kw,
                "battery_charge_kw": charge_input_kw,
                "battery_discharge_kw": discharge_kw,
                "soc_before_pct": soc_before * 100.0,
                "soc_pct": soc_after * 100.0,
                "shed_noncritical_kw": shed_kw,
                "unserved_kw": unserved_kw,
                "unserved_critical_kw": unserved_critical_kw,
                "unserved_noncritical_kw": unserved_noncritical_kw,
                "decision_layer": response_layer,
                "action": action,
                "decision_reason": decision_reason,
                "event_handled": event_handled,
                "alerts": ";".join(sorted(new_alerts)),
                "latency_ms": latency,
                "power_balance_error_kw": power_balance_error_kw,
            }
        )

    result = pd.DataFrame.from_records(records)
    return result


def compute_metrics(result: pd.DataFrame, config: ExperimentConfig, battery: BatteryConfig) -> dict[str, float]:
    """Calcula as métricas de uma execução (672 intervalos).

    Convenções de SoC (em %):
    - ``soc_pct`` é o estado ao FINAL de cada intervalo k = 1..N, após a ação;
    - ``soc_before_pct`` da primeira linha é o estado inicial imposto (t0);
    - ``soc_min_pct`` = mínimo de ``soc_pct`` (k = 1..N), isto é, SEM o estado
      inicial; mede o menor SoC resultante das decisões da política;
    - ``soc_min_incl_initial_pct`` = mínimo incluindo t0 (k = 0..N), definição
      convencional de mínimo no horizonte. Os dois valores só diferem quando o
      estado inicial é menor que todos os estados posteriores (caso de C07).
    """
    dt = config.step_hours
    peak_tariff = result["tariff_brl_kwh"] >= 1.20
    outage = ~result["grid_available"]
    grid_energy = float((result["grid_import_kw"] * dt).sum())
    cost = float((result["grid_import_kw"] * dt * result["tariff_brl_kwh"]).sum())
    pv_available = float((result["pv_available_kw"] * dt).sum())
    pv_used = float(((result["pv_to_load_kw"] + result["pv_to_charge_kw"]) * dt).sum())
    critical_requested = float((result.loc[outage, "critical_load_kw"] * dt).sum())
    critical_unserved = float((result.loc[outage, "unserved_critical_kw"] * dt).sum())
    critical_availability = (
        100.0 * (critical_requested - critical_unserved) / critical_requested
        if critical_requested > 0.0
        else 100.0
    )
    handled = set(
        value for value in result["event_handled"].astype(str).unique() if value
    )
    alert_count = int(result["alerts"].astype(bool).sum())
    forecast_error = result["requested_load_kw"] - result["demand_forecast_kw"]
    return {
        "grid_energy_kwh": grid_energy,
        "energy_cost_brl": cost,
        "peak_period_grid_kwh": float((result.loc[peak_tariff, "grid_import_kw"] * dt).sum()),
        "peak_grid_kw": float(result["grid_import_kw"].max()),
        "battery_charge_kwh": float((result["battery_charge_kw"] * dt).sum()),
        "battery_discharge_kwh": float((result["battery_discharge_kw"] * dt).sum()),
        "equivalent_cycles": float((result["battery_discharge_kw"] * dt).sum() / battery.capacity_kwh),
        "soc_min_pct": float(result["soc_pct"].min()),
        "soc_min_incl_initial_pct": float(
            min(result["soc_before_pct"].iloc[0], result["soc_pct"].min())
        ),
        "soc_end_pct": float(result["soc_pct"].iloc[-1]),
        "pv_available_kwh": pv_available,
        "pv_used_kwh": pv_used,
        "pv_utilization_pct": 100.0 * pv_used / pv_available if pv_available > 0 else 0.0,
        "pv_curtailed_kwh": float((result["pv_curtailed_kw"] * dt).sum()),
        "shed_noncritical_kwh": float((result["shed_noncritical_kw"] * dt).sum()),
        "unserved_total_kwh": float((result["unserved_kw"] * dt).sum()),
        "unserved_critical_kwh": critical_unserved,
        "critical_availability_pct": critical_availability,
        "infrastructure_energy_kwh": float((result["infrastructure_kw"] * dt).sum()),
        "mean_latency_ms": float(result["latency_ms"].mean()),
        "p95_latency_ms": float(result["latency_ms"].quantile(0.95)),
        "forecast_mae_kw": float(forecast_error.abs().mean()),
        "forecast_rmse_kw": float(np.sqrt(np.mean(forecast_error**2))),
        "alerts_count": float(alert_count),
        "automatic_event_types": float(len(handled)),
        "max_balance_error_kw": float(result["power_balance_error_kw"].max()),
    }


def experiment_pairs() -> dict[str, tuple[str, str]]:
    # C01 não aparece aqui porque representa apenas a linha de base sem BESS.
    # Sua métrica absoluta é incluída na síntese geral por build_scenario_overview.
    return {
        "C02": ("sem_bess", "referencia"),
        "C03": ("referencia", "proposta"),
        "C04": ("referencia", "proposta"),
        "C05": ("referencia", "proposta"),
        "C06": ("referencia", "proposta"),
        "C07": ("referencia", "proposta"),
        "C08": ("referencia", "proposta"),
    }


def strategies_for_scenario(code: str) -> list[str]:
    if code == "C01":
        return ["sem_bess"]
    if code == "C02":
        return ["sem_bess", "referencia"]
    return ["referencia", "proposta"]


def summarize_replications(metrics: pd.DataFrame) -> pd.DataFrame:
    metric_columns = [
        column
        for column in metrics.columns
        if column not in {"replication", "seed", "scenario", "strategy", "runtime_ms"}
    ]
    rows: list[dict[str, object]] = []
    for (scenario, strategy), group in metrics.groupby(["scenario", "strategy"]):
        for metric in metric_columns:
            values = group[metric].astype(float)
            std = float(values.std(ddof=1)) if len(values) > 1 else 0.0
            ci95 = 2.045 * std / math.sqrt(len(values)) if len(values) > 1 else 0.0
            rows.append(
                {
                    "scenario": scenario,
                    "strategy": strategy,
                    "metric": metric,
                    "mean": float(values.mean()),
                    "std": std,
                    "ci95": ci95,
                    "min": float(values.min()),
                    "max": float(values.max()),
                }
            )
    return pd.DataFrame(rows)


def paired_comparisons(metrics: pd.DataFrame) -> pd.DataFrame:
    ignored = {"replication", "seed", "scenario", "strategy", "runtime_ms"}
    metric_columns = [column for column in metrics.columns if column not in ignored]
    rows: list[dict[str, object]] = []
    for scenario, (baseline, treatment) in experiment_pairs().items():
        left = metrics[(metrics["scenario"] == scenario) & (metrics["strategy"] == baseline)]
        right = metrics[(metrics["scenario"] == scenario) & (metrics["strategy"] == treatment)]
        paired = left.merge(right, on="replication", suffixes=("_base", "_trat"))
        for metric in metric_columns:
            base = paired[f"{metric}_base"].astype(float)
            treatment_values = paired[f"{metric}_trat"].astype(float)
            delta = treatment_values - base
            std = float(delta.std(ddof=1)) if len(delta) > 1 else 0.0
            ci95 = 2.045 * std / math.sqrt(len(delta)) if len(delta) > 1 else 0.0
            base_mean = float(base.mean())
            rows.append(
                {
                    "scenario": scenario,
                    "baseline": baseline,
                    "treatment": treatment,
                    "metric": metric,
                    "baseline_mean": base_mean,
                    "treatment_mean": float(treatment_values.mean()),
                    "delta_mean": float(delta.mean()),
                    "delta_ci95": ci95,
                    "delta_pct": float(100.0 * delta.mean() / base_mean) if abs(base_mean) > 1e-12 else np.nan,
                }
            )
    return pd.DataFrame(rows)


def summary_value(
    summary: pd.DataFrame, scenario: str, strategy: str, metric: str
) -> pd.Series:
    row = summary[
        (summary["scenario"] == scenario)
        & (summary["strategy"] == strategy)
        & (summary["metric"] == metric)
    ]
    if row.empty:
        raise KeyError((scenario, strategy, metric))
    return row.iloc[0]


def build_scenario_overview(
    summary: pd.DataFrame, comparisons: pd.DataFrame
) -> pd.DataFrame:
    """Cria uma síntese ordenada, sem omissão ou repetição de cenários."""
    rows: list[dict[str, object]] = []
    for scenario, metric, label, effect_mode in PRIMARY_RESULT_SPECS:
        if effect_mode == "baseline":
            result = summary_value(summary, scenario, "sem_bess", metric)
            baseline_strategy = "sem_bess"
            evaluated_strategy = ""
            baseline_mean = float(result["mean"])
            evaluated_mean = np.nan
            effect_value = 0.0
            effect_unit = "linha_de_base"
        else:
            result = comparison_value(comparisons, scenario, metric)
            baseline_strategy = str(result["baseline"])
            evaluated_strategy = str(result["treatment"])
            baseline_mean = float(result["baseline_mean"])
            evaluated_mean = float(result["treatment_mean"])
            if effect_mode == "reduction_pct":
                effect_value = -float(result["delta_pct"])
                effect_unit = "%"
            elif effect_mode == "increase_pp":
                effect_value = float(result["delta_mean"])
                effect_unit = "p.p."
            else:
                raise ValueError(f"Modo de efeito desconhecido: {effect_mode}")
        rows.append(
            {
                "scenario": scenario,
                "scenario_name": SCENARIOS[scenario].name,
                "metric": metric,
                "label": label.replace("\n", " "),
                "baseline_strategy": baseline_strategy,
                "evaluated_strategy": evaluated_strategy,
                "baseline_mean": baseline_mean,
                "evaluated_mean": evaluated_mean,
                "effect_value": effect_value,
                "effect_unit": effect_unit,
            }
        )
    overview = pd.DataFrame(rows)
    if tuple(overview["scenario"]) != SCENARIO_CODES or overview["scenario"].duplicated().any():
        raise ValueError("Síntese de cenários fora da ordem ou com códigos repetidos")
    return overview


def scalability_experiment(config: ExperimentConfig, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows: list[dict[str, float | int | str]] = []
    for devices in [100, 250, 500, 1000, 2500, 5000]:
        for strategy in ["referencia", "proposta"]:
            samples: list[float] = []
            for index in range(3000):
                if strategy == "proposta":
                    layer = "Edge" if index % 4 == 0 else "Fog"
                else:
                    layer = "Cloud"
                samples.append(latency_ms(strategy, devices, layer, rng))
            rows.append(
                {
                    "devices": devices,
                    "strategy": strategy,
                    "mean_latency_ms": float(np.mean(samples)),
                    "p95_latency_ms": float(np.quantile(samples, 0.95)),
                    "infrastructure_power_kw": infrastructure_power_kw(strategy, devices),
                    "infrastructure_energy_kwh_day": infrastructure_power_kw(strategy, devices) * 24.0,
                }
            )
    return pd.DataFrame(rows)


def configure_plots() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "legend.fontsize": 8,
            "figure.dpi": 120,
        }
    )


def save_figure(fig: plt.Figure, filename: str) -> None:
    fig.savefig(FIGURES_DIR / filename, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def day_window(frame: pd.DataFrame, day_offset: int) -> pd.Series:
    day = pd.Timestamp(frame["timestamp"].min()).normalize() + pd.Timedelta(days=day_offset)
    return frame["timestamp"].between(day, day + pd.Timedelta(days=1), inclusive="left")


def plot_input_profile(base: pd.DataFrame) -> None:
    mask = day_window(base, 1)
    data = base.loc[mask]
    fig, ax1 = plt.subplots(figsize=(9.0, 3.8))
    ax1.plot(data["timestamp"], data["demand_user_kw"], color="#174EA6", lw=2, label="Demanda")
    ax1.plot(data["timestamp"], data["pv_potential_kw"], color="#2E8B57", lw=2, label="Geração FV potencial")
    ax1.set_ylabel("Potência (kW)")
    ax1.grid(alpha=0.25)
    ax2 = ax1.twinx()
    ax2.step(data["timestamp"], data["tariff_dynamic_brl_kwh"], where="post", color="#E67E22", lw=1.8, label="Tarifa")
    ax2.set_ylabel("Tarifa (R$/kWh)")
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    handles = ax1.get_lines() + ax2.get_lines()
    ax1.legend(handles, [line.get_label() for line in handles], loc="upper left", ncol=3)
    ax1.set_title("Perfis sintéticos de entrada em um dia representativo")
    fig.tight_layout()
    save_figure(fig, "perfil_sintetico_entrada.png")


def select_detail(details: pd.DataFrame, scenario: str, strategy: str) -> pd.DataFrame:
    return details[(details["scenario"] == scenario) & (details["strategy"] == strategy)].copy()


def soc_series(frame: pd.DataFrame, step_hours: float) -> tuple[pd.Series, np.ndarray]:
    """SoC nos instantes t_k: estado inicial da janela e estado ao FINAL de cada intervalo.

    Cada linha do resultado é indexada pelo instante inicial do intervalo, mas
    ``soc_pct`` é o estado após a ação; por isso ele é desenhado em t + Δt.
    """
    frame = frame.sort_values("timestamp")
    times = pd.concat(
        [
            frame["timestamp"].iloc[:1],
            frame["timestamp"] + pd.Timedelta(hours=step_hours),
        ],
        ignore_index=True,
    )
    values = np.concatenate([[float(frame["soc_before_pct"].iloc[0])], frame["soc_pct"].to_numpy(float)])
    return times, values


def step_series(frame: pd.DataFrame, column: str, step_hours: float) -> tuple[pd.Series, np.ndarray]:
    """Potência média de cada intervalo, para desenho em degraus (where='post')."""
    frame = frame.sort_values("timestamp")
    times = pd.concat(
        [frame["timestamp"], frame["timestamp"].iloc[-1:] + pd.Timedelta(hours=step_hours)],
        ignore_index=True,
    )
    values = frame[column].to_numpy(float)
    return times, np.concatenate([values, values[-1:]])


def fmt_br(value: float, decimals: int = 2) -> str:
    """Formata número no padrão brasileiro (milhar com ponto, decimal com vírgula)."""
    text = f"{abs(value):,.{decimals}f}".replace(",", "§").replace(".", ",").replace("§", ".")
    return f"−{text}" if value < 0 else text


def fmt_value(metric: str, value: float) -> str:
    prefix, suffix = METRIC_UNITS.get(metric, ("", ""))
    return f"{prefix}{fmt_br(value)}{suffix}"


def shade_peak_tariff(ax: plt.Axes, frame: pd.DataFrame, step_hours: float, label: bool = False) -> None:
    """Sombreia os intervalos de tarifa de ponta (R$ 1,38/kWh) presentes na janela."""
    frame = frame.sort_values("timestamp")
    peak = frame["tariff_brl_kwh"].to_numpy(float) >= 1.20
    starts = frame["timestamp"].to_numpy()
    first = True
    index = 0
    while index < len(peak):
        if peak[index]:
            end = index
            while end + 1 < len(peak) and peak[end + 1]:
                end += 1
            ax.axvspan(
                pd.Timestamp(starts[index]),
                pd.Timestamp(starts[end]) + pd.Timedelta(hours=step_hours),
                color="#FAD7A0",
                alpha=0.35,
                lw=0,
                label="Tarifa de ponta" if (label and first) else None,
            )
            first = False
            index = end + 1
        else:
            index += 1


def plot_c03(details: pd.DataFrame, config: ExperimentConfig, battery: BatteryConfig) -> None:
    dt = config.step_hours
    ref = select_detail(details, "C03", "referencia")
    prop = select_detail(details, "C03", "proposta")
    ref = ref.loc[day_window(ref, 1)]
    prop = prop.loc[day_window(prop, 1)]
    fig, axes = plt.subplots(2, 1, figsize=(9.0, 5.4), sharex=True)
    for ax in axes:
        shade_peak_tariff(ax, prop, dt, label=ax is axes[0])
    axes[0].step(*step_series(ref, "grid_import_kw", dt), where="post", label="Referência", color="#7F8C8D", lw=1.8)
    axes[0].step(*step_series(prop, "grid_import_kw", dt), where="post", label="Proposta", color="#174EA6", lw=2)
    axes[0].set_ylabel("Importação da rede (kW)")
    axes[0].grid(alpha=0.25)
    price = axes[0].twinx()
    price.step(*step_series(prop, "tariff_brl_kwh", dt), where="post", color="#E67E22", alpha=0.8, label="Tarifa")
    price.set_ylabel("Tarifa (R$/kWh)")
    handles = axes[0].get_lines() + price.get_lines() + axes[0].patches[:1]
    axes[0].legend(handles, [item.get_label() for item in handles], loc="upper left", ncol=4)
    ref_times, ref_soc = soc_series(ref, dt)
    prop_times, prop_soc = soc_series(prop, dt)
    axes[1].plot(ref_times, ref_soc, label="Referência", color="#7F8C8D", lw=1.8)
    axes[1].plot(prop_times, prop_soc, label="Proposta", color="#2E8B57", lw=2)
    axes[1].axhline(battery.soc_min * 100, color="#C0392B", ls="--", lw=1, label="SoC mínimo (20%)")
    axes[1].axhline(config.emergency_reserve_soc * 100, color="#6C3483", ls="-.", lw=1, label="Reserva de contingência (40%)")
    axes[1].set_ylabel("SoC ao fim do intervalo (%)")
    axes[1].set_xlabel("Horário (dia representativo: terça-feira, repetição 1)")
    axes[1].grid(alpha=0.25)
    axes[1].legend(loc="center", ncol=2)
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    fig.suptitle("C03 — resposta à tarifa variável")
    fig.tight_layout()
    save_figure(fig, "resultado_c03_tarifa.png")


def plot_c04(details: pd.DataFrame, config: ExperimentConfig) -> None:
    dt = config.step_hours
    ref = select_detail(details, "C04", "referencia")
    prop = select_detail(details, "C04", "proposta")
    event = pd.Timestamp(config.start).normalize() + pd.Timedelta(days=2, hours=14)
    window_start, window_end = event - pd.Timedelta(hours=2), event + pd.Timedelta(hours=4)
    ref = ref[ref["timestamp"].between(window_start, window_end)]
    prop = prop[prop["timestamp"].between(window_start, window_end)]
    fig, ax = plt.subplots(figsize=(9.0, 3.8))
    ax.axvspan(event, event + pd.Timedelta(hours=2), color="#F5B7B1", alpha=0.25, label="Evento de pico (+90 kW)")
    ax.step(*step_series(ref, "grid_import_kw", dt), where="post", color="#7F8C8D", lw=2.4, label="Rede — referência")
    ax.step(*step_series(prop, "grid_import_kw", dt), where="post", color="#174EA6", lw=2.2, label="Rede — proposta")
    ax.step(
        *step_series(ref, "requested_load_kw", dt),
        where="post",
        color="#C0392B",
        lw=1.4,
        ls=":",
        zorder=4,
        label="Demanda solicitada",
    )
    ax.axhline(config.demand_limit_kw, color="#2E8B57", ls="--", lw=1.2, label="Limite de demanda (135 kW)")
    ax.set_ylabel("Potência média no intervalo (kW)")
    ax.set_xlabel("Horário (quarta-feira, repetição 1)")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    ax.grid(alpha=0.25)
    ax.legend(loc="lower left", ncol=2)
    ax.set_title("C04 — atuação coordenada durante pico extraordinário")
    fig.tight_layout()
    save_figure(fig, "resultado_c04_pico.png")


def plot_c05(details: pd.DataFrame, config: ExperimentConfig, battery: BatteryConfig) -> None:
    dt = config.step_hours
    ref = select_detail(details, "C05", "referencia")
    prop = select_detail(details, "C05", "proposta")
    outage = pd.Timestamp(config.start).normalize() + pd.Timedelta(days=3, hours=17, minutes=30)
    start, end = outage - pd.Timedelta(hours=1), outage + pd.Timedelta(hours=4)
    ref = ref[ref["timestamp"].between(start, end, inclusive="left")]
    prop = prop[prop["timestamp"].between(start, end, inclusive="left")]
    ref_served = ref.assign(served_critical_kw=ref["critical_load_kw"] - ref["unserved_critical_kw"])
    prop_served = prop.assign(served_critical_kw=prop["critical_load_kw"] - prop["unserved_critical_kw"])
    fig, axes = plt.subplots(2, 1, figsize=(9.0, 6.0), sharex=True, gridspec_kw={"height_ratios": [1.25, 1]})
    for ax in axes:
        ax.axvspan(outage, outage + pd.Timedelta(hours=3), color="#F5B7B1", alpha=0.3, lw=0)
    axes[0].step(*step_series(prop, "requested_load_kw", dt), where="post", color="#C0392B", lw=1.3, ls=":", label="Carga total solicitada")
    axes[0].axhline(battery.max_discharge_kw, color="#7D3C98", ls="--", lw=1.1, label="Potência máx. de descarga (90 kW)")
    axes[0].step(*step_series(prop, "critical_load_kw", dt), where="post", color="#1B4F72", lw=1.4, label="Carga crítica solicitada")
    axes[0].step(*step_series(ref_served, "served_critical_kw", dt), where="post", color="#7F8C8D", lw=2, label="Crítica atendida — referência")
    axes[0].step(*step_series(prop_served, "served_critical_kw", dt), where="post", color="#2E8B57", lw=2, label="Crítica atendida — proposta")
    axes[0].set_ylabel("Potência média no intervalo (kW)")
    axes[0].set_ylim(-3, 168)
    axes[0].grid(alpha=0.25)
    axes[0].legend(loc="upper right", ncol=2, fontsize=7.5)
    ref_times, ref_soc = soc_series(ref, dt)
    prop_times, prop_soc = soc_series(prop, dt)
    axes[1].plot(ref_times, ref_soc, color="#7F8C8D", lw=2, marker="o", ms=2.5, label="SoC — referência")
    axes[1].plot(prop_times, prop_soc, color="#2E8B57", lw=2, marker="o", ms=2.5, label="SoC — proposta")
    axes[1].axhline(battery.soc_min * 100, color="#C0392B", ls="--", lw=1, label="SoC mínimo (20%)")
    axes[1].set_ylabel("SoC ao fim do intervalo (%)")
    axes[1].set_xlabel("Horário (quinta-feira, repetição 1; faixa rosada = falha da rede)")
    axes[1].grid(alpha=0.25)
    axes[1].legend(loc="upper right", ncol=3)
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    fig.suptitle("C05 — continuidade das cargas críticas durante falha da rede")
    fig.tight_layout()
    save_figure(fig, "resultado_c05_falha_rede.png")


def plot_c06(details: pd.DataFrame, config: ExperimentConfig) -> None:
    dt = config.step_hours
    ref = select_detail(details, "C06", "referencia")
    prop = select_detail(details, "C06", "proposta")
    ref = ref.loc[day_window(ref, 1)]
    prop = prop.loc[day_window(prop, 1)]
    fig, axes = plt.subplots(2, 1, figsize=(9.0, 5.2), sharex=True)
    for ax in axes:
        shade_peak_tariff(ax, prop, dt, label=ax is axes[0])
    axes[0].step(*step_series(ref, "pv_available_kw", dt), where="post", color="#E67E22", lw=1.8, label="Geração FV")
    axes[0].step(*step_series(ref, "grid_import_kw", dt), where="post", color="#7F8C8D", lw=1.8, label="Rede — referência")
    axes[0].step(*step_series(prop, "grid_import_kw", dt), where="post", color="#174EA6", lw=2, label="Rede — proposta")
    axes[0].set_ylabel("Potência média no intervalo (kW)")
    axes[0].grid(alpha=0.25)
    axes[0].legend(loc="upper left", ncol=4)
    ref_times, ref_soc = soc_series(ref, dt)
    prop_times, prop_soc = soc_series(prop, dt)
    axes[1].plot(ref_times, ref_soc, color="#7F8C8D", lw=1.8, label="SoC — referência")
    axes[1].plot(prop_times, prop_soc, color="#2E8B57", lw=2, label="SoC — proposta")
    axes[1].set_ylabel("SoC ao fim do intervalo (%)")
    axes[1].set_xlabel("Horário (dia representativo: terça-feira, repetição 1)")
    axes[1].grid(alpha=0.25)
    axes[1].legend(loc="lower center", ncol=2)
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    fig.suptitle("C06 — integração entre geração fotovoltaica e BESS")
    fig.tight_layout()
    save_figure(fig, "resultado_c06_fotovoltaica.png")


def plot_c07(details: pd.DataFrame, config: ExperimentConfig, battery: BatteryConfig) -> None:
    """Série temporal de SoC em C07, evidenciando o estado inicial t0 (22%)."""
    dt = config.step_hours
    ref = select_detail(details, "C07", "referencia").sort_values("timestamp")
    prop = select_detail(details, "C07", "proposta").sort_values("timestamp")
    start = pd.Timestamp(ref["timestamp"].min())
    end = start + pd.Timedelta(hours=30)
    ref = ref[ref["timestamp"] < end]
    prop = prop[prop["timestamp"] < end]
    fig, axes = plt.subplots(2, 1, figsize=(9.0, 6.0), sharex=True, gridspec_kw={"height_ratios": [2.0, 1]})
    for ax in axes:
        shade_peak_tariff(ax, prop, dt, label=ax is axes[0])
    ref_times, ref_soc = soc_series(ref, dt)
    prop_times, prop_soc = soc_series(prop, dt)
    axes[0].plot(ref_times, ref_soc, color="#7F8C8D", lw=2, label="SoC — referência")
    axes[0].plot(prop_times, prop_soc, color="#2E8B57", lw=2, label="SoC — proposta")
    axes[0].axhline(battery.soc_min * 100, color="#C0392B", ls="--", lw=1, label="SoC mínimo (20%)")
    axes[0].axhline(config.normal_reserve_soc * 100, color="#B9770E", ls=":", lw=1.2, label="Reserva normal (30%)")
    axes[0].axhline(config.emergency_reserve_soc * 100, color="#6C3483", ls="-.", lw=1, label="Reserva de contingência (40%)")
    initial = float(prop["soc_before_pct"].iloc[0])
    first_after = float(prop["soc_pct"].iloc[0])
    axes[0].scatter([start], [initial], color="black", zorder=5, s=22)
    axes[0].annotate(
        f"t0: {fmt_br(initial)}% (estado inicial imposto)",
        xy=(start, initial),
        xytext=(start + pd.Timedelta(hours=1.6), 9.0),
        fontsize=8,
        arrowprops={"arrowstyle": "->", "lw": 0.8},
    )
    axes[0].scatter([start + pd.Timedelta(hours=dt)], [first_after], color="#2E8B57", zorder=5, s=22)
    axes[0].annotate(
        f"fim do 1º intervalo: {fmt_br(first_after)}%",
        xy=(start + pd.Timedelta(hours=dt), first_after),
        xytext=(start + pd.Timedelta(hours=2.2), 57.0),
        fontsize=8,
        arrowprops={"arrowstyle": "->", "lw": 0.8},
    )
    reached = ref[ref["soc_pct"] <= battery.soc_min * 100 + 1e-9]
    if not reached.empty:
        when = pd.Timestamp(reached["timestamp"].iloc[0]) + pd.Timedelta(hours=dt)
        axes[0].annotate(
            f"referência atinge 20% às {when:%H:%M}",
            xy=(when, battery.soc_min * 100),
            xytext=(when + pd.Timedelta(hours=1.5), 9.0),
            fontsize=8,
            arrowprops={"arrowstyle": "->", "lw": 0.8},
        )
    axes[0].set_ylim(0, 105)
    axes[0].set_ylabel("SoC (%)")
    axes[0].grid(alpha=0.25)
    axes[0].legend(loc="upper left", ncol=3, fontsize=7.5)
    for frame, color, label in [(ref, "#7F8C8D", "referência"), (prop, "#2E8B57", "proposta")]:
        power = frame.assign(bess_kw=frame["battery_charge_kw"] - frame["battery_discharge_kw"])
        axes[1].step(*step_series(power, "bess_kw", dt), where="post", color=color, lw=1.8, label=f"BESS — {label}")
    axes[1].axhline(0, color="black", lw=0.6)
    axes[1].set_ylabel("Potência do BESS (kW)\n(+ carga, − descarga)")
    axes[1].set_xlabel("Data e horário (início: segunda-feira 06:00, repetição 1)")
    axes[1].grid(alpha=0.25)
    axes[1].legend(loc="lower right", ncol=2, fontsize=7.5)
    axes[1].xaxis.set_major_locator(mdates.HourLocator(byhour=range(0, 24, 6)))
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%d/%m\n%H:%M"))
    fig.suptitle("C07 — evolução do SoC a partir de 22% (primeiras 30 horas)")
    fig.tight_layout()
    save_figure(fig, "resultado_c07_soc.png")


def comparison_value(comparisons: pd.DataFrame, scenario: str, metric: str) -> pd.Series:
    row = comparisons[(comparisons["scenario"] == scenario) & (comparisons["metric"] == metric)]
    if row.empty:
        raise KeyError((scenario, metric))
    return row.iloc[0]


def plot_summary(overview: pd.DataFrame) -> None:
    """Síntese com unidades separadas: variação relativa (%) e diferença absoluta (p.p.).

    A variação relativa é (avaliado − base) / base × 100, com sinal: negativo
    indica redução e positivo indica aumento. Cada barra usa um indicador e um
    denominador próprios; por isso, as barras não são comparáveis entre si.
    """
    rows = {row.scenario: row for row in overview.itertuples(index=False)}
    labels = {code: label for code, _, label, _ in PRIMARY_RESULT_SPECS}
    pct_codes = [code for code, _, _, mode in PRIMARY_RESULT_SPECS if mode == "reduction_pct"]
    pp_codes = [code for code, _, _, mode in PRIMARY_RESULT_SPECS if mode == "increase_pp"]
    fig = plt.figure(figsize=(9.0, 5.0))
    grid = fig.add_gridspec(2, 1, height_ratios=[len(pct_codes), max(1, len(pp_codes)) + 0.45], hspace=0.5)
    ax_pct = fig.add_subplot(grid[0])
    ax_pp = fig.add_subplot(grid[1])

    variations = [
        100.0 * (rows[code].evaluated_mean - rows[code].baseline_mean) / rows[code].baseline_mean
        for code in pct_codes
    ]
    positions = np.arange(len(pct_codes))
    colors = ["#C0392B" if value > 0 else "#174EA6" for value in variations]
    bars = ax_pct.barh(positions, variations, color=colors, height=0.62)
    for bar, code, value in zip(bars, pct_codes, variations):
        row = rows[code]
        if row.metric == "p95_latency_ms":
            bar.set_hatch("///")
            bar.set_edgecolor("white")
        sign = "+" if value > 0 else ""
        text = (
            f"{sign}{fmt_br(value)}%  ({fmt_value(row.metric, row.baseline_mean)} → "
            f"{fmt_value(row.metric, row.evaluated_mean)})"
        )
        ax_pct.text(max(value, 0.0) + 2.0, bar.get_y() + bar.get_height() / 2, text, va="center", fontsize=8)
    ax_pct.axvline(0, color="black", lw=0.8)
    ax_pct.set_xlim(-105, 85)
    ax_pct.set_yticks(positions, [labels[code] for code in pct_codes], fontsize=8)
    ax_pct.invert_yaxis()
    ax_pct.grid(axis="x", alpha=0.25)
    ax_pct.set_xlabel("Variação relativa (%) = (avaliado − base) / base × 100   (negativo = redução; positivo = aumento)", fontsize=8.5)
    ax_pct.set_title("(a) Indicadores expressos em variação relativa (%)", fontsize=9, loc="left")

    differences = [float(rows[code].evaluated_mean - rows[code].baseline_mean) for code in pp_codes]
    positions_pp = np.arange(len(pp_codes))
    bars_pp = ax_pp.barh(positions_pp, differences, color="#2E8B57", height=0.5)
    for bar, code, value in zip(bars_pp, pp_codes, differences):
        row = rows[code]
        sign = "+" if value > 0 else ""
        text = (
            f"{sign}{fmt_br(value)} p.p.  ({fmt_value(row.metric, row.baseline_mean)} → "
            f"{fmt_value(row.metric, row.evaluated_mean)})"
        )
        ax_pp.text(max(value, 0.0) + 0.25, bar.get_y() + bar.get_height() / 2, text, va="center", fontsize=8)
    ax_pp.axvline(0, color="black", lw=0.8)
    ax_pp.set_xlim(-1.0, 12.0)
    ax_pp.set_yticks(positions_pp, [labels[code] for code in pp_codes], fontsize=8)
    ax_pp.invert_yaxis()
    ax_pp.grid(axis="x", alpha=0.25)
    ax_pp.set_xlabel("Diferença absoluta (pontos percentuais, p.p.) = avaliado − base")
    ax_pp.set_title("(b) Indicador expresso em pontos percentuais (p.p.)", fontsize=9, loc="left")

    baseline = rows["C01"]
    fig.text(
        0.01,
        0.005,
        f"C01 (linha de base sem BESS, tarifa constante): custo semanal de {fmt_value(baseline.metric, baseline.baseline_mean)}; "
        "não há variação a representar.\n"
        "Cada barra usa indicador e denominador próprios; os comprimentos não são comparáveis entre cenários. "
        "Hachura: resultado de modelo paramétrico.",
        fontsize=7.5,
        va="bottom",
    )
    fig.suptitle("Síntese do indicador principal de cada cenário (médias de 30 repetições)", fontsize=10)
    fig.subplots_adjust(left=0.36, right=0.98, top=0.92, bottom=0.15)
    save_figure(fig, "resultado_sintese_beneficios.png")


def plot_scalability(scale: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 4.0))
    colors = {"referencia": "#7F8C8D", "proposta": "#174EA6"}
    for strategy in ["referencia", "proposta"]:
        group = scale[scale["strategy"] == strategy].sort_values("devices")
        label = STRATEGY_LABELS[strategy]
        axes[0].plot(group["devices"], group["p95_latency_ms"], marker="o", lw=2, color=colors[strategy], label=label)
        axes[1].plot(group["devices"], group["infrastructure_energy_kwh_day"], marker="o", lw=2, color=colors[strategy], label=label)
    # Ponto de cruzamento analítico do consumo (as parcelas de sensores e gateways
    # são iguais nas duas arquiteturas; só o processamento difere).
    offset = infrastructure_power_kw("proposta", 0) - infrastructure_power_kw("referencia", 0)
    slope = (
        infrastructure_power_kw("proposta", 1000) - infrastructure_power_kw("referencia", 1000) - offset
    ) / 1000.0
    if slope < 0:
        crossover = -offset / slope
        axes[1].axvline(crossover, color="black", ls=":", lw=1)
        axes[1].annotate(
            f"cruzamento analítico ≈ {fmt_br(crossover, 0)} disp.",
            xy=(crossover, 120),
            xytext=(130, 200),
            fontsize=8,
            arrowprops={"arrowstyle": "->", "lw": 0.8},
        )
    axes[0].set_ylabel("Latência p95 por decisão (ms)")
    axes[1].set_ylabel("Energia da infraestrutura (kWh/dia)")
    for ax in axes:
        ax.set_xlabel("Quantidade de dispositivos (escala logarítmica)")
        ax.set_xscale("log")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7.5)
    axes[0].set_title("(a) Latência fim a fim — modelo paramétrico", fontsize=9)
    axes[1].set_title("(b) Consumo diário da infraestrutura — modelo paramétrico", fontsize=9)
    fig.tight_layout()
    save_figure(fig, "resultado_c08_escalabilidade.png")


def write_sqlite_tables(tables: dict[str, pd.DataFrame]) -> None:
    """Substitui somente as tabelas informadas no banco SQLite de resultados."""
    database = RESULTS_DIR / "simulacao_ioe.sqlite"
    with closing(sqlite3.connect(database)) as connection:
        for name, frame in tables.items():
            frame.to_sql(name, connection, if_exists="replace", index=False)
        if "resultados_intervalos" in tables:
            connection.execute("CREATE INDEX IF NOT EXISTS idx_resultado_cenario ON resultados_intervalos(scenario, strategy)")
            connection.execute("CREATE INDEX IF NOT EXISTS idx_resultado_tempo ON resultados_intervalos(timestamp)")
        connection.commit()


def write_sqlite(
    base: pd.DataFrame,
    details: pd.DataFrame,
    metrics: pd.DataFrame,
    summary: pd.DataFrame,
    comparisons: pd.DataFrame,
    overview: pd.DataFrame,
    scalability: pd.DataFrame,
) -> None:
    write_sqlite_tables(
        {
            "serie_base": base,
            "resultados_intervalos": details,
            "metricas_replicacoes": metrics,
            "metricas_resumo": summary,
            "comparacoes_pareadas": comparisons,
            "sintese_cenarios": overview,
            "escalabilidade": scalability,
        }
    )


def generate_figures(
    base: pd.DataFrame,
    details: pd.DataFrame,
    overview: pd.DataFrame,
    scale: pd.DataFrame,
    config: ExperimentConfig,
    battery: BatteryConfig,
) -> list[str]:
    """Gera todas as figuras do Capítulo 5 a partir dos resultados em memória."""
    configure_plots()
    plot_input_profile(base)
    plot_c03(details, config, battery)
    plot_c04(details, config)
    plot_c05(details, config, battery)
    plot_c06(details, config)
    plot_c07(details, config, battery)
    plot_summary(overview)
    plot_scalability(scale)
    return [
        "perfil_sintetico_entrada.png",
        "resultado_c03_tarifa.png",
        "resultado_c04_pico.png",
        "resultado_c05_falha_rede.png",
        "resultado_c06_fotovoltaica.png",
        "resultado_c07_soc.png",
        "resultado_sintese_beneficios.png",
        "resultado_c08_escalabilidade.png",
    ]


def run_experiment(config: ExperimentConfig, battery: BatteryConfig) -> dict[str, pd.DataFrame]:
    validate_scenario_definitions()
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    metric_rows: list[dict[str, object]] = []
    representative_details: list[pd.DataFrame] = []
    representative_base: pd.DataFrame | None = None
    start_clock = time.perf_counter()

    for replication in range(config.replications):
        seed = config.seed + replication
        base = generate_base_profile(config, seed)
        if replication == 0:
            representative_base = base.copy()
        for scenario in SCENARIOS.values():
            profile = apply_scenario(base, scenario, config)
            for strategy in strategies_for_scenario(scenario.code):
                simulation_start = time.perf_counter()
                result = simulate(profile, scenario, strategy, config, battery, seed)
                runtime_ms = (time.perf_counter() - simulation_start) * 1000.0
                metrics = compute_metrics(result, config, battery)
                metric_rows.append(
                    {
                        "replication": replication + 1,
                        "seed": seed,
                        "scenario": scenario.code,
                        "strategy": strategy,
                        "runtime_ms": runtime_ms,
                        **metrics,
                    }
                )
                if replication == 0:
                    representative_details.append(result)

    assert representative_base is not None
    elapsed = time.perf_counter() - start_clock
    details = pd.concat(representative_details, ignore_index=True)
    metrics_frame = pd.DataFrame(metric_rows)
    summary = summarize_replications(metrics_frame)
    comparisons = paired_comparisons(metrics_frame)
    overview = build_scenario_overview(summary, comparisons)
    scale = scalability_experiment(config, config.seed + 9999)

    representative_base.to_csv(DATA_DIR / "base_sintetica.csv", index=False, float_format="%.6f")
    details.to_csv(RESULTS_DIR / "resultados_intervalos.csv", index=False, float_format="%.6f")
    metrics_frame.to_csv(RESULTS_DIR / "metricas_replicacoes.csv", index=False, float_format="%.6f")
    summary.to_csv(RESULTS_DIR / "metricas_resumo.csv", index=False, float_format="%.6f")
    comparisons.to_csv(RESULTS_DIR / "comparacoes_pareadas.csv", index=False, float_format="%.6f")
    overview.to_csv(RESULTS_DIR / "sintese_cenarios.csv", index=False, float_format="%.6f")
    scale.to_csv(RESULTS_DIR / "escalabilidade.csv", index=False, float_format="%.6f")
    write_sqlite(representative_base, details, metrics_frame, summary, comparisons, overview, scale)

    generate_figures(representative_base, details, overview, scale, config, battery)

    metadata = {
        "generated_at_utc": pd.Timestamp.now(tz="UTC").isoformat(),
        "python": sys.version,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "matplotlib": matplotlib.__version__,
        "elapsed_seconds": elapsed,
        "config": asdict(config),
        "battery": asdict(battery),
        "scenarios": {code: asdict(value) for code, value in SCENARIOS.items()},
    }
    (RESULTS_DIR / "metadados_execucao.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return {
        "base": representative_base,
        "details": details,
        "metrics": metrics_frame,
        "summary": summary,
        "comparisons": comparisons,
        "overview": overview,
        "scalability": scale,
    }


def load_saved_results() -> dict[str, pd.DataFrame]:
    """Lê do SQLite (precisão completa) os resultados de uma campanha já executada."""
    database = RESULTS_DIR / "simulacao_ioe.sqlite"
    if not database.exists():
        raise FileNotFoundError(f"Banco de resultados não encontrado: {database}")
    with closing(sqlite3.connect(database)) as connection:
        base = pd.read_sql("SELECT * FROM serie_base", connection, parse_dates=["timestamp"])
        details = pd.read_sql("SELECT * FROM resultados_intervalos", connection, parse_dates=["timestamp"])
        metrics = pd.read_sql("SELECT * FROM metricas_replicacoes", connection)
        scale = pd.read_sql("SELECT * FROM escalabilidade", connection)
    details["grid_available"] = details["grid_available"].astype(bool)
    return {"base": base, "details": details, "metrics": metrics, "scalability": scale}


def add_derived_metrics(metrics: pd.DataFrame, battery: BatteryConfig) -> tuple[pd.DataFrame, list[str]]:
    """Acrescenta métricas introduzidas após a campanha, sem nova simulação.

    ``soc_min_incl_initial_pct`` depende apenas de ``soc_min_pct`` e do SoC
    inicial (determinístico) do cenário; a conta reproduz exatamente as mesmas
    operações de ponto flutuante usadas em ``simulate`` e ``compute_metrics``.
    """
    metrics = metrics.drop(columns=["soc_min_incl_initial_pct"], errors="ignore").copy()
    initial_pct = metrics["scenario"].map(
        lambda code: (SCENARIOS[code].initial_soc * battery.capacity_kwh) / battery.capacity_kwh * 100.0
    )
    with_bess = metrics["strategy"] != "sem_bess"
    values = np.where(with_bess, np.minimum(initial_pct, metrics["soc_min_pct"]), 0.0)
    metrics.insert(metrics.columns.get_loc("soc_min_pct") + 1, "soc_min_incl_initial_pct", values)
    return metrics, ["soc_min_incl_initial_pct = min(SoC inicial do cenário, soc_min_pct)"]


def reprocess_saved_results(config: ExperimentConfig, battery: BatteryConfig) -> dict[str, pd.DataFrame]:
    """Recalcula tabelas derivadas e figuras a partir dos resultados gravados.

    Não executa nova simulação: as séries intervalares, as métricas por repetição,
    a base sintética, a escalabilidade e ``metadados_execucao.json`` da campanha
    original são preservados. Apenas métricas derivadas, resumos, comparações
    pareadas, síntese e figuras são regenerados.
    """
    validate_scenario_definitions()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    saved = load_saved_results()
    metrics, derived = add_derived_metrics(saved["metrics"], battery)
    summary = summarize_replications(metrics)
    comparisons = paired_comparisons(metrics)
    overview = build_scenario_overview(summary, comparisons)

    metrics.to_csv(RESULTS_DIR / "metricas_replicacoes.csv", index=False, float_format="%.6f")
    summary.to_csv(RESULTS_DIR / "metricas_resumo.csv", index=False, float_format="%.6f")
    comparisons.to_csv(RESULTS_DIR / "comparacoes_pareadas.csv", index=False, float_format="%.6f")
    overview.to_csv(RESULTS_DIR / "sintese_cenarios.csv", index=False, float_format="%.6f")
    write_sqlite_tables(
        {
            "metricas_replicacoes": metrics,
            "metricas_resumo": summary,
            "comparacoes_pareadas": comparisons,
            "sintese_cenarios": overview,
        }
    )
    figures = generate_figures(saved["base"], saved["details"], overview, saved["scalability"], config, battery)
    record = {
        "generated_at_utc": pd.Timestamp.now(tz="UTC").isoformat(),
        "modo": "reprocessamento dos resultados gravados (sem nova simulação)",
        "python": sys.version,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "matplotlib": matplotlib.__version__,
        "fonte_dos_dados": "simulacao_ioe.sqlite: serie_base, resultados_intervalos, metricas_replicacoes, escalabilidade",
        "metricas_derivadas": derived,
        "tabelas_recalculadas": [
            "metricas_replicacoes (inclusão de métricas derivadas)",
            "metricas_resumo",
            "comparacoes_pareadas",
            "sintese_cenarios",
        ],
        "figuras_geradas": figures,
        "preservados": [
            "dados/base_sintetica.csv",
            "resultados/resultados_intervalos.csv",
            "resultados/escalabilidade.csv",
            "resultados/metadados_execucao.json",
        ],
    }
    (RESULTS_DIR / "registro_reprocessamento.json").write_text(
        json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return {
        "base": saved["base"],
        "details": saved["details"],
        "metrics": metrics,
        "summary": summary,
        "comparisons": comparisons,
        "overview": overview,
        "scalability": saved["scalability"],
    }


def print_key_results(overview: pd.DataFrame) -> None:
    print("\nResultados principais (médias de 30 repetições):")
    for row in overview.itertuples(index=False):
        if row.effect_unit == "linha_de_base":
            print(f"{row.scenario} {row.metric}: {row.baseline_mean:.3f} (linha de base sem BESS)")
        else:
            print(
                f"{row.scenario} {row.metric}: {row.baseline_mean:.3f} -> "
                f"{row.evaluated_mean:.3f} (efeito favorável {row.effect_value:.3f} {row.effect_unit})"
            )


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replications", type=int, default=30)
    parser.add_argument("--seed", type=int, default=20260811)
    parser.add_argument(
        "--reprocessar",
        action="store_true",
        help=(
            "recalcula métricas derivadas, tabelas de síntese e figuras a partir do "
            "banco SQLite já gravado, sem executar nova simulação"
        ),
    )
    args = parser.parse_args(list(argv) if argv is not None else None)
    config = ExperimentConfig(replications=args.replications, seed=args.seed)
    battery = BatteryConfig()
    if args.reprocessar:
        frames = reprocess_saved_results(config, battery)
    else:
        frames = run_experiment(config, battery)
    print_key_results(frames["overview"])
    print(f"\nResultados gravados em: {RESULTS_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
