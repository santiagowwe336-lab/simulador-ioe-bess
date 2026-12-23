"""Análise de sensibilidade dos modelos paramétricos de latência e de consumo da IoE.

Não altera o simulador nem os resultados da campanha principal. Grava:
- resultados/sensibilidade_latencia.csv: p95 (C08) com parâmetros escalados;
- resultados/sensibilidade_cruzamento.csv: nº de dispositivos em que o consumo da
  proposta se iguala ao da referência;
- resultados/sensibilidade_energia.csv: C03--C06 reexecutados (30 repetições, mesmas
  sementes) com a potência da infraestrutura escalada;
- ../Figuras/Resultados/resultado_sensibilidade.png.

Uso: python src/sensibilidade.py
"""

from __future__ import annotations

import math

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import simulador_ioe as sim

Z95 = 1.6448536  # quantil 95% da normal padrão
FACTORS = (0.5, 1.0, 1.5)
ENERGY_CASES = {
    # rótulo: (fator na referência, fator na proposta)
    "ambas_x0.5": (0.5, 0.5),
    "nominal": (1.0, 1.0),
    "ambas_x1.5": (1.5, 1.5),
    "ambas_x2.0": (2.0, 2.0),
    "proposta_x0.75": (1.0, 0.75),
    "proposta_x1.25": (1.0, 1.25),
    "proposta_x1.5": (1.0, 1.5),
}
ENERGY_METRICS = {
    "C03": ("energy_cost_brl", "peak_period_grid_kwh"),
    "C04": ("peak_grid_kw",),
    "C05": ("unserved_critical_kwh",),
    "C06": ("energy_cost_brl",),
}
PROCESSING = {"a_ref": 0.75, "b_ref": 0.00055, "a_prop": 1.10, "b_prop": 0.00035}


def p95_cloud(devices: int, factor: float = 1.0) -> float:
    return factor * (165.0 + 0.085 * devices + Z95 * (18.0 + 0.004 * devices))


def p95_fog(devices: int, factor: float = 1.0) -> float:
    return factor * (42.0 + 0.028 * devices + Z95 * (7.0 + 0.0025 * devices))


def latency_table() -> pd.DataFrame:
    rows = []
    for devices in (250, 2500):
        for ref_factor in FACTORS:
            for prop_factor in FACTORS:
                ref, prop = p95_cloud(devices, ref_factor), p95_fog(devices, prop_factor)
                rows.append(
                    {
                        "devices": devices,
                        "ref_factor": ref_factor,
                        "prop_factor": prop_factor,
                        "p95_ref_ms": ref,
                        "p95_prop_ms": prop,
                        "reduction_pct": 100.0 * (ref - prop) / ref,
                        "breakeven_ref_factor": p95_fog(devices) / p95_cloud(devices),
                    }
                )
    return pd.DataFrame(rows)


def crossover(a_ref: float, b_ref: float, a_prop: float, b_prop: float) -> float:
    """Dispositivos a partir dos quais a proposta consome menos (NaN se não há cruzamento).

    As parcelas de sensores e gateways são iguais nas duas estratégias e se cancelam.
    """
    slope = b_ref - b_prop
    return (a_prop - a_ref) / slope if slope > 0 else math.nan


def crossover_table() -> pd.DataFrame:
    rows = [{"parameter": "nominal", "factor": 1.0, "devices": crossover(**PROCESSING)}]
    for name in PROCESSING:
        for factor in (0.8, 1.2):
            values = dict(PROCESSING)
            values[name] *= factor
            rows.append({"parameter": name, "factor": factor, "devices": crossover(**values)})
    return pd.DataFrame(rows)


def energy_table(replications: int = 30) -> pd.DataFrame:
    config, battery = sim.ExperimentConfig(), sim.BatteryConfig()
    original = sim.infrastructure_power_kw
    rows = []
    try:
        for case, (ref_factor, prop_factor) in ENERGY_CASES.items():
            factor = {"referencia": ref_factor, "proposta": prop_factor}
            sim.infrastructure_power_kw = lambda s, d: factor[s] * original(s, d)
            for code, metrics in ENERGY_METRICS.items():
                values: dict[str, dict[str, list[float]]] = {
                    s: {m: [] for m in metrics} for s in factor
                }
                for rep in range(replications):
                    seed = config.seed + rep
                    base = sim.generate_base_profile(config, seed)
                    profile = sim.apply_scenario(base, sim.SCENARIOS[code], config)
                    for strategy in factor:
                        result = sim.simulate(
                            profile, sim.SCENARIOS[code], strategy, config, battery, seed
                        )
                        computed = sim.compute_metrics(result, config, battery)
                        for m in metrics:
                            values[strategy][m].append(computed[m])
                for m in metrics:
                    ref = np.array(values["referencia"][m])
                    prop = np.array(values["proposta"][m])
                    delta = prop - ref
                    rows.append(
                        {
                            "case": case,
                            "scenario": code,
                            "metric": m,
                            "ref_mean": ref.mean(),
                            "prop_mean": prop.mean(),
                            "delta_mean": delta.mean(),
                            "delta_ci95": 2.045 * delta.std(ddof=1) / math.sqrt(len(delta)),
                            "delta_pct": 100.0 * delta.mean() / ref.mean(),
                        }
                    )
    finally:
        sim.infrastructure_power_kw = original
    return pd.DataFrame(rows)


def plot(crossings: pd.DataFrame) -> None:
    sim.configure_plots()
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.7))
    factors = np.linspace(0.2, 1.5, 200)
    for prop_factor, style in ((0.5, ":"), (1.0, "-"), (1.5, "--")):
        reduction = [100 * (1 - p95_fog(2500, prop_factor) / p95_cloud(2500, f)) for f in factors]
        label = f"Fog × {prop_factor:.1f}".replace(".", ",")
        axes[0].plot(factors, reduction, ls=style, color="#174EA6", lw=2, label=label)
    axes[0].axhline(0, color="#C0392B", lw=1)
    axes[0].plot([1.0], [100 * (1 - p95_fog(2500) / p95_cloud(2500))], "o", color="#174EA6")
    axes[0].set_ylim(-60, 100)
    axes[0].set_xlabel("Fator aplicado aos parâmetros da Cloud")
    axes[0].set_ylabel("Redução da latência p95 (%)")
    axes[0].set_title("(a) Latência p95, 2.500 dispositivos")
    axes[0].grid(alpha=0.25)
    axes[0].legend(loc="lower right")

    names = {"a_ref": "a da referência", "b_ref": "b da referência",
             "a_prop": "a da proposta", "b_prop": "b da proposta"}
    nominal = float(crossings.loc[crossings.parameter == "nominal", "devices"].iloc[0])
    for y, name in enumerate(names):
        part = crossings[crossings.parameter == name].set_index("factor")["devices"]
        for factor, color in ((0.8, "#E67E22"), (1.2, "#2E8B57")):
            axes[1].barh(y, part[factor] - nominal, left=nominal, color=color, height=0.5,
                         label=("−20%" if factor < 1 else "+20%") if y == 0 else None)
            right = part[factor] > nominal
            axes[1].text(part[factor] + (60 if right else -60), y,
                         f"{part[factor]:,.0f}".replace(",", "."), va="center",
                         ha="left" if right else "right", fontsize=8)
    axes[1].axvline(nominal, color="#333333", lw=1)
    axes[1].set_yticks(range(len(names)), list(names.values()))
    axes[1].set_xlim(0, 4600)
    axes[1].set_xlabel("Dispositivos no ponto de cruzamento")
    axes[1].set_title("(b) Cruzamento do consumo (nominal: 1.750)")
    axes[1].grid(alpha=0.25, axis="x")
    axes[1].legend(loc="upper right")
    fig.tight_layout()
    sim.save_figure(fig, "resultado_sensibilidade.png")


def main() -> None:
    latency, crossings, energy = latency_table(), crossover_table(), energy_table()
    latency.to_csv(sim.RESULTS_DIR / "sensibilidade_latencia.csv", index=False, float_format="%.6f")
    crossings.to_csv(sim.RESULTS_DIR / "sensibilidade_cruzamento.csv", index=False, float_format="%.6f")
    energy.to_csv(sim.RESULTS_DIR / "sensibilidade_energia.csv", index=False, float_format="%.6f")
    plot(crossings)
    pd.set_option("display.width", 200)
    print(latency.round(2), crossings.round(1), energy.round(3), sep="\n\n")


if __name__ == "__main__":
    main()
