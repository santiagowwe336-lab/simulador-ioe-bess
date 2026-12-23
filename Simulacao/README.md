# Simulação da arquitetura IoE com BESS

Este diretório contém o experimento reproduzível utilizado no Capítulo 5. O
simulador compara uma arquitetura de referência, com acionamento do BESS por
horários fixos, à arquitetura proposta, com decisões distribuídas entre Edge,
Fog e Cloud.

## Execução

Com `uv` instalado, execute a partir deste diretório:

```powershell
uv run python src/simulador_ioe.py               # campanha completa (simula e grava tudo)
uv run python src/simulador_ioe.py --reprocessar # só recalcula sínteses e figuras
uv run --group dev pytest                        # 12 testes automatizados
uv run python src/sensibilidade.py               # análise de sensibilidade (não altera a campanha)
```

O primeiro comando recria a base sintética e executa 30 repetições de C01--C08
(sementes 20260811 a 20260840). C01 é a linha de base isolada sem BESS; C02
compara essa linha de base com o controle fixo; C03--C08 comparam a referência
com a proposta. Os resultados são gravados em CSV e SQLite, e as figuras são
atualizadas em `../Figuras/Resultados`.

O segundo comando não executa nova simulação: lê o banco SQLite já gravado,
acrescenta métricas derivadas, recalcula resumos, comparações pareadas, síntese
e figuras, e registra a operação em `resultados/registro_reprocessamento.json`.
A base sintética, as séries intervalares, a escalabilidade e
`metadados_execucao.json` da campanha original são preservados.

## Convenções de SoC

- `soc_pct`: SoC ao final de cada intervalo (após a ação de controle);
- `soc_min_pct`: mínimo de `soc_pct` nos intervalos k = 1..672, sem o estado
  inicial imposto pelo cenário;
- `soc_min_incl_initial_pct`: mínimo no horizonte incluindo o estado inicial t0
  (definição convencional; indicador principal de C07).

A atualização do SoC está em `simulate()` e segue
SoC(t+1) = SoC(t) + [eta_c * E_carga(t) - E_desc(t) / eta_d] / E_cap,
com energias medidas nos terminais externos do BESS (teste
`test_soc_update_matches_soc_equation`).

## Organização

- `src/simulador_ioe.py`: geração de dados, controladores, simulação e gráficos;
- `src/sensibilidade.py`: sensibilidade dos modelos de latência e de consumo;
- `tests/test_sensibilidade.py`: testes dessa análise;
- `tests/test_simulador.py`: testes de balanço energético, limites e equação do
  SoC, definição do SoC mínimo e propriedades esperadas dos cenários;
- `dados/base_sintetica.csv`: série representativa de demanda, tarifa e geração;
- `resultados/sintese_cenarios.csv`: um indicador principal para cada cenário,
  em ordem única de C01 a C08;
- `resultados/`: métricas, séries detalhadas, banco SQLite e metadados da execução.

As séries são sintéticas e não representam uma instalação real. A semente, os
parâmetros e todas as hipóteses ficam explícitos no código para permitir auditoria.
Os parâmetros dos modelos de latência e de consumo da infraestrutura são hipóteses
analíticas, e não medições.
