# Simulador de arquitetura IoE com BESS

Código, dados e resultados do Trabalho de Conclusão de Curso *Proposta de uma
Arquitetura Internet of Energy com Gerenciamento Inteligente de Energia e
Armazenamento Baseado em BESS*, de Santiago Henrique da Silva (Engenharia da
Computação, UFRPE, Unidade Acadêmica de Belo Jardim, 2026).

- `Simulacao/`: simulador em Python, testes, base sintética e resultados
  (instruções em [`Simulacao/README.md`](Simulacao/README.md));
- `Figuras/Resultados/`: gráficos gerados pelo simulador.

## Execução

```
cd Simulacao
uv run python src/simulador_ioe.py     # campanha completa
uv run python src/sensibilidade.py     # análise de sensibilidade
uv run --group dev pytest              # testes automatizados
```

Os dados são sintéticos. A latência e o consumo da infraestrutura vêm de modelos
paramétricos definidos pelo autor, e não de medições.
