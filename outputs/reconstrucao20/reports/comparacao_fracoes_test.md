# Reconstrução parcial: qualidade x fração a reconstruir

Splits: test (5 cavernas x 6 máscaras bfs/eden/cut). Mesmas cavernas e máscaras para todos os métodos; média ± erro-padrão.

| observado | a reconstruir | método | nós ocultos | F1 nós ↑ | precisão ↑ | revocação ↑ | Chamfer (s) ↓ | F-score pts ↑ | erro contagem ↓ | AUC fronteira ↑ |
|---|---|---|---|---|---|---|---|---|---|---|
| 50% | 50% | modelo geral (treino 25–85%) | 131 | 0.607 ± 0.021 | 0.771 | 0.517 | 1.031 ± 0.108 | 0.698 ± 0.022 | 0.286 | 0.988 |
| 50% | 50% | modelo especializado (treino 70–90%) | 131 | 0.502 ± 0.023 | 0.934 | 0.352 | 1.183 ± 0.124 | 0.627 ± 0.027 | 0.697 | 0.990 |
| 50% | 50% | base geométrica | 131 | 0.133 ± 0.008 | 0.081 | 0.379 | 3.952 ± 0.214 | 0.170 ± 0.009 | 1.885 | 0.760 |
| 60% | 40% | modelo geral (treino 25–85%) | 103 | 0.660 ± 0.024 | 0.813 | 0.568 | 0.907 ± 0.110 | 0.759 ± 0.024 | 0.271 | 0.986 |
| 60% | 40% | modelo especializado (treino 70–90%) | 103 | 0.605 ± 0.022 | 0.922 | 0.459 | 0.961 ± 0.109 | 0.719 ± 0.024 | 0.570 | 0.989 |
| 60% | 40% | base geométrica | 103 | 0.109 ± 0.006 | 0.062 | 0.442 | 4.514 ± 0.256 | 0.135 ± 0.007 | 3.477 | 0.762 |
| 70% | 30% | modelo geral (treino 25–85%) | 77 | 0.678 ± 0.026 | 0.779 | 0.614 | 0.918 ± 0.133 | 0.773 ± 0.025 | 0.242 | 0.983 |
| 70% | 30% | modelo especializado (treino 70–90%) | 77 | 0.663 ± 0.023 | 0.869 | 0.547 | 0.882 ± 0.113 | 0.769 ± 0.024 | 0.392 | 0.985 |
| 70% | 30% | base geométrica | 77 | 0.080 ± 0.004 | 0.044 | 0.468 | 4.994 ± 0.255 | 0.104 ± 0.005 | 5.932 | 0.767 |
| 80% | 20% | modelo geral (treino 25–85%) | 51 | 0.707 ± 0.031 | 0.747 | 0.683 | 0.983 ± 0.197 | 0.790 ± 0.030 | 0.246 | 0.981 |
| 80% | 20% | modelo especializado (treino 70–90%) | 51 | 0.728 ± 0.030 | 0.797 | 0.680 | 0.865 ± 0.157 | 0.814 ± 0.028 | 0.095 | 0.984 |
| 80% | 20% | base geométrica | 51 | 0.057 ± 0.004 | 0.030 | 0.505 | 5.567 ± 0.256 | 0.074 ± 0.004 | 10.897 | 0.775 |

## Por caverna: F1 de nós (média das máscaras)

| caverna | modelo geral (treino 25–85%) @ 50% obs. | modelo especializado (treino 70–90%) @ 50% obs. | base geométrica @ 50% obs. | modelo geral (treino 25–85%) @ 80% obs. | modelo especializado (treino 70–90%) @ 80% obs. | base geométrica @ 80% obs. |
|---|---|---|---|---|---|---|
| afrodites | 0.515 | 0.406 | 0.102 | 0.519 | 0.557 | 0.030 |
| krka-a-frame | 0.633 | 0.527 | 0.135 | 0.888 | 0.898 | 0.075 |
| lippukallio-kiipeily | 0.614 | 0.542 | 0.140 | 0.635 | 0.657 | 0.067 |
| tischoferhohle | 0.691 | 0.580 | 0.163 | 0.779 | 0.788 | 0.065 |
| viimsi-koobas | 0.583 | 0.456 | 0.124 | 0.713 | 0.742 | 0.049 |
