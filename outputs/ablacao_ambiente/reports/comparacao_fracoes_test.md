# Reconstrução parcial: qualidade x fração a reconstruir

Splits: test (5 cavernas x 6 máscaras bfs/eden/cut). Mesmas cavernas e máscaras para todos os métodos; média ± erro-padrão.

| observado | a reconstruir | método | nós ocultos | F1 nós ↑ | precisão ↑ | revocação ↑ | Chamfer (s) ↓ | F-score pts ↑ | erro contagem ↓ | AUC fronteira ↑ |
|---|---|---|---|---|---|---|---|---|---|---|
| 50% | 50% | com ambiente | 131 | 0.607 ± 0.021 | 0.771 | 0.517 | 1.031 ± 0.108 | 0.698 ± 0.022 | 0.286 | 0.988 |
| 50% | 50% | sem ambiente | 131 | 0.600 ± 0.023 | 0.772 | 0.508 | 1.015 ± 0.114 | 0.698 ± 0.024 | 0.272 | 0.989 |
| 50% | 50% | base geométrica | 131 | 0.133 ± 0.008 | 0.081 | 0.379 | 3.952 ± 0.214 | 0.170 ± 0.009 | 1.885 | 0.760 |
| 80% | 20% | com ambiente | 51 | 0.707 ± 0.031 | 0.747 | 0.683 | 0.983 ± 0.197 | 0.790 ± 0.030 | 0.246 | 0.981 |
| 80% | 20% | sem ambiente | 51 | 0.712 ± 0.032 | 0.751 | 0.689 | 0.921 ± 0.169 | 0.796 ± 0.029 | 0.252 | 0.981 |
| 80% | 20% | base geométrica | 51 | 0.057 ± 0.004 | 0.030 | 0.505 | 5.567 ± 0.256 | 0.074 ± 0.004 | 10.897 | 0.775 |

## Por caverna: F1 de nós (média das máscaras)

| caverna | com ambiente @ 50% obs. | sem ambiente @ 50% obs. | base geométrica @ 50% obs. | com ambiente @ 80% obs. | sem ambiente @ 80% obs. | base geométrica @ 80% obs. |
|---|---|---|---|---|---|---|
| afrodites | 0.515 | 0.503 | 0.102 | 0.519 | 0.524 | 0.030 |
| krka-a-frame | 0.633 | 0.645 | 0.135 | 0.888 | 0.898 | 0.075 |
| lippukallio-kiipeily | 0.614 | 0.588 | 0.140 | 0.635 | 0.620 | 0.067 |
| tischoferhohle | 0.691 | 0.691 | 0.163 | 0.779 | 0.774 | 0.065 |
| viimsi-koobas | 0.583 | 0.572 | 0.124 | 0.713 | 0.746 | 0.049 |
