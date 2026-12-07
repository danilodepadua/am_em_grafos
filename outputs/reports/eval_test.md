# Avaliação — splits: test

## Cavernas: all

| método | n | F1 nós ↑ | precisão ↑ | revocação ↑ | Chamfer (s) ↓ | F-score pts ↑ | erro contagem ↓ | AUC fronteira ↑ |
|---|---|---|---|---|---|---|---|---|
| modelo+ambiente | 15 | 0.598 | 0.761 | 0.507 | 1.068 | 0.697 | 0.255 | 0.991 |
| modelo sem ambiente | 15 | 0.577 | 0.774 | 0.477 | 1.045 | 0.690 | 0.308 | 0.991 |
| base geométrica | 15 | 0.126 | 0.077 | 0.363 | 4.360 | 0.162 | 1.902 | 0.748 |

## Cavernas: real

| método | n | F1 nós ↑ | precisão ↑ | revocação ↑ | Chamfer (s) ↓ | F-score pts ↑ | erro contagem ↓ | AUC fronteira ↑ |
|---|---|---|---|---|---|---|---|---|
| modelo+ambiente | 15 | 0.598 | 0.761 | 0.507 | 1.068 | 0.697 | 0.255 | 0.991 |
| modelo sem ambiente | 15 | 0.577 | 0.774 | 0.477 | 1.045 | 0.690 | 0.308 | 0.991 |
| base geométrica | 15 | 0.126 | 0.077 | 0.363 | 4.360 | 0.162 | 1.902 | 0.748 |

## Por caverna (modelo+ambiente, média das máscaras)

| caverna | F1 nós | Chamfer (s) | AUC fronteira |
|---|---|---|---|
| afrodites | 0.523 | 2.030 | 0.992 |
| krka-a-frame | 0.621 | 0.692 | 0.997 |
| lippukallio-kiipeily | 0.622 | 0.793 | 0.974 |
| tischoferhohle | 0.705 | 0.726 | 0.997 |
| viimsi-koobas | 0.521 | 1.097 | 0.995 |
