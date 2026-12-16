# Can one changed float alter the full answer?

This independent server patch reads and writes four bytes at one channel of the first row of the first 512-token layer 0 attention projection. That row is prompt position 13 on the measured schedule. The patch takes no donor file and changes no subsequent tokens directly. Stock checkpoint writes remain on. Each trial uses a new server, a short warm-up and one fresh prompt with up to 16 generated tokens.

Steps count representable float32 values toward positive or negative infinity. Off disables the callback. Zero writes the original value back. The selected channel came from the [prefix search](flip-bisect.md). The remaining channels are neighboring controls. Gap is log P(1) minus log P(5) before sampling.

| Channel | Steps | Before | After | Gap | Full answer |
|---:|---:|---:|---:|---:|---:|
| 7 | off | — | — | -1.5972 | `59` |
| 7 | 0 | 1.35324788 | 1.35324788 | -1.5972 | `59` |
| 7 | 1 | 1.35324788 | 1.353248 | +3.0823 | `100` |
| 7 | 2 | 1.35324788 | 1.35324812 | +3.0823 | `100` |
| 7 | -1 | 1.35324788 | 1.35324776 | +2.6387 | `100` |
| 7 | -2 | 1.35324788 | 1.35324764 | -0.8597 | `59` |
| 7 | 3 | 1.35324788 | 1.35324824 | +3.2672 | `100` |
| 7 | 4 | 1.35324788 | 1.35324836 | +3.8047 | `100` |
| 7 | -4 | 1.35324788 | 1.3532474 | -0.3085 | `59` |
| 7 | 8 | 1.35324788 | 1.35324883 | -1.5566 | `59` |
| 7 | -8 | 1.35324788 | 1.35324693 | -1.1236 | `59` |
| 7 | 16 | 1.35324788 | 1.35324979 | +2.9097 | `100` |
| 7 | -16 | 1.35324788 | 1.35324597 | +5.9028 | `100` |
| 7 | 32 | 1.35324788 | 1.3532517 | +3.6399 | `100` |
| 7 | -32 | 1.35324788 | 1.35324407 | +3.1545 | `100` |
| 0 | 2 | -0.396806657 | -0.396806598 | -1.5972 | `59` |
| 1 | 2 | 0.365065783 | 0.365065843 | -1.5972 | `59` |
| 2 | 2 | 0.488754094 | 0.488754153 | -1.5972 | `59` |
| 3 | 2 | 0.0920250714 | 0.0920250863 | -1.5972 | `59` |
| 4 | 2 | 0.0427349284 | 0.0427349359 | -1.5972 | `59` |
| 5 | 2 | 0.582104206 | 0.582104325 | -1.5972 | `59` |
| 6 | 2 | -0.386939555 | -0.386939496 | -1.5972 | `59` |
| 8 | 2 | -0.204044968 | -0.204044938 | -1.5972 | `59` |
| 9 | 2 | 0.102387428 | 0.102387443 | -1.5972 | `59` |
| 10 | 2 | 0.190796822 | 0.190796852 | -1.5972 | `59` |
| 11 | 2 | 0.153278768 | 0.153278798 | -1.5972 | `59` |
| 12 | 2 | -0.0363097042 | -0.0363096967 | -1.5972 | `59` |
| 13 | 2 | -0.363543361 | -0.363543302 | -1.5972 | `59` |
| 14 | 2 | -0.516809523 | -0.516809404 | -1.5972 | `59` |
| 15 | 2 | 0.118470401 | 0.118470415 | -1.5972 | `59` |
| 7 | 2 | 1.35324788 | 1.35324812 | +3.0823 | `100` |
| 7 | 0 | 1.35324788 | 1.35324788 | -1.5972 | `59` |
| 7 | 0 | 1.35324788 | 1.35324788 | -1.5972 | `59` |
| 7 | 2 | 1.35324788 | 1.35324812 | +3.0823 | `100` |

The interventions test sensitivity on a selected example. They do not identify a defective channel or supply a serving fix.
