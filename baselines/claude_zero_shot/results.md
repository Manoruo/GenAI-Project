| Direction | Split | Sentences | BLEU | chrF++ |
|---|---|---:|---:|---:|
| Cherokee → English | test | 1000 | 50.29 | 62.88 |
| Cherokee → English | out_test | 256 | 19.16 | 39.40 |
| Cherokee → English | dev | 1000 | 50.30 | 62.69 |
| Cherokee → English | out_dev | 256 | 18.78 | 40.11 |
| Cherokee → English | all splits pooled | 2512 | 44.13 | 57.67 |
| English → Cherokee | test | 1000 | 10.23 | 30.94 |
| English → Cherokee | out_test | 256 | 4.79 | 20.94 |
| English → Cherokee | dev | 1000 | 9.61 | 29.76 |
| English → Cherokee | out_dev | 256 | 6.11 | 21.93 |
| English → Cherokee | all splits pooled | 2512 | 8.90 | 28.20 |

BLEU signature: `nrefs:1|case:mixed|eff:no|tok:13a|smooth:exp|version:2.6.0`
chrF++ signature: `nrefs:1|case:mixed|eff:yes|nc:6|nw:2|space:no|version:2.6.0`
