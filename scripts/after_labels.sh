#!/bin/bash
# Runs once labelling is finished: benchmark re-encodes, validation frames, training shards.
cd /mnt/e/anime-dedup
PY=/home/nilas/.venvs/anime-dedup/bin/python
for i in $(seq 1 2000); do pgrep -f scripts/label_all.py >/dev/null || break; sleep 15; done
echo "labels done $(date +%T)"
nice -n 10 $PY scripts/encode_tiers.py val 3 > data/meta/enc_val.log 2>&1; echo "val encodes done $(date +%T)"
nice -n 10 $PY scripts/encode_tiers.py test 3 > data/meta/enc_test.log 2>&1; echo "test encodes done $(date +%T)"
nice -n 10 $PY scripts/build_valframes.py val data/cache/val 12 6 > data/meta/valframes.log 2>&1; echo "val frames done $(date +%T)"
nice -n 10 $PY scripts/encode_tiers.py train 3 > data/meta/enc_train.log 2>&1; echo "train encodes done $(date +%T)"
nice -n 10 $PY scripts/build_shards.py data/cache/train 131072 10 1 > data/meta/shards.log 2>&1; echo "shards done $(date +%T)"
