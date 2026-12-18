#!/bin/bash
# PKG embedding track · batch 7 (first batch from the research shortlist).
# Call from the existing sbatch script (same header, conda env and cd), in place of the old python lines:
#     bash run_batch7.sh
# About 5–6 hours in total. A failed run does not stop the next one.
export PYTORCH_ALLOC_CONF=expandable_segments:True
M=../metrics/gnn

# Model 1 with the level given straight to the heads (does the embedding get better or lazier?)
python gnn_m1.py --out $M/m1_persist --persist

# Model 2, adding one change at a time (all on gnn_v2 data, lr 2e-3, as v2b)
python gnn_m2.py --out $M/m2_b0                                                   # reference: v2b settings, new link evaluation
python gnn_m2.py --out $M/m2_b1 --ema 0.95                                        # + averaged weights
python gnn_m2.py --out $M/m2_b2 --ema 0.95 --pair --walk_neg                      # + pair features, hard negatives
python gnn_m2.py --out $M/m2_b3 --ema 0.95 --pair --walk_neg --persist            # + level to the heads
python gnn_m2.py --out $M/m2_b4 --ema 0.95 --pair --walk_neg --persist --load $M/m2_b3 --live 3   # b3 + monthly refresh (no retraining)

for e in m1_persist m2_b0 m2_b1 m2_b2 m2_b3 m2_b4; do
    python gnn_probes.py --emb $M/$e/embeddings
done
echo "batch 7 done"
