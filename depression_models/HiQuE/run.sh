#!/bin/bash

# test dropout
#for d in 0.4 0.5 0.6 0.7 0.8 0.9; do
#  python hique.py --dropout $d >/dev/null 2>&1
#  echo "$d done!"
#done

# test lr
for p in 1e-5 3e-5 5e-5 7e-5 9e-5 1e-4 3e-4 5e-4 7e-4 9e-4 1e-3 3e-3; do
  python hique.py --lr $p >/dev/null 2>&1
  echo "$p done!"
done