#!/bin/bash
# 单跑：run_one.sh <name> [key=value ...]
name="$1"; shift
cd /root/autodl-tmp/FedCodeFair || exit 1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export MKL_NUM_THREADS="${OMP_NUM_THREADS:-2}"

logfile="train_${name}.log"
if grep -qF "[test]" "$logfile" 2>/dev/null; then
  echo "$(date '+%F %T') [skip] ${name}"
  exit 0
fi

cfg="config/ml100k/run_${name}.ini"
cp -f config/ml100k/rqfedrec_fedcodefair.ini "$cfg"
sed -i "s/^output = .*/output = ${name}/" "$cfg"
for kv in "$@"; do
  k="${kv%%=*}"; v="${kv#*=}"
  if grep -qE "^${k} *=" "$cfg"; then
    sed -i "s|^${k} *=.*|${k} = ${v}|" "$cfg"
  else
    echo "${k} = ${v}" >> "$cfg"
  fi
done
rm -rf "log/FedCodeFair/${name}"
echo "=== START ${name} $(date '+%F %T') overrides: $* ==="
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  /root/miniconda3/bin/python -u -m entry.rqfedrec --config="$cfg" > "$logfile" 2>&1
echo "=== END ${name} $(date '+%F %T') exit=$? ==="
