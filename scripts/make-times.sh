#!/bin/bash
# times.csv from the logs of the measurement jobs, with the tile size of every run.
# Run from the repository root:  bash scripts/make-times.sh
OUT=times.csv
echo "job,step,data,part,p,thread,total,mode,tiles" > $OUT

# job 2822107 printed no tile size: all its runs used 512x2048
grep -h "^csv," logs/measure-2822107.out | cut -d, -f2- | sed 's/$/,512x2048/' >> $OUT

# job 2823510: the tile size is in the section headers (parts 2, 3 used 512x2048)
awk '/^--- tiles/ {t = $3} /^--- memory/ {t = "512x2048"} /^csv,/ {print substr($0, 5) "," t}' \
    logs/tiles-2823510.out >> $OUT

# the later jobs print the tile size themselves
for f in logs/measure2-*.out logs/extra-*.out; do
  if [ -f "$f" ]; then
    grep -h "^csv," "$f" | cut -d, -f2- >> $OUT
  fi
done

wc -l $OUT