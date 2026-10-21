#!/bin/bash
# usage: assemble.sh DAY md5c0 md5c1
T=/mnt/user-data/uploads/Trading/_research/flow_edge_2026-10-21/_tmp
for i in 1 2 3 4 5 6 7 8 9 10; do
 a=$(md5sum $T/c0.bin|cut -d' ' -f1); b=$(md5sum $T/c1.bin|cut -d' ' -f1)
 if [ "$a" = "$2" ] && [ "$b" = "$3" ]; then cat $T/c0.bin $T/c1.bin > /home/claude/flow_edge/book/$1.parquet; python3 -c "import pyarrow.parquet as pq;print('$1',pq.ParquetFile('/home/claude/flow_edge/book/$1.parquet').metadata.num_rows)"; exit 0; fi
 sleep 5; done; echo MISMATCH $a $b
