#!/bin/sh
# poll.sh <owner>/<kernel1> [<owner>/<kernel2>]: up to 8 checks, 60 s apart (fits one 10-minute call); stops when one ends.
for i in 1 2 3 4 5 6 7 8; do
  line="$(date +%H:%M)"; stop=0
  for k in "$@"; do s=$(kaggle kernels status "$k" 2>/dev/null | tail -1 | sed 's/.*Status\.//; s/"//g'); line="$line $k=$s"
    case "$s" in RUNNING|QUEUED|"") ;; *) stop=1;; esac; done
  echo "$line"; [ $stop = 1 ] && break; [ $i = 8 ] || python3 -c "import time; time.sleep(60)"
done
