#!/bin/zsh
# Run one four-rank study case, accounting for this launcher tree only.
set -eu
seconds=$1
limit_mib=$2
shift 2
unalias python 2>/dev/null || :
unalias python3 2>/dev/null || :
/opt/homebrew/bin/timeout -k 5s "${seconds}s" /usr/bin/time -l \
    /opt/homebrew/bin/mpiexec -n 4 /opt/homebrew/bin/python3 -S -u -m mpi4py "$@" &
job=$!
peak=0
while kill -0 "$job" 2>/dev/null; do
    rss=$(ps -axo pid=,ppid=,rss= | gawk -v root="$job" '
        {parent[$1]=$2; size[$1]=$3}
        END {
            for (p in size) {
                a=p
                while (a>1 && a!=root) a=parent[a]
                if (a==root) total+=size[p]
            }
            print total+0
        }')
    if (( rss > peak )); then peak=$rss; fi
    if (( rss > limit_mib * 1024 )); then
        print -u2 "Aggregate RSS limit reached: $rss KiB"
        kill -TERM "$job"
        break
    fi
    sleep 2
done
print "Peak aggregate RSS (two-second samples, KiB): $peak"
wait "$job"
