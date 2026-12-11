# the sweep of run.sh on 2 MiB pages (--huge)
DIR="$(date +%Y-%m-%d_%H-%M-%S)-huge"
mkdir results/$DIR
for mb in 1 2 4 8 16; do
  echo "$(date +%H:%M:%S) ${mb}mb"
  ./pt_probe --huge --piece-mb $mb           > results/$DIR/${mb}mb.txt
  echo "$(date +%H:%M:%S) ${mb}mb-shuf"
  ./pt_probe --huge --piece-mb $mb --shuffle > results/$DIR/${mb}mb-shuf.txt
done
echo "$(date +%H:%M:%S) done: results/$DIR"
