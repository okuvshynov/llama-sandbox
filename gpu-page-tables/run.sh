DIR="$(date +%Y-%m-%d_%H-%M-%S)"
mkdir results/$DIR
./pt_probe --piece-mb 1           > results/$DIR/1mb.txt
./pt_probe --piece-mb 1 --shuffle > results/$DIR/1mb-shuf.txt
./pt_probe --piece-mb 2           > results/$DIR/2mb.txt
./pt_probe --piece-mb 2 --shuffle > results/$DIR/2mb-shuf.txt
./pt_probe --piece-mb 4           > results/$DIR/4mb.txt
./pt_probe --piece-mb 4 --shuffle > results/$DIR/4mb-shuf.txt
./pt_probe --piece-mb 8           > results/$DIR/8mb.txt
./pt_probe --piece-mb 8 --shuffle > results/$DIR/8mb-shuf.txt
./pt_probe --piece-mb 16           > results/$DIR/16mb.txt
./pt_probe --piece-mb 16 --shuffle > results/$DIR/16mb-shuf.txt
