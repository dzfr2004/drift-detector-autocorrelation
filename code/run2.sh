while pgrep -f run1.sh >/dev/null; do sleep 5; done
J="java -Xmx5g -cp moa.jar:. E"; set -x
# class F is not in this repository (side check, not in the article): java -Xmx5g -cp moa.jar:. F e3 d/Electricity.csv Electricity P 50 2500 0 100000 o/f_Electricity.csv
# class F is not in this repository (side check, not in the article): java -Xmx5g -cp moa.jar:. F e3 d/NOAA.csv NOAA P 50 1500 0 100000 o/f_NOAA.csv
for s in Electricity NOAA Rialto Covtype Airlines Poker GMSC KDD99 Jiaolong Spam Outdoor; do $J e4 d/$s.csv $s 100000 400 o/e4_$s.csv; done
$J e2 l_blk.txt o/e2_blk.csv 10000 10000 2000 1 25,100,400,1600 30
$J e2 l_nc5000.txt o/e2_nc5000.csv 5000 10000 2000 1 - 60
$J e2 l_nc2500.txt o/e2_nc2500.csv 2500 10000 2000 1 - 120
$J e2 l_con.txt o/e2_con.csv 10000 10000 2000 1 - 30
$J e2 l_blk.txt o/e2_t5.csv 10000 10000 2000 5 - 30
