# Record of the original commands. Folder h and the -Donly filter are not in this repository; run the engine on one thread instead. See README.md.
set -x
java -Xmx2g -Donly=HDDM-W -cp moa.jar:h E e3 d/Electricity.csv Electricity PBO 50 2500 0 100000 oh/e3_Electricity_A.csv
java -Xmx2g -Donly=HDDM-W -cp moa.jar:h E e3 d/Electricity.csv Electricity P 50 2500 2500 100000 oh/e3_Electricity_G.csv
java -Xmx2g -Donly=HDDM-W -cp moa.jar:h E e3 d/NOAA.csv NOAA PBO 50 1500 0 100000 oh/e3_NOAA_A.csv
java -Xmx2g -Donly=HDDM-W -cp moa.jar:h E e3 d/NOAA.csv NOAA P 50 1500 1500 100000 oh/e3_NOAA_G.csv
java -Xmx2g -Donly=HDDM-W -cp moa.jar:h E e1 list1.txt oh/e1.csv
java -Xmx2g -Donly=HDDM-W -cp moa.jar:h E e3 d/Rialto.csv Rialto P 50 2500 0 100000 oh/e3_Rialto_A.csv
java -Xmx2g -Donly=HDDM-W -cp moa.jar:h E e3 d/Covtype.csv Covtype P 50 2500 0 100000 oh/e3_Covtype_A.csv
java -Xmx2g -Donly=HDDM-W -cp moa.jar:h E e3 d/Rialto.csv Rialto P 50 2500 2500 100000 oh/e3_Rialto_G.csv
java -Xmx2g -Donly=HDDM-W -cp moa.jar:h E e3 d/Covtype.csv Covtype P 50 2500 2500 100000 oh/e3_Covtype_G.csv
java -Xmx2g -Donly=HDDM-W -cp moa.jar:h E e3 d/Rialto.csv RialtoT BO 50 2500 0 100000 oh/e3_RialtoT_A.csv
java -Xmx2g -Donly=HDDM-W -cp moa.jar:h E e3 d/Covtype.csv CovtypeT BO 50 2500 0 100000 oh/e3_CovtypeT_A.csv
java -Xmx2g -Donly=HDDM-W -cp moa.jar:h E e2 list2.txt oh/e2.csv 10000 10000 2000 1 - 30
for s in Electricity NOAA Rialto Covtype Airlines Poker GMSC KDD99 Jiaolong Spam Outdoor; do java -Xmx2g -Donly=HDDM-W -cp moa.jar:h E e4 d/$s.csv $s 100000 400 oh/e4_$s.csv; done
java -Xmx2g -Donly=HDDM-W -cp moa.jar:h E e2 l_blk.txt oh/e2_blk.csv 10000 10000 2000 1 25,100,400,1600 30
java -Xmx2g -Donly=HDDM-W -cp moa.jar:h E e2 l_nc5000.txt oh/e2_nc5000.csv 5000 10000 2000 1 - 60
java -Xmx2g -Donly=HDDM-W -cp moa.jar:h E e2 l_nc2500.txt oh/e2_nc2500.csv 2500 10000 2000 1 - 120
java -Xmx2g -Donly=HDDM-W -cp moa.jar:h E e2 l_con.txt oh/e2_con.csv 10000 10000 2000 1 - 30
java -Xmx2g -Donly=HDDM-W -cp moa.jar:h E e2 l_blk.txt oh/e2_t5.csv 10000 10000 2000 5 - 30
