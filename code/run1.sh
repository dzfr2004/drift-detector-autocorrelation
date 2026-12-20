J="java -Xmx5g -cp moa.jar:. E"; set -x
$J e3 d/Electricity.csv Electricity PBO 50 2500 0 100000 o/e3_Electricity_A.csv
$J e3 d/Electricity.csv Electricity P 50 2500 2500 100000 o/e3_Electricity_G.csv
$J e3 d/NOAA.csv NOAA PBO 50 1500 0 100000 o/e3_NOAA_A.csv
$J e3 d/NOAA.csv NOAA P 50 1500 1500 100000 o/e3_NOAA_G.csv
$J e1 list1.txt o/e1.csv
$J e3 d/Rialto.csv Rialto P 50 2500 0 100000 o/e3_Rialto_A.csv
$J e3 d/Covtype.csv Covtype P 50 2500 0 100000 o/e3_Covtype_A.csv
$J e3 d/Rialto.csv Rialto P 50 2500 2500 100000 o/e3_Rialto_G.csv
$J e3 d/Covtype.csv Covtype P 50 2500 2500 100000 o/e3_Covtype_G.csv
$J e3 d/Rialto.csv RialtoT BO 50 2500 0 100000 o/e3_RialtoT_A.csv
$J e3 d/Covtype.csv CovtypeT BO 50 2500 0 100000 o/e3_CovtypeT_A.csv
$J e2 list2.txt o/e2.csv 10000 10000 2000 1 - 30
