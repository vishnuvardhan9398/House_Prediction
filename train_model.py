from io import StringIO
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import LabelEncoder
import pickle 

data = """city	area_sqft	bedrooms	bathrooms	age_years	metro_distance_km	price_inr
Chennai	1037	2	3	23	5.58	5302211
Hyderabad	866	2	2	7	6.43	3963593
Chennai	891	2	3	23	3.6	4806506
Hyderabad	1676	2	2	27	3.21	7987078
Bangalore	812	2	2	4	11.26	6233776
Chennai	757	2	2	29	7.44	2887367
Chennai	2107	2	3	3	5.47	13113038
Hyderabad	1543	4	5	1	5.14	9013294
Hyderabad	1241	3	4	2	6.15	7138994
Bangalore	547	1	2	11	8.57	4204835
Chennai	1122	3	3	21	11.46	5701869
Chennai	1998	4	5	15	10.21	11916586
Bangalore	539	3	3	12	3.84	5143977
Bangalore	2185	2	3	17	4.03	19972754
Hyderabad	600	2	3	29	5.49	2500000
Chennai	1146	2	3	10	10.67	6394013
Hyderabad	1873	3	4	5	0.68	10744923
Chennai	682	3	4	23	1.94	4026260
Chennai	733	2	2	1	5.8	4253245
Hyderabad	1754	3	4	18	9.98	8410453
Chennai	1559	3	4	23	5.47	9218915
Bangalore	545	1	1	2	5.96	4893839
Bangalore	1414	3	4	21	3.44	13163746
Chennai	961	2	2	20	9.73	4487274
Chennai	1532	2	2	25	3.52	8790048
Chennai	1494	2	3	5	4.11	9481986
Hyderabad	511	4	4	4	3.05	3229337
Chennai	2019	3	3	14	0.48	13272160
Bangalore	961	2	3	24	10.95	7175691
Hyderabad	1263	3	3	14	7.88	5928328
Chennai	1924	3	3	0	9.29	12236595
Hyderabad	906	3	3	12	4.56	4563552
Chennai	1311	2	2	21	9.88	6816877
Hyderabad	1924	3	3	4	7.32	9993185
Hyderabad	1974	3	3	29	7.95	9184530
Chennai	1195	1	1	2	8.71	6983886
Hyderabad	1314	2	3	20	1.27	6751597
Chennai	1045	2	3	15	0.32	6445331
Chennai	1211	3	4	19	9.35	6292644
Hyderabad	2069	2	3	10	6.91	10768631
Hyderabad	603	3	4	24	1.29	2532147
Bangalore	837	4	5	5	3.64	8534321
Hyderabad	1359	3	3	20	8.86	6186377
Hyderabad	1907	3	3	26	11.83	8390642
Bangalore	1437	3	4	20	4.47	12892766
Chennai	1280	3	3	5	0.9	8869700
Hyderabad	1894	3	3	4	7.27	9962396
Hyderabad	1791	2	2	16	3.68	8985159
Bangalore	1459	3	3	3	3.32	13991864
Bangalore	1307	3	3	29	8.37	10829851
Chennai	1125	1	1	29	11.56	4705113
Bangalore	1170	2	2	20	2.99	10342242
Hyderabad	1918	1	1	3	7.62	9738033
Bangalore	1697	4	4	23	1.49	15891381
Chennai	1535	1	1	4	5.93	9570972
Bangalore	1916	3	4	16	9.35	17133872
Chennai	745	2	2	3	2.7	4831427
Chennai	1052	2	3	0	0.81	7428500
Bangalore	633	3	4	25	5.83	5323811
Bangalore	607	3	4	4	10.1	4843866
Chennai	1331	2	2	13	3.55	8367574
Hyderabad	1782	3	3	8	6.91	9334315
Hyderabad	654	3	3	23	10.32	2500000
Hyderabad	1365	4	4	7	11.63	6166801
Bangalore	1571	3	4	20	1.06	14763116
Bangalore	650	4	5	29	7.72	4659334
Bangalore	1042	2	3	14	11.64	8658618
Chennai	1866	2	2	18	7.59	10627961
Hyderabad	552	3	4	29	8.61	2500000
Bangalore	1977	1	1	0	0.47	18940335
Chennai	579	1	1	12	1.22	3134162
Bangalore	831	3	3	7	6.77	7519654
Bangalore	1067	4	5	8	3.52	10402995
Bangalore	1615	2	2	21	4.88	13928584
Bangalore	2021	4	4	17	2.86	19077400
Bangalore	1468	4	4	15	5.49	13402773
Chennai	1319	3	4	21	4.55	7681352
Chennai	1880	1	1	15	6.09	11139359
Hyderabad	1490	2	3	23	0.64	7553308
Chennai	823	3	4	16	3.17	4692129
Hyderabad	1540	1	2	4	8.16	7719285
Chennai	1631	2	3	15	10.44	9154505
Bangalore	1167	3	3	27	3.73	10325551
Chennai	773	2	3	7	8.3	4583728
Bangalore	1344	1	1	7	0.45	12483041
Hyderabad	1962	2	3	15	9.8	9307678
Chennai	565	3	3	11	9.88	2735690
Hyderabad	1132	2	3	11	4.77	5521535
Hyderabad	765	4	4	9	1.07	4311041
Hyderabad	633	2	2	18	6.79	2500000
Chennai	1994	2	3	17	11.02	11527099
Chennai	1749	2	2	24	1.72	10489056
Bangalore	1540	3	4	19	4.16	13518414
Hyderabad	1524	2	3	21	6.63	7355439
Chennai	966	3	3	28	0.56	5829264
Hyderabad	1100	3	3	14	5.97	5242784
Bangalore	2063	2	2	2	10.9	18624495
Chennai	1112	4	5	20	1.66	7003766
Hyderabad	718	1	1	13	8.68	2725874
Chennai	1422	3	3	25	8.09	7894362
Bangalore	612	2	2	10	1.67	5470172
Hyderabad	2051	2	2	25	8.52	9690552
Chennai	1413	4	4	9	9.52	8506731
Bangalore	1701	3	4	23	10.48	14759010
Chennai	1839	4	5	26	6.32	10874883
Bangalore	698	4	5	13	0.8	6787362
Chennai	1517	2	2	17	3.31	8938469
Chennai	1669	2	3	18	3.96	10107443
Chennai	905	4	5	25	5.91	4974308
Hyderabad	2102	3	3	11	1.03	11113013
Chennai	1545	2	3	14	0.57	10110567
Hyderabad	1530	3	4	26	8.86	6666099
Bangalore	1019	2	2	10	3.27	9174356
Hyderabad	1043	1	1	14	11.2	3914329
Bangalore	1941	3	3	16	7.49	17530503
Bangalore	1503	4	4	23	0.63	13808634
Chennai	2098	2	3	10	0.45	13614829
Hyderabad	2097	3	4	2	1.72	11987916
Chennai	1175	1	2	17	7.63	6195667
Bangalore	1271	3	3	29	7.03	10501201
Hyderabad	1089	3	3	4	4.25	5816050
Bangalore	2032	3	3	26	6.37	17922431
Hyderabad	976	3	4	11	1.21	5335514
Bangalore	1759	3	4	29	9.37	15140321
Bangalore	2067	2	2	4	0.9	19934574
Hyderabad	1033	2	3	4	4.72	6107101
Chennai	1313	2	2	20	0.87	7934066
Bangalore	1690	2	2	14	9.81	14731467
Chennai	806	2	2	4	0.98	5385753
Bangalore	920	3	4	2	0.21	9694392
Hyderabad	668	3	4	5	1.53	4124985
Chennai	671	3	4	16	8.46	3413783
Hyderabad	1233	2	2	24	3.23	5905651
Bangalore	2141	3	4	26	4.11	19531313
Hyderabad	1359	2	3	22	2.06	6745961
Chennai	1888	2	2	15	1.47	11733873
Hyderabad	2071	4	4	12	3.26	11118923
Chennai	929	2	3	25	10.61	3976284
Bangalore	1615	3	4	7	3.63	15318011
Hyderabad	2109	2	3	9	7.38	10652005
Bangalore	1992	3	3	8	3.51	18900552
Hyderabad	1660	4	5	24	0.74	8868349
Chennai	602	3	3	25	11.23	2500000
Hyderabad	1744	2	2	25	10.95	7476212
Bangalore	2090	3	4	19	1.71	19284953
Hyderabad	1648	1	2	14	10.07	7793464
Hyderabad	1494	3	4	0	10.17	7966377
Chennai	1057	4	5	17	10.75	5621019
Hyderabad	1398	2	2	28	0.24	6997435
Chennai	1733	4	5	4	8.85	11153018
Hyderabad	1842	2	3	20	0.97	9936988
Chennai	2075	1	1	12	2.09	12907080
Chennai	1656	3	3	20	6.52	9504735
Hyderabad	1804	2	2	26	7.8	7975231
Hyderabad	1759	2	3	1	6.92	9457899
Bangalore	1986	2	2	22	6.31	17305049
Chennai	580	3	3	5	3.87	4004322
Bangalore	1789	2	3	2	1.44	17393059
Bangalore	978	2	2	17	9.39	7685593
Hyderabad	1186	3	3	10	5.53	6020818
Bangalore	1142	2	3	21	11.1	8847086
Bangalore	2121	3	3	22	8.16	18547313
Hyderabad	1426	1	2	6	6	6920245
Chennai	1694	3	3	2	8.64	10665441
Bangalore	1617	2	2	20	3.03	14516291
Chennai	2105	3	3	20	3.39	12851831
Chennai	864	3	4	10	2.1	5223265
Bangalore	1388	2	2	21	5.22	11888887
Bangalore	1911	4	5	2	3.69	18437689
Hyderabad	1685	2	3	8	11.89	8305398
Hyderabad	761	2	3	15	4.14	3731638
Chennai	1073	2	3	16	4.8	6129688
Bangalore	1121	3	3	11	10.85	9728488
Hyderabad	1809	3	3	4	5.93	9829955
Chennai	682	3	3	22	9.32	2973192
Bangalore	1038	2	2	5	0.81	9918745
Bangalore	693	3	3	28	4.27	5459243
Bangalore	1661	1	1	10	3.5	15055103
Chennai	848	1	1	15	1.6	5045158
Hyderabad	852	1	2	0	1.61	4648333
Hyderabad	1196	2	2	10	1.69	6489792
Chennai	769	3	4	11	9.62	4507993
Hyderabad	1329	3	4	4	1.91	7664359
Bangalore	1515	4	5	15	4.03	14157425
Bangalore	1900	3	3	27	7.32	16743811
Chennai	937	2	3	7	9.28	5135235
Bangalore	1457	1	1	17	9.25	12051005
Bangalore	1337	2	2	13	11.49	11481151
Hyderabad	1175	3	4	18	3.77	6131343
Chennai	1677	2	3	16	1	10580377
Chennai	1366	3	4	14	1.14	9091752
Hyderabad	1587	3	3	17	3.41	7999214
Chennai	788	4	4	16	10.93	3977396
Hyderabad	2029	2	2	13	11.25	9688059
Hyderabad	1908	2	3	1	1.76	10975332
Bangalore	1612	2	2	4	7.7	14718077
Bangalore	2060	3	4	6	7.27	19421422
Hyderabad	1294	4	4	19	0.65	7390188
Hyderabad	1494	2	2	5	0.49	8531039
Hyderabad	1537	4	4	9	2.9	8353772
"""

df = pd.read_csv(StringIO(data), sep="\t")
# Encode categorical variable
le = LabelEncoder()
df["city"] = le.fit_transform(df["city"])


# Features and target
X = df.drop("price_inr", axis=1)
y = df["price_inr"]


# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42 , shuffle=True
)

# STANDARDIZATION
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Save model
with open("model.pkl", "rb") as f:
    model = pickle.load(f)


print("✅ Model trained and saved successfully")