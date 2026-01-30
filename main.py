import pandas as pd
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

dataset = pd.read_csv("Social_Network_Ads.csv")

x = dataset.iloc[:,[1,2,3]].values
y = dataset.iloc[:,4].values

ct = ColumnTransformer(transformers=[('encoder',OneHotEncoder(),[0])],remainder='passthrough')
x = ct.fit_transform(x)

x_train,x_test,y_train,y_test = train_test_split(x,y,test_size=0.2)

classifier = KNeighborsClassifier(n_neighbors=5,metric='manhattan')
classifier.fit(x_train,y_train)

y_pred = classifier.predict(x_test)
accuracy = accuracy_score(y_test,y_pred)
print(accuracy)


