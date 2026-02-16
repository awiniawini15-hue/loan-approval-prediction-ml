import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score

loan_data=pd.read_csv(r"C:\Python311\projects in ml\support vector machine classifier\loandata.csv")

print(loan_data.head())
print(loan_data.isnull().sum())
loan_data=loan_data.dropna()

loan_data.replace({"Loan_Status":{'N':0,'Y':1}},inplace=True)
loan_data["Dependents"].replace({'3+':3},inplace=True)
loan_data.replace({"Gender":{'Male':1,'Female':0},
                   "Married":{'Yes':1,'No':0},
                   "Education":{'Graduate':1,'Not Graduate':0},
                   "Self_Employed":{'Yes':1,'No':0},
                   "Property_Area":{'Urban':2,'Semiurban':1,'Rural':0}},inplace=True)


X=loan_data.drop(columns=["Loan_Status","Loan_ID"],axis=1)
y=loan_data["Loan_Status"]
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=2)

model=SVC(kernel='linear')
model.fit(X_train,y_train)

X_train_pred=model.predict(X_train)
train_accuracy=accuracy_score(X_train_pred,y_train)
print(train_accuracy)

X_test_pred=model.predict(X_test)
test_accuracy=accuracy_score(X_test_pred,y_test)
print(test_accuracy)
X_new = X_test.iloc[39].to_numpy()

#reshape array
X_predict_reshaped=X_new.reshape(1,-1)

prediction=model.predict(X_predict_reshaped)

print(prediction)
if (prediction[0]==0):
    print('Not eligible for loan')
else:
    print('Eligible for loan')
    


