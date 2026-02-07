import numpy as np 
import pandas as pd 
import matplotlib.pyplot as plt 

from sklearn.preprocessing import StandardScaler # use to standardize the data into common range 
from sklearn.model_selection import train_test_split
from sklearn import  svm # to support vector machine algorithm
from sklearn.metrics import accuracy_score # to check the accuracy of the model


#Data collection and analysis 
#Using PIMA Diabetes Dataset from Kaggle
Diabetes_dataset = pd.read_csv("diabetes data.csv" , )
#printing the first five rows of dataet 
print(Diabetes_dataset.head())
#number of rows and colums of dataset 
print(Diabetes_dataset.shape)
#getting statistical measure of the data 
print(Diabetes_dataset.describe())
print(Diabetes_dataset['Outcome'].value_counts())
#0 -> Non Diabetics Person 
#1 - > Diabetics Person 
Diabetes_dataset.groupby('Outcome').mean()
#Seprating Data and Labels 
X = Diabetes_dataset.drop(columns = 'Outcome',axis = 1) # remove outcome from the main data 
Y = Diabetes_dataset['Outcome'] # store outcone in Var Y
print(X)
print(Y)

# data Standardization
scalar = StandardScaler()
scalar.fit(X)
standarized_data = scalar.transform(X)
X = standarized_data
print(X)
Y = Diabetes_dataset['Outcome']
print(Y)

#Train Test Split 
X_train , X_test , Y_train , Y_test = train_test_split(X,Y ,test_size=0.2,stratify = Y , random_state = 2  )
print(X.shape , X_train.shape , X_test.shape)
  #Model Training
classifier = svm.SVC(kernel = "linear")
#training the support vector machine classifier
 
classifier.fit(X_train, Y_train)
#Model Evaluation
#accuracy score on the training data
X_train_prediction = classifier.predict(X_train)
training_data_accuracy = accuracy_score(X_train_prediction , Y_train)

print("Accuracy score of training data : " , training_data_accuracy)

#accuracy score on the test data
X_test_prediction = classifier.predict(X_test)
testing_data_accuracy = accuracy_score(X_test_prediction , Y_test)

print("Accuracy score of training data : " , testing_data_accuracy)


#Making a predictive system 
input_data = (5,166,72,19,175,25.8,0.587,51)
#change the input data to numpy array
input_data_as_numpy_array = np.asarray(input_data)

#reshape the numpy array as we are predicting for one instance
input_data_reshaped  = input_data_as_numpy_array.reshape(1,-1)
#standardize the input data
std_data = scalar.transform(input_data_reshaped)
print(std_data)
prediction = classifier.predict(std_data)
print(prediction)

if (prediction[0] == 0):
    print("The person is not diabetic")
else:
    print("The person is diabetic")
        



