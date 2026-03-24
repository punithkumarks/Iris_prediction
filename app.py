import pickle
import streamlit as st
import numpy as np
import pandas as pd
import warnings

from scipy.ndimage import label
from sklearn.datasets import load_iris
warnings.filterwarnings("ignore")

## Load the model and the scaler:
with open('iris_scaler.pkl', 'rb') as f:
    scaler = pickle.load(f)

with open('iris_model.pkl', 'rb') as f:
    model = pickle.load(f)


st.title('Iris Data prediction App')
st.write('Enter the 4 features of your flower for predicting the flower name')

sepal_length=st.number_input("enter the sepal length",min_value=0.0)
sepal_width=st.number_input("enter the sepal width",min_value=0.0)
petal_length=st.number_input("enter the petal length",min_value=0.0)
petal_width=st.number_input( "enter the petal width",min_value=0.0)

if st.button("predict"):
    input_features=np.array([[sepal_length,sepal_width,petal_length,petal_width]])
    scaled_features = scaler.transform(input_features)
    prediction = model.predict(scaled_features)
    species = ['setosa','versicolor','virginica']
    st.success(f"the flower name is {species[prediction[0]]}")


