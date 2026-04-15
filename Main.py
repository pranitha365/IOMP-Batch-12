from keras.preprocessing import image
from keras.applications.vgg16 import preprocess_input
from keras.applications import ResNet50
from sklearn.preprocessing import MinMaxScaler
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import train_test_split
from keras.layers import Conv2D, MaxPool2D, Flatten, Dense, InputLayer, BatchNormalization, Dropout, LSTM, RepeatVector
from keras.utils import to_categorical
from keras.callbacks import ModelCheckpoint
from sklearn.metrics import accuracy_score
from keras.models import Sequential, load_model, Model
import pickle
import os
import io
import base64
import numpy as np
import cv2
import matplotlib.pyplot as plt  
#=================flask code starts here
from flask import Flask, render_template, request, redirect, url_for, session,send_from_directory
import pymysql

app = Flask(__name__)
app.secret_key = 'welcome'

labels = ['BIRAD1', 'Birad3', 'Birad4', 'Birad5']
X = np.load('model/X.npy')
Y = np.load('model/Y.npy')
#shuffling & normalizing image features as preprocessing
scaler = MinMaxScaler(feature_range = (0, 1))
X = scaler.fit_transform(X)
indices = np.arange(X.shape[0])
np.random.shuffle(indices)
X = X[indices]
Y = Y[indices]

def getModel():
    extension_model = Sequential()
    #defining input layer
    extension_models = Sequential()
    extension_model.add(InputLayer(input_shape=(64, 32, 1)))
    extension_model.add(Conv2D(64, (5, 5), activation='relu', strides=(2, 2), padding='same'))
    extension_model.add(MaxPool2D(pool_size=(2, 2), padding='same'))
    extension_model.add(Conv2D(50, (5, 5), activation='relu', strides=(2, 2), padding='same'))
    extension_model.add(MaxPool2D(pool_size=(2, 2), padding='same'))
    extension_model.add(BatchNormalization())
    extension_model.add(Conv2D(70, (3, 3), activation='relu', strides=(2, 2), padding='same'))
    extension_model.add(MaxPool2D(pool_size=(1, 1), padding='valid'))
    extension_model.add(BatchNormalization())
    extension_model.add(Flatten())
    extension_models.add(RepeatVector(3))
    extension_models.add(LSTM(32))#adding LSTM layer
    extension_model.add(Dense(units=100, activation='relu'))
    extension_model.add(Dense(units=100, activation='relu'))
    extension_model.add(Dropout(0.5))
    extension_model.add(Dense(units=4, activation='softmax'))
    #compile train and load model
    extension_model.compile(loss='categorical_crossentropy', optimizer="adam", metrics=['accuracy'])
    extension_model.load_weights("model/extension_weights.hdf5")
    return extension_model

@app.route('/Predict', methods=['GET', 'POST'])
def predictView():
    return render_template('Predict.html', msg='')

@app.route('/index', methods=['GET', 'POST'])
def index():
    return render_template('index.html', msg='')

@app.route('/UserLogin', methods=['GET', 'POST'])
def UserLogin():
    return render_template('UserLogin.html', msg='')

@app.route('/UserLoginAction', methods=['GET', 'POST'])
def UserLoginAction():
    if request.method == 'POST' and 't1' in request.form and 't2' in request.form:
        user = request.form['t1']
        password = request.form['t2']
        if user == "admin" and password == "admin":
            return render_template('UserScreen.html', msg="<font size=3 color=blue>Welcome "+user+"</font>")
        else:
            return render_template('UserLogin.html', msg="<font size=3 color=red>Invalid login details</font>")

@app.route('/Logout')
def Logout():
    return render_template('index.html', msg='')

@app.route('/PredictAction', methods=['GET', 'POST'])
def PredictAction():
    if request.method == 'POST':
        global scaler, resnet_model, labels
        data = request.files['t1']
        data = data.read()
        if os.path.exists("static/test.jpg"):
            os.remove("static/test.jpg")
        with open("static/test.jpg", "wb") as file:
            file.write(data)
        file.close()
        extension_model = getModel()
        resnet_model = ResNet50(weights='imagenet', include_top=False, pooling='avg')
        img = image.load_img("static/test.jpg", target_size=(150, 150))#read image
        img = image.img_to_array(img)
        img = np.expand_dims(img, axis=0)
        img = preprocess_input(img) #process image using VGG16
        features = resnet_model.predict(img)#extract features using Resnet50
        features = features.ravel()
        test = []
        test.append(features)
        test = np.asarray(test)
        test = scaler.transform(test)
        test = np.reshape(test, (test.shape[0], 64, 32, 1))
        predict = extension_model.predict(test)#now predict cancer type
        predict = np.argmax(predict)
        img = cv2.imread("static/test.jpg")
        img = cv2.resize(img, (600,400))#display image with predicted output
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        cv2.putText(img, 'Predicted As : '+labels[predict], (10, 25),  cv2.FONT_HERSHEY_SIMPLEX,0.7, (255, 0, 0), 2)
        plt.imshow(img)
        buf = io.BytesIO()
        plt.savefig(buf, format='png', bbox_inches='tight')
        img_b64 = base64.b64encode(buf.getvalue()).decode()
        plt.clf()
        plt.cla()
        return render_template('Predict.html', msg='Predicted As : '+labels[predict], img = img_b64)


if __name__ == '__main__':
    app.run()    
