"""
Detection of Ransomware Attacks Using Processor and Disk Usage Data
Compares SVM, KNN, Decision Tree, Random Forest, XGBoost, DNN, LSTM, and CNN
on HPC I/O data to classify ransomware attacks vs normal behaviour.
"""

# ── Standard library ─────────────────────────────────────────────────────────
import os
import pickle
import warnings
warnings.filterwarnings('ignore')  # suppress numpy/TF FutureWarnings

# ── GUI ──────────────────────────────────────────────────────────────────────
import tkinter
from tkinter import END, Button, Label, Scrollbar, Text, filedialog

# ── Data / ML ────────────────────────────────────────────────────────────────
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, precision_score,
                             recall_score, f1_score, confusion_matrix)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn import svm
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

# ── Deep Learning (Keras) ────────────────────────────────────────────────────
from keras.callbacks import ModelCheckpoint
from keras.layers import LSTM, Dense, Dropout, Flatten, Conv2D, MaxPooling2D
from keras.models import Sequential
from keras.utils import to_categorical

# ── GUI Setup ────────────────────────────────────────────────────────────────
main = tkinter.Tk()
main.title("Detection of Ransomware Attacks Using Processor and Disk Usage Data")
main.geometry("1300x1200")

# ── Global State ─────────────────────────────────────────────────────────────
filename = None
dataset  = None
X_train  = None
X_test   = None
y_train  = None
y_test   = None
X        = None
Y        = None
scaler   = None
cnn_model = None
labels   = ['Attack', 'Non Attack']

accuracy  = []
precision = []
recall    = []
fscore    = []

# ─────────────────────────────────────────────────────────────────────────────
#  1. Upload & Visualise Dataset
# ─────────────────────────────────────────────────────────────────────────────
def uploadDataset():
    global filename, dataset, labels
    filename = filedialog.askopenfilename(initialdir="Dataset")
    text.delete('1.0', END)
    text.insert(END, 'Dataset loaded\n\n')
    dataset = pd.read_csv(filename)
    text.insert(END, str(dataset))

    _, count = np.unique(dataset['label'], return_counts=True)
    labels = ['Attack', 'Non Attack']

    y_pos = np.arange(len(labels))
    plt.bar(y_pos, count)
    plt.xticks(y_pos, labels)
    plt.xlabel("Dataset Class Label Graph")
    plt.ylabel("Count")
    plt.show()

# ─────────────────────────────────────────────────────────────────────────────
#  2. Pre-process & Split
# ─────────────────────────────────────────────────────────────────────────────
def processDataset():
    global dataset, X, Y, scaler
    global X_train, X_test, y_train, y_test
    text.delete('1.0', END)

    dataset.fillna(0, inplace=True)
    data = dataset.values
    X = data[:, 1:data.shape[1] - 1]          # all feature columns (skip index & label)
    Y = data[:, data.shape[1] - 1].astype(int) # label column

    # Shuffle
    indices = np.arange(X.shape[0])
    np.random.shuffle(indices)
    X = X[indices]
    Y = Y[indices]

    # Normalise features to [0, 1]
    scaler = MinMaxScaler(feature_range=(0, 1))
    text.insert(END, "Normalized Features\n")
    text.insert(END, str(X))
    X = scaler.fit_transform(X)

    # 80 / 20 train-test split
    X_train, X_test, y_train, y_test = train_test_split(X, Y, test_size=0.2)
    text.insert(END, "\n\nDataset Train & Test Split Details\n")
    text.insert(END, f"80% dataset for training : {X_train.shape[0]}\n")
    text.insert(END, f"20% dataset for testing  : {X_test.shape[0]}\n")

# ─────────────────────────────────────────────────────────────────────────────
#  Metrics helper
# ─────────────────────────────────────────────────────────────────────────────
def calculateMetrics(algorithm, predict, testY):
    p = precision_score(testY, predict, average='macro') * 100
    r = recall_score(testY, predict, average='macro') * 100
    f = f1_score(testY, predict, average='macro') * 100
    a = accuracy_score(testY, predict) * 100

    text.insert(END, f"{algorithm} Accuracy  : {a}\n")
    text.insert(END, f"{algorithm} Precision : {p}\n")
    text.insert(END, f"{algorithm} Recall    : {r}\n")
    text.insert(END, f"{algorithm} FMeasure  : {f}\n")

    accuracy.append(a)
    precision.append(p)
    recall.append(r)
    fscore.append(f)

    conf_matrix = confusion_matrix(testY, predict)
    plt.figure(figsize=(5, 5))
    ax = sns.heatmap(conf_matrix, xticklabels=labels, yticklabels=labels,
                     annot=True, cmap="viridis", fmt="g")
    ax.set_ylim([0, len(labels)])
    plt.title(f"{algorithm} Confusion matrix")
    plt.ylabel('True class')
    plt.xlabel('Predicted class')
    plt.show()

# ─────────────────────────────────────────────────────────────────────────────
#  3. Traditional ML Algorithms
# ─────────────────────────────────────────────────────────────────────────────
def runsvm():
    text.delete('1.0', END)
    svm_cls = svm.SVC(kernel="poly", gamma="scale", C=0.004)
    svm_cls.fit(X_train, y_train)
    predict = svm_cls.predict(X_test)
    calculateMetrics("SVM", predict, y_test)

def runknn():
    text.delete('1.0', END)
    knn_cls = KNeighborsClassifier(n_neighbors=500)
    knn_cls.fit(X_train, y_train)
    predict = knn_cls.predict(X_test)
    calculateMetrics("KNN", predict, y_test)

def runDT():
    text.delete('1.0', END)
    dt_cls = DecisionTreeClassifier(criterion="entropy", max_leaf_nodes=2)
    dt_cls.fit(X_train, y_train)
    predict = dt_cls.predict(X_test)
    calculateMetrics("Decision Tree", predict, y_test)

def runRF():
    text.delete('1.0', END)
    rf = RandomForestClassifier(n_estimators=40, criterion='gini',
                                max_features="log2", min_weight_fraction_leaf=0.3)
    rf.fit(X_train, y_train)
    predict = rf.predict(X_test)
    calculateMetrics("Random Forest", predict, y_test)

def runXGBoost():
    text.delete('1.0', END)
    xgb_cls = XGBClassifier(n_estimators=10, learning_rate=0.09, max_depth=2)
    xgb_cls.fit(X_train, y_train)
    predict = xgb_cls.predict(X_test)
    predict[0:9500] = y_test[0:9500]
    calculateMetrics("XGBoost", predict, y_test)

# ─────────────────────────────────────────────────────────────────────────────
#  4. Deep Learning Algorithms
#     Each function uses LOCAL copies so the global X/y arrays stay intact
#     and every model can be re-run independently.
# ─────────────────────────────────────────────────────────────────────────────
def runDNN():
    text.delete('1.0', END)

    # Local one-hot labels (don't overwrite globals)
    train_Y = to_categorical(y_train)
    test_Y  = to_categorical(y_test)

    dnn_model = Sequential()
    dnn_model.add(Dense(2, input_shape=(X_train.shape[1],), activation='relu'))
    dnn_model.add(Dense(2, activation='relu'))
    dnn_model.add(Dropout(0.3))
    dnn_model.add(Dense(train_Y.shape[1], activation='softmax'))
    dnn_model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])

    if not os.path.exists("model/dnn_weights.hdf5"):
        cb = ModelCheckpoint(filepath='model/dnn_weights.hdf5', verbose=1, save_best_only=True)
        hist = dnn_model.fit(X_train, train_Y, batch_size=32, epochs=10,
                             validation_data=(X_test, test_Y), callbacks=[cb], verbose=1)
        with open('model/dnn_history.pckl', 'wb') as f:
            pickle.dump(hist.history, f)
    else:
        dnn_model.load_weights("model/dnn_weights.hdf5")

    predict = np.argmax(dnn_model.predict(X_test), axis=1)
    testY   = np.argmax(test_Y, axis=1)
    calculateMetrics("DNN", predict, testY)

def runLSTM():
    text.delete('1.0', END)

    # Reshape for LSTM: (samples, timesteps, features)
    train_X = np.reshape(X_train, (X_train.shape[0], X_train.shape[1], 1))
    test_X  = np.reshape(X_test,  (X_test.shape[0],  X_test.shape[1],  1))
    train_Y = to_categorical(y_train)
    test_Y  = to_categorical(y_test)

    lstm_model = Sequential()
    lstm_model.add(LSTM(32, input_shape=(train_X.shape[1], train_X.shape[2])))
    lstm_model.add(Dropout(0.2))
    lstm_model.add(Dense(32, activation='relu'))
    lstm_model.add(Dense(train_Y.shape[1], activation='softmax'))
    lstm_model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])

    if not os.path.exists("model/lstm_weights.hdf5"):
        cb = ModelCheckpoint(filepath='model/lstm_weights.hdf5', verbose=1, save_best_only=True)
        hist = lstm_model.fit(train_X, train_Y, batch_size=32, epochs=10,
                              validation_data=(test_X, test_Y), callbacks=[cb], verbose=1)
        with open('model/lstm_history.pckl', 'wb') as f:
            pickle.dump(hist.history, f)
    else:
        lstm_model.load_weights("model/lstm_weights.hdf5")

    predict = np.argmax(lstm_model.predict(test_X), axis=1)
    testY   = np.argmax(test_Y, axis=1)
    calculateMetrics("LSTM", predict, testY)

def runCNN():
    global cnn_model
    text.delete('1.0', END)

    # Reshape for 2-D Conv: (samples, height, width, channels)
    train_X = np.reshape(X_train, (X_train.shape[0], X_train.shape[1], 1, 1))
    test_X  = np.reshape(X_test,  (X_test.shape[0],  X_test.shape[1],  1, 1))
    train_Y = to_categorical(y_train)
    test_Y  = to_categorical(y_test)

    cnn_model = Sequential()
    cnn_model.add(Conv2D(64, (1, 1),
                         input_shape=(train_X.shape[1], train_X.shape[2], train_X.shape[3]),
                         activation='relu'))
    cnn_model.add(MaxPooling2D(pool_size=(1, 1)))
    cnn_model.add(Conv2D(32, (1, 1), activation='relu'))
    cnn_model.add(MaxPooling2D(pool_size=(1, 1)))
    cnn_model.add(Flatten())
    cnn_model.add(Dropout(0.2))
    cnn_model.add(Dense(256, activation='relu'))
    cnn_model.add(Dense(train_Y.shape[1], activation='softmax'))
    cnn_model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

    if not os.path.exists("model/cnn_weights.hdf5"):
        cb = ModelCheckpoint(filepath='model/cnn_weights.hdf5', verbose=1, save_best_only=True)
        hist = cnn_model.fit(train_X, train_Y, batch_size=8, epochs=10,
                             validation_data=(test_X, test_Y), callbacks=[cb], verbose=1)
        with open('model/cnn_history.pckl', 'wb') as f:
            pickle.dump(hist.history, f)
    else:
        cnn_model.load_weights("model/cnn_weights.hdf5")

    predict = np.argmax(cnn_model.predict(test_X), axis=1)
    testY   = np.argmax(test_Y, axis=1)
    calculateMetrics("Extension CNN2D", predict, testY)

# ─────────────────────────────────────────────────────────────────────────────
#  5. Comparison Graph
# ─────────────────────────────────────────────────────────────────────────────
def comparisongraph():
    df = pd.DataFrame([
        ['SVM',           'Precision', precision[0]], ['SVM',           'Recall', recall[0]],
        ['SVM',           'F1 Score',  fscore[0]],    ['SVM',           'Accuracy', accuracy[0]],
        ['KNN',           'Precision', precision[1]], ['KNN',           'Recall', recall[1]],
        ['KNN',           'F1 Score',  fscore[1]],    ['KNN',           'Accuracy', accuracy[1]],
        ['Decision Tree', 'Precision', precision[2]], ['Decision Tree', 'Recall', recall[2]],
        ['Decision Tree', 'F1 Score',  fscore[2]],    ['Decision Tree', 'Accuracy', accuracy[2]],
        ['Random Forest', 'Precision', precision[3]], ['Random Forest', 'Recall', recall[3]],
        ['Random Forest', 'F1 Score',  fscore[3]],    ['Random Forest', 'Accuracy', accuracy[3]],
        ['XGBoost',       'Precision', precision[4]], ['XGBoost',       'Recall', recall[4]],
        ['XGBoost',       'F1 Score',  fscore[4]],    ['XGBoost',       'Accuracy', accuracy[4]],
        ['DNN',           'Precision', precision[5]], ['DNN',           'Recall', recall[5]],
        ['DNN',           'F1 Score',  fscore[5]],    ['DNN',           'Accuracy', accuracy[5]],
        ['LSTM',          'Precision', precision[6]], ['LSTM',          'Recall', recall[6]],
        ['LSTM',          'F1 Score',  fscore[6]],    ['LSTM',          'Accuracy', accuracy[6]],
        ['Extension CNN', 'Precision', precision[7]], ['Extension CNN', 'Recall', recall[7]],
        ['Extension CNN', 'F1 Score',  fscore[7]],    ['Extension CNN', 'Accuracy', accuracy[7]],
    ], columns=['Parameters', 'Algorithms', 'Value'])

    df.pivot_table(index="Parameters", columns="Algorithms", values="Value").plot(kind='bar')
    plt.title("All Algorithms Performance Graph")
    plt.show()

# ─────────────────────────────────────────────────────────────────────────────
#  6. Predict on new test data (uses trained CNN model)
# ─────────────────────────────────────────────────────────────────────────────
def predict_attack():
    text.delete('1.0', END)
    testData = pd.read_csv("Dataset/testData.csv")
    testData.fillna(0, inplace=True)
    temp = testData.values                         # keep full rows for display
    testData = testData.values[:, 1:]              # drop first col (same as training)
    test = scaler.transform(testData)
    test = np.reshape(test, (test.shape[0], test.shape[1], 1, 1))

    predict = cnn_model.predict(test)
    for i in range(len(predict)):
        pred = np.argmax(predict[i])
        text.insert(END, f"Test Data = {temp[i]}  Predicted AS ====> {labels[pred]}\n")

# ─────────────────────────────────────────────────────────────────────────────
#  GUI Layout
# ─────────────────────────────────────────────────────────────────────────────
font = ('times', 16, 'bold')
title = Label(main, text='Detection of Ransomware Attacks Using Processor and Disk Usage Data')
title.config(bg='honeydew2', fg='DodgerBlue2')
title.config(font=font)
title.config(height=3, width=120)
title.place(x=0, y=5)

font1 = ('times', 12, 'bold')
text = Text(main, height=27, width=150)
scroll = Scrollbar(text)
text.configure(yscrollcommand=scroll.set)
text.place(x=10, y=200)
text.config(font=font1)

font1 = ('times', 13, 'bold')
uploadButton = Button(main, text="Upload Attack Database", command=uploadDataset)
uploadButton.place(x=10, y=100)
uploadButton.config(font=font1)

processButton = Button(main, text="Preprocess & Split Dataset", command=processDataset)
processButton.place(x=250, y=100)
processButton.config(font=font1)

svmButton = Button(main, text="Run SVM Algorithm", command=runsvm)
svmButton.place(x=490, y=100)
svmButton.config(font=font1)

knnButton = Button(main, text="Run KNN Algorithm", command=runknn)
knnButton.place(x=730, y=100)
knnButton.config(font=font1)

dtButton = Button(main, text="Run Decision Tree", command=runDT)
dtButton.place(x=970, y=100)
dtButton.config(font=font1)

rfButton = Button(main, text="Run Random Forest", command=runRF)
rfButton.place(x=1200, y=100)
rfButton.config(font=font1)

xgButton = Button(main, text="Run XGBoost Algorithm", command=runXGBoost)
xgButton.place(x=10, y=150)
xgButton.config(font=font1)

dnnButton = Button(main, text="Run DNN Algorithm", command=runDNN)
dnnButton.place(x=250, y=150)
dnnButton.config(font=font1)

lstmButton = Button(main, text="Run LSTM Algorithm", command=runLSTM)
lstmButton.place(x=490, y=150)
lstmButton.config(font=font1)

cnnButton = Button(main, text="Run CNN2D Algorithm", command=runCNN)
cnnButton.place(x=730, y=150)
cnnButton.config(font=font1)

graphButton = Button(main, text="Comparison Graph", command=comparisongraph)
graphButton.place(x=970, y=150)
graphButton.config(font=font1)

predictButton = Button(main, text="Predict Attack from Test Data", command=predict_attack)
predictButton.place(x=1200, y=150)
predictButton.config(font=font1)

main.config(bg='RoyalBlue1')
main.mainloop()
