#倒入一些必要的库
import numpy as np  # 导入NumPy库，用于科学计算，例如数组操作和数学函数。
import pandas as pd  # 导入Pandas库，用于数据分析和操作，例如读取CSV文件、处理数据表。
from sklearn import preprocessing  # 从Scikit-learn导入数据预处理模块。
from sklearn.linear_model import LinearRegression  # 导入线性回归模块
from sklearn.ensemble import RandomForestRegressor  # 导入随机森林回归模块
from sklearn.svm import LinearSVR  # 导入线性支持向量机模块
from sklearn.model_selection import train_test_split  # 导入函数用于划分训练集和测试集。
from keras.models import Sequential  # 导入Keras中的顺序模型，用于堆叠神经网络层。
from keras.layers import Dense, Dropout, Input, Activation, LSTM, GRU  # 导入Dense（全连接层）、Dropout（随机失活层）、Input（输入层）、Activation层、LSTM（长短期记忆网络）层、GRU层。
from keras.optimizers import Adam
from keras.regularizers import l2  # 导入L2正则化器，用于防止模型过拟合。
from scikeras.wrappers import KerasRegressor  # 从SciKeras库中导入Keras回归器包装器，用于结合Keras模型和Scikit-learn接口。
import optuna  # 导入Optuna库，用于超参数优化。
from keras.callbacks import EarlyStopping  # 导入EarlyStopping回调函数，用于监控训练过程并提前停止。
from sklearn.metrics import mean_absolute_error, mean_squared_error  # 导入用于评估模型性能的MAE和MSE指标。
import matplotlib.pyplot as plt  # 导入可视化图库
import tensorflow as tf  # 导入TensorFlow库
from math import sqrt
import os
import warnings
from concurrent.futures import ThreadPoolExecutor

# 设置Pandas显示选项
pd.set_option('expand_frame_repr', False)  # 设置当DataFrame列太多时不换行显示，而是横向压缩。
pd.set_option('display.max_rows', 5000)  # 设置Pandas显示的最大行数为5000。
pd.set_option('display.max_columns', None)  # 设置Pandas显示所有列，不隐藏。
pd.set_option('display.width', 1000)  # 设置显示宽度为1000，以避免内容换行。
pd.set_option('display.float_format', lambda x: '%.4f' % x)  # 设置浮点数显示为小数点后4位。

# 读取数据
df1 = pd.read_csv('000050.csv')  # 读取名为'000050.csv'的CSV文件到Pandas DataFrame。
df1 = df1.drop(columns=['date'])  # 删除'date'列，因为日期列对模型训练没有直接作用。
df1 = df1.dropna()  # 删除有缺失值的行，保证数据完整性。
df1 = df1[df1['pctChg'] != 0]  # 删除'pctChg'列中值为0的行，避免对涨跌幅度为零的数据建模。
df1 = df1.reset_index(drop=True)  # 重新对DataFrame索引，删除旧索引并生成新索引。
df1 = df1[['open', 'high', 'low', 'volume', 'amount', 'turn', 'peTTM', 'pbMRQ', 'psTTM', 'pcfNcfTTM', 'tradestatus', 'isST', 'pctChg', 'close']]  # 重新排列列顺序，并将'close'列放在最后。
print(df1.shape)  # 打印DataFrame的形状（行数和列数）。

# 数据归一化
min_max_scaler = preprocessing.MinMaxScaler()  # 初始化一个MinMaxScaler用于数据归一化，将数据缩放到[0, 1]范围。
df0 = min_max_scaler.fit_transform(df1)  # 对DataFrame中的所有特征进行归一化。

df = pd.DataFrame(df0, columns=df1.columns)  # 将归一化后的数据重新转换为Pandas DataFrame，并保留原列名。
X = df.iloc[:-1, :]  # 提取特征变量X，取DataFrame中除最后一行外的所有数据（用于错位生成目标变量）。
y = df.iloc[1:, -1]  # 提取目标变量y，取DataFrame中'close'列从第二行到最后一行的数据。
print(X.shape)
print(y.shape)

# 修正目标变量y的形状，使其为一维数组
y = y.values.ravel()  # 将目标变量y转换为一维NumPy数组。

#构造训练集测试集
x=X
input_size=len(x.iloc[1,:])
cut=len(y)//10#取最后10%为测试集
X_train, X_test=x.iloc[:-cut],x.iloc[-cut:]#列表的切片操作
y_train, y_test=y[:-cut],y[-cut:]
X_train,X_test,y_train,y_test=X_train.values,X_test.values,y_train,y_test
print(X_train.size)#通过输出训练集测试集的大小来判断数据格式正确。
print(X_test.size)
print(y_train.size)
print(y_test.size)

# 定义函数：在训练集上的拟合结果
def plot_train_results(y_train, y_train_predict):
    draw = pd.concat([pd.DataFrame(y_train), pd.DataFrame(y_train_predict)], axis=1)
    draw.iloc[1000:1500, 0].plot(figsize=(12, 6))
    draw.iloc[1000:1500, 1].plot(figsize=(12, 6))
    plt.legend(('real', 'predict'), fontsize='15')
    plt.title("Train Data", fontsize='30')
    # plt.show()
    plt.close()

# 定义函数：在测试集上的预测
def plot_test_results(y_test, y_test_predict):
    draw = pd.concat([pd.DataFrame(y_test), pd.DataFrame(y_test_predict)], axis=1)
    draw.iloc[:, 0].plot(figsize=(12, 6))
    draw.iloc[:, 1].plot(figsize=(12, 6))
    plt.legend(('real', 'predict'), loc='upper right', fontsize='15')
    plt.title("Test Data", fontsize='30')
    # plt.show()
    plt.close()

# 定义函数：评估模型的性能
def evaluate_model(y_true, y_pred):
    def mape(y_true, y_pred):
        return np.mean(np.abs((y_pred - y_true) / y_true)) * 100
    print(mean_absolute_error(y_pred, y_true))
    print(mean_squared_error(y_pred, y_true))
    print(mape(y_pred, y_true))

# 定义函数：计算测试集上预测涨跌的正确率
def predict_model(y_true, y_pred):
    y_var_test = y_true[1:] - y_true[:len(y_true) - 1]
    y_var_predict = y_pred[1:] - y_pred[:len(y_pred) - 1]
    txt = np.zeros(len(y_var_test))
    for i in range(len(y_var_test)):
        txt[i] = int(np.sign(y_var_test[i]) == np.sign(y_var_predict[i]).item())
    result = sum(txt) / len(txt)
    print('预测涨跌正确:', result)

# 5. 构建LSTM模型
print('LSTM模型')
# 设置滑动窗口大小
window = 90  # 定义滑动窗口的大小为90天。

# 采用滑动窗口构造特征和目标变量
def create_sliding_window(data, window_size):
    X, y = [], []  # 初始化特征X和目标y的列表。
    for i in range(len(data) - window_size):  # 遍历数据，构造滑动窗口。
        X.append(data.iloc[i:i + window_size].values)  # 将窗口内的数据作为特征。
        y.append(data.iloc[i + window_size, -1])  # 目标变量是窗口结束时的'close'
    return np.array(X), np.array(y)

X, y = create_sliding_window(df, window)  # 调用函数，生成特征和目标。
print("Before split:")
print("X shape:", X.shape)
print("y shape:", y.shape)
# 构造训练集和测试集
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.1, random_state=42)  # 使用train_test_split函数将数据集X和标签y划分为训练集和测试集。test_size=0.1表示测试集占10%。random_state=42确保分割的可重复性。
print("After split:")
print("X_train shape:", X_train.shape)
print("X_test shape:", X_test.shape)
print("y_train shape:", y_train.shape)
print("y_test shape:", y_test.shape)

# 定义模型构建函数
def create_lstm_model(neurons1=32, neurons2=16, dropout1=0.1, dropout2=0.1, optimizer='adam'):
    model = Sequential()
    model.add(Input(shape=(window, X_train.shape[2])))
    model.add(LSTM(neurons1, return_sequences=True))
    model.add(Dropout(dropout1))
    model.add(LSTM(neurons2, return_sequences=False))
    model.add(Dropout(dropout2))
    model.add(Dense(2, activation='relu'))
    model.add(Dense(1, activation='linear'))
    model.compile(loss='mse', optimizer=optimizer, metrics=['accuracy'])
    return model
 
# 定义目标函数
def objective(trial):
    neurons1 = trial.suggest_int('neurons1', 16, 128)  # 搜索第一层LSTM单元个数
    neurons2 = trial.suggest_int('neurons2', 8, 64)    # 搜索第二层LSTM单元个数
    dropout1 = trial.suggest_float('dropout1', 0.0, 0.5)
    dropout2 = trial.suggest_float('dropout2', 0.0, 0.5)
    optimizer = trial.suggest_categorical('optimizer', ['adam', 'rmsprop', 'Nadam'])
    batch_size = trial.suggest_categorical('batch_size', [32, 64, 128])
    epochs = trial.suggest_int('epochs', 50, 200)
 
    regressor = KerasRegressor(model=create_lstm_model, epochs=epochs, batch_size=batch_size, verbose=0)

    def train_and_evaluate(X_train_cv, y_train_cv, X_val_cv, y_val_cv):
        regressor.fit(X_train_cv, y_train_cv)
        return regressor.score(X_val_cv, y_val_cv)

    with ThreadPoolExecutor(max_workers=12) as executor:
        futures = [executor.submit(train_and_evaluate, X_train_cv, y_train_cv, X_val_cv, y_val_cv)
                   for X_train_cv, X_val_cv, y_train_cv, y_val_cv in
                   [train_test_split(X_train, y_train, test_size=0.2, random_state=np.random.randint(0, 1000)) for _ in
                    range(3)]]
        scores = [future.result() for future in futures]
 
    return np.mean(scores)
 
# 使用Optuna进行优化
study = optuna.create_study(direction='maximize')
study.optimize(objective, n_trials=25)
 
trial = study.best_trial
print("Best trial:")
print(f"Value: {trial.value}")
print("Params: ")
for key, value in trial.params.items():
    print(f"{key}: {value}")
 
# 使用最佳参数训练最终模型
best_params = {k: v for k, v in trial.params.items() if k in create_lstm_model.__code__.co_varnames}
model = create_lstm_model(**best_params)

# 创建EarlyStopping回调
early_stopping = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
 
# 训练模型
history = model.fit(X_train, y_train,
                    epochs=trial.params['epochs'],
                    batch_size=trial.params['batch_size'],
                    validation_split=0.2,
                    callbacks=[early_stopping],
                    verbose=1)

#在训练集上的预测
y_train_predict=model.predict(X_train)
#在测试集上的预测
y_test_predict=model.predict(X_test)
plot_train_results(y_train, y_train_predict)
plot_test_results(y_test, y_test_predict)
print('训练集上的MAE/MSE/MAPE')
evaluate_model(y_train, y_train_predict)
print('测试集上的MAE/MSE/MAPE')
evaluate_model(y_test, y_test_predict)
predict_model(y_test, y_test_predict)
