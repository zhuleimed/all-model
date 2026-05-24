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
    plt.show()
    plt.close()

# 定义函数：在测试集上的预测
def plot_test_results(y_test, y_test_predict):
    draw = pd.concat([pd.DataFrame(y_test), pd.DataFrame(y_test_predict)], axis=1)
    draw.iloc[:, 0].plot(figsize=(12, 6))
    draw.iloc[:, 1].plot(figsize=(12, 6))
    plt.legend(('real', 'predict'), loc='upper right', fontsize='15')
    plt.title("Test Data", fontsize='30')
    plt.show()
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

'''
# 1. 建立线性回归模型 预测
print('线性回归模型')
lr=LinearRegression()
model = lr.fit(X_train, y_train)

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

# 2. 建立随机森林模型 预测
print('随机森林模型')
rf=RandomForestRegressor()
model = rf.fit(X_train, y_train)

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

# 3. 建立回归线性支持向量机模型LinearSVR 预测
print('回归线性支持向量机模型')
svr = LinearSVR(max_iter=90000)  # 增加 max_iter最大迭代次数
model = svr.fit(X_train, y_train)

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

# 4. 构造 BP 神经网络模型，并应用贝叶斯优化方法进行超参数优化
print('BP神经网络模型')
# 定义模型构建函数
def create_model(neurons1=128, neurons2=64, neurons3=32,
                 dropout1=0.1, dropout2=0.1, dropout3=0.1, optimizer='rmsprop'):
    model = Sequential()  # 创建一个顺序模型。
    model.add(Input(shape=(X.shape[1],)))  # 使用Input层指定输入数据的形状。
    model.add(Dense(neurons1, activation='relu', kernel_regularizer=l2(0.01)))  # 添加第一层全连接层，激活函数为ReLU，并添加L2正则化。
    model.add(Dropout(dropout1))  # 添加第一层Dropout层，随机失活部分神经元。
    model.add(Dense(neurons2, activation='relu', kernel_regularizer=l2(0.01)))  # 添加第二层全连接层。
    model.add(Dropout(dropout2))  # 添加第二层Dropout层。
    model.add(Dense(neurons3, activation='relu', kernel_regularizer=l2(0.01)))  # 添加第三层全连接层。
    model.add(Dropout(dropout3))  # 添加第三层Dropout层。
    model.add(Dense(1))  # 添加输出层，只有一个神经元（回归问题）。
    model.compile(loss='mean_squared_error', optimizer=optimizer)  # 编译模型，损失函数为MSE，优化器为用户指定的类型。
    return model  # 返回构建好的模型。

# 定义目标函数
def objective(trial):
    neurons1 = trial.suggest_int('neurons1', 32, 512)  # 在32到512之间搜索第一层神经元个数。
    neurons2 = trial.suggest_int('neurons2', 32, 512)  # 搜索第二层神经元个数。
    neurons3 = trial.suggest_int('neurons3', 32, 512)  # 搜索第三层神经元个数。
    dropout1 = trial.suggest_float('dropout1', 0.0, 0.5)  # 搜索第一层Dropout率。
    dropout2 = trial.suggest_float('dropout2', 0.0, 0.5)  # 搜索第二层Dropout率。
    dropout3 = trial.suggest_float('dropout3', 0.0, 0.5)  # 搜索第三层Dropout率。
    optimizer = trial.suggest_categorical('optimizer', ['rmsprop', 'adam', 'Nadam'])  # 搜索优化器类型。
    batch_size = trial.suggest_categorical('batch_size', [32, 64, 128])  # 搜索批大小。
    epochs = trial.suggest_int('epochs', 50, 200)  # 搜索训练轮数。

    regressor = KerasRegressor(model=create_model, epochs=epochs, batch_size=batch_size, verbose=0)  # 创建Keras回归器。

    # 进行交叉验证
    scores = []  # 用于保存每次交叉验证的得分。
    for _ in range(3):  # 进行3折交叉验证。
        X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=np.random.randint(0, 1000))  # 划分训练集和验证集。
        regressor.fit(X_train, y_train)  # 训练模型。
        score = regressor.score(X_val, y_val)  # 计算模型在验证集上的得分。
        scores.append(score)  # 保存得分。

    return np.mean(scores)  # 返回3次交叉验证的平均得分。

# 使用Optuna进行优化
study = optuna.create_study(direction='maximize')  # 创建一个Optuna研究，以最大化目标函数值为方向。
study.optimize(objective, n_trials=25)  # 进行50次搜索试验，寻找最佳超参数组合。

# 输出最佳试验和参数
print("Best trial:")
trial = study.best_trial  # 获取最佳试验。

print(f"Value: {trial.value}")  # 输出最佳试验的目标函数值。
print("Params: ")
for key, value in trial.params.items():  # 输出最佳试验的超参数组合。
    print(f"{key}: {value}")

# 使用最佳参数训练最终模型
best_params = {k: v for k, v in trial.params.items() if k in create_model.__code__.co_varnames}  # 提取与模型构建函数参数匹配的最佳参数。

# 使用最佳参数构建最终模型
model = create_model(**best_params)  # 调用create_model函数，使用通过Optuna优化得到的最佳参数来创建最终模型。**best_params用于将字典best_params中的键值对作为参数传递给create_model函数。

# 构造训练集和测试集
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.1, random_state=42)  # 使用train_test_split函数将数据集X和标签y划分为训练集和测试集。test_size=0.1表示测试集占10%。random_state=42确保分割的可重复性。

# 训练模型
"""
创建一个EarlyStopping回调，用于在验证损失不再减小时提前停止训练。
monitor='val_loss'表示监控验证集上的损失。
patience=10表示在10个epoch内验证损失没有改善时停止训练。
restore_best_weights=True表示在训练结束后恢复具有最小验证损失的模型权重。
"""
early_stopping = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)

"""
使用训练集X_train和标签y_train训练最终模型。
epochs参数设置为Optuna优化得到的最佳epoch数。
batch_size参数设置为Optuna优化得到的最佳批次大小。
validation_split=0.2表示将20%的训练数据用作验证集。
callbacks=[early_stopping]将EarlyStopping回调传递给训练过程。
verbose=1用于在训练过程中显示进度条和指标。
"""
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
'''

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

# 划分训练集和测试集
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.1, random_state=42)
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
 
    scores = []
    for _ in range(3):
        X_train_cv, X_val_cv, y_train_cv, y_val_cv = train_test_split(X_train, y_train, test_size=0.2, random_state=np.random.randint(0, 1000))
        regressor.fit(X_train_cv, y_train_cv)
        score = regressor.score(X_val_cv, y_val_cv)
        scores.append(score)
 
    return np.mean(scores)
 
# 使用Optuna进行优化
with tf.device('/CPU:5'):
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
# with tf.device('/GPU:0'):
with tf.device('/CPU:10'):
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
'''

# 6. 构建GRU模型
print('GRU模型')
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

# 划分训练集和测试集
cut = len(y) // 10
X_train, X_test = X[:-cut], X[-cut:]
y_train, y_test = y[:-cut], y[-cut:]

print("After split:")
print("X_train shape:", X_train.shape)
print("X_test shape:", X_test.shape)
print("y_train shape:", y_train.shape)
print("y_test shape:", y_test.shape)


# 定义GRU模型构建函数
def create_gru_model(neurons1=64, neurons2=16, dropout1=0.1, dropout2=0.1, optimizer='adam'):
    model = Sequential()
    model.add(Input(shape=(window, X_train.shape[2])))
    model.add(GRU(neurons1, return_sequences=True))
    model.add(Dropout(dropout1))
    model.add(GRU(neurons2, return_sequences=False))
    model.add(Dropout(dropout2))
    model.add(Dense(4, activation='relu'))
    model.add(Dense(1, activation='linear'))  # 对于回归问题，通常使用线性激活函数
    model.compile(loss='mse', optimizer=optimizer, metrics=['accuracy'])
    return model

# 定义目标函数
def objective(trial):
    neurons1 = trial.suggest_int('neurons1', 32, 256)  # 搜索第一层GRU单元个数
    neurons2 = trial.suggest_int('neurons2', 16, 64)  # 搜索第二层GRU单元个数
    dropout1 = trial.suggest_float('dropout1', 0.0, 0.5)
    dropout2 = trial.suggest_float('dropout2', 0.0, 0.5)
    optimizer = trial.suggest_categorical('optimizer', ['adam', 'rmsprop', 'Nadam'])
    batch_size = trial.suggest_categorical('batch_size', [32, 64, 128])
    epochs = trial.suggest_int('epochs', 50, 200)

    regressor = KerasRegressor(model=create_gru_model, epochs=epochs, batch_size=batch_size, verbose=0)

    scores = []
    for _ in range(3):
        X_train_cv, X_val_cv, y_train_cv, y_val_cv = train_test_split(X_train, y_train, test_size=0.2,
                                                                      random_state=np.random.randint(0, 1000))
        regressor.fit(X_train_cv, y_train_cv)
        score = regressor.score(X_val_cv, y_val_cv)
        scores.append(score)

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
best_params = {k: v for k, v in trial.params.items() if k in create_gru_model.__code__.co_varnames}
model = create_gru_model(**best_params)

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
'''