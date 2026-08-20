# -*- coding: utf-8 -*-
"""
Created on Thu Nov 21 10:48:57 2024

@author: 1105d
"""

import random
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from tensorflow.keras import backend as K
from tensorflow.keras.saving import register_keras_serializable
from tensorflow.keras.models import load_model




# Python 및 Numpy의 랜덤 시드 설정
random.seed(42)
np.random.seed(42)

# TensorFlow 시드 고정
tf.random.set_seed(42)

# 데이터 로드
raw = pd.read_csv(r"C:\Users\1105d\Downloads\task2\Task2_data.csv")

# Timestamp 열을 pandas datetime 형식으로 변환
raw['Timestamp'] = pd.to_datetime(raw['Timestamp'])

# Timestamp를 Unix 타임스탬프(초 단위)로 변환
raw['Timestamp'] = raw['Timestamp'].astype(np.int64) // 10**9

# NaN값 확인
raw.isnull().sum()

# NaN 값 선형 보간으로 채우기
raw_cleaned = raw.interpolate(method='linear')

scaler = MinMaxScaler()
data_normalized = scaler.fit_transform(raw_cleaned)

# 시계열 형태로 변환 (samples, timesteps=1, features) 형태
timesteps = 1
x_train = np.array(data_normalized).reshape(-1, timesteps,data_normalized.shape[1])

# 모델 구성 함수
def conv_auto_model(x):
    n_steps = x.shape[1]
    n_features = x.shape[2]

    keras.backend.clear_session()
    model = keras.Sequential(
        [
            layers.Input(shape=(n_steps, n_features)),
            layers.Conv1D(filters=32, kernel_size=4, padding='same', activation="linear"),
            layers.Dense(8),
            layers.LSTM(units=4, activation="relu", return_sequences=False),
            layers.Dense(4),
            layers.RepeatVector(n_steps),
            layers.Dense(4),
            layers.LSTM(units=4, activation="relu", return_sequences=True),
            layers.Dense(8),
            layers.Conv1D(filters=32, kernel_size=4, padding='same', activation="linear"),
            layers.TimeDistributed(layers.Dense(x.shape[2], activation='linear'))
        ]
    )
    return model

# 모델 초기화 및 컴파일
model = conv_auto_model(x_train)
model.compile(optimizer='adam', loss='mse')
model.summary()

# 훈련
epochs = 20
batch = 16

# ModelCheckpoint 설정
checkpoint = ModelCheckpoint(
    r'C:\Users\1105d\Downloads\task2\model\best_model_v2.keras', # 모델 저장 경로
    monitor='loss',       # 모니터링할 성능 지표 (여기서는 'loss')
    save_best_only=True,  # 성능이 개선될 때만 모델 저장
    mode='min',           # 'min'은 loss가 최소일 때 저장
    verbose=1             # 저장할 때마다 출력 메시지 표시
)

# Early stopping 설정
early_stopping = EarlyStopping(monitor='loss', patience=5)

# 모델 훈련 시 ModelCheckpoint 콜백 추가
history = model.fit(x_train, x_train,
                    epochs=epochs, batch_size=batch,
                    callbacks=[early_stopping, checkpoint]).history

# history 데이터 추출 및 시각화
plt.plot(history['loss'], label='train loss')
plt.legend()
plt.xlabel('Epoch'); plt.ylabel('loss')
plt.show()





# 저장된 모델 불러오기
model = load_model(r'C:\Users\1105d\Downloads\task2\model\best_model_v2.keras')

# 훈련 데이터에 대한 예측 수행
x_train_pred = model.predict(x_train)

# 재구성 오류 계산 (평균 제곱 오차 사용)
reconstruction_errors = np.mean(np.square(x_train - x_train_pred), axis=(1, 2))

# 이상치 탐지 기준: 재구성 오류가 특정 임계값을 초과하는 경우를 이상치로 판단
threshold = np.percentile(reconstruction_errors, 99.54)
anomalies = reconstruction_errors > threshold

# 결과 출력
print(f"임계값: {threshold}")


total_count = len(reconstruction_errors)
anomaly_count = np.sum(anomalies)

print(f"이상 검출 개수: {anomaly_count} / 전체 개수: {total_count}")






# answer_sample 파일 로드
answer_sample = pd.read_csv(r"C:\Users\1105d\Downloads\task2\answer_sample.csv")

# 'Anomaly' 열에 모델에서 탐지한 이상 데이터 (0 또는 1) 삽입
answer_sample['Anomaly'] = anomalies.astype(int)

# 결과 확인 (변경된 부분 출력)
print(answer_sample.head())

# 수정된 파일을 새로운 CSV로 저장
answer_sample.to_csv(r'C:\Users\1105d\Downloads\task2\answer_v2(99.54, 484개)_end2.csv', index=False)