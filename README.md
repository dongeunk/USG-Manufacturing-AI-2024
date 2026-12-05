# [제5차] USG AI·데이터 제조혁신 경진대회 (2024)

[공식 대회 사이트](https://aifactory.space/ko/competitions/6686)

**장려상 (울산·경남지역혁신플랫폼 스마트제조ICT사업단장상) · 합산 410점**

삼오사 팀으로 참가한 제조혁신 AI 경진대회 프로젝트다. Swin Transformer 기반 용접 불량 분류와 Conv1D-LSTM Autoencoder 기반 공정 이상 탐지 모델을 개발했다.

## 1. 대회 개요 및 성과

제조 현장의 이미지와 공정 데이터를 활용해 품질 분류 및 이상 탐지 문제를 해결하는 대회다.

- 대회 기간: 2024.10.21 ~ 2024.12.05
- 과제 평가 기간: 2024.11.08 ~ 2024.11.13

| 과제 | 모델 | 공식 평가 지표 | 리더보드 성적 |
|---|---|---|---:|
| [초급 · 아크용접 불량 분류](https://aifactory.space/ko/competitions/6685) | Swin Transformer Base | Weighted F1 | **0.998667** (8위) |
| [중급 · 부품 가공 공정 이상 탐지](https://aifactory.space/ko/competitions/6684) | Conv1D-LSTM Autoencoder | Macro F2 | **0.6502285** (11위) |

[초급 리더보드](https://aifactory.space/ko/competitions/6685/leaderboard) · [중급 리더보드](https://aifactory.space/ko/competitions/6684/leaderboard)

합산 점수는 중급·초급 과제별 순위 점수를 7:3으로 반영한 공식 발표 기준이다.

## 2. Task 1 — 아크용접 불량 이미지 분류

아크용접 이미지를 정상(Good, 0)과 불량(Bad, 1)으로 분류하는 지도학습 과제다. 학습 이미지 3,500장, 테스트 이미지 1,500장이 제공됐다.

![초급 이미지 분류 파이프라인](figures/task1_pipeline.png)

### 데이터 전처리

- 원본 이미지마다 Gaussian Noise, Salt & Pepper Noise, Speckle Noise, Brightness Adjustment를 적용했다.
- 증강 후 총 17,500장(Good 8,105장, Bad 9,395장)을 확보했다.
- RGB 이미지를 224×224로 변환하고 ImageNet 평균·표준편차로 정규화했다.

### 모델 및 학습

사전학습 Swin Transformer Base(`swin_base_patch4_window7_224`)의 분류 헤드를 이진 분류에 맞게 변경하고 전체 모델을 미세조정했다.

| 항목 | 설정 |
|---|---|
| Framework | PyTorch, timm |
| Train / Validation | 80:20 (증강 후 분할) |
| Loss | CrossEntropyLoss |
| Optimizer / Learning Rate | AdamW / 0.0001 |
| Batch Size / Max Epochs | 32 / 100 |
| Early Stopping | Patience 10 |
| 모델 선택 | 검증 Weighted F1, 동률일 경우 낮은 검증 손실 |
| Seed | 42 |

[초급 코드](task1/swin_transformer.py) · [데이터 및 평가 규정](https://aifactory.space/ko/competitions/6685/data)

당시 제출 설명자료의 F1(0.999333)과 공식 리더보드 표시값(0.998667)의 차이는 원인이 확인되지 않아 공식 표시값을 대표 성적으로 사용했다.

## 3. Task 2 — 부품 가공 공정 이상 탐지

세 공정(P1·P2·P3)의 투입·가공 수량과 제어 신호 등 5분 단위 다변량 데이터를 이용해 이상 시점을 탐지하는 비지도학습 과제다.

![중급 이상 탐지 파이프라인](figures/task2_pipeline.png)

### 데이터 전처리

- Timestamp를 Unix 시간(초)으로 변환
- 결측값 선형 보간 및 MinMax 정규화
- 입력 차원을 (N, 1, 32)로 변환 (시간 변수 포함)

### 모델 및 학습

Conv1D와 LSTM을 결합한 Autoencoder로 입력을 저차원 표현에 압축하고 원래 입력을 재구성하도록 학습했다.

![Conv1D-LSTM Autoencoder 아키텍처](figures/autoencoder_architecture.png)

| 항목 | 설정 |
|---|---|
| Framework | TensorFlow, Keras |
| 입력 / 출력 | (1, 32) |
| Conv1D Filters / Kernel Size | 32 / 4 |
| LSTM Units / Latent Dimension | 4 / 4 |
| Loss / Optimizer | MSE / Adam |
| Batch Size / Max Epochs | 16 / 20 |
| 모델 선택 / Early Stopping | 최소 학습 손실 / Patience 5 |
| Seed | 42 |

### 재구성 오차 기반 이상 탐지

각 시점의 입력과 재구성값 사이의 평균제곱오차를 계산했다.

$$
e_t=\frac{1}{32}\sum_{j=1}^{32}(x_{t,j}-\hat{x}_{t,j})^2
$$

$$
\tau=\operatorname{percentile}_{99.54}(\{e_t\}),\qquad
\hat{y}_t=\mathbf{1}[e_t>\tau]
$$

재구성 오차의 **99.54 백분위수**를 임계값으로 설정했으며, 제출 설명자료에는 **484개 이상 시점**을 탐지했다고 기록돼 있다.

![재구성 오차 기반 이상 탐지 개념도 — 실제 실험 분포가 아님](figures/anomaly_detection.png)

평가 지표는 정밀도보다 재현율에 더 큰 비중을 두는 클래스별 F2의 평균(Macro F2)이다.

[중급 코드](task2/conv_lstm_autoencoder.py) · [데이터 및 평가 규정](https://aifactory.space/ko/competitions/6684/data)

## 4. 재현 안내

2024년 대회 당시 코드를 정리했으며, 이번 공개 과정에서 재학습과 재평가는 수행하지 않았다. 실행 조건, 데이터 보호 및 평가 설계상의 한계는 [재현 안내](docs/REPRODUCIBILITY.md)를 참고한다.

## 5. 저장소 구조

| 경로 | 내용 |
|---|---|
| [task1/](task1/) | Swin Transformer 학습 및 분류 |
| [task2/](task2/) | Autoencoder 학습 및 이상 탐지 |
| [figures/](figures/) | 모델 구조 및 파이프라인 그림 |
| [tools/](tools/) | 그림 생성 코드 |
| [docs/](docs/) | 재현 안내 |
