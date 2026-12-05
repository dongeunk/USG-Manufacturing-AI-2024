
# [제5차] USG AI·데이터 제조혁신 경진대회

[공식 대회 사이트](https://aifactory.space/ko/competitions/6686)

**Swin Transformer 기반 아크용접 불량 분류 및 Conv1D-LSTM Autoencoder 기반 제조공정 이상 탐지**

삼오사 팀은 제5차 대회에서 합산 **410점**으로 **장려상(울산·경남지역혁신플랫폼 스마트제조ICT사업단장상)**을 받았다. 팀은 두 과제에 참가했고, 나는 **중급 부품 가공 공정 이상 탐지**를 담당했다. [공식 수상자 발표](https://aifactory.space/ko/competitions/6686)

## 1. 대회 개요

울산·경남의 제조 현장 데이터를 바탕으로 AI·데이터 기술을 적용해 실제 제조 문제를 해결하는 대회다. 공식 공고는 울산·경남지역혁신플랫폼 스마트제조ICT사업단과 운영 플랫폼 인공지능팩토리(AIFactory)를 안내한다. 
전체 행사 기간은 2024년 10월 21일~12월 5일이며, 두 과제 페이지의 평가 기간은 11월 8일~13일이다. [대회 공고](https://aifactory.space/ko/competitions/6686) · [초급 과제](https://aifactory.space/ko/competitions/6685) · [중급 과제](https://aifactory.space/ko/competitions/6684)

## 2. 주요 성과

| 과제 | 문제 유형 | 모델 | 공식 평가 지표 | 삼오사 리더보드 표시 |
|---|---|---|---|---:|
| 초급 · 아크용접 불량 이미지 분류 | 지도학습 이진 분류 | 사전학습 Swin Transformer Base 미세조정 | Weighted F1 | **0.998667** · 8위 |
| 중급 · 부품 가공 공정 이상 탐지 | 비지도 이상 탐지 | Conv1D-LSTM Autoencoder | Macro F2 | **0.6502285** · 11위 |

위 순위는 과제별 공개 리더보드 표시다. 합산 410점과 장려상은 과제별 순위 점수를 중급:초급 7:3으로 반영한 공식 수상 발표에서 확인했다. [초급 리더보드](https://aifactory.space/ko/competitions/6685/leaderboard) · [중급 리더보드](https://aifactory.space/ko/competitions/6684/leaderboard) · [합산 규정 및 수상 발표](https://aifactory.space/ko/competitions/6686)

## 3. Task 1 — 초급 · 아크용접 불량 이미지 분류

### 문제와 데이터

아크용접 이미지에서 정상(Good, 0)과 불량(Bad, 1)을 구분한다. 공식 안내의 데이터 규모는 학습 이미지 3,500장과 테스트 이미지 1,500장이다. 이미지는 RGB로 읽었고 파일명과 bad 레이블은 CSV에서 불러왔다. [초급 데이터 및 평가 규정](https://aifactory.space/ko/competitions/6685/data) · [초급 코드](task1/swin_transformer.py)

![초급 학습 및 추론 파이프라인](figures/task1_pipeline.png)

### 데이터 증강과 전처리

학습 원본마다 Gaussian Noise, Salt & Pepper Noise, Speckle Noise, Brightness Adjustment를 각각 한 번 적용해 원본 레이블을 부여했다. 밝기 배율은 0.5~1.5에서 선택했다. 원본과 증강본을 합친 17,500장은 공식 학습 규모와 코드의 장당 네 가지 증강을 적용한 개수와 일치한다. 클래스별 개수는 제출 설명자료에 기록된 Good 8,105장, Bad 9,395장이다.

RGB 입력을 224×224로 조정하고 0–1로 스케일링한 뒤, 채널별 평균 [0.485, 0.456, 0.406]과 표준편차 [0.229, 0.224, 0.225]로 정규화했다. 원본과 증강본을 합친 뒤 학습·검증 데이터를 분할했다.

### 모델과 학습

timm의 사전학습 모델 **swin_base_patch4_window7_224**를 불러와 분류 헤드를 두 클래스 출력으로 교체하고 전체 모델을 미세조정했다.

| 항목 | 제출 코드 설정 |
|---|---|
| 입력 | RGB 224×224 |
| 학습·검증 분할 | 80:20, 시드 42 |
| 손실 함수 | CrossEntropyLoss |
| 옵티마이저 | AdamW, 학습률 0.0001 |
| 배치·최대 에폭 | 32·100 |
| 모델 선택 | 검증 Weighted F1이 높거나 동률에서 검증 손실이 더 낮을 때 저장 |
| 조기 종료 | 개선 없이 10 에폭 경과 시 중단 |

대회 평가는 Weighted F1을 사용하며 과제 안내의 Public과 Private 분할은 1:1이다. 제출 설명자료에는 테스트 F1 **0.999333**이 적혀 있으나 공식 리더보드 표시는 **0.998667**이다. 두 수치가 어떤 평가 범위나 제출 시점에서 달라졌는지 확인되지 않아 성과 표에는 공식 표시값을 사용했다. [공식 초급 평가 규정](https://aifactory.space/ko/competitions/6685/data) · [공식 초급 점수](https://aifactory.space/ko/competitions/6685/leaderboard)

## 4. Task 2 — 중급 · 부품 가공 공정 이상 탐지

### 문제와 데이터

세 공정(P1·P2·P3)의 여러 라인에서 측정한 투입 수량, 정상·불량 가공 수량과 제어 신호 합계를 사용해 이상 시점을 찾는다. 각 행은 5분 구간의 누적값이며 어느 공정·라인에서든 이상이 발생하면 해당 시점을 이상으로 평가한다. 결측값은 단순 기록 누락으로 정의된다. 공개 과제 설명에는 전체 행 수가 명시돼 있지 않다. 제출 모델 설정의 입력 특성은 시간 변수를 포함해 32개다. [중급 데이터와 평가 규정](https://aifactory.space/ko/competitions/6684/data)

![중급 전처리와 이상 시점 판정 파이프라인](figures/task2_pipeline.png)

### 전처리와 비지도학습

1. Timestamp 문자열을 datetime으로 변환한 뒤 Unix 시간(초)으로 바꿨다.
2. 열별 선형 보간으로 결측값을 채웠다.
3. Timestamp를 포함한 전체 입력 열에 MinMaxScaler를 맞춰 정규화했다.
4. 각 행을 하나의 입력으로 보고 $(N,1,32)$로 변환했다. 이상 라벨 없이 정규화한 입력 자체를 복원하도록 학습했다.

### Conv1D-LSTM Autoencoder

제출 Python과 저장 모델 설정의 레이어 순서가 일치한다. 아래 차원에는 배치 축을 생략했다. 양쪽 Conv1D는 필터 32개, 커널 4, same 패딩과 선형 활성화를 사용한다. Dense는 마지막 특성 축 크기를 바꾼다. LSTM은 ReLU 활성화를 사용하며, 인코더에서는 벡터를 출력하고 디코더에서는 시퀀스 축을 유지한다. TimeDistributed Dense는 각 시점을 입력 특성 32개로 복원한다. [중급 코드](task2/conv_lstm_autoencoder.py)

![제출 Autoencoder의 인코더, 병목, 디코더 및 텐서 차원](figures/autoencoder_architecture.png)

| 항목 | 제출 코드 설정 |
|---|---|
| 입력·출력 | 시점 1 × 특성 32 |
| 손실·옵티마이저 | 평균제곱오차(MSE)·Adam |
| 배치·최대 에폭 | 16·20 |
| 모델 저장 | 학습 손실 최솟값 기준 ModelCheckpoint |
| 조기 종료 | 학습 손실 개선 없이 5 에폭 경과 시 중단 |
| 시드 | Python, NumPy, TensorFlow 모두 42 |
| 이상치 임계값 | 같은 입력에서 구한 재구성 오차의 99.54 백분위수 |

### 재구성 오차와 이상 시점 판정

선택한 체크포인트로 입력을 복원하고 각 샘플의 시간·특성 축에 걸쳐 제곱 오차를 평균했다. 시간축이 1이므로 시점 $t$의 오차와 이상 판정은 다음과 같다.

$$
e_t=\frac{1}{32}\sum_{j=1}^{32}(x_{t,j}-\hat{x}_{t,j})^2
$$

$$
\tau=\operatorname{percentile}_{99.54}(\{e_t\}),\qquad
\hat{y}_t=\mathbf{1}[e_t>\tau]
$$

제출 설명자료에는 이 기준으로 **484개 이상 시점**을 표시했다고 기록돼 있다. 이는 모델이 표시한 이상 건수다.

![이상 탐지 원리 설명용 개념도. 실제 실험 데이터의 분포가 아님](figures/anomaly_detection.png)

공식 지표는 Macro F2다. 클래스별 $F_2=5PR/(4P+R)$를 평균하며, $P$는 정밀도, $R$은 재현율이다. F2는 재현율에 더 큰 비중을 둔다. 중급 과제의 데이터 페이지는 Public:Private 분할을 3:1로 표기하며, 대회 공통 안내에는 1:1도 기재돼 있다. 공식 중급 리더보드 표시값은 **0.6502285**다. [중급 평가 규정](https://aifactory.space/ko/competitions/6684/data) · [대회 공통 안내](https://aifactory.space/ko/competitions/6686) · [공식 중급 점수](https://aifactory.space/ko/competitions/6684/leaderboard)

## 5. 개인 담당 역할 및 활용 기술

장려상은 두 과제에 대한 팀 성과다. 내가 담당한 중급 과제에서는 시간 변수와 결측값의 전처리, MinMax 정규화, Conv1D-LSTM Autoencoder 재구성 학습, 오차 계산과 백분위수 기반 이상 판정을 수행했다. 초급의 이미지 증강과 Swin Transformer 미세조정은 팀의 수행 내용이다.

## 6. 재현 안내

2024년 대회 당시 코드를 바탕으로 정리했다. 이번 공개 과정에서 모델 재학습과 성능 재평가는 진행하지 않았다. 실행 조건, 원본 데이터 보호 절차와 기존 구현의 한계는 [재현 안내](docs/REPRODUCIBILITY.md)에 정리했다.

## 7. 저장소 구조

| 경로 | 역할 |
|---|---|
| [task1/swin_transformer.py](task1/swin_transformer.py) | 이미지 증강, Swin Transformer 학습 및 분류 결과 저장 |
| [task2/conv_lstm_autoencoder.py](task2/conv_lstm_autoencoder.py) | 공정 기록 전처리, Autoencoder 학습 및 이상 시점 판정 |
| [figures/](figures/) | 파이프라인, 모델 구조와 이상 탐지 설명 그림 |
| [tools/draw_figures.py](tools/draw_figures.py) | 고정된 설명용 구성으로 그림 생성 |
| [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) | 원래 실행 조건과 재현의 한계 |
| [.gitignore](.gitignore) | 대회 입력, 가중치, 제출 문서와 실행 출력 제외 |
