import torch
import numpy as np
import os
from pathlib import Path
import pandas as pd
from PIL import Image, ImageEnhance
import random
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from PIL import Image
import timm
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split

class Config:
    seed = 42  # 원하는 seed 값 설정
config = Config()

def Set_Seed(seed):
    # Python env Randomness
    os.environ['PYTHONHASHSEED'] = str(seed)
    # Basic Library Randomness
    random.seed(seed)
    np.random.seed(seed)
    # PyTorch Randomness
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    # CuDNN Randomness
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = True

Set_Seed(config.seed)

# 무작위 시드 설정 (재현성 보장)
random_seed = 42
random.seed(random_seed)
np.random.seed(random_seed)

# 경로 설정

# 원본이 아닌 별도 작업 사본을 지정한다. 증강은 사본의 이미지와 라벨을 갱신한다.
work_dir = Path(os.environ["USG_TASK1_WORK_DIR"])
output_dir = Path("outputs/task1")
output_dir.mkdir(parents=True, exist_ok=True)
train_images_dir = work_dir / 'train'
train_labels_file = work_dir / 'train_labels.csv'
os.makedirs(train_images_dir, exist_ok=True)

# Train 라벨 불러오기
train_df = pd.read_csv(train_labels_file)

# 현재 파일 개수 확인 (새로운 이미지의 숫자를 정하기 위해)
current_num = train_df.shape[0]

# 노이즈 및 품질 조절 함수 정의
def add_gaussian_noise(image, mean=0, std=0.1):
    np_image = np.array(image) / 255.0
    noise = np.random.normal(mean, std, np_image.shape)
    noisy_image = np.clip(np_image + noise, 0, 1) * 255
    return Image.fromarray(noisy_image.astype(np.uint8))

def add_salt_and_pepper_noise(image, salt_prob=0.01, pepper_prob=0.01):
    np_image = np.array(image)
    salt = np.random.rand(*np_image.shape[:2]) < salt_prob
    pepper = np.random.rand(*np_image.shape[:2]) < pepper_prob
    np_image[salt] = [255, 255, 255]
    np_image[pepper] = [0, 0, 0]
    return Image.fromarray(np_image.astype(np.uint8))

def add_speckle_noise(image):
    np_image = np.array(image) / 255.0
    noise = np.random.randn(*np_image.shape)
    noisy_image = np_image + np_image * noise
    noisy_image = np.clip(noisy_image, 0, 1) * 255
    return Image.fromarray(noisy_image.astype(np.uint8))

def adjust_brightness(image, factor=1.2):
    enhancer = ImageEnhance.Brightness(image)
    return enhancer.enhance(factor)

# 증강 유형 목록
augmentation_types = ["gaussian_noise", "salt_and_pepper_noise", "speckle_noise", "brightness"]

# 새로 증강된 이미지와 라벨을 저장할 리스트
augmented_images = []
augmented_labels = []

# 각 이미지에 증강 적용
for idx, row in train_df.iterrows():
    img_name, label = row['file_name'], row['bad']
    img_path = os.path.join(train_images_dir, img_name)
    image = Image.open(img_path).convert("RGB")

    # 각 증강 기법을 적용
    for augmentation in augmentation_types:
        random.seed(random_seed + idx)  # 이미지와 증강 유형별로 시드를 고정
        if augmentation == "gaussian_noise":
            augmented_image = add_gaussian_noise(image)
        elif augmentation == "salt_and_pepper_noise":
            augmented_image = add_salt_and_pepper_noise(image)
        elif augmentation == "speckle_noise":
            augmented_image = add_speckle_noise(image)
        elif augmentation == "brightness":
            factor = random.uniform(0.5, 1.5)
            augmented_image = adjust_brightness(image, factor=factor)

        # 새로운 이미지 이름을 숫자로 지정하여 일관성 유지
        new_img_name = f"train{current_num:04d}.jpeg"
        new_img_path = os.path.join(train_images_dir, new_img_name)

        # 증강 이미지 저장
        augmented_image.save(new_img_path)

        # 이미지와 라벨 추가
        augmented_images.append(new_img_name)
        augmented_labels.append(label)

        # 숫자 증가
        current_num += 1

# 증강된 데이터 프레임 생성 후 기존 데이터에 추가
augmented_df = pd.DataFrame({
    'file_name': augmented_images,
    'bad': augmented_labels
})
train_df = pd.concat([train_df, augmented_df], ignore_index=True)

# 기존 train_labels.csv에 덮어쓰기
train_df.to_csv(train_labels_file, index=False)
print("증강된 데이터와 라벨이 train_labels.csv에 추가되었습니다.")

train_images_dir = work_dir / 'train'
train_labels_file = work_dir / 'train_labels.csv'
test_images_dir = work_dir / 'test'
answer_sample_file = work_dir / 'answer_sample.csv'

# Train 라벨 불러오기
train_df = pd.read_csv(train_labels_file)
answer_sample = pd.read_csv(answer_sample_file)

# 커스텀 Dataset 클래스 정의
class WeldDataset(Dataset):
    def __init__(self, dataframe, images_dir, transform=None, is_test=False):
        self.dataframe = dataframe
        self.images_dir = images_dir
        self.transform = transform
        self.is_test = is_test

    def __len__(self):
        return len(self.dataframe)

    def __getitem__(self, idx):
        img_name = self.dataframe.iloc[idx, 0]
        img_path = os.path.join(self.images_dir, img_name)
        image = Image.open(img_path).convert("RGB")

        if self.transform:
            image = self.transform(image)

        if self.is_test:
            return image, img_name
        else:
            label = self.dataframe.iloc[idx, 1]
            return image, label

# 이미지 전처리 설정
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# 데이터셋 및 데이터로더 설정
train_data, val_data = train_test_split(train_df, test_size=0.2, random_state=random_seed)
train_dataset = WeldDataset(train_data, train_images_dir, transform=transform)
val_dataset = WeldDataset(val_data, train_images_dir, transform=transform)
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)

# class별 분포 확인
print(train_df['bad'].value_counts())

# 데이터의 변환 후 크기 확인
for images, labels in train_loader:
    print("Resized Image Shape:", images.shape)
    break

# Swin Transformer 모델 설정
class SwinTransformerModel(nn.Module):
    def __init__(self, num_classes=2):
        super(SwinTransformerModel, self).__init__()
        # Swin Transformer 모델을 timm 라이브러리에서 불러옴
        self.model = timm.create_model('swin_base_patch4_window7_224', pretrained=True)
        self.model.head = nn.Linear(self.model.head.in_features, num_classes)

    def forward(self, x):
        x = self.model(x)
        # Swin Transformer의 출력을 평균으로 축소하여 [batch_size, num_classes] 형태로 변경
        if x.dim() == 4:  # [batch_size, channels, height, width]
            x = x.mean(dim=[2, 3])  # height와 width 차원을 평균하여 제거
        return x


# 모델 초기화
model = SwinTransformerModel(num_classes=2)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)

# 손실 함수와 옵티마이저 설정
criterion = nn.CrossEntropyLoss()
optimizer = optim.AdamW(model.parameters(), lr=0.0001)

# 최적화된 학습 함수
def train_and_evaluate(model, train_loader, val_loader, criterion, optimizer, num_epochs, patience):
    global best_f1, best_loss, best_model_wts, early_stop_counter
    best_f1 = 0.0
    best_loss = float('inf')
    best_model_wts = None
    early_stop_counter = 0

    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        print(f"Epoch {epoch+1}/{num_epochs}, Loss: {running_loss/len(train_loader):.4f}")

        # Validation 단계에서 F1 Score 및 Loss 계산
        model.eval()
        val_labels = []
        val_preds = []
        val_running_loss = 0.0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)
                val_running_loss += loss.item()
                _, preds = torch.max(outputs, 1)
                val_labels.extend(labels.cpu().numpy())
                val_preds.extend(preds.cpu().numpy())

        # 평균 Validation 손실 계산
        val_loss = val_running_loss / len(val_loader)
        f1 = f1_score(val_labels, val_preds, average='weighted')
        print(f"Validation F1 Score: {f1:.4f}, Validation Loss: {val_loss:.4f}")

        # F1 Score가 더 높거나, F1 Score가 같으면서 Loss가 더 낮은 경우 최적 모델 저장
        if f1 > best_f1 or (f1 == best_f1 and val_loss < best_loss):
            best_f1 = f1
            best_loss = val_loss
            best_model_wts = model.state_dict()
            torch.save(best_model_wts, output_dir / 'best_model.pth')
            print("최적의 모델 가중치가 'best_model.pth'에 저장되었습니다.")
            early_stop_counter = 0  # 개선이 있으면 카운터 초기화
        else:
            early_stop_counter += 1
            print(f"Early Stopping Counter: {early_stop_counter}/{patience}")
            if early_stop_counter >= patience:
                print("조기 종료 조건 충족: 학습을 중지합니다.")
                break

    # 최적의 모델 가중치 로드
    model.load_state_dict(best_model_wts)
    return model

model = train_and_evaluate(model, train_loader, val_loader, criterion, optimizer, num_epochs=100, patience=10)

model.load_state_dict(torch.load(output_dir / 'best_model.pth', weights_only=True))
print("최적의 모델 가중치를 불러와 테스트를 시작합니다.")

# Test 데이터 예측
test_dataset = WeldDataset(answer_sample, test_images_dir, transform=transform, is_test=True)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)
test_preds = []

model.eval()
with torch.no_grad():
    for images, img_names in test_loader:
        images = images.to(device)
        outputs = model(images)
        _, preds = torch.max(outputs, 1)
        test_preds.extend(list(zip(img_names, preds.cpu().numpy())))

# 예측 결과를 answer_sample의 "bad" 열에 덮어쓰기
test_results = pd.DataFrame(test_preds, columns=['file_name', 'bad'])
test_results['bad'] = test_results['bad'].map({0: 0, 1: 1})

# answer_sample의 "bad" 열을 예측 결과로 업데이트
answer_sample.set_index('file_name', inplace=True)
answer_sample.update(test_results.set_index('file_name'))
answer_sample.reset_index(inplace=True)

# 결과 저장
submission_path = output_dir / "submission.csv"
answer_sample.to_csv(submission_path, index=False)
print(f"{submission_path}에 예측 결과를 저장했습니다.")
