
"""Create the portfolio illustrations. Inputs are fixed schematic labels."""
import argparse
from functools import lru_cache
from math import exp, sqrt
from statistics import NormalDist
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

W = 1100
S = 2
INK = "#192c43"
MUTED = "#41566e"
EDGE = "#bbcbd8"
BLUE = "#245e94"
TEAL = "#096b5f"
WARM = "#a34c1b"
PAPER = "#ffffff"


class Figure:
    def __init__(self, fonts, height, title, subtitle):
        self.fonts = fonts
        self.image = Image.new("RGB", (W*S,height*S),PAPER)
        self.pen = ImageDraw.Draw(self.image)
        self.box(1,1,W-2,height-2,PAPER,EDGE)
        self.text(42,44,title,30,True)
        self.text(42,86,subtitle,20,color=MUTED)

    @lru_cache
    def font(self, size, bold):
        return ImageFont.truetype(self.fonts[int(bold)],size*S)

    def text(self,x,y,label,size=22,bold=False,color=INK,anchor="lm"):
        self.pen.text((x*S,y*S),label,font=self.font(size,bold),anchor=anchor,fill=color)

    def box(self,x,y,x2,y2,fill,edge=None):
        self.pen.rectangle((x*S,y*S,x2*S,y2*S),fill=fill,outline=edge,width=S)

    def line(self, points, color=MUTED, width=2):
        self.pen.line([(x*S,y*S) for x,y in points],fill=color,width=width*S)

    def arrow(self, x, y):
        self.line([(x-10,y),(x+10,y)])
        self.line([(x+3,y-6),(x+10,y),(x+3,y+6)])

    def save(self, name):
        self.image.save(name,optimize=True)


def pipeline(fonts, title, steps, footer):
    f=Figure(fonts,321,title,"처리 흐름 · 알고리즘 설명용")
    width=(1016-(len(steps)-1)*30)//len(steps)
    for i,(head, label) in enumerate(steps):
        x=42+i*(width+30)
        f.box(x,125,x+width,244,"#edf4fa",EDGE)
        f.box(x,125,x+width,130,TEAL if i==len(steps)-1 else BLUE)
        f.text(x+width/2,164,head,21,True,anchor="mm")
        f.text(x+width/2,208,label,17,anchor="mm")
        if i<len(steps)-1:
            f.arrow(x+width+15,185)
    f.text(42,282,footer,19,color=MUTED)
    return f


def architecture(fonts):
    f=Figure(fonts,699,"중급 · Conv1D-LSTM Autoencoder 구조","저장 모델 설정과 제출 코드 기준 · 배치 축 생략")
    columns=[
        (42,BLUE,"Encoder",[("입력","(1, 32)"),("Conv1D · 32 / k=4","(1, 32)"),("Dense · 8","(1, 8)"),("LSTM · 4","(4,)")]),
        (395,TEAL,"Bottleneck",[("Dense · 4","(4,)"),("RepeatVector · 1","(1, 4)")]),
        (748,BLUE,"Decoder",[("Dense · 4","(1, 4)"),("LSTM · 4","(1, 4)"),("Dense · 8","(1, 8)"),("Conv1D · 32 / k=4","(1, 32)"),("TimeDistributed Dense · 32","(1, 32)")]),
    ]
    for x,color,title,layers in columns:
        f.box(x,126,x+308,178,color)
        f.text(x+154,151,title,25,True,PAPER,"mm")
        for i,(name,shape) in enumerate(layers):
            y=195+i*82
            f.box(x,y,x+308,y+64,"#edf4fa",EDGE)
            f.text(x+154,y+20,name,19,True,anchor="mm")
            f.text(x+154,y+45,shape,18,color=MUTED,anchor="mm")
            if i<len(layers)-1:
                f.line([(x+154,y+64),(x+154,y+82)],EDGE)
    for x in (372,725):
        f.arrow(x,152)
    f.text(42,626,"Conv1D는 same 패딩을 사용한다. Encoder LSTM은 벡터를, Decoder LSTM은 시퀀스를 출력한다.",19)
    f.text(42,657,"입력은 시점 1개 × 특성 32개이며, 출력은 같은 차원의 재구성값이다.",19,color=MUTED)
    return f


def anomaly(fonts):
    f=Figure(fonts,470,"중급 · 재구성 오차와 이상 시점 판정","이상 탐지 원리 설명용 개념도 · 실제 실험 데이터의 분포가 아님")
    floor=350
    split=783
    f.box(128,147,split,floor,"#eaf4f3")
    f.box(split,147,990,floor,"#fff0e5")
    center = 390
    sigma = (split-center)/NormalDist().inv_cdf(0.9954)
    points=[(x,floor-154*exp(-((x-center)/(sqrt(2)*sigma))**2)) for x in range(129,991,3)]
    f.line(points,BLUE,3)
    f.line([(128,147),(128,floor),(990,floor)])
    f.line([(split,147),(split,floor)],WARM,3)
    f.text(split,124,"99.54 백분위수",22,True,WARM,anchor="mm")
    f.text(355,377,"임계값 이하 · 정상",21,True,TEAL,anchor="mm")
    f.text(897,377,"임계값 초과 · 이상",21,True,WARM,anchor="mm")
    f.text(42,143,"빈도",18,color=MUTED)
    f.text(990,423,"재구성 오차 →",20,color=MUTED,anchor="rm")
    return f


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--font",required=True,help="Korean-capable TrueType font")
    p.add_argument("--bold-font",help="Optional bold face")
    p.add_argument("--out",type=Path,default=Path(__file__).resolve().parents[1]/"figures")
    args=p.parse_args()
    fonts=(args.font,args.bold_font or args.font)
    args.out.mkdir(parents=True,exist_ok=True)
    figures={
        "task1_pipeline.png":pipeline(fonts,"초급 · 아크용접 불량 이미지 분류",[
            ("용접 이미지","RGB 입력"),("데이터 증강","학습 이미지에 적용"),("크기·정규화","224×224"),
            ("Swin Base","사전학습 후 미세조정"),("이진 분류","Good / Bad"),
        ],"테스트 이미지에는 증강 없이 같은 크기 조정과 정규화를 적용한다."),
        "task2_pipeline.png":pipeline(fonts,"중급 · 부품 가공 공정 이상 탐지",[
            ("공정 기록","5분 단위 집계"),("전처리","시간·보간·정규화"),("오토인코더","Conv1D-LSTM"),
            ("재구성 오차","시점별 MSE"),("임계값","99.54 백분위수"),("이상 판정","정상 / 이상"),
        ],"입력을 복원한 뒤 시점별 오차가 임계값을 넘는지 비교한다."),
        "autoencoder_architecture.png":architecture(fonts),
        "anomaly_detection.png":anomaly(fonts),
    }
    for name,figure in figures.items():
        figure.save(args.out/name)


if __name__=="__main__":
    main()
