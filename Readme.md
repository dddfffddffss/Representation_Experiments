# Feature merge & decomposition Experiments

합성 데이터로 contrastive encoder의 표현 구조를 보는 실험 모음이다. 원자 feature와 그 조합을 정해 두고, 고정된 비선형 mixer로 섞은 관측만 encoder에 준 뒤, 학습된 3D·4D 구면 표현을 정답 구조와 비교한다.

## 실험

| | 질문 | 핵심 결과 |
|---|---|---|
| ex1 | 원자를 공유하는 조합 feature의 관계가 InfoNCE 표현에 남는가? positive 구성이 이를 바꾸는가? | 노이즈 positive는 공유 구조를 지운다(정답 구조와의 상관 0.32). 원자 마스킹 positive는 이를 보존한다(0.89). |
| ex2 | 동물과 배경이 편향되게 함께 나올 때 둘을 따로 표현하는가? (InfoNCE, LocRL, 배경 oracle) | 편향이 없어도 교차 배경 동물 정확도는 최고 0.61(우연 0.33)이다. 편향은 shortcut을 더하고, 중간 scale의 LocRL은 반대 배치(0.02)를 만든다. |

설정, 지표, 해석은 [theory/experiments.md](theory/experiments.md)에 있다.

## 결과 예시: 3D로 임베딩된 표현

### ex1: positive 구성에 따라 달라지는 feature 배치

![ex1 3D 임베딩: 노이즈 positive와 원자 마스킹 positive](docs/ex1_embedding.png)

- 노이즈 positive(왼쪽)는 6개 feature를 구면에 고르게 흩어 놓는다. 서로 정반대인 세 쌍, 즉 정팔면체에 가까운 배치다. E가 A를 포함하는데도 두 중심은 멀다.
- 원자 마스킹 positive(오른쪽)는 원자를 많이 공유하는 feature끼리 모은다. D와 F(F = C∪D)는 거의 겹치고, 공유가 없는 B와 C는 멀어진다.

### ex2: 동물과 배경이 분리되는가

![ex2 3D 임베딩: InfoNCE p=0.5, InfoNCE p=0.95, LocRL t=D̄/2 p=0.5](docs/ex2_embedding.png)

세로축은 배경 방향(사막이 위)이다. 선은 같은 동물을 초원에서 사막으로 바꿔 가며 넣은 입력의 궤적이다. 분리된 표현이라면 세 동물의 선이 나란히 세로로 뻗어야 한다.

- 편향이 없는 InfoNCE(왼쪽)에서도 선들이 제각각 휘어 있다.
- 편향 p = 0.95(가운데)에서는 드문 소수 조합(소·사막, 말·초원, 양·사막)이 거의 한 점으로 뭉치고(응집도 0.95–1.00), 흔한 다수 조합은 넓게 퍼진다(0.63–0.72). 흔한 조합은 배치 안에 같은 조합의 negative가 많아, 그 안의 강도 차이까지 서로 밀어내기 때문으로 보인다.
- 중간 scale의 LocRL(오른쪽)에서는 같은 동물의 두 배경이 구의 반대편으로 가고, 선들이 서로 엇갈린다.

그림은 seed 0 한 run이다. 그래서 제목의 수치가 위 표의 seed 평균과 조금 다르다. 다시 그리려면 `python docs/make_readme_figures.py`를 실행한다.

## 구조

```
ex1/ex1_sphere.py              실험 1 (결과: ex1/results/)
ex2/ex2_animal_background.py   실험 2 학습·평가
ex2/ex2_report.py              요약표, 그림, 3D/4D 뷰어 생성
ex2/viewer_template.html       뷰어 템플릿
theory/experiments.md          실험 노트
docs/make_readme_figures.py    이 Readme의 예시 그림 (저장된 결과에서 생성)
```

## 실행

Python 3.11, PyTorch 2.4, scikit-learn, matplotlib. GPU 없이 CPU에서 돈다.

```bash
python ex1/ex1_sphere.py
cd ex2 && python ex2_animal_background.py --workers 32
```

ex2 결과는 `ex2/results/`에 저장된다. 요약표 `summary.md`, 그림 `ex2_spheres.png`·`ex2_sweep.png`, 브라우저로 여는 단일 파일 뷰어 `ex2_viewer.html`이 생긴다.

## 참조할만한 논문

https://transformer-circuits.pub/2022/toy_model/index.html?utm_source=chatgpt.com

https://arxiv.org/abs/2106.04619
