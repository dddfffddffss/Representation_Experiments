# Representation Experiments

합성 데이터로 contrastive encoder의 표현 구조를 보는 실험 모음이다. 원자 feature와 그 조합을 정해 두고, 고정된 비선형 mixer로 섞은 관측만 encoder에 준 뒤, 학습된 3D·4D 구면 표현을 정답 구조와 비교한다.

## 실험

| | 질문 | 핵심 결과 |
|---|---|---|
| ex1 | 원자를 공유하는 조합 feature의 관계가 InfoNCE 표현에 남는가? positive 구성이 이를 바꾸는가? | 노이즈 positive는 공유 구조를 지운다(정답 구조와의 상관 0.32). 원자 마스킹 positive는 이를 보존한다(0.89). |
| ex2 | 동물과 배경이 편향되게 함께 나올 때 둘을 따로 표현하는가? (InfoNCE, LocRL, 배경 oracle) | 편향이 없어도 교차 배경 동물 정확도는 최고 0.61(우연 0.33)이다. 편향은 shortcut을 더하고, 중간 scale의 LocRL은 반대 배치(0.02)를 만든다. |

설정, 지표, 해석은 [theory/experiments.md](theory/experiments.md)에 있다.

## 구조

```
ex1/ex1_sphere.py              실험 1 (결과: ex1/results/)
ex2/ex2_animal_background.py   실험 2 학습·평가
ex2/ex2_report.py              요약표, 그림, 3D/4D 뷰어 생성
ex2/viewer_template.html       뷰어 템플릿
theory/experiments.md          실험 노트
```

## 실행

Python 3.11, PyTorch 2.4, scikit-learn, matplotlib. GPU 없이 CPU에서 돈다.

```bash
python ex1/ex1_sphere.py
cd ex2 && python ex2_animal_background.py --workers 32
```

ex2 결과는 `ex2/results/`에 저장된다. 요약표 `summary.md`, 그림 `ex2_spheres.png`·`ex2_sweep.png`, 브라우저로 여는 단일 파일 뷰어 `ex2_viewer.html`이 생긴다.
