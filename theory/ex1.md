1. Atomic feature와 compositional feature 정의
우선 원자적인 feature 10개를 정의하자.
\[
\mathcal A=\{a_1,a_2,\ldots,a_{10}\}.
\]

그리고 네가 제안한 조합을 그대로 사용해 보자.
Feature	원자 feature 구성
\(A\) (소)	2, 4, 6, 8, 10
\(B\)	3, 6, 9
\(C\)	5, 10
\(D\)	2, 5, 8
\(E=A\cup B\)	2, 3, 4, 6, 8, 9, 10
\(F=C\cup D\)	2, 5, 8, 10

여러 조합 feature가 동일한 원자를 공유하는 구조. 단일 tree가 아니라 compositional DAG에 해당해.
여기서 중요한 것은 \(A\)와 \(B\)는 서로 다른 concept이지만 원자 6을 공유하고, \(A\)와 \(D\)는 원자 2와 8을 공유한다는 점이야.

그래서 학습된 representation이 단순한 클러스터를 만드는지, 원자들의 공유 관계를 보존하는지, 상위 feature와 하위 feature를 가까이 배치하는지를 모두 분석할 수 있어.
2. True mixing function을 어떻게 만들 것인가?
각 feature tuple을 10차원 latent vector로 변환하자. 예를 들어 \(A=(2,4,6,8,10)\)이면
\[
u_A=(0,w_2,0,w_4,0,w_6,0,w_8,0,w_{10})
\]

이고, 활성화된 원자의 강도는 매 sample마다
\[
w_i\sim\operatorname{Unif}(0.7,1.3)
\]

에서 뽑는 거야.

그다음 고정된 random nonlinear mixing function을 사용해.
\[
\boxed{
X=f_{\mathrm{true}}(u)+\epsilon
}
\]

\[
f_{\mathrm{true}}(u)
=W_2\tanh(W_1u+b)
\]

\[
\epsilon\sim\mathcal N(0,0.04^2 I_{32}).
\]

Encoder는 섞인 관측 데이터만 받아서 3차원 representation을 출력해. 원자 feature의 정체나 조합 정보는 직접 주지 않아.
이렇게 하면 원자 feature와 조합 관계는 우리가 정확하게 알고 있지만, encoder는 그 구조를 모르는 상태에서 학습하게 돼.
3. InfoNCE의 positive pair를 두 가지로 구성
여기서 augmentation에 따라 결과가 크게 달라질 수 있어. 그래서 두 가지를 비교하는 게 좋겠어.
	실험 1	실험 2
Augmentation	Gaussian noise	Random feature masking + noise
Positive 1 예시	(2, 4, 6, 8, 10)	(2, 4, 6)
Positive 2 예시	(2, 4, 6, 8, 10)	(6, 8, 10)
학습 신호	동일 instance	동일 instance에서 파생된 부분

실험 1은 원자들의 조합 관계를 InfoNCE가 별도의 도움 없이 발견하는지 보는 것이고, 실험 2는 이미지의 random cropping처럼 부분과 전체의 관계가 학습에 반영되는지를 보는 거야.

두 실험 모두 동일한 일반 InfoNCE를 사용해.
\[
\mathcal L_{\mathrm{InfoNCE}}
=-\mathbb E\log
\frac{\exp(z_i^\top z_i^+/\tau)}
{\sum_{j=1}^B\exp(z_i^\top z_j^+/\tau)}.
\]

Representation은 \(z_i\in\mathbb R^3\)이며 L2 normalization을 적용해. 따라서 결과가 3차원 구면 위에 나타나고, 회전에 영향을 받지 않는 cosine similarity로 분석할 수 있어.