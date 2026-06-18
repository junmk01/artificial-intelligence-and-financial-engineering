# TinyGPT — 문자 단위 GPT 직접 구현하기

PyTorch로 처음부터 구현한 작은 GPT(Generative Pre-trained Transformer)입니다.
텍스트를 **글자(character) 단위**로 학습해, 다음 글자를 한 개씩 예측하며 문장을 생성합니다.

수업에서 제공된 단계별 노트북(bigram → MLP → self-attention → GPT)의 구조를 이해한 뒤,
최종 GPT 구조를 하나의 실행 가능한 스크립트로 정리·개선한 결과물입니다.

## 모델 구조

전체 흐름: `Data → Dataset → Model → Loss → Train → Sample`

```
입력 글자들
   │  token embedding (글자 → 벡터)  +  position embedding (위치 → 벡터)
   ▼
 Transformer Block × N
   ├─ Multi-Head Masked Self-Attention   (각 위치가 '앞 글자들'을 참조)
   ├─ FeedForward                         (각 위치가 모은 정보를 가공)
   └─ Residual connection + LayerNorm     (깊게 쌓아도 안정적으로 학습)
   ▼
 LayerNorm → Linear (lm_head)
   ▼
 각 위치의 다음 글자 확률
```

핵심 구성 요소:

| 구성 | 역할 |
|------|------|
| **Token / Position Embedding** | 글자의 *내용*과 *위치*를 각각 벡터로 표현해 더함 |
| **Masked Self-Attention** | 각 위치가 자기보다 앞쪽 글자들만 참조 (causal mask로 미래 차단) |
| **Multi-Head** | 여러 head가 서로 다른 관점으로 문맥을 동시에 파악 |
| **FeedForward** | 끌어모은 정보를 각 위치별로 비선형 변환 |
| **Residual + LayerNorm** | 층을 깊게 쌓아도 학습이 안정되도록 |

## 실행 방법

### 1. 환경

```bash
pip install torch
```

GPU(CUDA)가 있으면 자동으로 사용합니다. 없으면 CPU로 동작합니다(느림).
긴 학습은 **Google Colab의 무료 GPU** 사용을 권장합니다.

### 2. 데이터 준비

학습할 `.txt` 파일을 같은 폴더에 두고, `tiny_gpt.py` 상단의 `DATA_FILE` 값을 그 파일명으로 설정합니다.

```python
DATA_FILE = "input.txt"   # 원하는 텍스트 파일명으로 변경
```

`DATA_FILE = "input.txt"`로 두고 파일이 없으면, tiny shakespeare 데이터셋을 자동으로 내려받습니다.

> ⚠️ 저작권이 있는 텍스트로 학습할 경우, 그 텍스트 파일과 생성 결과는 공개 저장소에 올리지 마세요.

### 3. 학습 & 생성

```bash
python tiny_gpt.py
```

- 학습 로그로 `train` / `val` loss가 출력됩니다.
- 학습이 끝나면 생성된 텍스트가 콘솔에 출력되고 `sample_output.txt`로도 저장됩니다.

빠른 테스트는 환경변수로 학습량을 줄일 수 있습니다:

```bash
EPOCHS=2 STEPS=20 python tiny_gpt.py
```

## 하이퍼파라미터

`tiny_gpt.py` 상단에서 조절합니다.

| 변수 | 의미 | 기본값 |
|------|------|--------|
| `block_size` | 한 번에 보는 문맥 길이(글자 수, T) | 64 |
| `batch_size` | 한 번에 처리하는 샘플 수(B) | 64 |
| `emb_dim` | 글자 하나를 표현하는 벡터 차원(C) | 128 |
| `num_heads` | 어텐션 head 개수 | 4 |
| `num_layers` | Transformer Block 층 수 | 4 |
| `dropout` | 과적합 방지 비율 | 0.1 |
| `lr` | 학습률 | 3e-4 |

생성 시 옵션:

| 옵션 | 의미 |
|------|------|
| `max_new_tokens` | 생성할 글자 수 |
| `temperature` | 낮을수록 안정적·반복적, 높을수록 창의적·무작위 |
| `top_k` | 확률 상위 k개 후보만 사용해 이상한 글자 억제 |

## 결과와 한계

- 글자 단위만 학습했음에도 **철자, 띄어쓰기, 문장부호, 대화 형식(따옴표·줄바꿈)** 등을
  스스로 익혀 그럴듯한 형태의 텍스트를 생성합니다.
- 다만 **의미적 일관성**은 부족합니다. 이는 언어의 난이도 문제가 아니라
  **모델 크기(수십만 파라미터)와 데이터 양의 한계** 때문입니다.
  실제 대규모 언어모델은 이보다 수백만 배 큰 규모로 학습됩니다.
- 개선 방향: 모델/데이터 규모 확대, 더 긴 학습, **단어(subword) 단위 토크나이저** 도입 등.

## 파일 구성

```
tiny_gpt.py        # 모델 정의 + 학습 + 생성 (메인)
README.md          # 이 문서
```

## 참고

- Andrej Karpathy, *makemore* / *nanoGPT*
- Vaswani et al., *Attention Is All You Need* (2017)
