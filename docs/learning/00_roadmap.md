# 학습 로드맵

> 목표: 이 프로젝트의 코드를 **읽는 것을 넘어 스스로 설명할 수 있게 되는 것.**
> 요구사항 3절이 요구하는 "스스로 설명할 수 있어야 하는 5가지"를 학습 문서와 코드에 1:1로 연결했다.

## 1. 학습 목표 ↔ 학습 문서 ↔ 코드

| # | 스스로 설명할 수 있어야 하는 것 | 학습 문서 | 실제 코드 | 실습 |
|---|---|---|---|---|
| 1 | NumPy 벡터 연산으로 반복문 없이 배열을 처리하는 방법 | [01_numpy_vectorization](01_numpy_vectorization.md) | `pipeline.py` → `add_image_features` | `practice_numpy_images.ipynb` (전체), `practice_basics.ipynb` 5절 |
| 2 | 이미지의 평균·표준편차를 수치 피처로 바꾸는 원리 | [01_numpy_vectorization](01_numpy_vectorization.md) | 〃 | 리포트 2절 |
| 3 | IQR 이상치 탐지 로직의 구현과 원리 | [03_iqr_outliers](03_iqr_outliers.md) | `iqr_bounds`, `detect_outliers`, `treat_outliers` | `practice_basics.ipynb` 3절, 리포트 4절 |
| 4 | RFM으로 고객 세분화 후 전략 제안 | [06_rfm](06_rfm.md) | `calculate_rfm`, `segment_customers` | `practice_basics.ipynb` 6절, 리포트 7절 |
| 5 | 분석 로직을 Class로 구조화하는 방법 | [07_oop_dataanalyzer](07_oop_dataanalyzer.md) | `DataAnalyzer` 전체 | `tests/test_pipeline.py` |

그 밖에 분석 전체를 받치는 기반 지식:

| 문서 | 내용 |
|---|---|
| [02_pandas_eda](02_pandas_eda.md) | EDA란 무엇인가, Pandas 기본기, 병합, GroupBy, 결측 대치 |
| [04_statistics_correlation](04_statistics_correlation.md) | 평균/중앙값/표준편차/사분위수/왜도, 상관계수, **상관의 함정(교란)** |
| [05_visualization](05_visualization.md) | 6가지 차트를 언제 쓰고 어떻게 읽는가 |
| [08_self_check](08_self_check.md) | **설명하기 연습 + 모범답안 + 퀴즈** (이해했는지 점검) |

## 2. 권장 학습 순서

```
02 Pandas·EDA ─► 04 통계·상관 ─► 01 NumPy ─► 03 IQR ─► 05 시각화 ─► 06 RFM ─► 07 OOP ─► 08 자기점검
   (기반)           (기반)        (핵심 1,2)   (핵심 3)               (핵심 4)    (핵심 5)
```

| 회차 | 읽을 문서 | 같이 할 것 | 소요(대략) |
|---|---|---|---|
| 1 | 02, 04 | `practice_basics.ipynb` 1~2절을 실행하며 읽기 | 1.5시간 |
| 2 | 01 | `practice_numpy_images.ipynb` 1~10절 순서대로 실행, 문서 속 예제를 손으로 계산 | 1.5시간 |
| 3 | 03, 05 | `practice_basics.ipynb` 3~4절, 리포트 4절 읽기 | 1.5시간 |
| 4 | 06 | `practice_basics.ipynb` 6절, 리포트 7절 읽기 | 1.5시간 |
| 5 | 07 | `src/pipeline.py`를 위에서 아래로 읽기, 테스트 실행 | 2시간 |
| 6 | 08 | 모범답안을 가리고 **소리 내어 설명**해 보기 | 1.5시간 |

## 3. 문서를 읽는 방법: 4단계 (읽기 → 실행 → 변형 → 설명)

1. **읽기**: 문서의 개념 설명을 읽는다. 모르는 용어는 표시만 하고 일단 넘어간다.
2. **실행**: 문서 속 코드를 노트북 셀에 그대로 붙여 실행한다. 출력이 문서와 같은지 확인한다.
3. **변형**: 숫자 하나를 바꿔서 결과가 어떻게 달라지는지 본다. *"이걸 바꾸면 뭐가 달라질까?"* 를 먼저 예측하고 실행한다. 예측이 틀린 곳이 아직 이해하지 못한 곳이다.
4. **설명**: 문서를 덮고 자기 말로 설명한다. 막히면 그 부분만 다시 읽는다.

> 이해했다는 느낌과 설명할 수 있다는 것은 다르다. **설명이 막히면 이해한 게 아니다.**

## 4. 프로젝트 파일 지도

```
src/pipeline.py          ← 핵심. 7번 문서와 함께 위에서 아래로 읽는다
src/plots.py             ← 차트 함수. 5번 문서와 함께 읽는다
notebooks/analysis_report.ipynb   ← 분석 결과와 해석. 파이프라인이 실제로 돌아가는 모습
notebooks/practice_basics.ipynb   ← 작은 데이터로 하는 연습장
notebooks/practice_numpy_images.ipynb ← NumPy·이미지 피처 전용 연습장
tests/test_pipeline.py   ← 손계산 값으로 검증. "정답이 무엇인지" 알려주는 문서이기도 하다
scripts/generate_dataset.py ← 데이터가 어떻게 만들어졌는지 (합성 데이터)
```

## 5. 모르는 게 생겼을 때
- 오류 메시지는 **마지막 줄**부터 읽는다 (예: `KeyError: 'price'` → 'price'라는 열이 없다는 뜻).
- 값이 의심스러우면 중간 결과를 `print(변수.shape)`, `변수.head()`, `변수.dtypes`로 찍어 본다.
- 코드를 바꿨는데 결과가 그대로면 노트북 커널을 재시작(Restart)하고 처음부터 다시 실행한다.
