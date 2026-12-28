# 07. 객체 지향(OOP)과 `DataAnalyzer` 설계

> 이 문서의 목표 (학습 목표 5)
> - 클래스, 객체, 속성, 메서드, `self`, `__init__`을 설명한다.
> - **왜 절차 지향 스크립트 대신 클래스로 만들었는지** 장점을 구체적으로 말한다.
> - `DataAnalyzer`의 상태(속성)와 메서드의 흐름, 호출 순서의 의존성을 설명한다.
> - `src/pipeline.py`를 위에서 아래로 읽고 새 기능을 추가하는 방법을 안다.

---

## 1. 클래스 기초

### 비유
- **클래스(class)** = 설계도 (붕어빵 틀)
- **객체/인스턴스(instance)** = 설계도로 만든 실물 (붕어빵)
- 같은 틀로 여러 개를 만들 수 있고, 각 붕어빵은 **자기만의 속(상태)** 을 가진다.

```python
class Counter:
    def __init__(self, start=0):      # 객체가 만들어질 때 한 번 실행되는 초기화 함수
        self.value = start            # 속성(attribute): 객체가 기억하는 값

    def add(self, n):                 # 메서드(method): 객체가 할 수 있는 동작
        self.value += n
        return self.value

a = Counter()         # 객체 생성. __init__ 실행됨
b = Counter(100)
a.add(5)              # 5
b.add(5)              # 105   ← a와 b는 서로 별개의 상태를 가진다
```

| 용어 | 뜻 | 위 예 |
|---|---|---|
| 클래스 | 객체의 설계도 | `Counter` |
| 객체(인스턴스) | 클래스로 만든 실물 | `a`, `b` |
| **속성(attribute)** | 객체가 가진 데이터 | `self.value` |
| **메서드(method)** | 클래스 안에 정의한 함수 | `add` |
| **`self`** | "지금 이 객체 자신" | 메서드의 첫 번째 인자 |
| `__init__` | 생성 시 호출되는 초기화 메서드 | |

### `self`가 헷갈릴 때
`a.add(5)`를 부르면 파이썬이 `Counter.add(a, 5)`로 처리한다. 즉 **`a`가 `self`로 전달된다.** 그래서 메서드 안에서 `self.value`는 "`a`의 value"가 된다. 호출할 때 `self`를 직접 쓰지는 않지만 **정의할 때는 반드시 첫 인자로 적는다.** (빠뜨리면 `TypeError: takes 1 positional argument but 2 were given`.)

---

## 2. 왜 클래스로 만드는가

### 절차 지향 스크립트의 문제
```python
# analysis.py (절차 지향)
df = pd.read_csv("data.csv")
df["name_len"] = df["name"].str.len()
q1 = df["price"].quantile(0.25)
...
# 수십~수백 줄이 위에서 아래로 쭉 이어진다
```
- 일부만 다시 쓰기 어렵다 (복사-붙여넣기).
- 임계값을 바꿔 실험하려면 코드를 직접 고쳐야 한다.
- 어떤 데이터가 어디서 바뀌는지 추적하기 어렵다.
- 테스트하기 어렵다.

### 클래스의 장점 (이 프로젝트에서 실제로 얻은 것)

| 장점 | 이 프로젝트의 예 |
|---|---|
| **상태를 한곳에 모은다** | `self.df`, `self.product_images`, `self.rfm`을 모든 메서드가 공유. 메서드마다 df를 인자로 넘기고 돌려받을 필요가 없다 |
| **단계를 이름 붙인 메서드로 분리** | `load_data → handle_missing_values → detect_outliers → calculate_rfm`. 파이프라인의 흐름이 메서드 이름으로 읽힌다 |
| **파라미터를 인자로** | `detect_outliers("price", threshold=3.0)`처럼 실험이 쉽다 (요구사항: "주요 파라미터는 메서드 인자로") |
| **재사용** | 같은 클래스에 다른 CSV 경로만 주면 다른 데이터에도 쓴다 |
| **테스트 가능** | 작은 가짜 데이터로 메서드 단위 검증 (`tests/test_pipeline.py`) |
| **안전장치를 한곳에** | `_require_loaded()`가 "load_data()를 먼저 하세요"를 모든 메서드에 일관되게 적용 |

---

## 3. `DataAnalyzer` 구조 한눈에 보기

```
DataAnalyzer
 ├─ 생성자 __init__(products_path, orders_path, image_shape)
 │
 ├─ [상태 / 속성]
 │    df               분석용 표 (주문 라인 단위, 메서드가 열을 계속 추가)
 │    df_raw           load 직후 원본 복사본 (처리 전/후 비교용)
 │    product_images   이미지 배열 (상품 수, H, W, C)
 │    product_features 상품별 img_mean, img_std
 │    outlier_bounds   {열 이름: (하한, 상한)}
 │    rfm              고객별 RFM 표
 │    ref_date         RFM 기준일
 │
 ├─ [1 로드]     load_data
 ├─ [2 피처]     add_text_features, add_image_features
 ├─ [3 결측]     missing_report, handle_missing_values
 ├─ [4 이상치]   iqr_bounds(static), detect_outliers, treat_outliers
 ├─ [5 금액]     add_amount
 ├─ [6 통계]     summary_stats, correlation, monthly_sales
 ├─ [7 RFM]      calculate_rfm, segment_customers, segment_summary
 └─ [편의]       run_pipeline (전체를 한 번에)
```

### 생성자: 설정만 저장하고 일은 하지 않는다
```python
def __init__(self, products_path, orders_path, image_shape=(16, 16, 3)):
    self.products_path = products_path
    self.orders_path = orders_path
    self.image_shape = tuple(image_shape)
    self.df = None                      # 아직 로드 전
    ...
```
`__init__`은 **경로와 설정만 기억**하고, 파일 읽기는 `load_data()`로 분리했다.
- 객체를 만들자마자 무거운 일을 하지 않아서, 경로를 확인하거나 설정을 바꾼 뒤에 로드할 수 있다.
- 요구사항 예시(`self.df = None; self.data_path = ...`)와 같은 패턴이다.

### 타입 힌트
```python
def load_data(self) -> pd.DataFrame:
def detect_outliers(self, column: str, threshold: float = 1.5) -> pd.DataFrame:
self.df: Optional[pd.DataFrame] = None
```
`: str`, `-> pd.DataFrame`은 **"이 자리에 이런 타입이 온다"는 설명**이다. 실행에는 영향이 없지만 코드를 읽는 사람에게 큰 도움이 된다. `Optional[X]`는 "X 또는 None". (`str | None` 같은 새 문법은 Python 3.10 이상이라 3.8 호환을 위해 `typing.Optional`을 썼다.)

---

## 4. 메서드별 입력·출력·부수효과

**부수효과** = 메서드가 객체의 상태(`self.df` 등)를 바꾸는 것.

| 메서드 | 읽는 것 | **바꾸는 것(부수효과)** | 돌려주는 것 |
|---|---|---|---|
| `load_data` | CSV | `df`, `df_raw`, `product_images` 생성 | `df` |
| `add_text_features` | `product_name` | `df`에 `name_len`, `word_cnt` 열 추가 | `df` |
| `add_image_features` | `product_images` | `df`에 `img_mean`, `img_std`, `product_features` | `df` |
| `missing_report` | `df` | 없음 | 결측 현황 표 |
| `handle_missing_values` | `df` | **`df`의 결측을 채움** | 처리 기록 표 |
| `iqr_bounds` (static) | 인자만 | 없음 | (하한, 상한) |
| `detect_outliers` | `df` | `outlier_bounds` 저장 | 이상치 행들 |
| `treat_outliers` | `df` | `df`에 `{열}_clean` 추가 | 처리된 Series |
| `add_amount` | `price`, `quantity` | `df`에 `amount` 추가 | `df` |
| `summary_stats` / `correlation` / `monthly_sales` | `df` | 없음 | 통계표 |
| `calculate_rfm` | `df` | `rfm`, `ref_date` 생성 | `rfm` |
| `segment_customers` | `rfm` | `rfm`에 `segment` 열 추가 | `rfm` |
| `segment_summary` | `rfm` | 없음 | 세그먼트 요약표 |

### 설계 원칙: 읽기 전용과 변경을 구분한다
- **통계·요약 메서드**(`summary_stats` 등)는 상태를 바꾸지 않는다 → 몇 번 불러도 안전.
- **처리 메서드**는 `self.df`를 직접 고친다 → 순서가 중요하다.
- 처리 전 원본은 `df_raw`에 복사해 두어 **전/후 비교**가 가능하다.

### 정적 메서드 `@staticmethod`
```python
@staticmethod
def iqr_bounds(series, threshold=1.5):    # self가 없다
```
이 함수는 `self.df` 같은 객체의 상태를 **전혀 쓰지 않는다.** 입력(series)만으로 결과가 정해진다. 이런 함수에 `@staticmethod`를 붙이면 `self` 없이 클래스에 속한 도구 함수로 둘 수 있고, **객체를 만들지 않고도** 쓸 수 있다.
```python
DataAnalyzer.iqr_bounds(pd.Series([10,12,13,14,15,16,18,20,100]))   # (5.5, 25.5)
```
`_percentile_score`도 같은 이유로 static이다. 이름 앞의 **밑줄 `_`** 은 "클래스 내부에서만 쓰는 도우미"라는 파이썬 관례다.

---

## 5. 호출 순서와 의존성

```
load_data
   │
   ├─► add_text_features
   ├─► add_image_features
   │
   ├─► handle_missing_values ──┐ (price 결측을 먼저 채워야)
   │                           ▼
   ├─► treat_outliers      add_amount ──► calculate_rfm ──► segment_customers ──► segment_summary
   │      (price_clean)    (amount)         (rfm)             (segment)
   │
   └─► detect_outliers / summary_stats / correlation / monthly_sales  (언제든 읽기 전용)
```

### 순서가 중요한 이유 (그리고 안전장치)
| 순서 | 이유 | 코드의 방어 |
|---|---|---|
| `load_data`가 가장 먼저 | 모든 것이 `self.df`에 의존 | `_require_loaded()` → `RuntimeError("먼저 load_data()를 호출하세요.")` |
| 결측 대치 → `add_amount` | `price`가 NaN이면 `amount`도 NaN, 매출이 조용히 줄어듦 | `add_amount`가 결측이 남아 있으면 `ValueError`로 **막는다** |
| `add_amount` → `calculate_rfm` | RFM의 Monetary가 `amount` 필요 | `calculate_rfm`이 `amount` 열이 없으면 `ValueError` |
| `calculate_rfm` → `segment_customers` | 점수가 있어야 분류 | `RuntimeError("먼저 calculate_rfm()을 호출하세요.")` |

> **좋은 설계는 잘못된 사용을 "조용히 틀린 값"이 아니라 "큰 소리로 에러"로 알려 준다.** 순서를 어기면 이유와 해결 방법이 적힌 에러가 난다.

```python
def add_amount(self, price_col="price", qty_col="quantity", out_col="amount"):
    df = self._require_loaded()
    if df[price_col].isna().any():
        raise ValueError("{}에 결측치가 있습니다. handle_missing_values()를 먼저 실행하세요.".format(price_col))
    df[out_col] = df[price_col] * df[qty_col]
    return df
```

### `run_pipeline`: 전체를 한 번에
```python
def run_pipeline(self, missing_strategy="group_median", group_col="category", outlier_threshold=1.5):
    self.load_data()
    self.add_text_features()
    self.add_image_features()
    self.handle_missing_values(strategy=missing_strategy, group_col=group_col)
    self.treat_outliers("price", threshold=outlier_threshold)
    self.add_amount()
    self.calculate_rfm()
    self.segment_customers()
    return self.df
```
개별 메서드를 **조합한 레시피**일 뿐 새로운 로직이 없다. 단계별로 결과를 보고 싶으면 메서드를 하나씩 부르고(리포트가 이 방식), 빠르게 전체 결과가 필요하면 `run_pipeline()`을 부른다.

---

## 6. 요구사항과 코드의 대응

| 요구사항 | 구현 |
|---|---|
| `DataAnalyzer` 클래스 | `class DataAnalyzer` |
| 필수 메서드 `load_data`, `handle_missing_values`, `detect_outliers`, `calculate_rfm` | 모두 구현 |
| 이상치 임계값을 **인자**로 | `detect_outliers(column, threshold=1.5)` |
| 결측 대치 전략을 **인자**로 | `handle_missing_values(strategy=..., group_col=..., columns=...)` |
| 요구사항 예시 시그니처 `calculate_rfm(customer_col, date_col, amount_col)` | 같은 인자 + 선택 인자(`order_col`, `ref_date`, `n_bins`)를 **뒤에 기본값과 함께** 추가해 호환 |
| 전처리·피처 엔지니어링·요약 통계를 수행 | 위 표의 메서드들 |
| 절차 지향 스크립트가 아닌 OOP | 클래스 + 상태 + 메서드 |

> 요구사항 예시의 `handle_missing_values(self, strategy='group_mean', group_col=None)`처럼 **열 인자가 없는** 형태도 지원한다: `columns`를 생략하면 결측이 있는 모든 수치형 열을 처리한다.

---

## 7. 기능 추가하기 (연습)

### 예 1. 새로운 결측 대치 전략 추가
`handle_missing_values`의 `valid` 집합과 분기에 전략을 하나 더 넣으면 된다. (예: `"constant"`로 0 채우기를 추가하려면 `valid`에 이름을 넣고 `fill`을 상수로 정의.)
**꼭 함께 할 것:** `tests/test_pipeline.py`에 테스트를 추가한다.

### 예 2. 카테고리별 IQR 이상치 탐지
```python
def detect_outliers_by_group(self, column, group_col, threshold=1.5):
    df = self._require_loaded()
    parts = []
    for name, g in df.groupby(group_col):           # 그룹 수가 적으니 반복문이 허용된다
        lower, upper = self.iqr_bounds(g[column], threshold)
        parts.append(g[(g[column] < lower) | (g[column] > upper)])
    return pd.concat(parts)
```
03번 문서에서 지적한 한계("Electronics가 통째로 이상치로 잡힘")를 확인하는 확장이다. 이 프로젝트 데이터에 실제로 적용하면 **407행**이 나오고 Electronics 46, Sports 138, Fashion 116, Books 88, Beauty 15, Home 4로 분포가 달라진다 (전체 기준은 355행, Electronics 254). 기존 `iqr_bounds`를 **재사용**한다는 점이 클래스 설계의 이점이다.

---

## 8. 테스트: 코드가 맞다는 증거

`tests/test_pipeline.py`는 **손으로 계산한 정답**과 코드 결과를 비교한다 (표준 라이브러리 `unittest`).

| 테스트 | 검증 내용 |
|---|---|
| `test_iqr_bounds_hand_calculation` | `[10,...,100]`에서 하한 5.5, 상한 25.5 |
| `test_image_features_match_loop_result` | 벡터 연산 결과 = 반복문 결과 (반복문은 **검증용으로만**) |
| `test_rfm_values_by_hand` | 고객 10의 R=31, F=2, M=220 등 손계산 값 |
| `test_recency_score_is_reversed` | 가장 최근 고객이 가장 높은 R 점수 |
| `test_add_amount_requires_imputation` | 결측이 있으면 `ValueError` |
| `test_no_banned_imports` | 금지 라이브러리(sklearn, PIL, cv2 등)가 import 되지 않았는지 |

```
python -m unittest discover -s tests -v      # 17개 테스트 실행
```

### 테스트 데이터를 작게 만드는 이유
```python
products = pd.DataFrame({"product_id": [1,2,3,4], ..., "price": [100.0, np.nan, 10.0, 1000.0], ...})
```
상품 4개, 이미지 2×2. **손으로 정답을 계산할 수 있는 크기**여야 코드의 정답을 신뢰할 수 있다. 4,510행 데이터로는 손계산이 불가능하다.

---

## 9. 자주 하는 실수

| 실수 | 증상 | 설명 |
|---|---|---|
| 메서드 정의에서 `self` 누락 | `TypeError: ... takes 0 positional arguments but 1 was given` | 첫 인자는 항상 `self` |
| 속성을 `self.` 없이 사용 | `NameError` | `df`가 아니라 `self.df` |
| `load_data()` 없이 다른 메서드 호출 | `RuntimeError` | 안내 메시지대로 먼저 호출 |
| **같은 셀을 두 번 실행** | 결과가 달라 보임 | 처리 메서드는 `self.df`를 직접 바꾼다. `handle_missing_values`, `add_text_features` 등은 다시 실행해도 결과가 같지만(멱등), 처음부터 다시 하려면 **`load_data()`부터** 실행한다 (새 `df`로 초기화됨) |
| 노트북에서 `src`를 수정했는데 반영 안 됨 | 옛 동작 | **커널 재시작** (이미 import된 모듈은 다시 읽지 않는다) |
| `df = analyzer.df`로 받고 복사했다고 착각 | 원본이 바뀜 | 같은 객체를 가리킨다. 복사본이 필요하면 `.copy()` (그래서 `df_raw`가 따로 있다) |

---

## 10. 확인 문제

1. 클래스와 객체의 차이를 붕어빵 비유로 설명해 보자.
2. `self`는 무엇이고 메서드를 호출할 때 왜 직접 안 넘기는가?
3. `__init__`에서 파일을 읽지 않고 `load_data()`로 분리한 이유는?
4. `iqr_bounds`가 `@staticmethod`인 이유는?
5. `add_amount()`가 결측이 있을 때 에러를 내도록 한 이유는? 에러를 내지 않으면 무슨 일이 생기는가?
6. 절차 지향 스크립트 대비 클래스 구조의 장점 세 가지를 이 프로젝트의 예로 들어 보자.
7. "카테고리별 IQR 탐지"를 추가한다면 기존 코드의 무엇을 재사용하는가?

<details>
<summary>정답 보기</summary>

1. 클래스는 붕어빵 틀(설계도), 객체는 그 틀로 만든 붕어빵. 같은 틀로 여러 개를 만들고 각자 다른 속(상태)을 가진다.
2. `self`는 메서드를 호출한 그 객체 자신이다. `a.add(5)`는 파이썬이 `Counter.add(a, 5)`로 바꿔 `a`를 자동으로 첫 인자로 넘긴다.
3. 객체 생성 시 무거운 일을 하지 않고, 경로 확인이나 설정 변경 후 원하는 시점에 로드할 수 있게 하려고. 단계가 분리되어 있어 테스트하기도 쉽다.
4. 객체의 상태(`self`)를 전혀 쓰지 않고 입력만으로 결과가 정해지기 때문에. 객체 없이도 호출할 수 있다.
5. `price`가 NaN이면 `amount`도 NaN이 되어 합계에서 조용히 빠지고 **매출과 RFM이 틀린 채로 에러 없이** 진행된다. 큰 소리로 에러를 내서 순서를 지키게 한다.
6. 예: 상태(`df`)를 메서드들이 공유 / 파라미터를 인자로 받아 실험이 쉬움 / 작은 데이터로 단위 테스트 가능 / 순서 오류에 대한 안전장치를 한곳에서 관리.
7. `iqr_bounds`(경계 계산)와 `_require_loaded`. 그룹별로 나눠서 같은 함수를 반복 호출하면 된다.
</details>
