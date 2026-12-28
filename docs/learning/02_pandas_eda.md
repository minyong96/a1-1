# 02. EDA와 Pandas 기초

> 이 문서의 목표
> - EDA가 무엇이고 왜 모델링보다 먼저 하는지 설명한다.
> - DataFrame, `info`/`describe`, 불리언 인덱싱, `merge`, `groupby().transform()`, `fillna`를 쓰고 설명한다.
> - 이 프로젝트의 `load_data()`와 `handle_missing_values()`를 한 줄씩 읽는다.

---

## 1. EDA (Exploratory Data Analysis, 탐색적 데이터 분석)

### 정의
모델을 만들거나 결론을 내리기 **전에** 데이터가 어떻게 생겼는지 눈과 숫자로 확인하는 과정.

요리에 비유하면 재료 손질이다. 상한 재료가 없는지(결측·이상치), 양은 충분한지(행 수), 무슨 재료인지(열의 종류)를 먼저 본다. 이 단계를 건너뛰면 **GIGO(Garbage In, Garbage Out)**, 쓰레기가 들어가면 쓰레기가 나온다.

### EDA에서 던지는 질문들
| 질문 | 확인하는 방법 | 이 프로젝트에서 |
|---|---|---|
| 몇 행, 몇 열이고 각 열은 무슨 타입인가? | `shape`, `info()`, `dtypes` | 리포트 1절 |
| 비어 있는 값은? | `isna().sum()` | `missing_report()` |
| 값이 어떻게 퍼져 있나? | `describe()`, 히스토그램 | 리포트 5, 6절 |
| 튀는 값은? | IQR, 박스플롯 | `detect_outliers()` |
| 변수끼리 관계는? | 상관계수, 산점도 | 리포트 5-2 |
| 시간에 따른 변화는? | 라인차트 | 리포트 6-4 |
| 그룹별로 다른가? | `groupby` | RFM, 카테고리별 비교 |

### 데이터 용어
| 용어 | 뜻 | 이 프로젝트 예 |
|---|---|---|
| 행 = 관측치(observation) | 데이터 1건 | 주문 라인 1개 |
| 열 = 변수(variable, feature) | 속성 | `price`, `category` |
| 수치형 | 크기·계산이 의미 있는 숫자 | `price`, `quantity` |
| 범주형 | 종류를 나누는 값 | `category` |
| 결측치 | 비어 있는 값 (`NaN`) | `price` 8.47% |
| 이상치 | 나머지와 동떨어진 값 | 3,203,700원 상품 |

---

## 2. DataFrame과 Series

- **DataFrame**: 엑셀 시트 같은 2차원 표 (행 + 열).
- **Series**: 표의 **열 하나** (값 + 인덱스).

```python
import pandas as pd
df = pd.DataFrame({"name": ["a", "b", "c"], "price": [100, 250, 80]})

df["price"]            # Series (열 하나)
df[["name", "price"]]  # DataFrame (열 여러 개 → 대괄호 두 겹)
df.shape               # (3, 2)
```

### 구조 파악 3종 세트
| 메서드 | 보여주는 것 | 꼭 볼 것 |
|---|---|---|
| `head(n)` | 위쪽 n행 | 열 이름, 값의 형태 |
| `info()` | 열별 **비어있지 않은 개수**와 dtype | Non-Null 개수가 행 수보다 적으면 결측 |
| `describe()` | 수치형 열의 개수·평균·표준편차·최솟값·사분위수·최댓값 | **평균 vs 50%(중앙값)** 차이 |

> 리포트 1절에서 `price`의 Non-Null은 4,128인데 행은 4,510이다 → 382개가 비어 있다. `describe()`의 평균(151,403)이 중앙값(88,900)보다 훨씬 커서 오른쪽으로 긴 분포임을 알 수 있다.

---

## 3. 불리언 인덱싱: 조건으로 행 고르기

```python
df["price"] > 100            # [False, True, False]  ← 벡터 연산
df[df["price"] > 100]        # True인 행만 남는다
```

여러 조건은 **각각 괄호로 묶고** `&`(그리고), `|`(또는)를 쓴다. 파이썬의 `and`/`or`는 쓸 수 없다.
```python
df[(df["price"] > 50) & (df["price"] < 200)]      # 괄호 필수
df[(df["price"] < 50) | (df["price"] > 200)]      # IQR 이상치 탐지가 이 형태
```
```python
s = pd.Series([1, 5, 10])
((s > 2) & (s < 8)).tolist()    # [False, True, False]
((s < 2) | (s > 8)).tolist()    # [True, False, True]
```

---

## 4. 파생 변수와 문자열 메서드

```python
df["name_len"] = df["name"].str.len()                  # 글자 수
df["word_cnt"] = df["name"].str.split().str.len()      # 단어 수
```
- `.str`은 열 전체에 문자열 함수를 **한 번에** 적용한다 (벡터 연산).
- `"Red Shirt".split()` → `["Red", "Shirt"]`, 그 길이 2가 단어 수.
- `str.split().str.len()`처럼 `.str`을 두 번 쓰는 이유: 첫 `.str.split()`의 결과가 "리스트의 Series"이고, 두 번째 `.str.len()`이 그 **리스트의 길이**를 센다.

---

## 5. 데이터 합치기: `merge`

이 프로젝트는 **상품 표(300행)** 와 **주문 표(4,510행)** 를 `product_id`로 합친다.

```python
df = orders.merge(products, on="product_id", how="left", validate="many_to_one")
```
| 인자 | 뜻 |
|---|---|
| `on="product_id"` | 이 열의 값이 같은 행끼리 붙인다 |
| `how="left"` | **왼쪽(orders)의 행을 모두 유지**하고, 짝이 없으면 오른쪽 열을 NaN으로 채운다 |
| `validate="many_to_one"` | "orders의 여러 행이 products의 한 행에 대응"이어야 한다. 아니면 에러 → products에 같은 `product_id`가 중복되어 있으면 행이 부풀어 오르는 사고를 막아 준다 |

```python
o = pd.DataFrame({"pid": [1, 1, 2], "q": [1, 2, 3]})
p = pd.DataFrame({"pid": [1, 2], "name": ["a", "b"]})
len(o.merge(p, on="pid", how="left", validate="many_to_one"))   # 3 (행 수 유지)
```
> **확인 습관:** 합친 뒤에는 행 수가 예상과 같은지 확인한다 (`len(orders) == len(df)`).

---

## 6. GroupBy: 그룹별로 계산하기

"카테고리별 평균 가격" 같은 질문에 답하는 도구. **쪼개고(split) → 계산하고(apply) → 합친다(combine).**

```python
df.groupby("category")["price"].median()          # 카테고리마다 값 1개 → 길이 = 카테고리 수
df.groupby("category")["price"].transform("median")   # 모든 행에 "자기 그룹의 값"을 붙임 → 길이 = 행 수
```
| | 결과 길이 | 용도 |
|---|---|---|
| `agg` / `median()` 등 | 그룹 수 | 그룹별 요약표 (RFM 집계) |
| **`transform`** | **원래 행 수** | 원래 표에 그룹 통계를 붙이기 (결측 대치) |

### 손으로 보는 `transform`
```
cat  price        transform("median")
 A    10     →        20    (A 그룹의 중앙값: 10, 30 → 20)
 A    NaN    →        20
 A    30     →        20
 B   100     →       100    (B 그룹의 중앙값: 100)
 B    NaN    →       100
```

---

## 7. 결측치 그룹별 대치

```python
d = pd.DataFrame({"cat": ["A","A","A","B","B"], "price": [10, np.nan, 30, 100, np.nan]})
fill = d.groupby("cat")["price"].transform("median")   # [20, 20, 20, 100, 100]
d["price"].fillna(fill)                                # [10, 20, 30, 100, 100]
```
- `fillna(값 또는 Series)`: **비어 있는 곳만** 채운다. 이미 값이 있는 곳(10, 30, 100)은 건드리지 않는다.
- 전체 평균 대신 **그룹별 통계**를 쓰는 이유: 의류의 빈 가격을 전자제품 평균으로 채우면 말이 안 된다. 이 프로젝트에서 카테고리별 가격 중앙값은 Books 17,500원 ~ Electronics 187,300원으로 약 10.7배 차이가 난다.
- **평균 대신 중앙값**을 쓰는 이유: 극단값(이상치)에 흔들리지 않는다.

### 대치 전략 선택 가이드
| 전략 | 언제 | 주의 |
|---|---|---|
| `group_median` | 그룹 간 차이가 크고 이상치가 있을 때 (이 프로젝트) | 그룹이 너무 작으면 불안정 |
| `group_mean` | 그룹 안에서 분포가 대칭일 때 | 이상치에 약함 |
| `median` / `mean` | 그룹 간 차이가 작을 때 | 그룹 차이를 무시함 |
| (삭제) | 결측이 매우 적을 때 | 행을 잃는다 |

### 이 프로젝트의 실제 코드 (`handle_missing_values`)
```python
stat = strategy.replace("group_", "")            # "group_median" → "median"
...
for col in columns:
    before = int(df[col].isna().sum())
    if strategy.startswith("group_"):
        fill = df.groupby(group_col)[col].transform(stat)   # 각 행에 "자기 그룹의 통계"를 붙인다
    else:
        fill = df[col].agg(stat)
    df[col] = df[col].fillna(fill)
    if df[col].isna().any():                                 # 그룹 전체가 결측이던 경우의 안전장치
        df[col] = df[col].fillna(df[col].agg(stat))
```
- `transform(stat)`에 문자열 `"median"`을 넘기면 해당 통계 함수가 적용된다.
- 마지막 `if`: 어떤 그룹의 값이 **전부** 결측이면 그 그룹의 중앙값도 NaN이라 채울 수 없다. 이 경우 전체 통계로 한 번 더 채운다 (안전장치).
- 인자(`strategy`, `group_col`, `columns`)로 동작을 바꿀 수 있게 한 것이 요구사항 "주요 파라미터는 메서드 인자로"다.

---

## 8. `load_data()` 읽기

```python
products = pd.read_csv(self.products_path, parse_dates=["reg_date"])
orders = pd.read_csv(self.orders_path, parse_dates=["order_date"])
```
`parse_dates`: 문자열 `"2024-01-05"`를 **날짜 타입(datetime64)** 으로 바꾼다. 날짜 타입이어야 `max()`, 뺄셈(`기준일 - 날짜`), `.dt.month` 같은 계산이 된다.

```python
products["image_idx"] = np.arange(len(products))       # 0, 1, 2, ... (product_images 배열에서의 위치)
...
if df["image_idx"].isna().any():
    raise ValueError("orders에 products에 없는 product_id가 있습니다.")
df["image_idx"] = df["image_idx"].astype(int)
```
- `left` merge에서 짝이 없는 행의 `image_idx`는 NaN이 된다 → 이것으로 "상품 표에 없는 상품이 주문됨"을 감지한다.
- NaN이 섞이면 열이 `float`이 되므로, 확인 후 `astype(int)`로 되돌린다.

---

## 9. 자주 하는 실수

| 실수 | 증상 | 해결 |
|---|---|---|
| 조건을 괄호 없이 `&`로 연결 | `ValueError: truth value of a Series is ambiguous` | `(조건1) & (조건2)` |
| `df[["a"]]`와 `df["a"]` 혼동 | 결과가 DataFrame인지 Series인지 달라짐 | `type()`으로 확인 |
| 결측을 채우기 전에 계산 | NaN이 계산에 전파되어 금액이 NaN | `add_amount()`는 결측이 남아 있으면 에러를 낸다 |
| `merge` 후 행 수가 늘어남 | 키 중복 | `validate="many_to_one"` |
| 원본을 덮어쓰고 비교를 못 함 | 처리 전/후 비교 불가 | `df_raw = df.copy()` |

---

## 10. 확인 문제

1. `info()`에서 `price`가 `4128 non-null`이고 전체가 4,510행이면 결측은 몇 개인가?
2. `groupby("a")["b"].median()`과 `.transform("median")`의 차이를 결과 길이로 설명해 보자.
3. 다음 코드의 결과는? `pd.Series([10, np.nan, 30]).fillna(20).tolist()`
4. `how="left"` merge에서 오른쪽 표에 짝이 없는 행은 어떻게 되나?
5. 가격 결측을 **전체 중앙값**이 아니라 **카테고리별 중앙값**으로 채운 이유는?

<details>
<summary>정답 보기</summary>

1. 4,510 − 4,128 = **382개**
2. `median()`은 그룹마다 1개(길이 = 그룹 수), `transform`은 모든 행에 자기 그룹의 값을 붙인다(길이 = 원래 행 수). 그래서 `fillna`에는 `transform` 결과를 쓴다.
3. `[10.0, 20.0, 30.0]` (NaN만 20으로 채워진다)
4. 왼쪽 행은 그대로 유지되고, 오른쪽에서 가져오는 열이 NaN으로 채워진다.
5. 카테고리 간 가격 차이가 크기(약 10.7배) 때문이다. 전체 중앙값(88,900원)을 쓰면 Books는 약 5배 부풀려지고 Electronics는 절반 이하로 깎인다.
</details>
