# 이커머스 멀티모달 데이터 분석 (EDA + RFM 고객 세분화)

상품명(텍스트), 가격(수치), 카테고리(범주), 등록일/주문일(날짜), 상품 이미지(NumPy 배열)가 섞인
이커머스 데이터를 **NumPy와 Pandas만으로** 전처리하고, EDA와 RFM 분석으로 비즈니스 인사이트를 도출한다.

> ⚠️ **데이터 안내**: 이 프로젝트의 데이터는 `scripts/generate_dataset.py`로 **직접 생성한 합성(가짜) 데이터**다.
> 분석 방법과 코드 구조를 보여주기 위한 것이며, 아래 인사이트는 **실제 비즈니스 결론이 아니라 예시**다.
> (외부 데이터를 사용하지 않았으므로 별도의 출처/라이선스 표기 대상이 없다. 실제 데이터로 교체하는 방법은 아래 참고.)

## 1. 프로젝트 개요

| 항목 | 내용 |
|---|---|
| 목표 | 멀티모달 피처 엔지니어링, 결측/이상치 처리, 통계 분석, 시각화 6종, RFM 세분화, 인사이트 도출 |
| 핵심 클래스 | `src/pipeline.py`의 `DataAnalyzer` |
| 분석 리포트 | `notebooks/analysis_report.ipynb` (실행 결과 포함) |
| 사용 라이브러리 | NumPy, Pandas, Matplotlib, Seaborn (그 외 금지 라이브러리 미사용) |
| Python | 3.8 이상 |

## 2. 데이터 설명

### 파일
| 파일 | 크기 | 설명 |
|---|---|---|
| `data/products.csv` | 300행 × 7열 | 상품 정보 |
| `data/orders.csv` | 4,510행 × 5열 | 주문 라인 (한 주문에 1~3개 상품) |

### 열 구성
| 열 | 파일 | 유형 | 설명 |
|---|---|---|---|
| `product_id` | 둘 다 | 식별자 | 상품 번호 (두 파일을 잇는 키) |
| `product_name` | products | **텍스트** | 상품명 (1~7단어) |
| `category` | products | **범주형** | Electronics, Fashion, Beauty, Home, Sports, Books |
| `price` | products | **수치형** | 가격(원). **약 6% 결측** |
| `rating` | products | 수치형 | 평점(1~5). **약 8% 결측** |
| `reg_date` | products | **날짜형** | 상품 등록일 |
| `image` | products | **이미지(배열)** | 16×16×3 RGB 픽셀 768개를 `"[12, 34, ...]"` 문자열로 저장 |
| `order_id` | orders | 식별자 | 주문 번호 |
| `customer_id` | orders | 식별자 | 고객 번호 (500명) |
| `order_date` | orders | **날짜형** | 주문일 (2023-01-09 ~ 2024-12-31) |
| `quantity` | orders | 수치형 | 주문 수량 |

`DataAnalyzer.load_data()`가 두 파일을 합쳐 **4,510행 × 11열**의 분석용 표를 만든다 (이미지는 `product_images` 배열 `(300, 16, 16, 3)`로 별도 보관).

### 합성 데이터의 설계 (알아둘 점)
- 결측치는 실습을 위해 **일부러 주입**했다 (가격 6%, 평점 8% 상품).
- 가격에는 극단적으로 비싼 상품(약 4%)을 섞었고, Electronics의 가격대가 높다.
- 이미지는 카테고리별 기본 색 + 잡음으로 만들었고, 비싼 상품일수록 명암 대비가 조금 크다.
- 고객은 VIP, 단골, 일반, 신규, 이탈, 1회 구매 유형으로 생성했고 11~12월에 주문이 몰리도록 했다.
- 따라서 **데이터에 설계된 패턴을 분석으로 다시 확인하는 것**이므로 실제 데이터에서의 발견과는 다르다.

### 실제 데이터로 바꾸려면
`products.csv`와 `orders.csv`를 위 열 구성에 맞춰 준비하고 `DataAnalyzer(products_path, orders_path, image_shape=(H, W, C))`에 경로를 넘기면 된다.
Kaggle/AI Hub 등 외부 데이터를 쓸 때는 **출처와 라이선스를 이 절에 반드시 기재**한다.

## 3. 폴더 구조
```
.
├── README.md
├── requirements.txt
├── data/
│   ├── products.csv
│   └── orders.csv
├── scripts/
│   └── generate_dataset.py        # 합성 데이터 생성 (시드 고정)
├── src/
│   ├── pipeline.py                # DataAnalyzer 클래스 (핵심)
│   └── plots.py                   # 시각화 도우미 함수
├── notebooks/
│   ├── analysis_report.ipynb      # 분석 리포트 (제출용)
│   └── practice_basics.ipynb      # 기초 개념 연습장
├── reports/figures/               # 리포트가 저장한 그래프 (PNG)
├── tests/
│   └── test_pipeline.py           # 단위 테스트 (17개)
└── docs/                          # 요구사항 분석, 학습 자료
```

## 4. 실행 방법

```bash
# 1) 가상환경 만들기 (Python 3.8 이상)
python3 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate

# 2) 라이브러리 설치
pip install -r requirements.txt
pip install jupyter                  # 노트북을 실행할 때만 필요

# 3) (선택) 데이터 다시 생성 - 같은 시드라 항상 같은 파일이 나온다
python scripts/generate_dataset.py

# 4) 분석 리포트 열기
jupyter notebook notebooks/analysis_report.ipynb

# 5) 단위 테스트
python -m unittest discover -s tests -v
```

> VS Code에서 노트북을 열 때는 오른쪽 위에서 **커널을 `.venv`로 선택**해야 한다.
> (그 venv에 패키지가 설치되어 있지 않으면 `No module named 'numpy'` 오류가 난다.)

### 코드로 직접 사용하기
```python
from src.pipeline import DataAnalyzer

analyzer = DataAnalyzer("data/products.csv", "data/orders.csv")
analyzer.load_data()
analyzer.add_text_features()
analyzer.add_image_features()                                        # 반복문 없는 NumPy 벡터 연산
analyzer.handle_missing_values(strategy="group_median", group_col="category")
analyzer.treat_outliers("price", threshold=1.5)                      # IQR 클리핑 → price_clean
analyzer.add_amount()
analyzer.calculate_rfm()
analyzer.segment_customers()
print(analyzer.segment_summary())

# 위 순서를 한 번에: analyzer.run_pipeline()
```

## 5. DataAnalyzer 주요 메서드

| 메서드 | 역할 | 주요 파라미터 |
|---|---|---|
| `load_data()` | CSV 로드, 이미지 문자열을 배열로 복구, 주문+상품 병합 | |
| `add_text_features()` | 상품명 → `name_len`, `word_cnt` | `text_col` |
| `add_image_features()` | 이미지 → `img_mean`, `img_std` | `step` (다운샘플) |
| `handle_missing_values()` | 결측치 대치 | `strategy`, `group_col`, `columns` |
| `detect_outliers()` | IQR 이상치 행 반환 | `column`, `threshold` |
| `treat_outliers()` | 이상치 처리 → `{column}_clean` | `threshold`, `method` |
| `calculate_rfm()` | 고객별 R, F, M 값과 점수 | `customer_col`, `date_col`, `amount_col`, `ref_date`, `n_bins` |
| `segment_customers()` | 6개 세그먼트 분류 | `high`, `low`, `loyal_min_f` |

## 6. 분석 결과 요약

| 항목 | 결과 |
|---|---|
| 결측치 | `price` 382건(8.47%), `rating` 369건(8.18%) → 카테고리별 중앙값으로 대치 |
| 이상치 (IQR 1.5) | `price` 355행(7.9%), 상한 315,600원. 이 중 71.5%가 Electronics |
| 이상치 처리 효과 | 평균 145,694 → 108,545원, 왜도 7.28 → 1.17 |
| 상관 | `price`–`img_mean` −0.49이나 카테고리 안에서는 −0.10~0.24 (카테고리가 만든 착시) |
| RFM | VIP 92명(18.4%)이 매출의 49.1%, Churned 139명(27.8%) |

![세그먼트](reports/figures/08_rfm_segments.png)
![월별 매출](reports/figures/07_monthly_sales.png)

## 7. 비즈니스 인사이트

> 합성 데이터 기반의 예시이며, "기대 효과"는 데이터가 보장하지 않는 **가정**이다.

### 인사이트 1. 매출의 절반을 VIP가 만든다
- **(근거)** VIP는 고객의 **18.4%(92명)**이지만 매출의 **49.1%**를 차지한다 (평균 구매 14.4회, 평균 4,194,011원, 마지막 구매 평균 24일 전). VIP+Loyal로 넓히면 고객 37.8%가 매출 68.0%다. VIP 1명의 이탈은 전체 매출의 약 **0.53%**에 해당한다. (그래프: `08_rfm_segments.png`)
- **(실행)** **VIP 대상** → 전용 멤버십(연말 시즌 조기 구매권, 무료 배송, 전담 쿠폰) 제공 → VIP 이탈 방지와 객단가 유지가 기대 효과.
- **(검증)** 현재 데이터에는 마진과 고객 생애가치(LTV)가 없어 VIP 혜택 비용 대비 효과를 알 수 없으므로, **마진 데이터와 VIP 이탈 시 매출 감소 시뮬레이션**이 추가로 필요하다.

### 인사이트 2. 과거 우량 고객 60명이 조용히 이탈했다 (At Risk)
- **(근거)** At Risk는 **60명(12.0%)**으로 과거 평균 **6.8회, 1,856,697원**을 구매했지만(Loyal의 1,534,611원보다 높음) 마지막 구매가 평균 **426일** 전이다. 이 그룹의 누적 구매액은 매출의 **14.2%**다. (그래프: `08_rfm_segments.png`)
- **(실행)** **At Risk 대상** → 과거 구매 카테고리 기반 맞춤 복귀 쿠폰 + "오랜만이에요" 메시지 → 가정: 10%(6명)가 복귀하면 과거 구매액 기준 약 **1,114만 원**(6 × 1,856,697원) 규모의 재구매 기회. (과거 구매액은 상한 추정이며 복귀 후 구매액은 더 작을 수 있다.)
- **(검증)** 426일 동안 무구매인 이유가 가격, 품질, 경쟁사 이동인지 모르므로 **이탈 사유 설문 데이터**가 필요하다. 반증 가능성: 쿠폰 A/B 테스트에서 반응률이 대조군과 같다면 쿠폰은 효과가 없는 것이다.

### 인사이트 3. 연말(11~12월)에 매출이 몰린다
- **(근거)** 11~12월 매출 비중은 2023년 **29.2%**, 2024년 **26.8%**이며, 12월 매출(61.8백만 / 60.5백만 원)은 연 월평균(33.0 / 32.5백만 원)의 약 **1.9배**다. (그래프: `07_monthly_sales.png`)
- **(실행)** **Loyal·VIP 대상** → 10월부터 얼리버드 쿠폰을 먼저 발송하고, 연말 재고와 광고 예산을 10~12월에 집중 배분 → 연말 품절 방지와 성수기 매출 극대화가 기대 효과.
- **(검증)** 관측 기간이 2년뿐이라 계절성과 일회성 프로모션 효과를 분리할 수 없다. **광고비/프로모션 이력 데이터**와 더 긴 기간의 데이터가 필요하다.

### 인사이트 4. 신규 고객이 두 번째 구매로 이어지지 않는다
- **(근거)** New는 **94명(18.8%)**이지만 평균 구매 **1.4회**, 평균 388,653원으로 매출 기여는 **4.65%**에 그친다. 반면 Loyal은 평균 6.6회, 1,534,611원이다.
- **(실행)** **New 대상** → 첫 구매 후 30일 이내 재구매 쿠폰과 구매 카테고리 연관 상품 추천 → 가정: 10%(약 9명)가 Loyal 수준으로 전환하면 고객당 약 1,145,958원(1,534,611 − 388,653) 증가, 합계 약 **1,031만 원**.
- **(검증)** New는 정의상 "최근에 산 고객"이라 시간이 지나면 자연스럽게 재구매할 수도 있다. **첫 구매 → 재구매 전환율 코호트 데이터**로 쿠폰 없이도 전환되는 비율을 먼저 확인해야 한다.

### 인사이트 5. Electronics가 건수보다 매출에 크게 기여한다
- **(근거)** Electronics는 주문 라인의 **21.2%**지만 매출의 **39.8%**를 차지한다 (Fashion은 라인 27.2%, 매출 24.2%). (그래프: `05_category_bars.png`)
- **(실행)** **Electronics 구매 고객 대상** → 케이스, 충전기 등 액세서리 번들 제안 → 객단가 상승이 기대 효과.
- **(검증)** 매출이 아닌 **마진** 기준으로도 Electronics가 우위인지 확인하려면 카테고리별 원가 데이터가 필요하다.

## 8. 제약 사항 준수

| 제약 | 준수 |
|---|---|
| 허용 라이브러리 (NumPy, Pandas, Matplotlib, Seaborn) | 소스에서 이 4개와 표준 라이브러리만 사용 |
| OpenCV, Pillow 금지 | 이미지는 CSV 문자열 → `ast.literal_eval` → NumPy 배열로 복구해 직접 처리 |
| scikit-learn, NLTK 금지 | RFM 점수는 `rank(pct=True)`로 직접 구현, 단어 수는 `str.split()` |
| 자동 EDA 금지 | 미사용 |
| 이미지 피처는 반복문 금지 | `mean(axis=(1,2,3))`, `std(axis=(1,2,3))` |
| IQR 직접 구현 | `DataAnalyzer.iqr_bounds`, `detect_outliers` |

금지 라이브러리 미사용은 `tests/test_pipeline.py`의 `TestConstraints`가 자동으로 검사한다.

## 9. 한계

- 합성 데이터이므로 인사이트는 실제 비즈니스로 일반화할 수 없다.
- 분석 단위가 **주문 라인**이라 많이 팔린 상품이 가격 통계에서 더 큰 비중을 갖는다.
- RFM 세그먼트 규칙은 직접 정한 것이며 규칙을 바꾸면 고객 수가 달라진다 (예: Regular는 18명뿐인 남는 그룹).
- 이상치 1.5×IQR 기준은 관례값이며, 전체 가격에 한 번 적용하므로 Electronics처럼 가격대가 높은 카테고리가 이상치로 많이 잡힌다. 카테고리별 IQR을 적용하는 방법도 고려할 수 있다.
# a1-1
