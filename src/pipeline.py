"""이커머스 멀티모달 데이터 분석 파이프라인.

``DataAnalyzer`` 클래스 하나에 "불러오기 → 피처 엔지니어링 → 결측/이상치 처리 →
통계 → RFM 고객 세분화"의 전 과정을 메서드로 나누어 담았다.

사용 순서 (자세한 설명은 docs/learning/07_oop_dataanalyzer.md):

    analyzer = DataAnalyzer("data/products.csv", "data/orders.csv")
    analyzer.load_data()                       # 1. 불러오기 + 이미지 문자열 → 배열 복구
    analyzer.add_text_features()               # 2. 상품명 → 글자 수, 단어 수
    analyzer.add_image_features()              # 3. 이미지 → 평균, 표준편차 (벡터 연산)
    analyzer.handle_missing_values(...)        # 4. 결측치 그룹별 대치
    analyzer.treat_outliers("price")           # 5. IQR 이상치 처리
    analyzer.add_amount()                      # 6. 주문 금액 = 가격 x 수량
    analyzer.calculate_rfm()                   # 7. 고객별 R, F, M 점수
    analyzer.segment_customers()               # 8. 세그먼트 분류

허용 라이브러리(NumPy, Pandas)만 사용한다. scikit-learn, Pillow, OpenCV 등은 쓰지 않는다.
"""
import ast
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

# 세그먼트 표시 순서 (표/그래프에서 이 순서로 보여준다)
SEGMENT_ORDER = ["VIP", "Loyal", "New", "Regular", "At Risk", "Churned"]


class DataAnalyzer:
    """멀티모달 이커머스 데이터를 분석하는 파이프라인 클래스.

    Parameters
    ----------
    products_path : str
        상품 CSV 경로 (product_id, product_name, category, price, rating, reg_date, image).
    orders_path : str
        주문 CSV 경로 (order_id, customer_id, order_date, product_id, quantity).
    image_shape : tuple
        이미지 한 장의 (높이, 너비, 채널). CSV의 image 열은 이 곱만큼의 숫자를 담고 있어야 한다.

    Attributes
    ----------
    df : DataFrame
        주문 라인 단위로 상품 정보를 합친 분석용 표 (파이프라인이 열을 계속 추가한다).
    df_raw : DataFrame
        load_data 직후의 원본 복사본 (처리 전/후 비교용).
    product_images : ndarray, shape (상품 수, 높이, 너비, 채널)
        복구한 이미지 배열.
    rfm : DataFrame
        calculate_rfm 결과 (고객 1명 = 1행).
    """

    def __init__(self, products_path: str, orders_path: str,
                 image_shape: Tuple[int, int, int] = (16, 16, 3)):
        self.products_path = products_path
        self.orders_path = orders_path
        self.image_shape = tuple(image_shape)

        self.df: Optional[pd.DataFrame] = None
        self.df_raw: Optional[pd.DataFrame] = None
        self.product_images: Optional[np.ndarray] = None
        self.product_features: Optional[pd.DataFrame] = None
        self.outlier_bounds: Dict[str, Tuple[float, float]] = {}
        self.rfm: Optional[pd.DataFrame] = None
        self.ref_date: Optional[pd.Timestamp] = None

    # ------------------------------------------------------------------
    # 내부 도우미
    # ------------------------------------------------------------------
    def _require_loaded(self) -> pd.DataFrame:
        """load_data()를 먼저 호출했는지 확인하고 df를 돌려준다."""
        if self.df is None:
            raise RuntimeError("먼저 load_data()를 호출하세요.")
        return self.df

    # ------------------------------------------------------------------
    # 1. 데이터 로드
    # ------------------------------------------------------------------
    def load_data(self) -> pd.DataFrame:
        """CSV 두 개를 읽어 하나의 분석용 표로 합친다.

        - image 열(문자열)을 ``ast.literal_eval``로 리스트로 복구한 뒤 NumPy 배열로 쌓는다.
        - 주문(orders)에 상품(products) 정보를 product_id 기준으로 붙인다.
        - 이미지는 표에 넣지 않고 ``product_images`` 배열로 따로 보관하며,
          표에는 그 배열의 위치를 가리키는 ``image_idx`` 열만 둔다.
        """
        products = pd.read_csv(self.products_path, parse_dates=["reg_date"])
        orders = pd.read_csv(self.orders_path, parse_dates=["order_date"])

        # "[12, 34, ...]" 형태의 문자열 → 숫자 리스트 → (상품 수, H, W, C) 배열
        parsed = products["image"].map(ast.literal_eval)
        flat = np.array(parsed.tolist(), dtype=np.uint8)
        self.product_images = flat.reshape((len(products),) + self.image_shape)

        products = products.drop(columns="image")
        products["image_idx"] = np.arange(len(products))   # product_images에서의 위치

        df = orders.merge(products, on="product_id", how="left", validate="many_to_one")
        if df["image_idx"].isna().any():
            raise ValueError("orders에 products에 없는 product_id가 있습니다.")
        df["image_idx"] = df["image_idx"].astype(int)

        self.df = df
        self.df_raw = df.copy()
        return self.df

    # ------------------------------------------------------------------
    # 2~3. 멀티모달 피처 엔지니어링
    # ------------------------------------------------------------------
    def add_text_features(self, text_col: str = "product_name") -> pd.DataFrame:
        """텍스트(상품명) → 숫자 피처 2개 (글자 수 ``name_len``, 단어 수 ``word_cnt``)."""
        df = self._require_loaded()
        df["name_len"] = df[text_col].str.len()
        df["word_cnt"] = df[text_col].str.split().str.len()
        return df

    def add_image_features(self, step: int = 1) -> pd.DataFrame:
        """이미지 → 숫자 피처 2개 (평균 밝기 ``img_mean``, 표준편차 ``img_std``).

        for 반복문 없이 NumPy 벡터 연산만 쓴다.

        - ``axis=(1, 2, 3)`` : 높이·너비·채널 축을 접고 "상품 축(0번)"만 남긴다.
        - ``step`` : 슬라이싱 ``[:, ::step, ::step, :]`` 으로 단순 다운샘플링 (Pillow 없이 리사이즈).
        """
        df = self._require_loaded()
        if step < 1:
            raise ValueError("step은 1 이상이어야 합니다.")

        imgs = self.product_images[:, ::step, ::step, :]
        mean_per_product = imgs.mean(axis=(1, 2, 3))     # shape (상품 수,)
        std_per_product = imgs.std(axis=(1, 2, 3))       # shape (상품 수,)
        self.product_features = pd.DataFrame(
            {"img_mean": mean_per_product, "img_std": std_per_product})

        # 상품별 값을 주문 라인으로 퍼뜨린다 (정수 배열 인덱싱 = 벡터 연산)
        idx = df["image_idx"].to_numpy()
        df["img_mean"] = mean_per_product[idx]
        df["img_std"] = std_per_product[idx]
        return df

    # ------------------------------------------------------------------
    # 4. 결측치
    # ------------------------------------------------------------------
    def missing_report(self) -> pd.DataFrame:
        """열별 결측치 개수와 비율 (결측이 있는 열만, 많은 순)."""
        df = self._require_loaded()
        report = pd.DataFrame({"missing": df.isna().sum(), "ratio_pct": df.isna().mean() * 100})
        return report[report["missing"] > 0].sort_values("missing", ascending=False)

    def handle_missing_values(self, strategy: str = "group_median",
                              group_col: Optional[str] = None,
                              columns: Optional[Sequence[str]] = None) -> pd.DataFrame:
        """결측치를 채운다.

        Parameters
        ----------
        strategy : {"group_median", "group_mean", "median", "mean"}
            ``group_*`` 은 group_col 별로 계산한 통계로, 나머지는 전체 통계로 채운다.
        group_col : str, optional
            그룹 기준 열 (group_* 전략에서 필수).
        columns : sequence of str, optional
            처리할 열. 생략하면 결측이 있는 모든 수치형 열.

        Returns
        -------
        DataFrame
            열별 처리 기록 (처리 전 결측 수, 처리 후 결측 수).
        """
        df = self._require_loaded()
        valid = {"group_median", "group_mean", "median", "mean"}
        if strategy not in valid:
            raise ValueError("지원하지 않는 strategy: {} (사용 가능: {})".format(strategy, sorted(valid)))
        if strategy.startswith("group_") and group_col is None:
            raise ValueError("group_* 전략에는 group_col이 필요합니다.")

        stat = strategy.replace("group_", "")            # "median" 또는 "mean"
        if columns is None:
            numeric = df.select_dtypes(include="number").columns
            columns = [c for c in numeric if df[c].isna().any()]

        log = []
        for col in columns:
            before = int(df[col].isna().sum())
            if strategy.startswith("group_"):
                fill = df.groupby(group_col)[col].transform(stat)   # 각 행에 "자기 그룹의 통계"를 붙인다
            else:
                fill = df[col].agg(stat)
            df[col] = df[col].fillna(fill)
            if df[col].isna().any():                                 # 그룹 전체가 결측이던 경우의 안전장치
                df[col] = df[col].fillna(df[col].agg(stat))
            log.append({"column": col, "strategy": strategy, "group_col": group_col,
                        "missing_before": before, "missing_after": int(df[col].isna().sum())})
        return pd.DataFrame(log)

    # ------------------------------------------------------------------
    # 5. 이상치 (IQR)
    # ------------------------------------------------------------------
    @staticmethod
    def iqr_bounds(series: pd.Series, threshold: float = 1.5) -> Tuple[float, float]:
        """IQR 방식의 (하한, 상한).

        하한 = Q1 - threshold x IQR,  상한 = Q3 + threshold x IQR,  IQR = Q3 - Q1.
        """
        q1 = series.quantile(0.25)
        q3 = series.quantile(0.75)
        iqr = q3 - q1
        return q1 - threshold * iqr, q3 + threshold * iqr

    def detect_outliers(self, column: str, threshold: float = 1.5) -> pd.DataFrame:
        """IQR 범위를 벗어난 행들을 돌려준다 (경계값은 ``outlier_bounds``에 저장)."""
        df = self._require_loaded()
        lower, upper = self.iqr_bounds(df[column], threshold)
        self.outlier_bounds[column] = (lower, upper)
        return df[(df[column] < lower) | (df[column] > upper)]

    def treat_outliers(self, column: str, threshold: float = 1.5, method: str = "clip") -> pd.Series:
        """이상치를 처리해 ``{column}_clean`` 열로 저장한다 (원본 열은 그대로 둔다).

        method="clip"   : 하한/상한 밖의 값을 경계값으로 바꾼다 (행 보존).
        method="median" : 이상치를 중앙값으로 바꾼다.
        """
        df = self._require_loaded()
        lower, upper = self.iqr_bounds(df[column], threshold)
        self.outlier_bounds[column] = (lower, upper)

        if method == "clip":
            cleaned = df[column].clip(lower=lower, upper=upper)
        elif method == "median":
            is_out = (df[column] < lower) | (df[column] > upper)
            cleaned = df[column].mask(is_out, df[column].median())
        else:
            raise ValueError("method는 'clip' 또는 'median' 이어야 합니다.")
        df[column + "_clean"] = cleaned
        return cleaned

    # ------------------------------------------------------------------
    # 6. 파생: 주문 금액
    # ------------------------------------------------------------------
    def add_amount(self, price_col: str = "price", qty_col: str = "quantity",
                   out_col: str = "amount") -> pd.DataFrame:
        """주문 금액 = 가격 x 수량. 가격 결측이 남아 있으면 에러를 낸다."""
        df = self._require_loaded()
        if df[price_col].isna().any():
            raise ValueError("{}에 결측치가 있습니다. handle_missing_values()를 먼저 실행하세요.".format(price_col))
        df[out_col] = df[price_col] * df[qty_col]
        return df

    # ------------------------------------------------------------------
    # 7. 요약 통계 / 상관
    # ------------------------------------------------------------------
    def summary_stats(self, columns: Iterable[str]) -> pd.DataFrame:
        """열별 평균, 중앙값, 표준편차, 사분위수 등 요약 통계표."""
        d = self._require_loaded()[list(columns)]
        stats = pd.DataFrame({
            "mean": d.mean(), "median": d.median(), "std": d.std(),
            "min": d.min(), "q1": d.quantile(0.25), "q3": d.quantile(0.75), "max": d.max(),
        })
        stats["iqr"] = stats["q3"] - stats["q1"]
        return stats

    def correlation(self, pairs: Sequence[Tuple[str, str]], method: str = "pearson") -> pd.DataFrame:
        """변수 쌍별 상관계수. 예: ``[("price", "name_len"), ("img_mean", "img_std")]``."""
        df = self._require_loaded()
        rows = [{"var1": a, "var2": b, "corr": df[a].corr(df[b], method=method)} for a, b in pairs]
        return pd.DataFrame(rows)

    def monthly_sales(self, amount_col: str = "amount", date_col: str = "order_date") -> pd.Series:
        """월별 매출 합계 (인덱스: 각 월의 시작일)."""
        df = self._require_loaded()
        month = df[date_col].dt.to_period("M").dt.to_timestamp()
        return df.groupby(month)[amount_col].sum()

    # ------------------------------------------------------------------
    # 8. RFM
    # ------------------------------------------------------------------
    @staticmethod
    def _percentile_score(values: pd.Series, n_bins: int = 5, higher_is_better: bool = True) -> pd.Series:
        """값을 1~n_bins 점으로 바꾼다 (상위 몇 %에 속하는지 기준).

        - ``rank(pct=True)`` : 순위를 0~1 사이 비율로 바꾼다 (동점은 평균 순위 → 같은 점수).
        - ``ceil(비율 x n_bins)`` : 5분위라면 0~0.2 → 1점, ... 0.8~1.0 → 5점.
        - Recency처럼 "작을수록 좋은" 값은 부호를 뒤집어서(higher_is_better=False) 점수를 매긴다.
        """
        s = values if higher_is_better else -values
        pct = s.rank(pct=True)
        return np.ceil(pct * n_bins).clip(1, n_bins).astype(int)

    def calculate_rfm(self, customer_col: str = "customer_id", date_col: str = "order_date",
                      amount_col: str = "amount", order_col: str = "order_id",
                      ref_date: Optional[pd.Timestamp] = None, n_bins: int = 5) -> pd.DataFrame:
        """고객별 Recency, Frequency, Monetary 값과 1~n_bins 점수를 계산한다.

        - Recency   : 기준일 - 고객의 마지막 주문일 (일). 기준일 기본값 = 최종 거래일 + 1일.
        - Frequency : 고객의 서로 다른 주문(order_col) 수.
        - Monetary  : 고객의 amount 합계.
        """
        df = self._require_loaded()
        if amount_col not in df.columns:
            raise ValueError("{} 열이 없습니다. add_amount()를 먼저 실행하세요.".format(amount_col))

        self.ref_date = pd.Timestamp(ref_date) if ref_date is not None else df[date_col].max() + pd.Timedelta(days=1)

        grouped = df.groupby(customer_col)
        rfm = pd.DataFrame({
            "recency": (self.ref_date - grouped[date_col].max()).dt.days,
            "frequency": grouped[order_col].nunique(),
            "monetary": grouped[amount_col].sum(),
        })
        rfm["R"] = self._percentile_score(rfm["recency"], n_bins, higher_is_better=False)
        rfm["F"] = self._percentile_score(rfm["frequency"], n_bins)
        rfm["M"] = self._percentile_score(rfm["monetary"], n_bins)
        self.rfm = rfm
        return rfm

    def segment_customers(self, high: int = 4, low: int = 2, loyal_min_f: int = 3) -> pd.DataFrame:
        """RFM 점수로 고객을 6개 세그먼트로 나눈다 (위에서부터 먼저 맞는 규칙 적용).

        | 세그먼트 | 규칙                              | 의미               |
        |---------|-----------------------------------|--------------------|
        | VIP     | R, F, M 모두 high 이상            | 최근, 자주, 많이   |
        | At Risk | R <= low 이면서 F >= high         | 단골이었는데 이탈 중 |
        | Churned | R <= low                          | 오래 구매 없음     |
        | New     | R >= high 이면서 F <= low         | 최근 첫 구매 위주  |
        | Loyal   | F >= loyal_min_f                  | 꾸준한 단골        |
        | Regular | 위에 모두 해당하지 않음           | 일반 고객          |
        """
        if self.rfm is None:
            raise RuntimeError("먼저 calculate_rfm()을 호출하세요.")
        r, f, m = self.rfm["R"], self.rfm["F"], self.rfm["M"]
        conditions = [
            (r >= high) & (f >= high) & (m >= high),
            (r <= low) & (f >= high),
            (r <= low),
            (r >= high) & (f <= low),
            (f >= loyal_min_f),
        ]
        labels = ["VIP", "At Risk", "Churned", "New", "Loyal"]
        self.rfm["segment"] = np.select(conditions, labels, default="Regular")
        return self.rfm

    def segment_summary(self) -> pd.DataFrame:
        """세그먼트별 고객 수, 비중, 평균 R/F/M, 매출 비중."""
        if self.rfm is None or "segment" not in self.rfm.columns:
            raise RuntimeError("먼저 calculate_rfm()과 segment_customers()를 호출하세요.")
        g = self.rfm.groupby("segment")
        summary = pd.DataFrame({
            "customers": g.size(),
            "avg_recency": g["recency"].mean(),
            "avg_frequency": g["frequency"].mean(),
            "avg_monetary": g["monetary"].mean(),
            "total_monetary": g["monetary"].sum(),
        })
        summary["customer_share_pct"] = summary["customers"] / summary["customers"].sum() * 100
        summary["revenue_share_pct"] = summary["total_monetary"] / summary["total_monetary"].sum() * 100
        order: List[str] = [s for s in SEGMENT_ORDER if s in summary.index]
        return summary.loc[order]

    # ------------------------------------------------------------------
    # 한 번에 실행
    # ------------------------------------------------------------------
    def run_pipeline(self, missing_strategy: str = "group_median", group_col: str = "category",
                     outlier_threshold: float = 1.5) -> pd.DataFrame:
        """전체 파이프라인을 기본 설정으로 순서대로 실행하고 분석용 표를 돌려준다."""
        self.load_data()
        self.add_text_features()
        self.add_image_features()
        self.handle_missing_values(strategy=missing_strategy, group_col=group_col)
        self.treat_outliers("price", threshold=outlier_threshold)
        self.add_amount()
        self.calculate_rfm()
        self.segment_customers()
        return self.df
