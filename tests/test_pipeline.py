"""DataAnalyzer 단위 테스트 (표준 라이브러리 unittest 사용).

실행:  python -m unittest discover -s tests -v     (프로젝트 루트에서)

작은 가짜 데이터를 임시 폴더에 만들어서, 정답을 손으로 계산할 수 있는 값으로 검증한다.
"""
import os
import re
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.pipeline import DataAnalyzer  # noqa: E402

IMG_SHAPE = (2, 2, 3)   # 테스트용 아주 작은 이미지 (2x2 픽셀, RGB)


def _img_str(value):
    """모든 픽셀이 value인 이미지를 CSV 문자열로."""
    return str([value] * int(np.prod(IMG_SHAPE)))


def _img_str_two(a, b):
    """앞 절반은 a, 뒤 절반은 b인 이미지 (표준편차가 0이 아니게)."""
    n = int(np.prod(IMG_SHAPE))
    return str([a] * (n // 2) + [b] * (n - n // 2))


class AnalyzerTestBase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        products = pd.DataFrame({
            "product_id": [1, 2, 3, 4],
            "product_name": ["Red Shirt", "Blue Jeans Slim Fit", "Cheap Pen", "Gold Watch"],
            "category": ["A", "A", "B", "B"],
            "price": [100.0, np.nan, 10.0, 1000.0],        # 2번 상품 가격 결측 (A 그룹 중앙값 = 100)
            "rating": [4.0, 5.0, np.nan, 3.0],
            "reg_date": ["2024-01-01"] * 4,
            "image": [_img_str(100), _img_str_two(0, 200), _img_str(50), _img_str(250)],
        })
        orders = pd.DataFrame({
            "order_id": [1, 1, 2, 3, 4, 5],
            "customer_id": [10, 10, 10, 20, 30, 30],
            "order_date": ["2024-01-01", "2024-01-01", "2024-03-01", "2024-02-01", "2024-03-30", "2024-03-31"],
            "product_id": [1, 3, 1, 4, 3, 2],
            "quantity": [1, 2, 1, 1, 1, 1],
        })
        cls.products_path = os.path.join(cls.tmp.name, "products.csv")
        cls.orders_path = os.path.join(cls.tmp.name, "orders.csv")
        products.to_csv(cls.products_path, index=False)
        orders.to_csv(cls.orders_path, index=False)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def make(self):
        a = DataAnalyzer(self.products_path, self.orders_path, image_shape=IMG_SHAPE)
        a.load_data()
        return a


class TestLoadAndFeatures(AnalyzerTestBase):
    def test_load_merges_and_restores_images(self):
        a = self.make()
        self.assertEqual(len(a.df), 6)                       # 주문 라인 수 유지
        self.assertEqual(a.product_images.shape, (4,) + IMG_SHAPE)
        self.assertEqual(a.product_images.dtype, np.uint8)
        self.assertIn("category", a.df.columns)

    def test_text_features(self):
        a = self.make()
        a.add_text_features()
        row = a.df[a.df["product_id"] == 1].iloc[0]          # "Red Shirt"
        self.assertEqual(row["name_len"], 9)
        self.assertEqual(row["word_cnt"], 2)

    def test_image_features_match_loop_result(self):
        a = self.make()
        a.add_image_features()
        loop_mean = np.array([a.product_images[i].mean() for i in range(4)])
        loop_std = np.array([a.product_images[i].std() for i in range(4)])
        np.testing.assert_allclose(a.product_features["img_mean"], loop_mean)
        np.testing.assert_allclose(a.product_features["img_std"], loop_std)
        # 2번 상품: 절반 0, 절반 200 → 평균 100, 표준편차 100
        self.assertAlmostEqual(a.product_features.loc[1, "img_mean"], 100.0)
        self.assertAlmostEqual(a.product_features.loc[1, "img_std"], 100.0)

    def test_downsample_step(self):
        a = self.make()
        a.add_image_features(step=2)                          # 2x2 → 1x1 로 줄어든다
        self.assertEqual(a.product_features.shape[0], 4)


class TestMissing(AnalyzerTestBase):
    def test_group_median_fills_price(self):
        a = self.make()
        log = a.handle_missing_values(strategy="group_median", group_col="category", columns=["price"])
        self.assertEqual(int(log.loc[0, "missing_before"]), 1)
        self.assertEqual(int(log.loc[0, "missing_after"]), 0)
        # A 그룹의 결측 대치값 = A 그룹 중앙값 = 100 (상품 1의 가격)
        self.assertEqual(a.df.loc[a.df["product_id"] == 2, "price"].isna().sum(), 0)

    def test_group_strategy_requires_group_col(self):
        a = self.make()
        with self.assertRaises(ValueError):
            a.handle_missing_values(strategy="group_mean")

    def test_unknown_strategy(self):
        a = self.make()
        with self.assertRaises(ValueError):
            a.handle_missing_values(strategy="magic")

    def test_add_amount_requires_imputation(self):
        a = DataAnalyzer(self.products_path, self.orders_path, image_shape=IMG_SHAPE)
        df = a.load_data()
        df.loc[0, "price"] = np.nan
        with self.assertRaises(ValueError):
            a.add_amount()


class TestOutliers(unittest.TestCase):
    def test_iqr_bounds_hand_calculation(self):
        s = pd.Series([10, 12, 13, 14, 15, 16, 18, 20, 100])
        lower, upper = DataAnalyzer.iqr_bounds(s, 1.5)        # Q1=13, Q3=18, IQR=5
        self.assertEqual((lower, upper), (5.5, 25.5))

    def test_threshold_widens_bounds(self):
        s = pd.Series([10, 12, 13, 14, 15, 16, 18, 20, 100])
        self.assertEqual(DataAnalyzer.iqr_bounds(s, 3.0)[1], 33.0)


class TestOutlierMethods(AnalyzerTestBase):
    def test_detect_and_clip(self):
        a = self.make()
        a.df["x"] = [10, 12, 13, 14, 15, 100]
        found = a.detect_outliers("x", threshold=1.5)
        self.assertEqual(found["x"].tolist(), [100])
        cleaned = a.treat_outliers("x", threshold=1.5, method="clip")
        self.assertEqual(len(cleaned), 6)                     # 행은 보존
        self.assertLess(cleaned.max(), 100)
        self.assertEqual(a.df["x"].max(), 100)                # 원본 열은 그대로

    def test_bad_method(self):
        a = self.make()
        with self.assertRaises(ValueError):
            a.treat_outliers("price", method="delete")


class TestRFM(AnalyzerTestBase):
    def _prepared(self):
        a = self.make()
        a.handle_missing_values(strategy="group_median", group_col="category")
        a.add_amount()
        return a

    def test_rfm_values_by_hand(self):
        a = self._prepared()
        rfm = a.calculate_rfm()
        # 기준일 = 최종 거래일(2024-03-31) + 1일 = 2024-04-01
        self.assertEqual(a.ref_date, pd.Timestamp("2024-04-01"))
        # 고객 10: 마지막 주문 03-01 → 31일, 주문 2건(order 1, 2), 금액 100*1 + 10*2 + 100*1 = 220
        self.assertEqual(rfm.loc[10, "recency"], 31)
        self.assertEqual(rfm.loc[10, "frequency"], 2)
        self.assertEqual(rfm.loc[10, "monetary"], 220)
        # 고객 30: 마지막 주문 03-31 → 1일, 주문 2건, 금액 10 + 100(결측 대치값) = 110
        self.assertEqual(rfm.loc[30, "recency"], 1)
        self.assertEqual(rfm.loc[30, "frequency"], 2)
        self.assertEqual(rfm.loc[30, "monetary"], 110)

    def test_recency_score_is_reversed(self):
        a = self._prepared()
        rfm = a.calculate_rfm()
        # Recency가 가장 작은(가장 최근) 고객이 가장 높은 R 점수를 받아야 한다
        best = rfm["recency"].idxmin()
        self.assertEqual(rfm.loc[best, "R"], rfm["R"].max())

    def test_scores_in_range(self):
        a = self._prepared()
        rfm = a.calculate_rfm(n_bins=5)
        for col in ["R", "F", "M"]:
            self.assertTrue(rfm[col].between(1, 5).all())

    def test_segment_requires_rfm(self):
        a = self.make()
        with self.assertRaises(RuntimeError):
            a.segment_customers()


class TestConstraints(unittest.TestCase):
    """금지 라이브러리가 소스에 import 되어 있지 않은지 검사한다."""

    BANNED = ["sklearn", "cv2", "PIL", "nltk", "pandas_profiling", "ydata_profiling", "sweetviz"]

    def test_no_banned_imports(self):
        for fname in ["src/pipeline.py", "src/plots.py"]:
            with open(os.path.join(ROOT, fname), encoding="utf-8") as f:
                imports = re.findall(r"^\s*(?:import|from)\s+([\w\.]+)", f.read(), flags=re.M)
            roots = {name.split(".")[0] for name in imports}
            self.assertFalse(roots & set(self.BANNED), "{}: 금지 라이브러리 사용".format(fname))


if __name__ == "__main__":
    unittest.main()
