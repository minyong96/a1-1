"""합성(synthetic) 이커머스 데이터셋 생성 스크립트.

실행:  python scripts/generate_dataset.py

만들어지는 파일 (data/ 폴더):
    products.csv : 상품 300개  (상품명=텍스트, 가격/평점=수치, 카테고리=범주, 등록일=날짜, 이미지=배열)
    orders.csv   : 주문 라인    (주문번호, 고객, 주문일, 상품, 수량)

주의: 이 데이터는 **실제 데이터가 아니라 직접 생성한 가짜 데이터**다.
      시드(SEED)를 고정했으므로 몇 번을 실행해도 똑같은 파일이 만들어진다.
      (이 파일은 데이터 "생성"용이므로 반복문을 사용한다.
       "for 루프 금지" 규칙은 분석 파이프라인의 피처 계산에 적용된다.)
"""
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 2024
N_PRODUCTS = 300
N_CUSTOMERS = 500
IMG_SHAPE = (16, 16, 3)            # (높이, 너비, RGB 채널)
START = pd.Timestamp("2023-01-01")
END = pd.Timestamp("2024-12-31")

# 카테고리별 설정: 가격 중앙값, 가격 퍼짐(sigma), 이미지 기본 색(RGB), 상품 종류
CATEGORIES = {
    "Electronics": dict(median=170000, sigma=0.6, rgb=(70, 80, 110),
                        items=["Earphones", "Keyboard", "Monitor", "Charger", "Speaker", "Webcam", "Tablet", "Smart Watch"]),
    "Fashion": dict(median=60000, sigma=0.6, rgb=(170, 110, 120),
                    items=["T-Shirt", "Jeans", "Jacket", "Sneakers", "Dress", "Backpack", "Hoodie"]),
    "Beauty": dict(median=28000, sigma=0.5, rgb=(225, 180, 190),
                   items=["Serum", "Lipstick", "Cleanser", "Sunscreen", "Perfume", "Face Mask"]),
    "Home": dict(median=45000, sigma=0.6, rgb=(150, 140, 100),
                 items=["Lamp", "Blanket", "Cushion", "Mug Set", "Storage Box", "Air Purifier"]),
    "Sports": dict(median=70000, sigma=0.6, rgb=(60, 140, 90),
                   items=["Yoga Mat", "Dumbbell", "Running Shoes", "Water Bottle", "Tent", "Bike Helmet"]),
    "Books": dict(median=16000, sigma=0.35, rgb=(200, 170, 120),
                  items=["Novel", "Cookbook", "Workbook", "Comic", "Photo Book"]),
}
CATEGORY_P = [0.20, 0.22, 0.15, 0.15, 0.15, 0.13]

ADJECTIVES = ["Classic", "Slim", "Eco", "Smart", "Daily", "Compact", "Soft", "Portable",
              "Premium", "Limited", "Pro", "Deluxe"]
PREMIUM_WORDS = {"Premium", "Limited", "Pro", "Deluxe"}      # 이름에 있으면 가격이 오르는 단어
EXTRAS = ["for Men", "for Women", "Set", "2-Pack", "with Case", "Wireless", "Edition", "Black", "White", "Large"]

# 월별 계절 가중치 (11~12월 쇼핑 시즌에 주문이 몰리도록)
MONTH_WEIGHT = {1: 0.8, 2: 0.8, 3: 0.9, 4: 0.9, 5: 1.0, 6: 1.0,
                7: 0.9, 8: 0.9, 9: 1.0, 10: 1.1, 11: 1.6, 12: 1.8}

CUSTOMER_TYPES = ["vip", "loyal", "regular", "new", "churned", "onetime"]
CUSTOMER_TYPE_P = [0.08, 0.17, 0.25, 0.15, 0.25, 0.10]


def make_products(rng):
    """상품 테이블 생성 (이미지는 문자열로 직렬화해서 CSV에 저장할 수 있게 한다)."""
    cat_names = list(CATEGORIES)
    categories = rng.choice(cat_names, size=N_PRODUCTS, p=CATEGORY_P)

    rows, prices = [], []
    for cat in categories:
        spec = CATEGORIES[cat]
        n_adj = rng.choice([0, 1, 2], p=[0.3, 0.5, 0.2])
        n_extra = rng.choice([0, 1, 2], p=[0.4, 0.4, 0.2])
        adjs = list(rng.choice(ADJECTIVES, size=n_adj, replace=False))
        extras = list(rng.choice(EXTRAS, size=n_extra, replace=False))
        name = " ".join(adjs + [str(rng.choice(spec["items"]))] + extras)

        n_premium = sum(a in PREMIUM_WORDS for a in adjs)
        price = spec["median"] * rng.lognormal(0, spec["sigma"]) * (1.5 ** n_premium)
        if rng.random() < 0.04:                    # 4%는 진짜로 비싼 상품 (극단값)
            price *= rng.uniform(4, 8)
        price = max(1000, int(round(price / 100)) * 100)
        prices.append(price)
        rows.append({"product_name": name, "category": cat})

    products = pd.DataFrame(rows)
    products.insert(0, "product_id", np.arange(1, N_PRODUCTS + 1))
    products["price"] = prices

    # 이미지: 카테고리 기본 색 + 상품별 밝기 + 잡음. 비싼 상품일수록 명암 대비(잡음)가 조금 크다.
    price_pct = products["price"].rank(pct=True).to_numpy()
    images = []
    for i, cat in enumerate(products["category"]):
        brightness = rng.normal(0, 25)
        contrast = rng.uniform(8, 35) + 25 * price_pct[i]
        img = np.array(CATEGORIES[cat]["rgb"]) + brightness + rng.normal(0, contrast, IMG_SHAPE)
        images.append(np.clip(img, 0, 255).astype(np.uint8))
    products["image"] = ["[" + ", ".join(map(str, im.ravel())) + "]" for im in images]

    # 평점, 등록일
    products["rating"] = np.round(np.clip(rng.normal(4.0, 0.6, N_PRODUCTS), 1, 5), 1)
    reg_offsets = rng.integers(0, 365, size=N_PRODUCTS)
    products["reg_date"] = pd.Timestamp("2022-01-01") + pd.to_timedelta(reg_offsets, unit="D")

    # 결측치 주입 (실습용): 가격 6%, 평점 8%
    products.loc[rng.choice(N_PRODUCTS, size=int(N_PRODUCTS * 0.06), replace=False), "price"] = np.nan
    products.loc[rng.choice(N_PRODUCTS, size=int(N_PRODUCTS * 0.08), replace=False), "rating"] = np.nan

    # 가격 결측 때문에 아래 주문 생성에서 쓸 "진짜 가격"은 따로 보관
    products.attrs["true_price"] = np.array(prices)
    return products[["product_id", "product_name", "category", "price", "rating", "reg_date", "image"]]


def seasonal_weights(days):
    """날짜 배열 -> 선택 확률 가중치 (계절성 + 완만한 성장)."""
    month_w = np.array([MONTH_WEIGHT[m] for m in days.month])
    growth = 1 + 0.5 * (days - START).days / (END - START).days
    return month_w * np.asarray(growth)


def sample_dates(rng, first, last, n):
    """first~last 사이에서 n개의 주문 날짜를 뽑는다 (마지막 날짜는 반드시 포함)."""
    if n == 1 or first >= last:
        return [last] * n if first >= last else [last]
    days = pd.date_range(first, last)
    w = seasonal_weights(days)
    picked = rng.choice(len(days), size=n - 1, p=w / w.sum())
    return sorted(list(days[picked]) + [last])


def customer_plan(rng, ctype):
    """고객 유형별 (첫 주문일, 마지막 주문일, 주문 횟수)."""
    day = lambda d: pd.Timedelta(days=int(d))
    if ctype == "vip":
        first = START + day(rng.integers(0, 121))
        last = END - day(rng.integers(0, 31))
        n = rng.integers(12, 31)
    elif ctype == "loyal":
        first = START + day(rng.integers(0, 251))
        last = END - day(rng.integers(0, 91))
        n = rng.integers(6, 13)
    elif ctype == "regular":
        first = START + day(rng.integers(0, 401))
        last = END - day(rng.integers(30, 201))
        n = rng.integers(3, 7)
    elif ctype == "new":
        first = END - day(rng.integers(0, 61))
        last = first + day(rng.integers(0, (END - first).days + 1))
        n = rng.integers(1, 3)
    elif ctype == "churned":
        first = START + day(rng.integers(0, 201))
        last = min(first + day(rng.integers(30, 251)), END - day(240))
        n = rng.integers(2, 9)
    else:  # onetime
        first = START + day(rng.integers(0, 501))
        last = first
        n = 1
    return first, max(first, last), int(n)


def make_orders(rng, products):
    """주문 라인 테이블 생성. 한 주문(order)에 1~3개 상품 라인이 들어간다."""
    true_price = products.attrs["true_price"]
    cats = products["category"].to_numpy()
    price_pct = pd.Series(true_price).rank(pct=True).to_numpy()
    popularity = rng.lognormal(0, 0.8, N_PRODUCTS)       # 인기 있는 상품은 더 자주 팔린다

    types = rng.choice(CUSTOMER_TYPES, size=N_CUSTOMERS, p=CUSTOMER_TYPE_P)
    lines = []
    for cust_id, ctype in enumerate(types, start=1):
        first, last, n = customer_plan(rng, ctype)
        pref_cat = rng.choice(list(CATEGORIES))
        w = popularity * np.where(cats == pref_cat, 3.0, 1.0)
        if ctype in ("vip", "loyal"):
            w = w * (1 + 2 * price_pct)                  # 단골은 비싼 상품도 잘 산다
        w = w / w.sum()

        for date in sample_dates(rng, first, last, n):
            k = rng.choice([1, 2, 3], p=[0.6, 0.3, 0.1])
            for pid_idx in rng.choice(N_PRODUCTS, size=k, replace=False, p=w):
                qty = 1 if true_price[pid_idx] >= 200000 else rng.choice([1, 2, 3, 4], p=[0.7, 0.2, 0.07, 0.03])
                lines.append((cust_id, date, int(pid_idx) + 1, int(qty)))

    orders = pd.DataFrame(lines, columns=["customer_id", "order_date", "product_id", "quantity"])
    # 같은 (고객, 날짜)의 라인들을 하나의 주문으로 묶어 주문번호를 부여한다
    orders = orders.sort_values(["order_date", "customer_id"]).reset_index(drop=True)
    orders["order_id"] = orders.groupby(["order_date", "customer_id"], sort=False).ngroup() + 100001
    return orders[["order_id", "customer_id", "order_date", "product_id", "quantity"]]


def main():
    out_dir = Path(__file__).resolve().parents[1] / "data"
    out_dir.mkdir(exist_ok=True)
    rng = np.random.default_rng(SEED)

    products = make_products(rng)
    orders = make_orders(rng, products)

    products.to_csv(out_dir / "products.csv", index=False)
    orders.to_csv(out_dir / "orders.csv", index=False)
    print(f"products.csv : {len(products)}행 x {products.shape[1]}열")
    print(f"orders.csv   : {len(orders)}행 x {orders.shape[1]}열 "
          f"(주문 {orders['order_id'].nunique()}건, 고객 {orders['customer_id'].nunique()}명)")
    print(f"주문 기간    : {orders['order_date'].min().date()} ~ {orders['order_date'].max().date()}")


if __name__ == "__main__":
    main()
