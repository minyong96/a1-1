"""시각화 도우미 함수 모음.

노트북이 길어지지 않도록 차트 그리기를 함수로 분리했다.
모든 함수는 제목(title)과 축 레이블(xlabel, ylabel)을 반드시 받는다.
"""
from typing import Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib import font_manager


def set_korean_font() -> Optional[str]:
    """설치된 한글 폰트를 찾아 matplotlib 기본 폰트로 지정한다. 찾으면 폰트 이름을 돌려준다."""
    available = {f.name for f in font_manager.fontManager.ttflist}
    chosen = None
    for name in ["AppleGothic", "Malgun Gothic", "NanumGothic", "Noto Sans CJK KR"]:
        if name in available:
            plt.rcParams["font.family"] = name
            chosen = name
            break
    plt.rcParams["axes.unicode_minus"] = False        # 음수 부호(-)가 깨지지 않게
    return chosen


def _get_ax(ax):
    """ax가 없으면 새 그림을 만든다."""
    return ax if ax is not None else plt.subplots(figsize=(6, 4))[1]


def plot_histogram(series: pd.Series, title: str, xlabel: str, ylabel: str = "빈도",
                   bins: int = 30, ax=None, color: str = "steelblue"):
    """히스토그램: 수치형 변수의 분포."""
    ax = _get_ax(ax)
    ax.hist(series.dropna(), bins=bins, color=color, edgecolor="white")
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    return ax


def plot_boxplot_compare(before: pd.Series, after: pd.Series, title: str, ylabel: str,
                         label_before: str = "처리 전", label_after: str = "처리 후",
                         xlabel: str = "구분", ax=None):
    """박스플롯: 이상치 처리 전/후 비교 (박스 밖의 점이 IQR 기준 이상치)."""
    ax = _get_ax(ax)
    data = pd.concat([
        pd.DataFrame({xlabel: label_before, ylabel: before.to_numpy()}),
        pd.DataFrame({xlabel: label_after, ylabel: after.to_numpy()}),
    ])
    sns.boxplot(data=data, x=xlabel, y=ylabel, ax=ax, hue=xlabel, legend=False,
                palette=["#9ecae1", "#a1d99b"])
    ax.set_title(title)
    return ax


def plot_bar(counts: pd.Series, title: str, xlabel: str, ylabel: str = "개수",
             ax=None, color: str = "steelblue", rotation: int = 0, fmt: Optional[str] = None):
    """막대그래프: 범주별 빈도. 막대 위에 값을 표시한다.

    fmt를 생략하면 정수형 데이터는 "%d", 실수형 데이터는 "%.1f"로 자동 선택한다
    (실수를 "%d"로 찍으면 4.6이 4로 잘려 보이기 때문).
    """
    ax = _get_ax(ax)
    if fmt is None:
        fmt = "%d" if pd.api.types.is_integer_dtype(counts) else "%.1f"
    bars = ax.bar(counts.index.astype(str), counts.to_numpy(), color=color)
    ax.bar_label(bars, fmt=fmt)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.tick_params(axis="x", rotation=rotation)
    return ax


def plot_heatmap(matrix: pd.DataFrame, title: str, xlabel: str, ylabel: str,
                 fmt: str = ".2f", cmap: str = "coolwarm", center: Optional[float] = None, ax=None):
    """히트맵: 값의 크기를 색으로 표현 (상관행렬, 세그먼트별 점수 등)."""
    ax = _get_ax(ax)
    sns.heatmap(matrix, annot=True, fmt=fmt, cmap=cmap, center=center, ax=ax)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    return ax


def plot_scatter(x: pd.Series, y: pd.Series, title: str, xlabel: str, ylabel: str,
                 ax=None, alpha: float = 0.4, fit_line: bool = True):
    """산점도: 두 수치형 변수의 관계. fit_line=True면 np.polyfit으로 추세선을 함께 그린다."""
    ax = _get_ax(ax)
    ax.scatter(x, y, alpha=alpha, s=15, color="steelblue")
    if fit_line:
        valid = x.notna() & y.notna()
        slope, intercept = np.polyfit(x[valid], y[valid], 1)
        xs = np.linspace(x[valid].min(), x[valid].max(), 100)
        ax.plot(xs, slope * xs + intercept, color="crimson", linewidth=2, label="추세선")
        ax.legend()
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    return ax


def plot_line(series: pd.Series, title: str, xlabel: str, ylabel: str, ax=None, marker: str = "o"):
    """라인차트: 시간에 따른 추세 (인덱스가 날짜)."""
    ax = _get_ax(ax)
    ax.plot(series.index, series.to_numpy(), marker=marker, color="steelblue")
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.tick_params(axis="x", rotation=45)
    ax.grid(alpha=0.3)
    return ax


def show_sample_images(images: np.ndarray, indices: Sequence[int], titles: Sequence[str], figsize=(10, 2.5)):
    """배열로 저장된 이미지 몇 장을 그려서 확인한다 (imshow는 배열을 그림으로 보여주는 함수)."""
    fig, axes = plt.subplots(1, len(indices), figsize=figsize)
    for ax, i, t in zip(np.atleast_1d(axes), indices, titles):
        ax.imshow(images[i])
        ax.set_title(t, fontsize=9)
        ax.axis("off")
    fig.tight_layout()
    return fig
