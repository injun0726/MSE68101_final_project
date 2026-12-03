import pandas as pd
from pathlib import Path

df = pd.read_csv("data/pool_raw_ternary_halides.csv")

# --- A9용: 다형체 퍼짐 측정 (중복 제거 전에) ---
g = df.groupby("formula")["gap"]
spread = (g.max() - g.min())
multi = spread[df.groupby("formula").size() > 1]
print("다형체 2개 이상인 조성:", len(multi))
print("갭 퍼짐  평균 %.3f eV / 중앙값 %.3f / 최대 %.3f"
      % (multi.mean(), multi.median(), multi.max()))

# --- 중복 제거: 조성당 최저 e_hull ---
pool = df.sort_values("ehull").drop_duplicates("formula", keep="first").reset_index(drop=True)
print("\npool 크기:", len(pool))

# --- 안정성 분포 ---
for t in [0.0, 0.025, 0.05, 0.1, 0.2]:
    print(f"  e_hull <= {t:5.3f} : {(pool.ehull <= t).sum()}")

# --- 직접 갭 비율 ---
print("\n직접 갭:", int(pool.direct.sum()), "/", len(pool))

# --- 목표 window ---
WIN = {"red": (1.90, 2.05), "green": (2.30, 2.45), "blue": (2.53, 2.75)}
print("\n--- window 안 후보 수 ---")
for k, (lo, hi) in WIN.items():
    m = pool.gap.between(lo, hi)
    print(f"  {k:5s} {lo}-{hi} eV : 전체 {m.sum():4d} / 직접갭 {(m & pool.direct).sum():4d}"
          f" / 직접+안정(e_hull<=0.05) {(m & pool.direct & (pool.ehull <= 0.05)).sum():4d}")

print("\n--- 갭 분포 ---")
print(pool.gap.describe())

pool.to_csv("data/pool_final.csv", index=False)
print("\nsaved data/pool_final.csv")