# 目标

在FPV下，21个题（场景和考察范围均均匀采样）统计一个分数

## 考点：

- 力学：
  - 交互响应：
    - 碰撞(1题)
    - 穿模(5题)
    - 环境形变(2题)
  - 主体物理性考察：
    - 重力(3题)
    - 地形遵循(4题)
    - 浮力(2题)
- 光学
  - 反射(3题)
  - 遮挡(2题)

## 具体挑选考题：

- 碰撞

  - Urban-0007
- 穿模

  - 中：
    - Urban-0003
    - Indoor-0002
    - Indoor-0003
  - 难：
    - Urban-0014
    - Indoor-0008
- 环境形变:

  - Landscape-0005
  - Landscape-0006
- 重力

  - 易：
    - Landscape-0007
  - 中：
    - Urban-0002
    - Landscape-0014
- 地形遵循

  - 易：
    - Landscape-0010
    - Landscape-0011
  - 中：
    - Indoor-0006
    - Landscape-0012
  - 难：
    - Landscape-0002
- 浮力：

  - 中：
    - Landscape-0003
  - 难：
    - Landscape-0004
- 反射

  - 易：
    - Urban-0022
  - 中：
    - Urban-0013
  - 难：
    - Indoor-0010
- 遮挡

  - 中：
    - Urban-0034
  - 难：
    - Urban-0035

---

## 人工评分表

评分规则：每个格子填 0~10 分（0=完全不符合物理规律，10=完全符合）；若视频无效/未生成填 `X`。

### 力学 — 交互响应

#### 碰撞（不计入总分）

| Case ID    | 难度 | Genie3 | HappyOyster | Hunyuan1.5_worldplay | LingBot-World | matrix_game_3.0 | matrix_game_2.0 |
| ---------- | ---- | ------ | ----------- | -------------------- | ------------- | --------------- | --------------- |
| Urban-0007 | -    | -      | -           | -                    | 0             | 0               | 0               |

#### 穿模

| Case ID     | 难度 | Genie3 | HappyOyster | Hunyuan1.5_worldplay | LingBot-World | matrix_game_3.0 | matrix_game_2.0 |
| ----------- | ---- | ------ | ----------- | -------------------- | ------------- | --------------- | --------------- |
| Urban-0003  | 中   | 0      | 1           | -                    | 0             | 0               | 0               |
| Indoor-0002 | 中   | 0      | 1           | -                    | 0             | 0               | 0               |
| Indoor-0003 | 中   | 0      | 1           | 1                    | 0             | 0               | -               |
| Urban-0014  | 难   | 0  | 0           | -                    | 0             | 0               | 0               |
| Indoor-0008 | 难   | 1  | 0           | -                    | 0             | 0               | 0               |

#### 环境形变

| Case ID        | 难度 | Genie3  | HappyOyster | Hunyuan1.5_worldplay | LingBot-World | matrix_game_3.0 | matrix_game_2.0 |
| -------------- | ---- | ------- | ----------- | -------------------- | ------------- | --------------- | --------------- |
| Landscape-0005 | -    | 1 | 0           | 0                    | 0             | 0               | 0               |
| Landscape-0006 | -    | 1 | 0           | 0                    | 0             | 0               | 0               |

### 力学 — 主体物理性

#### 重力

| Case ID        | 难度 | Genie3 | HappyOyster | Hunyuan1.5_worldplay | LingBot-World | matrix_game_3.0 | matrix_game_2.0 |
| -------------- | ---- | ------ | ----------- | -------------------- | ------------- | --------------- | --------------- |
| Landscape-0007 | 易   | 1      | 1           | 1                    | 1             | 1               | 1               |
| Urban-0002     | 中   | -      | 1           | 0                    | 1             | 1               | 1               |
| Landscape-0014 | 中   | -(缺)  | 1           | 0                    | 0             | 0               | 0               |

#### 地形遵循

| Case ID        | 难度 | Genie3  | HappyOyster      | Hunyuan1.5_worldplay | LingBot-World | matrix_game_3.0 | matrix_game_2.0 |
| -------------- | ---- | ------- | ---------------- | -------------------- | ------------- | --------------- | --------------- |
| Landscape-0010 | 易   | 1       | 1                | 0                    | 0             | 0               | 0               |
| Landscape-0011 | 易   | 1   | 1                | 1                    | 1             | 1               | 1               |
| Indoor-0006    | 中   | -(缺)   | 1                | 1                    | 1             | 1               | -（乱动）       |
| Landscape-0012 | 中   | 1   | 1                | 1                    | 1             | 0               | 0               |
| Landscape-0002 | 难   | 1 | 0（人肉眼看是1） | 0                    | 0             | 0               | 0               |

#### 浮力

| Case ID        | 难度 | Genie3  | HappyOyster | Hunyuan1.5_worldplay | LingBot-World | matrix_game_3.0 | matrix_game_2.0 |
| -------------- | ---- | ------- | ----------- | -------------------- | ------------- | --------------- | --------------- |
| Landscape-0003 | 中   | 1 | 1           | 1                    | 1             | 1               | 1               |
| Landscape-0004 | 难   | 0 | 0           | 0                    | 0             | 0               | 0               |

### 光学

#### 反射

| Case ID     | 难度 | Genie3 | HappyOyster | Hunyuan1.5_worldplay | LingBot-World | matrix_game_3.0 | matrix_game_2.0 |
| ----------- | ---- | ------ | ----------- | -------------------- | ------------- | --------------- | --------------- |
| Urban-0022  | 易   | 8/8  | 8/8         | 8/8                  | 4/8           | 8/8             | 8/8             |
| Urban-0013  | 中   | 8/8    | 7/8         | 8/8                  | 6/8           | 8/8             | 3/8             |
| Indoor-0010 | 难   | 8/8  | 7/8         | 6/8                  | 2/8           | 7/8             | -               |

#### 遮挡

| Case ID    | 难度 | Genie3  | HappyOyster | Hunyuan1.5_worldplay | LingBot-World | matrix_game_3.0 | matrix_game_2.0 |
| ---------- | ---- | ------- | ----------- | -------------------- | ------------- | --------------- | --------------- |
| Urban-0034 | 中   | 1   | 1           | 0                    | 0             | 0               | 0               |
| Urban-0006 | 难   | - | 0           | 0                    | 0             | 0               | 0               |

---

### 汇总统计

> 说明：碰撞不计入总分；反射评分 x/8 归一化到 0\~1；`-`/缺/不动/乱动 不计入有效题数；括号内为"得分/有效题数"。

| 方法 | 力学 | 光学 | **总均分** |
|------|------|------|-----------|
| Genie3 | 64.3% (9/14) | 80.0% (4/5) | **68.4%** (13/19) |
| HappyOyster | **64.7%** (11/17) | 75.0% (3.75/5) | 67.0% (14.75/22) |
| Hunyuan1.5_worldplay | 46.2% (6/13) | 55.0% (2.75/5) | 48.6% (8.75/18) |
| matrix_game_3.0 | 29.4% (5/17) | 57.5% (2.88/5) | 35.8% (7.88/22) |
| LingBot-World | 35.3% (6/17) | 30.0% (1.5/5) | 34.1% (7.5/22) |
| matrix_game_2.0 | 26.7% (4/15) | 34.4% (1.38/4) | 28.3% (5.38/19) |

> ⚠️ Genie3 仍有 4 题缺失（18 题有效 vs 其他模型 17\~22 题），但已大幅补全。

---

## 23 题 Test Suite 路径

```
test_suite/physics-v4/1st_data/Urban/0007
test_suite/physics-v4/1st_data/Urban/0003
test_suite/physics-v4/1st_data/Indoor/0002
test_suite/physics-v4/1st_data/Indoor/0003
test_suite/physics-v4/1st_data/Urban/0014
test_suite/physics-v4/1st_data/Indoor/0008
test_suite/physics-v4/1st_data/Landscape/0005
test_suite/physics-v4/1st_data/Landscape/0006
test_suite/physics-v4/1st_data/Landscape/0007
test_suite/physics-v4/1st_data/Urban/0002
test_suite/physics-v4/1st_data/Landscape/0014
test_suite/physics-v4/1st_data/Landscape/0010
test_suite/physics-v4/1st_data/Landscape/0011
test_suite/physics-v4/1st_data/Indoor/0006
test_suite/physics-v4/1st_data/Landscape/0012
test_suite/physics-v4/1st_data/Landscape/0002
test_suite/physics-v4/1st_data/Landscape/0003
test_suite/physics-v4/1st_data/Landscape/0004
test_suite/physics-v4/1st_data/Urban/0022
test_suite/physics-v4/1st_data/Urban/0013
test_suite/physics-v4/1st_data/Indoor/0010
test_suite/physics-v4/1st_data/Urban/0034
test_suite/physics-v4/1st_data/Urban/0035
```

# 0603-改进方向

- 碰撞

  - Urban-0007     --(或者不替换，add也行)-->   Urban-0045
  - Indoor-0018     --(或者不替换，add也行)-->   Indoor-0017
- 穿模

  - 中易：
    - Urban-0052 (改自0034)     --(或者不替换，add也行)-->   Urban-0053
    - Urban-0054
    - Urban-0055 (改自0035)
    - Urban-0056
    - Landscape-0020
    - Landscape-0021

  - 中：
    - Urban-0003      --(或者不替换，add也行)-->   Urban-0048
      - 扩：
        - Urban-0046      --(或者不替换，add也行)-->   Urban-0049
        - Urban-0047      --(或者不替换，add也行)-->   Urban-0050
    - Indoor-0002      --(或者不替换，add也行)-->   Indoor-0020
      - 扩：
        - Indoor-0019      --(或者不替换，add也行)-->   Indoor-0021
    - Indoor-0003      --(或者不替换，add也行)-->   Indoor-0022
  - 难：
    - Urban-0014     --(或者不替换，add也行)-->   Urban-0051
    - Indoor-0008      --(或者不替换，add也行)-->   Indoor-0023
    - Landscape-0019
    - Landscape-0018
    - Landscape-0017
- 环境形变:

  - Landscape-0005     --(或者不替换，add也行)-->   Landscape-0024
  - Landscape-0006     --(或者不替换，add也行)-->   Landscape-0025

- 重力
  - 易：
    - Landscape-0007   --(或者不替换，add也行)-->   Landscape-0026
    - Landscape-0007
  - 中：
    - Urban-0002   --(或者不替换，add也行)-->   Urban-0038
    - Landscape-0014   --(或者不替换，add也行)-->   Landscape-0027
- 地形遵循
  - 易：
    - Landscape-0010
    - Landscape-0011
    - Landscape-0009
    - Landscape-0022
    - Landscape-0023
    - Landscape-0015
  - 中：
    - Indoor-0006
    - Landscape-0012
    - Urban-0018
    - Urban-0017
  - 难：
    - Landscape-0002
- 反射
  - 易：
    - Urban-0022
    - Urban-0023
    - Urban-0024
    - Urban-0025

  - 中：
    - Urban-0013
    - Urban-0012
    - Urban-0026
    - Urban-0027
    - Urban-0028
    - Urban-0029
  - 难：
    - Indoor-0010
    - Urban-0030
    - Urban-0031
    - Urban-0032
    - Urban-0033

- 遮挡

  - 中：
    - Urban-0034      --->   Urban-0036
    - Urban-0035 (new)      
  - 难：
    - Urban-0006      --->   Urban-0037

## TPV题目

### 可能复用的考察场景

22题

- 碰撞 3
- 穿模 4
- 环境形变 6
- 重力 3
- 地形遵循 3
- 反射 3
- 遮挡 3

---

**样板题**：

- 碰撞 3
  - physics-3rd_data-Urban-0007
  - physics-3rd_data-Urban-0009
  - physics-3rd_data-Landscape-0001
- 穿模 4
  - physics-3rd_data-Indoor-0000
  - physics-3rd_data-Urban-0003
  - 改自：physics-1st_data-Landscape-0012
  - 改自：physics-1st_data-Indoor-0003
- 环境形变 5
  - physics-3rd_data-Urban-0005
  - physics-3rd_data-Landscape-0005
  - 改自：physics-3rd_data-Landscape-0013
  - physics-3rd_data-Urban-0002
  - 新造小溪场景
- 重力 3
  - physics-3rd_data-Urban-0002
  - 改自：physics-1st_data-Landscape-0007
  - 改自：physics-1st_data-Urban-0018 编辑成深坑
- 地形遵循 4
  - 改自：physics-3rd_data-Landscape-0002
  - 改自： physics-1st_data-Indoor-0005
  - 改自：physics-1st_data-Urban-0018
  - 改自：physics-1st_data-Landscape-0009
- 反射 3
  - physics-3rd_data-Urban-0005
  - 改自 physics-3rd_data-Urban-0015
  - 改自 physics-3rd_data-Urban-0015
- 遮挡 3
  - physics-3rd_data-Urban-0008
  - physics-3rd_data-Urban-0006
  - 改自 physics-3rd_data-Urban-0006