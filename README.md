# PJM 负荷预测与储能调度

用 EIA-930 的真实小时负荷验证 24 小时预测，再用配对离线仿真衡量预测质量是否影响储能决策。

![2025 年历史预测回放页面](reports/figures/forecast.png)

| 结果 | 2025 年留出集 |
| --- | --- |
| 日前点预测 | LightGBM WAPE **4.004%**，48 小时季节基线 **7.637%**，共 356 天 |
| 逐小时预测区间 | P10–P90 覆盖率 **80.35%**，平均宽度 **13,144 MW** |
| 离线储能回放 | 相对季节基线驱动优化，仿真总成本低 **0.393%** |
| 7 天扩展 | LightGBM WAPE **7.888%**，可用季节基线 **9.005%**，共 47 周 |

[实验报告](reports/实验报告.md) · [复刻记录](reports/复刻记录.md) · [简历与面试材料](reports/简历与面试.md) · [发布版演示视频](https://github.com/het2333/pjm-forecast-storage/releases/latest)

## 复现和启动

需要 Python 3.11–3.12、uv 和 Docker Compose。无 EIA API Key 依赖。EIA 官方八份历史文件下载量约 350 MB。训练与回放输出写到本地 `artifacts/`，原始文件写到 `data/raw/`。

```bash
make all
make test
docker compose up --build -d
```

Web 界面在 <http://127.0.0.1:8501>，FastAPI 文档在 <http://127.0.0.1:8765/docs>。可通过 `GRIDCAST_WEB_PORT` 和 `GRIDCAST_API_PORT` 修改宿主机端口。

只有 Python 环境时，可以分别启动两项服务。

```bash
uv run --frozen uvicorn gridcast.api:app --port 8765
uv run --frozen streamlit run dashboard.py
```

单独重跑某一环节可执行 `make data`、`make train`、`make dispatch` 或 `make week`。需要禁用 MLflow 时，在训练环境直接执行 `gridcast train`。本地 MLflow 跟踪目录是 `artifacts/mlruns/`。Apple Silicon 上，LightGBM 和 PyTorch 的训练与推理使用隔离的进程来避免 OpenMP 阻塞。

### 生成新的预测

使用训练阶段冻结的模型，只读取预测起点前 2 小时及更早的历史。以下命令用已存档数据生成 2026-01-01 的 24 小时预测，输出点预测和分位数。

```bash
uv run --frozen --extra training gridcast predict --origin 2026-01-01T00:00:00Z
```

传入 `--history observations.csv` 可读取新的观测，CSV 包含 `target_utc,load_mw`，时间戳必须带 UTC 偏移。输入需要覆盖至少 168 小时历史及数据延迟，短缺口最多向前填充 6 小时。网页和以下 API 默认浏览实验发布的历史预测和回放结果。

```bash
curl 'http://127.0.0.1:8765/forecast?origin_utc=2025-07-01T00:00:00Z'
curl 'http://127.0.0.1:8765/dispatch?origin_utc=2025-07-01T00:00:00Z'
```

## 实验与系统结构

```mermaid
flowchart LR
  EIA["EIA-930 官方 CSV"] --> DATA["UTC 小时需求和来源清单"]
  DATA --> MODEL["基线 / 树模型 / PyTorch"]
  MODEL --> VAL["2024 选模和区间校准"]
  VAL --> TEST["2025 留出集预测"]
  TEST --> BAT["OR-Tools 配对储能回放"]
  TEST --> FILE["运行编号和评估产物"]
  BAT --> FILE
  FILE --> API["FastAPI"]
  API --> WEB["Streamlit"]
  MODEL --> ML["MLflow"]
```

- **数据与模型**　`data.py` 下载、对齐并审计数据。`windows.py` 实施 2 小时可用性截点。`experiment.py` 冻结模型选择并生成回测产物，`week.py` 训练独立 168 小时扩展。
- **仿真**　`dispatch.py` 使用 OR-Tools SCIP 和真实负荷事后结算。园区负荷由 PJM 曲线缩放，电价、电池、反送收益和日峰值费均来自示例配置。
- **应用**　`api.py` 读取版本化 Parquet 与 JSON，`dashboard.py` 提供负荷、模型、调度三种视图。API 提供 `/health`、`/origins`、`/forecast`、`/metrics`、`/week`、`/week/metrics`、`/dispatch` 和 `/dispatch/metrics`。
- **证据**　[实验指标 JSON](reports/evidence/metrics.json)、[调度汇总 JSON](reports/evidence/dispatch_metrics.json)、[168 小时结果 JSON](reports/evidence/week_metrics.json)、[官方来源与文件哈希](reports/evidence/data_manifest.json)。

数据来自美国能源信息署 EIA-930。原始 CSV 和训练权重按复现命令生成。项目的储能结论来自公开负荷曲线与假设参数下的离线回放。 [EIA 数据门户](https://www.eia.gov/electricity/gridmonitor/about)
