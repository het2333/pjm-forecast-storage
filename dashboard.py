"""Streamlit client for the real Git-tracked API contract."""

import os

import httpx
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st


st.set_page_config(page_title="PJM 负荷预测与储能调度", page_icon="⚡", layout="wide")
st.markdown(
    """<style>
    .block-container { max-width: 1450px; padding: 2.55rem 2.8rem 3rem; }
    section[data-testid="stSidebar"] { border-right: 1px solid #2b3e50; }
    [data-testid="stMetric"] { padding: .25rem 0 .55rem; }
    [data-testid="stMetricValue"] { font-variant-numeric: tabular-nums; letter-spacing: -.035em; }
    hr { border-color: #2b3e50; }
    @media(max-width:640px) { .block-container { padding: 2.3rem 1.1rem; } }
    </style>""",
    unsafe_allow_html=True,
)

API_ROOT = os.environ.get("GRIDCAST_API_URL", "http://127.0.0.1:8765")
MINT, AMBER, BLUE, TEXT = "#54DCC8", "#F6B86A", "#78AFFF", "#DDE9F1"
NAMES = {
    "persistence": "最新可用值", "seasonal_48h": "48 小时季节基线", "seasonal_168h": "168 小时季节基线",
    "lightgbm": "LightGBM", "xgboost": "XGBoost", "lstm": "LSTM", "patchtst": "PatchTST 风格",
    "tft": "TFT 风格", "lightgbm_week": "LightGBM",
}
STRATEGIES = {
    "no_storage": "无储能", "tou_rule": "峰谷规则", "seasonal_optimizer": "季节基线优化",
    "forecast_optimizer": "预测模型优化", "perfect_foresight": "完美预测下界",
}


@st.cache_data(ttl=30, show_spinner=False)
def request(path, **parameters):
    response = httpx.get(API_ROOT + path, params=parameters, timeout=12)
    response.raise_for_status()
    return response.json()


def chart(figure, height=395, ytitle=None, time_axis=True):
    figure.update_layout(
        height=height, template="plotly_dark", margin=dict(t=16, b=10, l=12, r=16),
        paper_bgcolor="#101A27", plot_bgcolor="#101A27",
        font=dict(family="Inter, PingFang SC, Microsoft YaHei, sans-serif", color=TEXT, size=13),
        legend=dict(orientation="h", x=0, y=1.11), hovermode="x unified",
    )
    figure.update_xaxes(gridcolor="#26374A", zeroline=False, tickformat="%m/%d %H:%M" if time_axis else None)
    figure.update_yaxes(gridcolor="#26374A", zeroline=False, title_text=ytitle, rangemode="normal")
    st.plotly_chart(figure, use_container_width=True, config={"displayModeBar": False})


def show_forecast(meta, origin, horizon):
    response = request("/forecast" if horizon == 24 else "/week", origin_utc=origin)
    hourly = pd.DataFrame(response["hours"])
    hourly["target_utc"] = pd.to_datetime(hourly["target_utc"], utc=True)
    actual, point = hourly["actual_mw"], hourly["point_mw"]
    a, b, c, d = st.columns(4)
    a.metric("预测模型", NAMES[response["selected_model"]])
    b.metric("实测峰值", f"{actual.max():,.0f} MW")
    c.metric("时段 WAPE", f"{100 * (actual - point).abs().sum() / actual.sum():.2f}%")
    if horizon == 24:
        inside = (actual >= hourly["p10_mw"]) & (actual <= hourly["p90_mw"])
        d.metric("当日区间覆盖", f"{int(inside.sum())} / {len(hourly)} 小时")
    else:
        d.metric("预测窗口", "168 小时")
    st.subheader(f"未来 {horizon} 小时负荷")
    figure = go.Figure()
    timeline = hourly["target_utc"]
    if horizon == 24:
        figure.add_trace(go.Scatter(x=timeline, y=hourly["p90_mw"], mode="lines",
                                    line=dict(width=0), showlegend=False, hoverinfo="skip"))
        figure.add_trace(go.Scatter(x=timeline, y=hourly["p10_mw"], mode="lines",
                                    line=dict(width=0), fill="tonexty", fillcolor="rgba(84,220,200,.18)",
                                    name="P10–P90", hoverinfo="skip"))
        figure.add_trace(go.Scatter(x=timeline, y=hourly["p50_mw"], mode="lines",
                                    line=dict(color="#97AFBD", width=1.4, dash="dot"), name="P50"))
    figure.add_trace(go.Scatter(x=timeline, y=point, name="点预测", line=dict(color=MINT, width=3)))
    figure.add_trace(go.Scatter(x=timeline, y=actual, name="事后实测", line=dict(color=AMBER, width=2.3)))
    figure.update_traces(hovertemplate="%{y:,.0f} MW<extra></extra>")
    chart(figure, ytitle="PJM 负荷 / MW")
    st.caption("时间轴为 UTC 小时末。实测曲线用于事后评分。")
    if horizon == 24:
        st.caption(f"2025 年整体区间覆盖率 {meta['quantile']['coverage_pct']:.1f}%，"
                   f"平均宽度 {meta['quantile']['mean_width_mw']:,.0f} MW。")
    st.download_button("下载这个窗口的 CSV", hourly.to_csv(index=False).encode("utf-8"),
                       f"pjm-{horizon}h-{origin[:10]}.csv", mime="text/csv")


def show_models(meta):
    scores = meta["test"]
    chosen = meta["selected_model"]
    names = sorted(scores, key=lambda name: scores[name]["wape_pct"])
    st.subheader("2025 年留出集表现")
    st.caption(f"{meta['splits']['test']['windows']} 个配对 24 小时窗口。"
               f"点预测由 2024 年验证集选定为 {NAMES[chosen]}。")
    left, right = st.columns([1, 1.25])
    with left:
        figure = go.Figure(go.Bar(
            x=[scores[name]["wape_pct"] for name in names][::-1],
            y=[NAMES[name] for name in names][::-1], orientation="h",
            text=[f"{scores[name]['wape_pct']:.2f}%" for name in names][::-1],
            marker_color=[MINT if name == chosen else BLUE for name in names][::-1],
            hovertemplate="%{y} %{x:.2f}%<extra></extra>",
        ))
        figure.update_xaxes(title="WAPE / %")
        chart(figure, height=370, time_axis=False)
    with right:
        figure = go.Figure()
        for name in dict.fromkeys([chosen, "lightgbm", "lstm", meta["seasonal_model"]]):
            figure.add_trace(go.Scatter(
                x=list(range(1, 25)), y=scores[name]["lead_mae_mw"], name=NAMES[name],
                line=dict(width=3 if name == chosen else 1.7),
            ))
        figure.update_xaxes(title="预测步长 / 小时", tickformat=".0f")
        chart(figure, height=370, ytitle="MAE / MW", time_axis=False)
    headline = st.columns(3)
    quantile = meta["quantile"]
    headline[0].metric("P10–P90 覆盖", f"{quantile['coverage_pct']:.1f}%")
    headline[1].metric("区间均宽", f"{quantile['mean_width_mw']:,.0f} MW")
    headline[2].metric("P50 Pinball Loss", f"{quantile['pinball_mw']['p50']:,.0f} MW")
    row_data = [{
        "模型": NAMES[name], "验证 WAPE %": round(meta["validation"][name]["wape_pct"], 3),
        "测试 WAPE %": round(scores[name]["wape_pct"], 3), "MAE / MW": round(scores[name]["mae_mw"]),
        "RMSE / MW": round(scores[name]["rmse_mw"]), "峰值 MAE / MW": round(scores[name]["peak_mae_mw"]),
        "峰时时差 / h": round(scores[name]["peak_hour_mae"], 2),
    } for name in names]
    with st.expander("完整指标、季节误差、SHAP 与误差监控"):
        st.dataframe(row_data, width="stretch", hide_index=True)
        st.dataframe([
            {"模型": NAMES[name], **{season: round(value, 3)
                                    for season, value in scores[name]["seasonal_wape_pct"].items()}}
            for name in names
        ], width="stretch", hide_index=True)
        st.caption("LightGBM TreeSHAP 样本的平均绝对贡献")
        st.dataframe(meta["tree_shap"][:8], width="stretch", hide_index=True)
        st.caption(f"日 WAPE 超出验证期第 95 百分位 {meta['drift']['validation_daily_p95_wape_pct']:.2f}% 的月度计数")
        st.dataframe(meta["drift"]["monthly"], width="stretch", hide_index=True)


def show_dispatch(origin):
    result = request("/dispatch", origin_utc=origin)
    stats = request("/dispatch/metrics")
    values = pd.DataFrame(result["daily"]).set_index("strategy")
    curve = pd.DataFrame(result["hours"])
    curve["target_utc"] = pd.to_datetime(curve["target_utc"], utc=True)
    delta, ref = values.loc["forecast_optimizer"], values.loc["seasonal_optimizer"]
    cols = st.columns(4)
    cols[0].metric("日期仿真成本", f"${delta.total_usd:,.2f}")
    cols[1].metric("日期最大购电功率", f"{delta.peak_grid_kw:,.1f} kW")
    cols[2].metric("全期相对季节优化节约", f"{stats['forecast_vs_seasonal_pct']:+.3f}%")
    cols[3].metric("配对测试日", f"{stats['paired_days']} 天")
    st.subheader("电池运行回放")
    selected = st.selectbox("查看策略", list(STRATEGIES), index=3, format_func=STRATEGIES.get)
    result_day = curve[curve.strategy == selected]
    figure = make_subplots(specs=[[{"secondary_y": True}]])
    x = result_day["target_utc"]
    figure.add_trace(go.Scatter(x=x, y=result_day["load_kw"], name="仿真园区负荷",
                                line=dict(color=AMBER, width=2)), secondary_y=False)
    figure.add_trace(go.Scatter(x=x, y=result_day["grid_import_kw"], name="实际回放购电",
                                line=dict(color=MINT, width=3)), secondary_y=False)
    figure.add_trace(go.Bar(x=x, y=result_day["charge_kw"] - result_day["discharge_kw"], name="充电＋ / 放电－",
                            marker_color=np.where(result_day["charge_kw"] > 0.001, BLUE, "#CA84D9"),
                            opacity=0.65), secondary_y=False)
    figure.add_trace(go.Scatter(x=x, y=result_day["soc_pct"], name="SOC / %",
                                line=dict(color="#C0D0EA", dash="dot")), secondary_y=True)
    figure.update_yaxes(range=[0, 100], title_text="SOC / %", secondary_y=True, showgrid=False)
    figure.update_yaxes(title_text="功率 / kW", secondary_y=False)
    chart(figure)
    st.caption(f"所选日预测模型优化与季节基线优化成本差为 ${delta.total_usd - ref.total_usd:+.2f}。"
               "曲线来自公开区域负荷缩放和假设电价，属于离线仿真。")
    st.subheader("五种策略的同日结算")
    st.dataframe(
        [{"策略": STRATEGIES[name], "电量费 / $": round(row.energy_usd, 2), "日峰值费 / $": round(row.peak_usd, 2),
          "损耗 / $": round(row.wear_usd, 2), "总成本 / $": round(row.total_usd, 2),
          "峰值 / kW": round(row.peak_grid_kw, 1)} for name, row in values.iterrows()],
        width="stretch", hide_index=True,
    )
    with st.expander("全期汇总与仿真假设"):
        st.dataframe([{**row, "strategy": STRATEGIES[row["strategy"]]} for row in stats["strategies"]],
                     width="stretch", hide_index=True)
        battery = result["battery"]
        st.write(f"电池 {battery['capacity_kwh']:.0f} kWh / {battery['power_kw']:.0f} kW。"
                 f"峰谷电价 ${battery['on_peak_usd_per_kwh']:.2f} / ${battery['off_peak_usd_per_kwh']:.2f} 每 kWh。"
                 f"日峰值费 ${battery['daily_peak_usd_per_kw']:.2f} 每 kW。")


def main():
    st.title("PJM 负荷预测与储能调度")
    st.caption("美国 EIA-930 小时级实际需求 · 2025 年历史回测")
    with st.sidebar:
        st.subheader("分析视图")
        view = st.radio("视图", ["负荷预测", "模型对比", "储能调度"], label_visibility="collapsed")
        st.divider()
        st.markdown("[EIA-930 数据来源](https://www.eia.gov/electricity/gridmonitor/about)")
    try:
        health = request("/health")
        if not health["forecast_ready"]:
            st.info("还没有已发布的预测产物。完成仓库 README 中的数据和训练步骤后刷新。")
            return
        meta = request("/metrics")
        with st.sidebar:
            st.caption(f"实验 {meta['run_id']}")
            horizon = 24
            if view == "负荷预测":
                horizon = st.radio("预测窗口", [24, 168], horizontal=True, format_func=lambda h: f"{h} 小时")
            if view != "模型对比":
                available = request("/origins", horizon_hours=horizon)["origin_utc"]
                example = next((item for item in available if item.startswith("2025-07-01")), available[0])
                origin = st.selectbox("预测起点 / UTC", available, index=available.index(example),
                                      format_func=lambda value: value[:10] + " 00:00")
        if view == "负荷预测":
            show_forecast(meta, origin, horizon)
        elif view == "模型对比":
            show_models(meta)
        elif health["dispatch_ready"]:
            show_dispatch(origin)
        else:
            st.info("预测已就绪。运行储能回放即可查看调度结果。")
    except httpx.HTTPStatusError as exc:
        if exc.response.status_code == 404:
            st.warning("所选起点没有完整的配对回放，请选择其他日期。")
        elif exc.response.status_code == 503:
            st.info("当前产物还未生成，可先查看其他视图。")
        else:
            st.error(f"服务返回 HTTP {exc.response.status_code}，可刷新后重试。")
    except httpx.RequestError:
        st.error("无法连接预测 API。请检查服务是否已启动。")


if __name__ == "__main__":
    main()
