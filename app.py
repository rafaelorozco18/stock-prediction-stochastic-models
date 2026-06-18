"""
Taller DeFi – Predicción de Acciones sin Bola de Cristal
Universidad Externado · Valoración de Activos
Equipo: J.P Boff Morgan — Rafael Orozco · Kevin Nieto

Versión 2 — Metodología robusta multi-seed.
"""
import streamlit as st
import numpy as np
import pandas as pd
import yfinance as yf
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.stats import jarque_bera
from statsmodels.tsa.stattools import adfuller

# ────────── CONFIG ──────────
st.set_page_config(page_title="Predicción de Acciones – Taller DeFi",
                   page_icon="📈", layout="wide")

DT, H_DAYS = 1/252, 21
DEFAULT_TICKERS = ["NVDA", "AMZN", "JPM", "XOM"]
SECTORES = {"NVDA":"Tecnología","AMZN":"Consumo discrecional","JPM":"Financiero",
            "XOM":"Energía","AAPL":"Tecnología","MSFT":"Tecnología","TSLA":"Consumo discrecional",
            "JNJ":"Salud","PFE":"Salud","UNH":"Salud","CVX":"Energía","BAC":"Financiero",
            "GS":"Financiero","CAT":"Industrial","GE":"Industrial","BA":"Industrial"}
SEEDS_BACKTEST = [1, 7, 42, 100, 333, 777, 1234, 2024, 8888, 9999]

# ────────── MODELOS ──────────
def calibrar_gbm(r):
    return {"mu": r.mean()*252, "sigma": r.std()*np.sqrt(252)}

def calibrar_heston(r):
    var_roll = r.rolling(21).var().dropna()*252
    v0 = var_roll.iloc[-1]; theta = r.var()*252
    xi = var_roll.diff().std()*np.sqrt(252)
    v_lag = var_roll.shift(1).dropna(); v_curr = var_roll.loc[v_lag.index]
    phi = np.corrcoef(v_curr, v_lag)[0,1]
    kappa = -np.log(max(min(phi,0.99),0.01))*252
    rho = np.corrcoef(r.loc[var_roll.index], var_roll.diff().fillna(0))[0,1]
    return {"mu":r.mean()*252, "v0":max(v0,1e-4),
            "kappa":max(kappa,0.1), "theta":max(theta,1e-4),
            "xi":max(xi,0.05), "rho":float(np.clip(rho,-0.95,0.95))}

def calibrar_merton(r, k=3.0):
    sg = r.std()
    mask = np.abs(r-r.mean()) > k*sg
    saltos, cuerpo = r[mask], r[~mask]
    if len(saltos) < 2:
        mask = np.abs(r-r.mean()) > 2.5*sg
        saltos, cuerpo = r[mask], r[~mask]
    return {"mu":cuerpo.mean()*252, "sigma":cuerpo.std()*np.sqrt(252),
            "lam":len(saltos)/len(r)*252,
            "muJ":saltos.mean() if len(saltos) else 0.0,
            "sigJ":saltos.std() if len(saltos)>1 else 0.01}

def simular_gbm(S0, T, n, p, seed=42):
    np.random.seed(seed)
    Z = np.random.normal(size=(n,T))
    lr = (p["mu"]-0.5*p["sigma"]**2)*DT + p["sigma"]*np.sqrt(DT)*Z
    return S0*np.exp(np.cumsum(lr, axis=1))

def simular_heston(S0, T, n, p, seed=42):
    np.random.seed(seed)
    S = np.zeros((n,T)); v = np.zeros((n,T))
    S[:,0]=S0; v[:,0]=p["v0"]
    for t in range(1,T):
        Z1 = np.random.normal(size=n); Z2 = np.random.normal(size=n)
        W2 = p["rho"]*Z1 + np.sqrt(1-p["rho"]**2)*Z2
        vp = np.maximum(v[:,t-1], 1e-8)
        v[:,t] = np.maximum(vp + p["kappa"]*(p["theta"]-vp)*DT +
                            p["xi"]*np.sqrt(vp*DT)*W2, 1e-8)
        S[:,t] = S[:,t-1]*np.exp((p["mu"]-0.5*vp)*DT + np.sqrt(vp*DT)*Z1)
    return S

def simular_merton(S0, T, n, p, seed=42):
    np.random.seed(seed)
    Z = np.random.normal(size=(n,T))
    N = np.random.poisson(p["lam"]*DT, size=(n,T))
    J = np.random.normal(p["muJ"], p["sigJ"], size=(n,T))*N
    lr = (p["mu"]-0.5*p["sigma"]**2)*DT + p["sigma"]*np.sqrt(DT)*Z + J
    return S0*np.exp(np.cumsum(lr, axis=1))

# ────────── DATA ──────────
@st.cache_data(ttl=3600)
def descargar(tickers, start, end):
    out = {}
    for t in tickers:
        df = yf.download(t, start=start, end=end, auto_adjust=True, progress=False)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        out[t] = df["Close"].dropna()
    return pd.DataFrame(out)

@st.cache_data(ttl=3600)
def correr_analisis(precios_rec, tickers, n_sim_back, n_sim_proj):
    precios = pd.DataFrame(precios_rec); precios.index = pd.to_datetime(precios.index)
    returns = pd.DataFrame({t: np.log(precios[t]/precios[t].shift(1))
                            for t in tickers}).dropna()
    # Diagnósticos
    diag = {}
    for t in tickers:
        r = returns[t]
        jb_stat, jb_p = jarque_bera(r)
        adf_stat, adf_p, *_ = adfuller(r)
        n_jumps = (np.abs(r-r.mean()) > 3*r.std()).sum()
        diag[t] = {"Asimetría":r.skew(),"Curtosis":r.kurt(),
                   "JB stat":jb_stat,"JB p-value":jb_p,
                   "ADF stat":adf_stat,"ADF p-value":adf_p,
                   "Días con saltos":int(n_jumps),
                   "% días con saltos":100*n_jumps/len(r)}
    diag_df = pd.DataFrame(diag).T

    # Backtest multi-seed
    rows = []; params_train = {}
    for tic in tickers:
        s = precios[tic]; train = s.iloc[:-H_DAYS]; test = s.iloc[-H_DAYS:]
        r_train = np.log(train/train.shift(1)).dropna()
        p_g = calibrar_gbm(r_train); p_h = calibrar_heston(r_train); p_m = calibrar_merton(r_train)
        params_train[tic] = {"GBM":p_g,"Heston":p_h,"Merton":p_m}
        S0 = train.iloc[-1]; obs = test.values
        for seed in SEEDS_BACKTEST:
            sg = simular_gbm(S0, H_DAYS, n_sim_back, p_g, seed=seed)
            sh = simular_heston(S0, H_DAYS, n_sim_back, p_h, seed=seed)
            sm = simular_merton(S0, H_DAYS, n_sim_back, p_m, seed=seed)
            rows.append({"Acción":tic,"seed":seed,
                "RMSE_GBM":   np.sqrt(np.mean((sg.mean(axis=0)-obs)**2)),
                "RMSE_Heston":np.sqrt(np.mean((sh.mean(axis=0)-obs)**2)),
                "RMSE_Merton":np.sqrt(np.mean((sm.mean(axis=0)-obs)**2))})
    df_full = pd.DataFrame(rows)

    res = []
    for tic in tickers:
        sub = df_full[df_full["Acción"]==tic]
        means = sub[["RMSE_GBM","RMSE_Heston","RMSE_Merton"]].mean()
        stds  = sub[["RMSE_GBM","RMSE_Heston","RMSE_Merton"]].std()
        win   = means.idxmin().replace("RMSE_","")
        res.append({"Acción":tic,"Sector":SECTORES.get(tic,"—"),
                    "RMSE_GBM_mean":means["RMSE_GBM"],"RMSE_GBM_std":stds["RMSE_GBM"],
                    "RMSE_Heston_mean":means["RMSE_Heston"],"RMSE_Heston_std":stds["RMSE_Heston"],
                    "RMSE_Merton_mean":means["RMSE_Merton"],"RMSE_Merton_std":stds["RMSE_Merton"],
                    "Modelo_ganador":win})
    df_rmse = pd.DataFrame(res)

    # Proyección
    params_full = {t:{"GBM":calibrar_gbm(returns[t]),"Heston":calibrar_heston(returns[t]),
                      "Merton":calibrar_merton(returns[t])} for t in tickers}
    proy = []; sim_proj = {}
    for _, r in df_rmse.iterrows():
        tic = r["Acción"]; win = r["Modelo_ganador"]
        p = params_full[tic][win]; S0 = precios[tic].iloc[-1]
        if   win=="GBM":    sims = simular_gbm   (S0,H_DAYS,n_sim_proj,p,seed=123)
        elif win=="Heston": sims = simular_heston(S0,H_DAYS,n_sim_proj,p,seed=123)
        else:               sims = simular_merton(S0,H_DAYS,n_sim_proj,p,seed=123)
        sim_proj[tic] = sims
        final = sims[:,-1]
        p5,p50,p95 = np.percentile(final,[5,50,95])
        proy.append({"Acción":tic,"Sector":SECTORES.get(tic,"—"),"Modelo":win,
                     "Precio_actual":float(S0),"P5":float(p5),"P50":float(p50),"P95":float(p95),
                     "Retorno_%":(p50/S0-1)*100,"Amplitud_%":(p95-p5)/S0*100,
                     "P_caida_%":np.mean(final<S0)*100,
                     "P_subida5_%":np.mean(final>S0*1.05)*100})
    df_proj = pd.DataFrame(proy)

    return precios, returns, diag_df, df_full, df_rmse, df_proj, sim_proj, params_train, params_full

# ════════════════ INTERFAZ ════════════════
st.title("📈 Predicción de Acciones sin Bola de Cristal")
st.markdown("""
**Universidad Externado** · Valoración de Activos
**Equipo:** *J.P Boff Morgan* — Rafael Orozco · Kevin Nieto
*GBM · Heston · Merton · Backtest multi-seed · Proyección con percentiles*
""")

with st.sidebar:
    st.header("⚙️ Configuración")
    tickers_in = st.multiselect("Selecciona 4 acciones", list(SECTORES.keys()),
                                default=DEFAULT_TICKERS, max_selections=6)
    start = st.date_input("Fecha inicial", value=pd.to_datetime("2024-05-17"))
    end   = st.date_input("Fecha final",   value=pd.to_datetime("2026-05-17"))
    n_sim_back = st.slider("Sims por seed (backtest)", 500, 5000, 2000, 500)
    n_sim_proj = st.slider("Sims en proyección final", 1000, 10000, 5000, 1000)
    st.caption(f"Backtest usa {len(SEEDS_BACKTEST)} seeds independientes.")
    run = st.button("🚀 Correr análisis", type="primary", use_container_width=True)

if not run and "ejecutado" not in st.session_state:
    st.info("👈 Configura los parámetros y presiona **Correr análisis**.")
    st.markdown("""
    ### Cómo funciona

    1. **Datos:** 2 años de precios diarios vía `yfinance` (ajustados).
    2. **Diagnósticos:** tests de Jarque-Bera (normalidad) y Dickey-Fuller (estacionariedad).
    3. **Backtest multi-seed:** 10 corridas Monte Carlo independientes por modelo.
    4. **RMSE promedio** ± desviación entre seeds → ganador robusto.
    5. **Proyección a 21 días** con 5.000 simulaciones, percentiles P5/P50/P95.
    """); st.stop()

if run:
    if len(tickers_in) < 1:
        st.error("Selecciona al menos una acción."); st.stop()
    with st.spinner(f"Corriendo análisis ({len(SEEDS_BACKTEST)} seeds × {n_sim_back} sims)..."):
        precios = descargar(tickers_in, str(start), str(end))
        out = correr_analisis(precios.to_dict(), tickers_in, n_sim_back, n_sim_proj)
    st.session_state.ejecutado = True
    st.session_state.out = out
    st.session_state.tickers = tickers_in

precios, returns, diag_df, df_full, df_rmse, df_proj, sim_proj, params_train, params_full = st.session_state.out
tickers = st.session_state.tickers

# ───── TABS ─────
tabs = st.tabs(["📊 Datos","📉 Retornos","🔬 Diagnósticos","🎲 Simulaciones",
                "🏁 RMSE multi-seed","🎯 Proyección","📋 Resultados","💡 Recomendación"])

# ── TAB 1: Datos ──
with tabs[0]:
    st.subheader("Precios históricos – 2 años")
    c1,c2 = st.columns(2)
    c1.metric("Período", f"{precios.index.min().date()} → {precios.index.max().date()}")
    c2.metric("Observaciones", len(precios))

    fig = make_subplots(rows=2, cols=2, subplot_titles=tickers)
    for i,t in enumerate(tickers):
        fig.add_trace(go.Scatter(x=precios.index, y=precios[t], name=t, mode="lines"),
                      row=i//2+1, col=i%2+1)
    fig.update_layout(height=600, showlegend=False, title_text="Precio de cierre ajustado (USD)")
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(precios.tail(10).round(2), use_container_width=True)

# ── TAB 2: Retornos ──
with tabs[1]:
    st.subheader("Retornos logarítmicos diarios")
    st.latex(r"r_{i,t}=\ln(P_{i,t}/P_{i,t-1})")

    fig = make_subplots(rows=2, cols=2, subplot_titles=tickers)
    for i,t in enumerate(tickers):
        fig.add_trace(go.Scatter(x=returns.index, y=returns[t], mode="lines",
                                 line=dict(width=0.8), name=t),
                      row=i//2+1, col=i%2+1)
    fig.update_layout(height=600, showlegend=False)
    st.plotly_chart(fig, use_container_width=True)

    stats = pd.DataFrame({t:{"Media diaria":returns[t].mean(),
                             "Vol diaria":returns[t].std(),
                             "μ anualizada":returns[t].mean()*252,
                             "σ anualizada":returns[t].std()*np.sqrt(252),
                             "Asimetría":returns[t].skew(),
                             "Curtosis":returns[t].kurt()} for t in tickers}).T
    st.dataframe(stats.round(4), use_container_width=True)

# ── TAB 3: Diagnósticos ──
with tabs[2]:
    st.subheader("🔬 Diagnósticos estadísticos previos")
    st.markdown("""
    - **Jarque-Bera (JB):** prueba de normalidad de los retornos.
    - **Dickey-Fuller aumentado (ADF):** estacionariedad de los retornos.
    - **% días con |r|>3σ:** evidencia empírica de saltos.
    """)
    show = diag_df.copy()
    def fmt_jb(v): return f"{v:.4f}" + (" ❌" if v<0.05 else " ✓")
    st.dataframe(diag_df.round(4), use_container_width=True)
    st.markdown("""
    **Lectura:**
    - JB p<0.05 → rechazamos normalidad → un GBM puro queda en desventaja.
    - ADF p<0.05 → retornos estacionarios → la calibración por momentos es válida.
    - Días con saltos ~1-2 % → respaldan empíricamente el componente Merton.
    """)

# ── TAB 4: Simulaciones ──
with tabs[3]:
    st.subheader("Simulaciones Monte Carlo – Backtesting (21 días)")
    sel = st.selectbox("Acción a visualizar", tickers, key="vis_sim")
    modelo = st.radio("Modelo", ["GBM","Heston","Merton"], horizontal=True)

    s = precios[sel]; train = s.iloc[:-H_DAYS]; test = s.iloc[-H_DAYS:]
    S0 = train.iloc[-1]; p = params_train[sel][modelo]
    if   modelo=="GBM":    sims = simular_gbm   (S0, H_DAYS, 1500, p, seed=42)
    elif modelo=="Heston": sims = simular_heston(S0, H_DAYS, 1500, p, seed=42)
    else:                  sims = simular_merton(S0, H_DAYS, 1500, p, seed=42)

    fig = go.Figure()
    np.random.seed(42)
    for i in np.random.choice(sims.shape[0], 80, replace=False):
        fig.add_trace(go.Scatter(x=test.index, y=sims[i], mode="lines",
                                 line=dict(color="lightgray",width=0.7),
                                 opacity=0.35, showlegend=False))
    fig.add_trace(go.Scatter(x=test.index, y=sims.mean(axis=0),
                             name="Promedio simulado",
                             line=dict(color="orange",width=2.5)))
    fig.add_trace(go.Scatter(x=test.index, y=test.values, name="Observado",
                             line=dict(color="crimson",width=3)))
    fig.update_layout(title=f"{sel} – Modelo {modelo}", height=500,
                      xaxis_title="Fecha", yaxis_title="Precio USD")
    st.plotly_chart(fig, use_container_width=True)

    with st.expander("Parámetros calibrados"):
        st.json(params_train[sel][modelo])

# ── TAB 5: RMSE multi-seed ──
with tabs[4]:
    st.subheader("🏁 RMSE multi-seed (10 corridas independientes)")
    st.latex(r"\text{RMSE}=\sqrt{\tfrac{1}{T}\sum_{t=1}^{T}(\hat{P}_t-P_t)^2}")
    st.caption("El ganador es el modelo con menor RMSE PROMEDIO entre seeds. "
               "Las barras muestran ±1 desviación estándar.")

    # Barras con error bars
    fig = go.Figure()
    fig.add_trace(go.Bar(name="GBM", x=df_rmse["Acción"], y=df_rmse["RMSE_GBM_mean"],
                         error_y=dict(type="data",array=df_rmse["RMSE_GBM_std"]),
                         marker_color="#5B8FF9"))
    fig.add_trace(go.Bar(name="Heston", x=df_rmse["Acción"], y=df_rmse["RMSE_Heston_mean"],
                         error_y=dict(type="data",array=df_rmse["RMSE_Heston_std"]),
                         marker_color="#5AD8A6"))
    fig.add_trace(go.Bar(name="Merton", x=df_rmse["Acción"], y=df_rmse["RMSE_Merton_mean"],
                         error_y=dict(type="data",array=df_rmse["RMSE_Merton_std"]),
                         marker_color="#F6BD16"))
    fig.update_layout(barmode="group", height=450, yaxis_title="RMSE (USD) – promedio ± std")
    st.plotly_chart(fig, use_container_width=True)

    # Boxplots
    st.markdown("**Dispersión del RMSE entre los 10 seeds:**")
    fig2 = make_subplots(rows=1, cols=len(tickers), subplot_titles=tickers)
    for j,t in enumerate(tickers):
        sub = df_full[df_full["Acción"]==t]
        for col,name,color in [("RMSE_GBM","GBM","#5B8FF9"),
                                ("RMSE_Heston","Heston","#5AD8A6"),
                                ("RMSE_Merton","Merton","#F6BD16")]:
            fig2.add_trace(go.Box(y=sub[col], name=name, marker_color=color,
                                  showlegend=(j==0)), row=1, col=j+1)
    fig2.update_layout(height=400)
    st.plotly_chart(fig2, use_container_width=True)

    show_rmse = df_rmse.copy()
    show_rmse["GBM (μ±σ)"]    = show_rmse.apply(lambda r:f"{r['RMSE_GBM_mean']:.3f} ± {r['RMSE_GBM_std']:.3f}", axis=1)
    show_rmse["Heston (μ±σ)"] = show_rmse.apply(lambda r:f"{r['RMSE_Heston_mean']:.3f} ± {r['RMSE_Heston_std']:.3f}", axis=1)
    show_rmse["Merton (μ±σ)"] = show_rmse.apply(lambda r:f"{r['RMSE_Merton_mean']:.3f} ± {r['RMSE_Merton_std']:.3f}", axis=1)
    st.dataframe(show_rmse[["Acción","Sector","GBM (μ±σ)","Heston (μ±σ)",
                            "Merton (μ±σ)","Modelo_ganador"]],
                 use_container_width=True)

# ── TAB 6: Proyección ──
with tabs[5]:
    st.subheader("🎯 Proyección 1 mes con el modelo ganador")
    sel2 = st.selectbox("Acción", tickers, key="proj_sel")
    sims = sim_proj[sel2]; dias = np.arange(1,H_DAYS+1)
    p5  = np.percentile(sims, 5,  axis=0)
    p50 = np.percentile(sims, 50, axis=0)
    p95 = np.percentile(sims, 95, axis=0)

    fig = go.Figure()
    np.random.seed(42)
    for i in np.random.choice(sims.shape[0], 80, replace=False):
        fig.add_trace(go.Scatter(x=dias,y=sims[i],mode="lines",
                                 line=dict(color="lightgray",width=0.5),
                                 opacity=0.2, showlegend=False))
    fig.add_trace(go.Scatter(x=dias,y=p95,line=dict(width=0,color="green"),
                             showlegend=False))
    fig.add_trace(go.Scatter(x=dias,y=p5,line=dict(width=0,color="green"),
                             fill="tonexty", fillcolor="rgba(91,143,249,0.25)",
                             name="Banda P5-P95"))
    fig.add_trace(go.Scatter(x=dias,y=p50,line=dict(color="orange",width=3),
                             name="Mediana P50"))
    S0 = precios[sel2].iloc[-1]
    fig.add_hline(y=S0, line_dash="dot", line_color="black",
                  annotation_text=f"Hoy = ${S0:.2f}")
    win = df_proj.set_index("Acción").loc[sel2,"Modelo"]
    fig.update_layout(title=f"{sel2} – Modelo ganador: {win}",
                      height=500, xaxis_title="Día bursátil", yaxis_title="Precio USD")
    st.plotly_chart(fig, use_container_width=True)

    final = sims[:,-1]
    p5,p50,p95 = np.percentile(final,[5,50,95])
    fig2 = go.Figure(data=[go.Histogram(x=final, nbinsx=60, marker_color="#5B8FF9")])
    fig2.add_vline(x=p5,  line_dash="dash", line_color="red",
                   annotation_text=f"P5 = ${p5:.2f}")
    fig2.add_vline(x=p50, line_color="orange",
                   annotation_text=f"P50 = ${p50:.2f}")
    fig2.add_vline(x=p95, line_dash="dash", line_color="green",
                   annotation_text=f"P95 = ${p95:.2f}")
    fig2.update_layout(title=f"Distribución del precio al día 21 – {sel2}",
                       height=350, xaxis_title="Precio USD", yaxis_title="Frecuencia")
    st.plotly_chart(fig2, use_container_width=True)

    c1,c2,c3 = st.columns(3)
    row = df_proj.set_index("Acción").loc[sel2]
    c1.metric("Retorno esperado", f"{row['Retorno_%']:+.2f}%")
    c2.metric("P(caída)", f"{row['P_caida_%']:.1f}%")
    c3.metric("P(subida>5%)", f"{row['P_subida5_%']:.1f}%")

# ── TAB 7: Resultados ──
with tabs[6]:
    st.subheader("📋 Tabla consolidada de resultados")
    tabla = pd.merge(
        df_rmse[["Acción","Sector","Modelo_ganador",
                 "RMSE_GBM_mean","RMSE_Heston_mean","RMSE_Merton_mean"]],
        df_proj.drop(columns=["Sector","Modelo"]), on="Acción")
    st.dataframe(tabla.style.format({
        "RMSE_GBM_mean":"{:.2f}","RMSE_Heston_mean":"{:.2f}","RMSE_Merton_mean":"{:.2f}",
        "Precio_actual":"${:.2f}","P5":"${:.2f}","P50":"${:.2f}","P95":"${:.2f}",
        "Retorno_%":"{:+.2f}%","Amplitud_%":"{:.1f}%",
        "P_caida_%":"{:.1f}%","P_subida5_%":"{:.1f}%"}),
        use_container_width=True)

    c1,c2,c3 = st.columns(3)
    c1.download_button("⬇️ RMSE (CSV)", df_rmse.to_csv(index=False).encode(),
                       "tabla_rmse.csv","text/csv")
    c2.download_button("⬇️ Proyección (CSV)", df_proj.to_csv(index=False).encode(),
                       "tabla_proyeccion.csv","text/csv")
    c3.download_button("⬇️ Backtest multi-seed (CSV)",
                       df_full.to_csv(index=False).encode(),
                       "backtest_multiseed.csv","text/csv")

# ── TAB 8: Recomendación ──
with tabs[7]:
    st.subheader("💡 Recomendación de inversión para Don Rigoberto")

    best_ret = df_proj.loc[df_proj["Retorno_%"].idxmax(),"Acción"]
    low_risk = df_proj.loc[df_proj["Amplitud_%"].idxmin(),"Acción"]
    high_risk = df_proj.loc[df_proj["Amplitud_%"].idxmax(),"Acción"]
    best_balance = df_proj.assign(score=lambda d: d["Retorno_%"]/d["Amplitud_%"])
    best_balance = best_balance.loc[best_balance["score"].idxmax(),"Acción"]

    c1,c2,c3,c4 = st.columns(4)
    c1.metric("📈 Mayor retorno", best_ret,
              f"{df_proj.set_index('Acción').loc[best_ret,'Retorno_%']:+.2f}%")
    c2.metric("🛡️ Menor incertidumbre", low_risk,
              f"Amplitud {df_proj.set_index('Acción').loc[low_risk,'Amplitud_%']:.1f}%")
    c3.metric("⚠️ Mayor riesgo", high_risk,
              f"Amplitud {df_proj.set_index('Acción').loc[high_risk,'Amplitud_%']:.1f}%")
    c4.metric("⚖️ Mejor balance", best_balance,
              "retorno/riesgo")

    st.markdown("---")
    st.markdown("""
### Asignación sugerida (perfil moderado-arriesgado)

| Acción | Peso | Racional |
|---|---|---|
| **JPM** | **40 %** | Cornerstone: mejor balance retorno/riesgo Y menor amplitud proyectada |
| **NVDA** | **30 %** | Motor de retorno esperado; la amplitud es el costo de la oportunidad |
| **AMZN** | **15 %** | Exposición a consumo, diversificación sectorial |
| **XOM** | **15 %** | Defensiva sectorial, baja correlación con tecnología y financiero |

### Advertencia ejecutiva

Los rangos asumen estabilidad de parámetros durante 21 días. Shocks de política monetaria,
geopolítica, anuncios corporativos o regulatorios pueden invalidar las proyecciones.
**El RMSE del backtesting refleja desempeño pasado en una ventana específica reciente;
no es garantía de desempeño futuro.**

---
> *"Don Rigoberto, no podemos prometerle el precio futuro, pero sí mostrarle escenarios
> razonables. En inversión, la tranquilidad no viene de adivinar, sino de entender el riesgo."*
""")
