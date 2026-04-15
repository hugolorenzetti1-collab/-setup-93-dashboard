"""
Dashboard Setup 9.2 / 9.3 - Ações B3
-----------------------------------
App Streamlit para backtest do sistema 9.3 (compra) e 9.2 (venda) em ações da B3,
com fonte automática via yfinance.

Como rodar:
    pip install streamlit yfinance pandas plotly numpy
    streamlit run app.py
"""

import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime, timedelta

st.set_page_config(page_title="Setup 9.2/9.3 Dashboard", layout="wide", page_icon="📈")

# ============================================================
# LISTA DE ATIVOS PRÉ-CADASTRADOS (ações brasileiras)
# ============================================================
ATIVOS = {
    "PETR4 - Petrobras PN":     "PETR4.SA",
    "PETR3 - Petrobras ON":     "PETR3.SA",
    "VALE3 - Vale ON":          "VALE3.SA",
    "ITUB4 - Itaú PN":          "ITUB4.SA",
    "BBDC4 - Bradesco PN":      "BBDC4.SA",
    "BBAS3 - Banco do Brasil":  "BBAS3.SA",
    "SANB11 - Santander":       "SANB11.SA",
    "ITSA4 - Itaúsa PN":        "ITSA4.SA",
    "ABEV3 - Ambev ON":         "ABEV3.SA",
    "B3SA3 - B3":               "B3SA3.SA",
    "WEGE3 - WEG":              "WEGE3.SA",
    "MGLU3 - Magazine Luiza":   "MGLU3.SA",
    "LREN3 - Lojas Renner":     "LREN3.SA",
    "RENT3 - Localiza":         "RENT3.SA",
    "JBSS3 - JBS":              "JBSS3.SA",
    "SUZB3 - Suzano":           "SUZB3.SA",
    "KLBN11 - Klabin":          "KLBN11.SA",
    "PRIO3 - PetroRio":         "PRIO3.SA",
    "CSAN3 - Cosan":            "CSAN3.SA",
    "RADL3 - RaiaDrogasil":     "RADL3.SA",
    "HAPV3 - Hapvida":          "HAPV3.SA",
    "EQTL3 - Equatorial":       "EQTL3.SA",
    "ELET3 - Eletrobras":       "ELET3.SA",
    "GGBR4 - Gerdau":           "GGBR4.SA",
    "USIM5 - Usiminas":         "USIM5.SA",
    "CSNA3 - CSN":              "CSNA3.SA",
    "EMBR3 - Embraer":          "EMBR3.SA",
    "AZUL4 - Azul":             "AZUL4.SA",
    "CVCB3 - CVC":              "CVCB3.SA",
    "IBOV - Ibovespa":          "^BVSP",
    "SMAL11 - Small Caps ETF":  "SMAL11.SA",
    "BOVA11 - Ibov ETF":        "BOVA11.SA",
}

# ============================================================
# FUNÇÕES DE DADOS
# ============================================================

@st.cache_data(ttl=3600, show_spinner=False)
def baixar_dados(ticker: str, anos: int) -> pd.DataFrame:
    """Baixa histórico diário do yfinance."""
    end = datetime.now()
    start = end - timedelta(days=anos*365 + 300)  # margem p/ MME200
    data = yf.download(ticker, start=start, end=end, progress=False, auto_adjust=True)
    if data is None or data.empty:
        return pd.DataFrame()
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)
    data = data.rename(columns={'Open':'Open','High':'High','Low':'Low','Close':'Close'})
    data = data[['Open','High','Low','Close']].dropna().reset_index()
    data = data.rename(columns={'Date':'Date'})
    return data


# ============================================================
# LÓGICA DO BACKTEST
# ============================================================

def rodar_backtest(df: pd.DataFrame, params: dict) -> pd.DataFrame:
    """Roda o setup 9.2 / 9.3 com os parâmetros fornecidos."""
    df = df.copy()
    df['MME_curta']  = df['Close'].ewm(span=params['mme_curta'], adjust=False).mean()
    df['MME_media']  = df['Close'].ewm(span=params['mme_media'], adjust=False).mean()
    df['MME_longa']  = df['Close'].ewm(span=params['mme_longa'], adjust=False).mean()
    df['MME_xl']     = df['Close'].ewm(span=params['mme_xl'], adjust=False).mean()

    df['Mc_up']  = (df['MME_curta'] > df['MME_curta'].shift(1)) & (df['MME_curta'].shift(1) > df['MME_curta'].shift(2))
    df['Mc_dn']  = (df['MME_curta'] < df['MME_curta'].shift(1)) & (df['MME_curta'].shift(1) < df['MME_curta'].shift(2))
    df['Mm_up']  = df['MME_media'] > df['MME_media'].shift(1)
    df['Mm_dn']  = df['MME_media'] < df['MME_media'].shift(1)
    df['Ml_up']  = df['MME_longa'] > df['MME_longa'].shift(1)
    df['Ml_dn']  = df['MME_longa'] < df['MME_longa'].shift(1)
    df['Mx_up']  = df['MME_xl'] > df['MME_xl'].shift(1)
    df['Mx_dn']  = df['MME_xl'] < df['MME_xl'].shift(1)

    filtro_up  = df['Mc_up']
    filtro_dn  = df['Mc_dn']
    if params['usar_media']:
        filtro_up &= df['Mm_up']; filtro_dn &= df['Mm_dn']
    if params['usar_longa']:
        filtro_up &= df['Ml_up']; filtro_dn &= df['Ml_dn']
    if params['usar_xl']:
        filtro_up &= df['Mx_up']; filtro_dn &= df['Mx_dn']

    df['trig_buy']  = df['Mc_up'] & (df['Low']  < df['Low'].shift(1))  & filtro_up
    df['trig_sell'] = df['Mc_dn'] & (df['High'] > df['High'].shift(1)) & filtro_dn

    tick = params['tick']
    alvo_R = params['alvo_R']
    custo_rt = params['custo_contrato'] * params['contratos'] * 2 if params['contratos']>0 else 0.0
    multiplier = params['multiplier']
    contratos = params['contratos']

    trades = []
    i = max(params['mme_xl'], params['mme_longa']) + 3
    n = len(df)
    while i < n-1:
        row = df.iloc[i]
        # ------- COMPRA 9.3 -------
        if params['operar_compra'] and row['trig_buy']:
            tl, th = row['Low'], row['High']
            entry = th + tick; stop = tl - tick
            risk = entry - stop
            if risk <= 0: i += 1; continue
            alvo = entry + alvo_R*risk
            j = i+1; entered=False; cancelled=False
            while j < n and not entered and not cancelled:
                d = df.iloc[j]
                if d['MME_curta'] <= df.iloc[j-1]['MME_curta'] and d['Close'] < tl:
                    cancelled=True; break
                if d['Low'] < tl and d['Mc_up'] and (filtro_up.iloc[j] if hasattr(filtro_up,'iloc') else True):
                    tl=d['Low']; th=d['High']; entry=th+tick; stop=tl-tick
                    risk=entry-stop; alvo=entry+alvo_R*risk; j+=1; continue
                if d['High'] >= entry:
                    entered=True; entry_date=d['Date']
                    k=j; exit_p=None; exit_date=None
                    while k < n:
                        dd = df.iloc[k]
                        if dd['Low'] <= stop: exit_p=stop; exit_date=dd['Date']; break
                        if dd['High'] >= alvo: exit_p=alvo; exit_date=dd['Date']; break
                        k+=1
                    if exit_date is None: exit_date=df.iloc[-1]['Date']; exit_p=df.iloc[-1]['Close']
                    res = (exit_p - entry) * multiplier * contratos - custo_rt
                    trades.append(dict(setup='9.3 Compra', entry_date=entry_date, exit_date=exit_date,
                        entry=entry, stop=stop, alvo=alvo, saida=exit_p, resultado=res,
                        dias=(exit_date-entry_date).days))
                    i = k; break
                j += 1
            if not entered: i = j
            else: i += 1
            continue
        # ------- VENDA 9.2 -------
        if params['operar_venda'] and row['trig_sell']:
            tl, th = row['Low'], row['High']
            entry = tl - tick; stop = th + tick
            risk = stop - entry
            if risk <= 0: i += 1; continue
            alvo = entry - alvo_R*risk
            j = i+1; entered=False; cancelled=False
            while j < n and not entered and not cancelled:
                d = df.iloc[j]
                if d['MME_curta'] >= df.iloc[j-1]['MME_curta'] and d['Close'] > th:
                    cancelled=True; break
                if d['High'] > th and d['Mc_dn'] and (filtro_dn.iloc[j] if hasattr(filtro_dn,'iloc') else True):
                    tl=d['Low']; th=d['High']; entry=tl-tick; stop=th+tick
                    risk=stop-entry; alvo=entry-alvo_R*risk; j+=1; continue
                if d['Low'] <= entry:
                    entered=True; entry_date=d['Date']
                    k=j; exit_p=None; exit_date=None
                    while k < n:
                        dd = df.iloc[k]
                        if dd['High'] >= stop: exit_p=stop; exit_date=dd['Date']; break
                        if dd['Low'] <= alvo: exit_p=alvo; exit_date=dd['Date']; break
                        k+=1
                    if exit_date is None: exit_date=df.iloc[-1]['Date']; exit_p=df.iloc[-1]['Close']
                    res = (entry - exit_p) * multiplier * contratos - custo_rt
                    trades.append(dict(setup='9.2 Venda', entry_date=entry_date, exit_date=exit_date,
                        entry=entry, stop=stop, alvo=alvo, saida=exit_p, resultado=res,
                        dias=(exit_date-entry_date).days))
                    i = k; break
                j += 1
            if not entered: i = j
            else: i += 1
            continue
        i += 1

    if not trades:
        return pd.DataFrame(), df
    tr = pd.DataFrame(trades).sort_values('entry_date').reset_index(drop=True)
    tr['gain'] = tr['resultado'] > 0
    tr['equity'] = params['capital'] + tr['resultado'].cumsum()
    return tr, df


def calcular_metricas(tr: pd.DataFrame, capital: float) -> dict:
    if tr.empty:
        return {}
    wins = tr[tr['gain']]; losses = tr[~tr['gain']]
    total = len(tr)
    wr = len(wins)/total if total else 0
    aw = wins['resultado'].mean() if len(wins) else 0
    al = losses['resultado'].mean() if len(losses) else 0
    po = abs(aw/al) if al else 0
    exp = tr['resultado'].mean()
    pf = wins['resultado'].sum()/abs(losses['resultado'].sum()) if len(losses) else np.inf
    tot = tr['resultado'].sum()
    ret = tot/capital
    eq = tr['equity']; pk = eq.cummax(); dd = eq - pk
    mdd = dd.min(); mddp = (dd/pk).min()
    seq = 0; ms = 0
    for r in tr['resultado']:
        if r <= 0: seq += 1; ms = max(ms, seq)
        else: seq = 0
    return dict(total=total, wins=len(wins), losses=len(losses), wr=wr, aw=aw, al=al,
                payoff=po, exp=exp, pf=pf, tot=tot, ret=ret, mdd=mdd, mddp=mddp, seq=ms)


# ============================================================
# UI
# ============================================================

st.title("📈 Dashboard Setup 9.2 / 9.3")
st.caption("Backtest dos setups 9.2 (venda) e 9.3 (compra) em ações da B3 · Fonte: Yahoo Finance via yfinance")

# ------- Sidebar: parâmetros -------
with st.sidebar:
    st.header("🎯 Ativo")
    modo = st.radio("Seleção", ["Pré-cadastrado", "Digitar ticker"], horizontal=True)
    if modo == "Pré-cadastrado":
        nome = st.selectbox("Escolha o ativo", list(ATIVOS.keys()), index=0)
        ticker = ATIVOS[nome]
    else:
        ticker = st.text_input("Ticker (formato yfinance, ex.: PETR4.SA)", value="PETR4.SA").strip().upper()
        nome = ticker
    anos = st.slider("Histórico (anos)", 1, 20, 10)

    st.header("🎛️ Parâmetros do Sistema")
    operar_compra = st.checkbox("Operar 9.3 (compra)", value=True)
    operar_venda  = st.checkbox("Operar 9.2 (venda)", value=False)

    st.markdown("**Médias móveis (EMA)**")
    mme_curta = st.number_input("Curta (gatilho)", min_value=3, max_value=50, value=9)
    mme_media = st.number_input("Média", min_value=10, max_value=100, value=21)
    mme_longa = st.number_input("Longa", min_value=20, max_value=200, value=80)
    mme_xl    = st.number_input("Extra longa", min_value=50, max_value=400, value=200)

    st.markdown("**Filtros de tendência**")
    usar_media = st.checkbox("Exigir média subindo/descendo", value=True)
    usar_longa = st.checkbox("Exigir longa subindo/descendo", value=True)
    usar_xl    = st.checkbox("Exigir extra-longa subindo/descendo", value=True)

    st.markdown("**Risco e saída**")
    alvo_R = st.slider("Alvo (múltiplo do risco)", 1.0, 4.0, 2.5, step=0.1)

    st.header("💰 Financeiro")
    capital = st.number_input("Capital inicial (R$)", value=100_000.0, step=10_000.0, format="%.2f")
    contratos = st.number_input("Quantidade (ações/contratos)", min_value=1, value=1000)
    multiplier = st.number_input("Multiplicador (R$ por R$1 por lote)", value=1.0, step=0.1,
                                  help="Ações: 1. Milho CCM: 450. WIN: 0.20")
    custo_contrato = st.number_input("Custo por ponta (R$ por lote)", value=0.0, step=1.0)
    tick = st.number_input("Tick (menor variação)", value=0.01, step=0.01, format="%.2f")

# ------- Baixa os dados -------
with st.spinner(f"Baixando histórico de {ticker}..."):
    df = baixar_dados(ticker, anos)

if df.empty:
    st.error(f"❌ Não foi possível baixar dados de **{ticker}**. Verifique o ticker.")
    st.stop()

# ------- Roda o backtest -------
params = dict(
    mme_curta=mme_curta, mme_media=mme_media, mme_longa=mme_longa, mme_xl=mme_xl,
    usar_media=usar_media, usar_longa=usar_longa, usar_xl=usar_xl,
    operar_compra=operar_compra, operar_venda=operar_venda,
    alvo_R=alvo_R, tick=tick,
    capital=capital, contratos=contratos, multiplier=multiplier, custo_contrato=custo_contrato,
)
tr, df_indicadores = rodar_backtest(df, params)
m = calcular_metricas(tr, capital)

# ============================================================
# LAYOUT PRINCIPAL
# ============================================================
col1, col2 = st.columns([3, 1])
with col1:
    st.subheader(f"📊 {nome}")
    st.caption(f"Ticker: `{ticker}` | Período: {df['Date'].min().date()} a {df['Date'].max().date()} | {len(df)} pregões")
with col2:
    preco_atual = df['Close'].iloc[-1]
    var_dia = (df['Close'].iloc[-1]/df['Close'].iloc[-2] - 1) if len(df)>1 else 0
    st.metric("Preço atual", f"R$ {preco_atual:,.2f}", f"{var_dia:.2%}")

# ------- Métricas -------
if not tr.empty:
    c1,c2,c3,c4,c5,c6 = st.columns(6)
    c1.metric("Trades", m['total'])
    c2.metric("Acerto", f"{m['wr']:.1%}")
    c3.metric("Profit Factor", f"{m['pf']:.2f}")
    c4.metric("Resultado", f"R$ {m['tot']:,.0f}", f"{m['ret']:.1%}")
    c5.metric("Drawdown máx", f"{m['mddp']:.1%}")
    c6.metric("Expectativa/trade", f"R$ {m['exp']:,.0f}")
else:
    st.warning("Nenhum trade gerado com os parâmetros atuais. Ajuste os filtros ou aumente o histórico.")

# ------- Gráfico principal -------
tab1, tab2, tab3, tab4 = st.tabs(["📈 Gráfico", "📉 Equity Curve", "📋 Trades", "⚙️ Parâmetros"])

with tab1:
    fig = go.Figure()
    fig.add_trace(go.Candlestick(x=df['Date'], open=df['Open'], high=df['High'], low=df['Low'], close=df['Close'],
                                  name='Preço', increasing_line_color='#26a69a', decreasing_line_color='#ef5350'))
    if usar_media:
        fig.add_trace(go.Scatter(x=df_indicadores['Date'], y=df_indicadores['MME_media'], name=f'MME {mme_media}',
                                  line=dict(color='#1f77b4', width=1, dash='dash')))
    if usar_longa:
        fig.add_trace(go.Scatter(x=df_indicadores['Date'], y=df_indicadores['MME_longa'], name=f'MME {mme_longa}',
                                  line=dict(color='#ff7f0e', width=1.5)))
    if usar_xl:
        fig.add_trace(go.Scatter(x=df_indicadores['Date'], y=df_indicadores['MME_xl'], name=f'MME {mme_xl}',
                                  line=dict(color='#9467bd', width=1.5)))
    if not tr.empty:
        gains = tr[tr['gain']]; losses = tr[~tr['gain']]
        compras = tr[tr['setup']=='9.3 Compra']
        vendas  = tr[tr['setup']=='9.2 Venda']
        if len(compras):
            fig.add_trace(go.Scatter(x=compras['entry_date'], y=compras['entry'], mode='markers',
                                      marker=dict(symbol='triangle-up', size=12, color='#2e7d32', line=dict(color='black', width=1)),
                                      name='Entrada compra'))
        if len(vendas):
            fig.add_trace(go.Scatter(x=vendas['entry_date'], y=vendas['entry'], mode='markers',
                                      marker=dict(symbol='triangle-down', size=12, color='#c62828', line=dict(color='black', width=1)),
                                      name='Entrada venda'))
        if len(gains):
            fig.add_trace(go.Scatter(x=gains['exit_date'], y=gains['saida'], mode='markers',
                                      marker=dict(symbol='circle', size=10, color='#4caf50', line=dict(color='black', width=1)),
                                      name='Saída GAIN'))
        if len(losses):
            fig.add_trace(go.Scatter(x=losses['exit_date'], y=losses['saida'], mode='markers',
                                      marker=dict(symbol='x', size=12, color='#f44336', line=dict(color='black', width=1)),
                                      name='Saída LOSS'))
    fig.update_layout(
        height=700, xaxis_rangeslider_visible=False,
        hovermode='x unified', template='plotly_white',
        margin=dict(l=10,r=10,t=30,b=10),
        legend=dict(orientation='h', yanchor='bottom', y=1.02, xanchor='left', x=0),
    )
    st.plotly_chart(fig, use_container_width=True)

with tab2:
    if not tr.empty:
        figeq = go.Figure()
        figeq.add_trace(go.Scatter(x=tr['exit_date'], y=tr['equity'], mode='lines',
                                    line=dict(color='#1f77b4', width=2), name='Equity'))
        figeq.add_hline(y=capital, line_dash='dash', line_color='gray', annotation_text='Capital inicial')
        figeq.update_layout(height=500, template='plotly_white',
                            xaxis_title='Data', yaxis_title='Patrimônio (R$)',
                            margin=dict(l=10,r=10,t=30,b=10))
        st.plotly_chart(figeq, use_container_width=True)
    else:
        st.info("Sem trades para plotar.")

with tab3:
    if not tr.empty:
        tr_show = tr.copy()
        tr_show['entry_date'] = tr_show['entry_date'].dt.strftime('%d/%m/%Y')
        tr_show['exit_date']  = tr_show['exit_date'].dt.strftime('%d/%m/%Y')
        tr_show = tr_show[['setup','entry_date','exit_date','entry','stop','alvo','saida','dias','resultado','equity']]
        tr_show.columns = ['Setup','Entrada','Saída','Preço entrada','Stop','Alvo','Preço saída','Dias','Resultado (R$)','Equity (R$)']
        st.dataframe(tr_show.style.format({
            'Preço entrada':'{:.2f}','Stop':'{:.2f}','Alvo':'{:.2f}','Preço saída':'{:.2f}',
            'Resultado (R$)':'R$ {:,.2f}','Equity (R$)':'R$ {:,.2f}'
        }), use_container_width=True, height=500)
        csv = tr.to_csv(index=False).encode('utf-8')
        st.download_button("📥 Baixar trades em CSV", csv, f"trades_{ticker}.csv", "text/csv")
    else:
        st.info("Sem trades para exibir.")

with tab4:
    st.json(params)
    st.caption("Regras resumidas:")
    st.markdown(f"""
    - **9.3 Compra**: MME{mme_curta} subindo 2 candles + candle com mínima menor que anterior
    - **Filtros**: {'MME'+str(mme_media)+' subindo' if usar_media else ''} {'| MME'+str(mme_longa)+' subindo' if usar_longa else ''} {'| MME'+str(mme_xl)+' subindo' if usar_xl else ''}
    - **Entrada**: 1 tick acima da máxima do candle de gatilho
    - **Stop**: 1 tick abaixo da mínima do candle de gatilho
    - **Alvo**: {alvo_R:.1f} × risco (posição sai 100% junto)
    - **9.2 Venda** é o espelho perfeito do 9.3 para o lado vendido
    """)

st.divider()
st.caption("⚠️ Backtest histórico não garante resultado futuro. Dados do Yahoo Finance podem ter ajustes por proventos/splits.")
