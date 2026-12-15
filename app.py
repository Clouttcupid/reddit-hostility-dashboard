"""
Reddit Hostility Monitor - interactive dashboard for the Community Safety Lead.
Run from this folder with:   streamlit run app.py

Design follows Shneiderman's mantra:
  1. Overview first   - headline numbers, cluster map, hub network
  2. Zoom and filter  - sidebar filters, lasso/box selection, zoomable charts
  3. Details on demand - pick one subreddit: its ego network, timeline and post titles
"""
import re
import numpy as np
import pandas as pd
import networkx as nx
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="Reddit Hostility Monitor", layout="wide")

# Okabe-Ito colour-blind-safe palette + a different marker shape per cluster,
# so no meaning is carried by colour alone
ORDER = ["Drama & Callout", "Debate & Commentary", "Hobby & Meme", "Quick Link-Sharers"]
COLOURS = dict(zip(ORDER, ["#D55E00", "#CC79A7", "#0072B2", "#56B4E9"]))
SYMBOLS = dict(zip(ORDER, ["circle", "square", "triangle-up", "diamond"]))
GREY = "#BDBDBD"


# ---------------- Data (cached so the app stays fast) ----------------
@st.cache_data
def load():
    subs = pd.read_parquet("data/subreddits.parquet")
    monthly = pd.read_parquet("data/monthly.parquet")
    edges = pd.read_parquet("data/hostile_edges.parquet")
    titles = pd.read_parquet("data/titles.parquet")
    return subs, monthly, edges, titles


@st.cache_resource
def search_index(clean_text):
    vec = TfidfVectorizer(min_df=3, max_df=0.5)
    return vec, vec.fit_transform(clean_text.fillna(""))


subs, monthly, edges, titles = load()
vec, X = search_index(titles["clean"])

# ---------------- Sidebar: filters (zoom and filter) ----------------
st.sidebar.header("Filters")
st.sidebar.info("**How to use:** pick a community group and a year below. "
                "Every chart on the page updates to match.")
group = st.sidebar.radio("1. Community group", ["All groups"] + ORDER)
clusters = ORDER if group == "All groups" else [group]
months = sorted(pd.to_datetime(monthly["month"].unique()))
year = st.sidebar.radio("2. Year", ["All years", "2014", "2015", "2016", "2017 (Jan–Apr)", "Custom range"], horizontal=True)
if year == "All years":
    start, end = months[0], months[-1]
elif year == "Custom range":
    start, end = st.sidebar.select_slider(
        "Custom date range", options=months, value=(months[0], months[-1]),
        format_func=lambda m: pd.Timestamp(m).strftime("%b %Y"))
else:
    y = int(year[:4])
    start, end = pd.Timestamp(f"{y}-01-01"), pd.Timestamp(f"{y}-12-01")
with st.sidebar.expander("More filters"):
    min_links = st.slider("Only subreddits that sent at least this many links", 30, 500, 30, step=10)
st.sidebar.caption("Tip: drag a box or lasso on the cluster map to select subreddits. "
                   "Every other chart updates to your selection. Double-click the map to clear it.")

f_subs = subs[subs["cluster"].isin(clusters) & (subs["links_sent"] >= min_links)]
f_month = monthly[monthly["source"].isin(f_subs["subreddit"]) &
                  monthly["month"].between(start, end)]

# ---------------- Header and headline numbers (overview first) ----------------
st.title("Reddit Hostility Monitor")
st.markdown("**Big Idea:** one group of communities, *Drama & Callout*, is about a fifth of active subreddits "
            "but sends most of Reddit's hostile cross-community links. Monitoring that group and its top hubs "
            "covers most of the problem.")

host_total = f_month["hostile"].sum()
dc_share = f_month.loc[f_month.cluster == "Drama & Callout", "hostile"].sum() / max(host_total, 1)
c1, c2, c3, c4 = st.columns(4)
c1.metric("Subreddits shown", f"{len(f_subs):,}")
c2.metric("Hostile links in range", f"{host_total:,}")
c3.metric("Hostile share of all links", f"{host_total / max(f_month['links'].sum(), 1):.1%}")
c4.metric("Sent by Drama & Callout", f"{dc_share:.0%}")

# ---------------- View 1: cluster map (select / brush) ----------------
left, right = st.columns([1.1, 1])
with left:
    st.subheader("1. Cluster map: select subreddits")
    fig = px.scatter(f_subs, x="pc1", y="pc2", color="cluster", symbol="cluster",
                     color_discrete_map=COLOURS, symbol_map=SYMBOLS, category_orders={"cluster": ORDER},
                     hover_name="subreddit",
                     hover_data={"pc1": False, "pc2": False, "cluster": True, "links_sent": ":,",
                                 "hostile_share": ":.1%"},
                     labels={"pc1": "PC1: more negative and angry →", "pc2": "PC2: more positive tone →",
                             "hostile_share": "Hostile share", "links_sent": "Links sent"})
    fig.update_traces(marker=dict(size=6, opacity=0.65))
    fig.update_layout(height=430, margin=dict(l=10, r=10, t=10, b=10), dragmode="lasso",
                      legend=dict(orientation="h", y=-0.2, title=None))
    event = st.plotly_chart(fig, use_container_width=True, on_select="rerun", key="map",
                            selection_mode=("points", "box", "lasso"))

selected = []
if event and event.selection and event.selection.points:
    selected = [p["hovertext"] for p in event.selection.points if "hovertext" in p]
sel_subs = f_subs[f_subs["subreddit"].isin(selected)] if selected else f_subs
sel_label = f"your {len(sel_subs):,} selected subreddits" if selected else "all subreddits shown"

# ---------------- View 2: hub network (linked highlighting) ----------------
with right:
    st.subheader("2. Hostile-link network of the top hubs")
    e = edges[edges["month"].between(start, end)]
    e = e[e["source"].isin(f_subs["subreddit"])]
    agg = e.groupby(["source", "target"])["weight"].sum().reset_index()
    top_nodes = f_subs.nlargest(40, "pagerank_source")["subreddit"].tolist()
    sub_e = agg[agg["source"].isin(top_nodes) & agg["target"].isin(top_nodes) & (agg["weight"] >= 3)]
    G = nx.from_pandas_edgelist(sub_e, "source", "target", "weight")
    if G.number_of_nodes() > 0:
        pos = nx.spring_layout(G, k=1.2, seed=7)
        ex, ey = [], []
        for u, v in G.edges():
            ex += [pos[u][0], pos[v][0], None]; ey += [pos[u][1], pos[v][1], None]
        info = subs.set_index("subreddit")
        nodes = list(G.nodes())
        hl = set(sel_subs["subreddit"]) if selected else set(nodes)
        net = go.Figure()
        net.add_trace(go.Scatter(x=ex, y=ey, mode="lines", line=dict(width=0.5, color="#CCCCCC"),
                                 hoverinfo="skip", showlegend=False))
        net.add_trace(go.Scatter(
            x=[pos[n][0] for n in nodes], y=[pos[n][1] for n in nodes], mode="markers+text",
            text=[n if info.loc[n, "pagerank_source"] > 0.006 else "" for n in nodes],
            textposition="top center", textfont=dict(size=9),
            marker=dict(size=[8 + 900 * info.loc[n, "pagerank_source"] for n in nodes],
                        color=[COLOURS[info.loc[n, "cluster"]] if n in hl else GREY for n in nodes],
                        symbol=[SYMBOLS[info.loc[n, "cluster"]] for n in nodes],
                        line=dict(width=0.5, color="white")),
            hovertext=[f"r/{n}<br>{info.loc[n, 'cluster']}<br>Hostile links sent: {int(info.loc[n, 'hostile_links']):,}"
                       for n in nodes], hoverinfo="text", showlegend=False))
        net.update_layout(height=430, margin=dict(l=10, r=10, t=10, b=10),
                          xaxis=dict(visible=False), yaxis=dict(visible=False))
        st.plotly_chart(net, use_container_width=True)
        st.caption("Node size = PageRank as a source of hostile links. Grey = not in your selection.")
    else:
        st.info("No hub links in this filter.")

# ---------------- View 3: time series (zoom and pan) + View 4: top hubs ----------------
a, b = st.columns([1.4, 1])
sel_month = f_month[f_month["source"].isin(sel_subs["subreddit"])]
with a:
    st.subheader(f"3. Hostile links per month, by group: {sel_label}")
    ts = sel_month.groupby(["month", "cluster"])["hostile"].sum().reset_index()
    fig = px.line(ts, x="month", y="hostile", color="cluster", color_discrete_map=COLOURS,
                  category_orders={"cluster": ORDER}, labels={"hostile": "Hostile links", "month": ""})
    for tr in fig.data:
        tr.line.dash = {"Drama & Callout": "solid", "Debate & Commentary": "dash",
                        "Hobby & Meme": "dot", "Quick Link-Sharers": "dashdot"}[tr.name]
    fig.update_layout(height=340, margin=dict(l=10, r=10, t=10, b=10),
                      legend=dict(orientation="h", y=-0.25, title=None), hovermode="x unified")
    st.plotly_chart(fig, use_container_width=True)
with b:
    st.subheader("4. Top 10 individual subreddits sending hostile links")
    st.caption("Each bar is one subreddit. Pick one under 'Details on demand' below to see who it attacks.")
    top = sel_month.groupby(["source", "cluster"])["hostile"].sum().nlargest(10).reset_index()[::-1]
    fig = px.bar(top, x="hostile", y="source", color="cluster", orientation="h", color_discrete_map=COLOURS,
                 category_orders={"cluster": ORDER}, labels={"hostile": "Hostile links", "source": ""},
                 text="hostile", pattern_shape="cluster",
                 pattern_shape_map=dict(zip(ORDER, ["", "/", ".", "x"])))
    fig.update_layout(height=340, margin=dict(l=10, r=10, t=10, b=10), showlegend=False,
                      yaxis=dict(categoryorder="total ascending"))
    st.plotly_chart(fig, use_container_width=True)

# ---------------- View 5: animation over time (dynamic view) ----------------
st.subheader("5. How hostility moves over time: press ▶ to play")
q = f_month.copy()
q["quarter"] = pd.to_datetime(q["month"]).dt.to_period("Q").astype(str)
anim = q.groupby(["quarter", "cluster"])["hostile"].sum().reset_index()
full = pd.MultiIndex.from_product([sorted(anim.quarter.unique()), ORDER], names=["quarter", "cluster"])
anim = anim.set_index(["quarter", "cluster"]).reindex(full, fill_value=0).reset_index()
fig = px.bar(anim, x="hostile", y="cluster", color="cluster", animation_frame="quarter", orientation="h",
             color_discrete_map=COLOURS, category_orders={"cluster": ORDER},
             range_x=[0, anim["hostile"].max() * 1.1], labels={"hostile": "Hostile links in the quarter", "cluster": ""})
fig.update_layout(height=320, margin=dict(l=10, r=10, t=10, b=10), showlegend=False)
st.plotly_chart(fig, use_container_width=True)
st.caption("Drama & Callout leads in every quarter. Its hostile links grow as Reddit grows, "
           "while the hostile share of all links stays near 11%: a steady pattern, not a one-off spike.")

# ---------------- Details on demand: one subreddit ----------------
st.divider()
st.header("Details on demand: one subreddit")
choices = sel_subs.sort_values("hostile_links", ascending=False)["subreddit"].tolist()
if not choices:
    st.stop()
pick = st.selectbox("Choose one subreddit to inspect (ordered by hostile links sent, most first)", choices)
row = subs.set_index("subreddit").loc[pick]
d1, d2, d3, d4 = st.columns(4)
d1.markdown(f"**Cluster**  \n{row['cluster']}")
d2.metric("Links sent", f"{int(row['links_sent']):,}")
d3.metric("Hostile share", f"{row['hostile_share']:.1%}")
d4.metric("Hostile links received", f"{int(row['hostile_received']):,}")

g1, g2 = st.columns([1, 1])
with g1:
    st.subheader(f"Ego network of r/{pick}")
    ego = edges[((edges.source == pick) | (edges.target == pick)) & edges["month"].between(start, end)]
    ego = ego.groupby(["source", "target"])["weight"].sum().reset_index()
    ego = pd.concat([ego[ego.source == pick].nlargest(12, "weight"), ego[ego.target == pick].nlargest(8, "weight")])
    if len(ego):
        EG = nx.from_pandas_edgelist(ego, "source", "target", "weight", create_using=nx.DiGraph)
        # Ego layout: the chosen subreddit in the centre, its targets on the right,
        # the communities that attack it on the left
        pos = {pick: np.array([0.0, 0.0])}
        outs = [t for t in ego[ego.source == pick].target if t != pick]
        ins = [s_ for s_ in ego[ego.target == pick].source if s_ != pick and s_ not in outs]
        for i, n in enumerate(outs):
            a_ = np.pi / 2 - np.pi * (i + 0.5) / max(len(outs), 1)
            pos[n] = np.array([np.cos(a_), np.sin(a_)])
        for i, n in enumerate(ins):
            a_ = np.pi / 2 + np.pi * (i + 0.5) / max(len(ins), 1)
            pos[n] = np.array([np.cos(a_), np.sin(a_)])
        efig = go.Figure()
        for _, r in ego.iterrows():
            out = r.source == pick
            efig.add_annotation(x=pos[r.target][0], y=pos[r.target][1], ax=pos[r.source][0], ay=pos[r.source][1],
                                xref="x", yref="y", axref="x", ayref="y", showarrow=True, arrowhead=2,
                                arrowwidth=1 + np.log1p(r.weight) / 2,
                                arrowcolor="#D55E00" if out else "#0072B2", opacity=0.6)
        others = [n for n in EG.nodes() if n != pick]
        efig.add_trace(go.Scatter(x=[pos[n][0] for n in others], y=[pos[n][1] for n in others],
                                  mode="markers+text", text=others, textposition="top center",
                                  textfont=dict(size=9), marker=dict(size=10, color=GREY), hoverinfo="text"))
        efig.add_trace(go.Scatter(x=[0], y=[0], mode="markers+text", text=[f"r/{pick}"], textposition="bottom center",
                                  marker=dict(size=22, color=COLOURS[row["cluster"]], symbol=SYMBOLS[row["cluster"]])))
        efig.update_layout(height=420, showlegend=False, margin=dict(l=10, r=10, t=10, b=10),
                           xaxis=dict(visible=False), yaxis=dict(visible=False))
        st.plotly_chart(efig, use_container_width=True)
        st.caption("Right side, orange arrows = communities it sends hostile links TO (top 12). "
                   "Left side, blue arrows = communities that send hostile links to IT (top 8). "
                   "Arrow thickness = number of links.")
    else:
        st.info("No hostile links in this date range.")
with g2:
    st.subheader(f"r/{pick} over time")
    m = monthly[(monthly.source == pick) & monthly["month"].between(start, end)]
    fig = go.Figure()
    fig.add_trace(go.Bar(x=m["month"], y=m["links"] - m["hostile"], name="Other links", marker_color=GREY))
    fig.add_trace(go.Bar(x=m["month"], y=m["hostile"], name="Hostile links", marker_color="#D55E00",
                         marker_pattern_shape="/"))
    fig.update_layout(barmode="stack", height=420, margin=dict(l=10, r=10, t=10, b=10),
                      legend=dict(orientation="h", y=-0.15))
    st.plotly_chart(fig, use_container_width=True)

# ---------------- Text: search the post titles (information retrieval) ----------------
st.subheader("Search post titles")
st.caption("Searches 220,000+ titles from 227 popular subreddits, ranked by TF-IDF cosine similarity.")
query = st.text_input("Keyword search", value="banned subreddit drama")
if query.strip():
    clean_q = " ".join(re.sub(r"[^a-z\s]", " ", query.lower()).split())
    scores = cosine_similarity(vec.transform([clean_q]), X).ravel()
    best = scores.argsort()[::-1][:15]
    res = titles.iloc[best][["subreddit", "cluster", "title"]].copy()
    res["cluster"] = res["cluster"].fillna("Not profiled")
    res.insert(0, "score", scores[best].round(3))
    res = res[res.score > 0]
    st.dataframe(res, use_container_width=True, hide_index=True)

st.caption("Data: Kumar et al. (2018), Reddit Hyperlink Network, Stanford SNAP; post titles from "
           "daspartho/subreddit-posts (Hugging Face, Apache-2.0). Built with Streamlit and Plotly.")
