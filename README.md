# Reddit Hostility Monitor (COSC 31001 Project 2 dashboard)

An interactive dashboard for a Reddit **Community Safety Lead**: where do hostile
cross-community links come from, and which communities should be monitored first?

## Run it

**Option A: public link (no install).** The deployed app runs on Streamlit Community Cloud:
**https://reddit-hostility-monitor.streamlit.app/**

**Option B: run locally with one command.** With Python 3.10+ installed:

```
pip install -r requirements.txt && streamlit run app.py
```

The app opens at http://localhost:8501.

## What's inside

| View | Interaction |
|---|---|
| Headline numbers | Update with every filter |
| 1. Cluster map (PCA of 2,391 subreddits) | Box or lasso **select**; hover **tooltips**; **zoom and pan** |
| 2. Hub network | **Linked highlighting**: non-selected hubs turn grey |
| 3. Hostile links per month | Follows the selection; zoom and pan |
| 4. Top 10 senders | Follows the selection |
| 5. Quarter-by-quarter bars | **Animation** with play button and time slider |
| Details on demand | **Drill-down** to one subreddit: ego network, timeline |
| Search | Keyword **retrieval** over 220,000+ post titles, ranked by TF-IDF cosine score |

The sidebar holds the **filters**: a short how-to note, one community group, one-click year buttons (or a custom date range) and minimum activity. These were simplified after the usability test.

Accessibility: the Okabe-Ito colour-blind-safe palette; each cluster also has its own marker
shape, line dash and bar pattern, so no meaning is carried by colour alone. All controls are
standard Streamlit widgets and can be reached with the keyboard (Tab / arrow keys).

## Data files (`data/`)

Made by `06_dashboard_data.py` in the code bundle from the cleaned data:
`subreddits.parquet`, `monthly.parquet`, `hostile_edges.parquet`, `titles.parquet`.

## Sources

- Kumar, S., Hamilton, W. L., Leskovec, J., & Jurafsky, D. (2018). Community interaction and conflict on the web. *Proceedings of the 2018 World Wide Web Conference*, 933–943. Data: https://snap.stanford.edu/data/soc-RedditHyperlinks.html
- daspartho. (2022). *subreddit-posts* [Data set]. Hugging Face. https://huggingface.co/datasets/daspartho/subreddit-posts (Apache-2.0)
