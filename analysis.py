import os
import pandas as pd
import numpy as np
import networkx as nx
from sklearn.preprocessing import StandardScaler
from sklearn.metrics.pairwise import euclidean_distances
import matplotlib.pyplot as plt

DATA_PATH = "volleyball_ncaa_div1_2022_23.csv"

TEAM_COL_CANDIDATES = ["Team", "TEAM", "team", "School", "SCHOOL", "school"]

FEATURES_WANTED = [
    "assists_per_set",
    "kills_per_set",
    "digs_per_set",
    "blocks_per_set",
    "hitting_pctg",
]

THRESHOLD = 2.0
TOP_K = 10


def find_team_col(df):
    for c in TEAM_COL_CANDIDATES:
        if c in df.columns:
            return c
    raise ValueError("Team column not found.")


def require_columns(df, cols):
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")


def print_top(metric_name, series, k=10):
    print(f"\nTop {k} by {metric_name}:")
    for i, (name, val) in enumerate(series.sort_values(ascending=False).head(k).items(), start=1):
        print(f"{i}. {name}: {val:.6f}")


def main():
    if not os.path.exists(DATA_PATH):
        print("Dataset not found.")
        return 1

    df = pd.read_csv(DATA_PATH)

    team_col = find_team_col(df)
    require_columns(df, FEATURES_WANTED)

    work = df[[team_col] + FEATURES_WANTED].copy()
    work[FEATURES_WANTED] = work[FEATURES_WANTED].apply(pd.to_numeric, errors="coerce")
    work = work.dropna(subset=FEATURES_WANTED)

    teams = work[team_col].astype(str).tolist()

    scaler = StandardScaler()
    X = scaler.fit_transform(work[FEATURES_WANTED].values)

    dist = euclidean_distances(X)

    G = nx.Graph()
    G.add_nodes_from(teams)

    n = len(teams)
    for i in range(n):
        for j in range(i + 1, n):
            if dist[i, j] < THRESHOLD:
                G.add_edge(teams[i], teams[j])

    print("\n--- Network Summary ---")
    print(f"Nodes: {G.number_of_nodes()}")
    print(f"Edges: {G.number_of_edges()}")

    degree_c = nx.degree_centrality(G)
    betweenness_c = nx.betweenness_centrality(G)
    pagerank_c = nx.pagerank(G)

    results = pd.DataFrame({
        "Team": teams,
        "DegreeCentrality": [degree_c.get(t, 0.0) for t in teams],
        "BetweennessCentrality": [betweenness_c.get(t, 0.0) for t in teams],
        "PageRank": [pagerank_c.get(t, 0.0) for t in teams],
    }).sort_values(by="PageRank", ascending=False)

    print_top("Degree Centrality", results.set_index("Team")["DegreeCentrality"], TOP_K)
    print_top("Betweenness Centrality", results.set_index("Team")["BetweennessCentrality"], TOP_K)
    print_top("PageRank", results.set_index("Team")["PageRank"], TOP_K)

    results.to_csv("centrality_results.csv", index=False)

    plt.figure(figsize=(12, 12))
    pos = nx.spring_layout(G, k=0.15, seed=42)
    nx.draw(G, pos, node_size=30, alpha=0.6, with_labels=False)
    plt.title("NCAA Volleyball Performance Similarity Network (2022–2023)")
    plt.savefig("network.png", dpi=200)
    plt.show()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())