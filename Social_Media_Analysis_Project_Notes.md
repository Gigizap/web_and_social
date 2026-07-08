# Social Media Analysis — Project Notes & Approach

Course: **Web and Social Media Search and Analysis** (Prof. Marco Viviani, UniMiB — BSc AI)
Track chosen: **Project 1 — Social Media Analysis** (not Social Search).

These notes summarise the project requirements and the main points of the relevant lecture
decks, so the whole group has one reference. Each summary cites the **source deck** it comes from.

---

## Part A — What the project asks for

*Source: `PROJECT INSTRUCTIONS.pdf`*

- **Groups** of 2 (max 3).
- Pick a **topic** (keyword and/or hashtag) *or* a set of **known users** of your choice.
- Then do all of the following:
  1. **Objective** — define what you want to discover/describe (the phenomenon).
  2. **Data collection** — text, network-related data, metadata.
  3. **Analysis — BOTH are required:**
     - **Network Analysis** (e.g. centrality measures, community detection).
     - **Content Analysis** (e.g. sentiment analysis, emotion analysis, NER).
  4. **Visualization.**
- Example past projects (for inspiration only — *new ideas are encouraged*): US Elections 2020,
  #FlatEarth, F1/Ferrari community analysis, #CrazyPizza (aspect-based sentiment).

### Deliverables
- **Final report** (+ presentation).
- **Data.**
- **Source code** (+ a `readme` file).
- Shared via a **Google Drive folder** named `WSA_surname1_surname2_...`, shared with the
  professor + tutors listed in the instructions.
- **Deadline:** at least **7 days before** the written exam. Project must be submitted *with* an exam sitting.
- **Presentation:** ~15 min PowerPoint; **each group member presents an aspect**.

### The report must discuss (and how points are assigned — max 8)
| Section | What to write | Points |
|---|---|---|
| **Objective** | What phenomenon you want to discover/describe | Completeness & clarity — **1** |
| **Data** | Collection strategy + description of available data | Correctness — **1** |
| **Models** | The analysis models used | Correctness — **2.5** |
| **Results** | Analysis, visualization, discussion | Completeness & clarity — **2.5** + Effectiveness of visualizations — **1** |

> Note: **Models** and **Results** together are worth **6 of 8 points** — invest most effort there.

---

## Part B — Recommended approach (end-to-end pipeline)

1. **Pick a topic with tension/structure.** Good topics have (a) enough volume of posts, (b) more
   than one "camp" or community, and (c) opinion/emotion in the text. Polarised or event-driven
   topics (elections, a sports rivalry, a product launch, a controversy) work best because they
   give you *both* interesting network structure *and* interesting content.
2. **Define a sharp objective + a few questions/hypotheses.** e.g. "Are pro/anti communities
   separated (echo chambers)? Who are the hubs/influencers? Does sentiment differ per community?
   Which entities are most discussed and with what sentiment?"
3. **Collect data** (see LAB mapping below). Capture *both*:
   - **Network signal:** follows, retweets/reposts, mentions, replies, quotes → edges.
   - **Content + metadata:** post text, author, timestamp, hashtags, likes, language.
4. **Build the graph.** Decide nodes (users, or hashtags) and edges (mention/retweet/reply/follow;
   directed or undirected; weighted by interaction count). Store as edge list / adjacency list.
5. **Network Analysis:** basic stats (order, size, density, degree distribution, components) →
   **centrality** (degree, closeness, betweenness) → **community detection** (Louvain, etc.) →
   interpret (hubs, bridges, echo chambers, assortativity).
6. **Content Analysis:** clean text → **sentiment/emotion** (VADER/lexicon or a model) and/or
   **NER** (entities discussed) → optionally aspect-based sentiment → cross with communities/time.
7. **Cross the two analyses** — this is what makes a project stand out: e.g. *sentiment per
   community*, *emotion over time around an event*, *entities per hub*.
8. **Visualize:** network layout coloured by community (Gephi/NetworkX), sentiment bar/stacked
   charts, time series, word clouds, aspect pie charts.
9. **Write the report** in the 4-section structure above; make each visualization answer a question.

### Suggested Python stack
- Data: **Bluesky API** (LAB 2 — Twitter/X is now paywalled), web scraping (LAB 1).
- Graph: **NetworkX**; visualization: **Gephi**, matplotlib/plotly.
- Sentiment: **VADER**, SentiWordNet, NRC EmoLex, or a transformer model.
- NER: **spaCy**, or CRF-based / transformer NER.

### Which LAB helps which step (labs are in the ZIP files)
| Step | Lab |
|---|---|
| Data collection (scraping) | LAB 1 — Python and Web Scraping |
| Data collection (social API) | LAB 2 — Bluesky API |
| Network analysis | LAB 3 — Graph Analysis |
| Community detection | LAB 4 — Community Detection |
| Sentiment analysis | LAB 5 — Sentiment Analysis |
| NER | LAB 6 — NER |
| (Social Search track only) | LAB 7 — IR & Social Search, LAB 8 — RAG & Gen-IR |

---

## Part C — Main points from the relevant lecture decks

### 02 · The Social Web
*Source: `02_WSA_The_Social_Web`*

- Social media = interactive Web 2.0 apps built on **User-Generated Content (UGC)**, user
  profiles, and links between profiles → online social networks.
- Conceptual background: **social presence** & **media richness** (media differ in intimacy/
  immediacy and information richness); **self-presentation**; the **7 functional building blocks**.
- **Types of data** you can analyse: articles, posts, tweets, threads, reviews, images/videos.
- **Key split that defines this project — analyses of the social web fall into two macro-categories:**
  - **Social Network Analysis** → centrality, community detection, …
  - **Social Content Analysis** → NLP, text mining, …
  (Your project must do **one of each**.)
- Tools mentioned: R/Python libraries, **Gephi**, **Neo4j**, Tableau; platform-internal analytics.

### 03–04 · Network & Graph Theory
*Source: `03_WSA_Network_Graph_Theory`, `04_WSA_Network_Graph_Theory`*

- A **network = graph** `G = (V, E)`: vertices/nodes + edges/arcs; both can carry attributes.
  **SNA = investigating social structures via graph theory.**
- **Directed vs undirected** (e.g. Twitter follow = directed; Facebook friendship = undirected).
- Core vocabulary: **degree** (in-/out-degree for directed), min/max/**average degree**,
  **handshaking lemma** (Σdegree = 2·|E|), neighbourhood, isolated/regular/complete graphs.
- **Walk / trail / path / cycle / circuit**; **length**, **distance** (shortest path),
  **eccentricity**, **radius**, **diameter**.
- **Connectivity**: connected graph, **connected components**, **articulation points** & **bridges**
  (removal disconnects the graph — resilience). Directed: **strongly/weakly connected components (SCCs)**.
- **Clique** (fully connected subset): maximal vs maximum clique.
- **Clustering coefficient** — how close a node's neighbours are to being a clique:
  - **Local** `cc(v)` — density among a node's neighbours.
  - **Average** — mean of local coefficients.
  - **Global / transitivity** — closed triples ÷ all triples.
- **Representations**: adjacency matrix, incidence matrix, **adjacency list** (efficient for sparse
  social graphs). Also: labeled/**weighted** graphs, trees, DFS/BFS traversal.
- Social mapping: actors need not be people (can be posts, hashtags, objects); ties can be
  emotional or hierarchical.

### 05 · Complex Networks
*Source: `05_WSA_Complex_Networks`*

- Real interaction networks are **complex systems** — "the result is different from the sum of the
  parts"; behaviour comes from interactions and shows **emergent** collective phenomena.
- Baselines: **regular networks** (fixed structure, entropy ≈ 0) and **random / Erdős–Rényi
  graphs** (edges with probability p). Real networks resemble **neither** exactly.
- **Ego-centric** (around one node) vs **socio-centric** (whole) networks.
- **Four hallmark properties of complex/social networks:**
  1. **Small-world** — short paths between any two nodes ("six degrees"; Milgram, Erdős number,
     Bacon number). Enables fast information (and disease) spread.
  2. **Clustering** — friends of friends tend to be friends (high clustering coefficient vs a random net).
  3. **Strength of weak ties** (Granovetter) — weak ties act as **bridges** between clusters;
     measured via shortcut bridges, **neighbourhood overlap**, or interaction frequency.
  4. **Scale-free** — power-law degree distribution: a few **hubs** with very many links;
     arises via **preferential attachment** ("rich get richer"). Hubs = influencers/connectors,
     critical for spread and for cohesion (and vulnerability if removed).

### 06 · Metrics for Social Network Analysis  ← core for Network Analysis
*Source: `06_WSA_Metrics_SNA`*

- Three families of metrics: **connection**, **distribution**, **segmentation**.
- **Connection:** **homophily** (ties to similar actors → filter bubbles/echo chambers),
  multiplexity, **reciprocity**, **network closure / triadic closure**, proximity.
- **Distribution:** **bridges**, **density** (actual ÷ possible edges), **distance**, structural holes,
  tie strength, and — most importantly — **CENTRALITY**.
- **Centrality measures (know these — they are the heart of the network analysis):**
  - **Degree centrality** `c_D(v) = d(v)` — number of connections; in-degree ≈ popularity,
    out-degree ≈ gregariousness. Normalised: ÷ (n−1). "Immediate risk" of catching what flows.
  - **Closeness centrality** `c_C(v) = 1 / Σ d(v,u)` — how *quickly* a node reaches all others →
    fast information dissemination / influence.
  - **Betweenness centrality** `c_B(v) = Σ σ_st(v)/σ_st` — how often a node lies on shortest paths →
    a **bridge/broker** controlling information flow between groups.
  - **Delta centrality** — a node's importance = its contribution to network "performance"
    (connectivity or efficiency) when removed.
- **Segmentation:** cliques, social circles, clustering coefficient, **cohesion / structural
  cohesion** (= node connectivity: min nodes/ties to remove to disconnect a group).
- Tooling: **Neo4j** graph algorithms library (shortest path, centrality, PageRank, community
  detection, modularity).

### 07–08 · Community Detection  ← core for Network Analysis
*Source: `07_WSA_Community_Detection`, `08_WSA_Community_Detection`*

- **Community** = a group of nodes with **high internal** and **low external** connectivity;
  often modular/nested, and functionally meaningful. (Broader/looser term: *cohesive subgroup*.)
- **Observable** communities (explicit groups, hashtags, friendships) vs **latent** communities
  (inferred by algorithms/network analysis/topic modelling).
- **Why detect communities:** discover functionally-related groups, study inter-group interaction
  (e.g. **echo chambers** in polarised topics — then run sentiment per community), infer missing
  node attributes, predict unobserved links.
- Related concepts: **scale-free**, **preferential attachment**, **assortativity** (Pearson `r`:
  do similar-degree/attribute nodes connect? social networks are usually **assortative**;
  hubs may link to or avoid hubs). Assortativity affects the **giant component** and resilience.
- **Clustering vs community detection vs partitioning:** clustering works on a distance matrix
  (data not linked); community detection & partitioning use the graph directly (data linked).
- **Algorithm families (pick one and justify it):**
  - **Hierarchical** — agglomerative (merge) or divisive (split).
  - **Modularity-based** — **modularity Q** measures how far community structure is from random
    (`Q≈1` strong, `Q≈0` none). **Louvain** (fast, local modularity optimisation, hierarchical;
    non-overlapping, undirected) and **Girvan–Newman** (iteratively remove highest
    **edge-betweenness** edges).
  - **Label propagation (LPA)** — nodes adopt the majority label of neighbours.
  - **Random-walk based** — **Walktrap**, **Infomap**.
  - **Graph partitioning** — spectral clustering, **Kernighan–Lin** (minimise cut size), FluidC, METIS.
- **Practical default:** **Louvain** (via NetworkX/`python-louvain`/Gephi) — fast, standard, gives
  a modularity score you can report. Girvan–Newman for small graphs / didactic clarity.

### 09–10 · Sentiment Analysis  ← core for Content Analysis
*Source: `09_WSA_Sentiment_Analysis`, `10_WSA_Sentiment_Analysis`*

- Two basic tasks: **emotion recognition** (categorise happiness/sadness/anger/… ) and
  **polarity detection** (positive / negative / neutral). Sentiment analysis ⊂ affective computing.
- **Emotion models:** **Ekman's 6 basic emotions**; **Plutchik's wheel**; the **circumplex model**
  (two axes: **valence** = positivity/negativity, **arousal** = intensity).
- **Opinion = quintuple `(e, g, s, h, t)`**: entity, aspect/target, sentiment, holder, time.
  Sentiment itself = `(type, orientation, intensity)`; orientation/polarity = pos/neg/neutral.
- **Aspect-based sentiment analysis (ABSA)** — sentiment per *aspect* of an entity (e.g. a camera's
  *picture quality* vs *battery* vs *weight*); summarise as an **aspect-based opinion summary**
  (counts/% pos vs neg per aspect). *(This is exactly the #CrazyPizza example.)*
- **Three approach families:**
  1. **Knowledge-based (lexicon)** — accessible/cheap, but weak on linguistic rules
     (negation "not happy", context).
  2. **Supervised (ML/DL)** — learn from an annotated corpus.
  3. **Hybrid** — lexicons as extra features for a supervised model.
- **Lexicons / resources:** **WordNet**, **SentiWordNet** (pos/neg/obj per synset), **AFINN**
  (−5…+5 unigrams), **VADER** (rule-based, **best for social-media / short informal text**:
  handles negation, intensifiers, capitalisation, emojis, slang), **SenticNet**; emotion lexicons:
  **NRC EmoLex**, **LIWC**, **WordNet-Affect**. Datasets: **SemEval**, Stanford Sentiment, Amazon,
  Yelp.
- **Challenges (mention in Models/discussion):** negation, intensifiers/diminishers, figurative
  language, and **ambiguity** — syntactic, semantic, pragmatic, and **emotional** (irony/sarcasm,
  e.g. "can't wait 😊" vs "can't wait…").

### 11 · Named Entity Recognition, Linking, Disambiguation  ← content-analysis option
*Source: `11_WSA_NER_NEL_NED`*

- **NER** — identify & classify entities (Person, Organization, Location, Date, …) → structured info
  (an Information Extraction task).
- **NEL** — link a mention to a **unique entry in a knowledge base** (Wikidata / DBpedia / YAGO),
  via URLs or **RDF triples** (subject–predicate–object).
- **NED** — **disambiguate** when one term maps to several entities (context decides); related to
  **Word Sense Disambiguation**; classic method = **Lesk algorithm** (definition overlap).
- **NER as a sequence-labelling problem:** classic model = **Conditional Random Fields (CRF)**
  (models `P(Y|X)` with emission + transition feature functions); modern = **RNN/LSTM/Transformer**
  models, often outperforming CRF.
- **Social-media challenges:** short/noisy text, typos, abbreviations, out-of-vocabulary and
  out-of-KB entities, hashtag/overlap entities, user-coined terms, fast context shifts.
- **Evaluation:** exact vs partial match (precision/recall/F1).
- Tools: **spaCy** for NER; DBpedia/Wikidata for linking.

---

## Part D — Concrete checklist for your group

- [ ] Choose topic (keyword/hashtag or users) + write a 3–5 sentence **objective** with 2–3 questions.
- [ ] Decide graph model: nodes = ? edges = ? directed? weighted by ?
- [ ] Collect data (Bluesky API / scraping) — save raw data (you must submit it).
- [ ] Build graph in NetworkX; report order, size, density, degree distribution, components.
- [ ] **Centrality:** degree, closeness, betweenness → identify hubs & bridges.
- [ ] **Community detection:** run Louvain → report number of communities + **modularity Q**;
      check **assortativity**.
- [ ] **Content analysis:** clean text → **VADER** sentiment (and/or **spaCy NER**); optionally ABSA
      or emotions (NRC/Plutchik).
- [ ] **Cross-analysis:** sentiment per community / over time; entities per hub.
- [ ] **Visualize:** Gephi network coloured by community; sentiment charts; time series; word cloud.
- [ ] Write report (Objective / Data / **Models** / **Results**) + build ~15-min slides so **each
      member presents a part**.
- [ ] Package: report + data + code + `readme` → Drive folder `WSA_surname1_surname2`.

---

### Deck relevance at a glance
| Deck | Relevance to this project |
|---|---|
| 00 Intro, 01 Internet/Web | Background/context (low priority) |
| **02 Social Web** | Framing: SNA vs Content Analysis, data types, tools |
| **03–04 Graph Theory** | Foundations for the network model |
| **05 Complex Networks** | Properties: small-world, scale-free, hubs, weak ties |
| **06 Metrics SNA** | **Centrality & network metrics (core)** |
| **07–08 Community Detection** | **Communities, Louvain/Girvan–Newman, modularity (core)** |
| **09–10 Sentiment Analysis** | **Sentiment/emotion/ABSA, VADER, lexicons (core)** |
| **11 NER/NEL/NED** | Entity-based content analysis (alternative/complement) |
| 12 Search | Only for the *Social Search* project (not this one) |
