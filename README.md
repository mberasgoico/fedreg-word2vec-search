# Search US banking regulation by topic

Describe a compliance topic in a few words and get the closest matching documents from the US Federal Register.
It covers 6,654 rules, proposed rules and notices from six financial regulators, 2010–2026. It is built with
Word2Vec in PySpark, and searching needs no Spark, no API key and no GPU.

```console
$ python search.py "flood insurance" --top 3
  1. [0.849] Loans in Areas Having Special Flood Hazards
     FDIC | Rule | 2015-07-21 | https://www.federalregister.gov/documents/2015/07/21/2015-15956/...
  2. [0.842] Loans in Areas Having Special Flood Hazards-Private Flood Insurance
     FDIC | Proposed Rule | 2016-11-07 | https://www.federalregister.gov/documents/2016/11/07/2016-26411/...
  3. [0.831] Loans in Areas Having Special Flood Hazards
     FDIC | Proposed Rule | 2013-10-30 | https://www.federalregister.gov/documents/2013/10/30/2013-24724/...
```

## Try it

You need Python 3.10 or newer. The trained vectors and the data are in the repo. From the repo folder:

```bash
pip install numpy pandas
python search.py "suspicious activity report money laundering"
```

Options: `--top 20` for more results, and `--agency` with `cfpb`, `fdic`, `occ`, `fed`, `fincen` or `ncua` to filter.
A document issued jointly by several agencies is listed under only one of them, so the filter can miss joint rules.

## Why I built it

Microfinance institutions in the Dominican Republic face a growing list of reporting requirements, and finding the
rule that applies is slow manual work. This is a first building block for a compliance assistant: the retrieval step.
Dominican banking circulars are not available as a clean public dataset, so I used US banking regulation as a
stand-in. The same pipeline could be retrained on another regulator's documents.

## How it works

1. **Collect:** [`fetch_fedreg.py`](fetch_fedreg.py) downloads 12,334 documents from the Federal Register API;
   6,656 have an abstract.
2. **Clean:** split title + abstract into words, then drop numbers, English stopwords and 25 regulatory filler words
   such as "federal" and "section".
3. **Train:** Word2Vec learns a 100-dimensional vector per word. A document is the average of its word vectors.
4. **Search:** the query gets the same treatment, and every document is ranked by cosine similarity.

[`fedreg_word2vec_search.ipynb`](fedreg_word2vec_search.ipynb) explains each step and includes all outputs.

## Does it work?

It is competitive with plain keyword matching, not clearly better. Share of the top 50 results that are relevant, on
five test queries:

![Word2Vec and keyword overlap compared on five queries](figures/word2vec_vs_keywords.png)

| Mean over 5 queries | Top 20 | Top 50 |
|---|---|---|
| Keyword overlap | 0.92 | 0.808 |
| Word2Vec, 100-dim (used by `search.py`) | 0.90 | 0.852 |
| Word2Vec, 200-dim | **0.93** | **0.872** |

"Relevant" here means the title or abstract contains one of a few expected keywords. **No person judged the results**,
so read these as rough indicators:

- **The privacy win is misleading.** All 50 results for *customer data privacy* are Privacy Act notices about the
  agencies' own records, not banks' duties to customers. They count as relevant only because they say "privacy".
- **Averaging loses phrases.** For *small business lending data collection*, keyword matching wins, because the
  averaged vector drifts towards lending in general.

As a separate check that the vectors capture topic, a logistic regression on them predicts which of the six agencies
issued a document with **95.9 % accuracy**, against 23.1 % for always guessing the most common agency. With agency
names removed from the text it still reaches 93.6 %.

## Limitations

- It searches titles and abstracts, not the full text of each regulation.
- It only knows words seen at least 5 times in the corpus. `search.py` tells you which query words it ignored.
- English only, US only, and not legal advice.

## Run the notebook or refresh the data

This needs [conda](https://conda-forge.org/download/), which also installs the Java that Spark requires:

```bash
conda create -n fedreg-search --override-channels -c conda-forge python=3.12 openjdk=17
conda activate fedreg-search
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute --inplace fedreg_word2vec_search.ipynb
```

It takes about two minutes and regenerates `figures/`, `outputs/` and `model/`. To get newer documents, run
`python fetch_fedreg.py` first; the numbers will then differ from those above. To cover other agencies, edit the
`AGENCIES` list there, and update the short names in the notebook and `search.py` to match.

## What's in the repo

| Path | Contents |
|---|---|
| `search.py` | Command-line search |
| `fedreg_word2vec_search.ipynb` | Full pipeline, explained, with outputs |
| `fetch_fedreg.py` | Federal Register API downloader |
| `requirements.txt` | Packages for re-running the notebook |
| `data/` | The dataset, and a log of documents retrieved per agency and year |
| `model/word2vec.npz` | Word and document vectors used by `search.py` |
| `outputs/` | Top 50 results per test query, and the precision table |
| `figures/` | Charts |

## Credits

By Máximo Beras-Goico Canalda. Started as a project for the AI Foundational Models course at IE Business School.
Data from the [Federal Register](https://www.federalregister.gov/), whose documents are US government works in the
public domain. Code under the [MIT License](LICENSE).
