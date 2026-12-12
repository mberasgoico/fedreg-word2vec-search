"""Search US banking regulation from the command line.

    python search.py "suspicious activity report money laundering"
    python search.py "capital requirements" --top 5 --agency occ

Uses the Word2Vec vectors exported by the notebook (model/word2vec.npz), so it needs only numpy and pandas.
"""
import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent
AGENCIES = {'cfpb': 'consumer-financial-protection-bureau', 'fdic': 'federal-deposit-insurance-corporation',
            'occ': 'comptroller-of-the-currency', 'fed': 'federal-reserve-system',
            'fincen': 'financial-crimes-enforcement-network', 'ncua': 'national-credit-union-administration'}


def tokenize(text, stopwords):
    """Same steps as the notebook: lower-case, 2+ character words, no pure numbers, no stopwords."""
    tokens = re.findall(r'\w+', text.lower(), flags=re.ASCII)   # ASCII: Java's \w, used by Spark, is ASCII-only
    return [t for t in tokens if len(t) >= 2 and not t.isdigit() and t not in stopwords]


def search(query, top=10, agency=None):
    """Return (results, ignored_words): documents ranked by cosine similarity to the query."""
    m = np.load(ROOT / 'model' / 'word2vec.npz')
    index = {w: i for i, w in enumerate(m['words'])}
    tokens = tokenize(query, set(m['stopwords']))
    known = [t for t in tokens if t in index]
    ignored = [t for t in tokens if t not in index]
    if not known:
        raise ValueError('None of the query words are in the vocabulary. Try more common regulatory terms.')

    q = m['word_vectors'][[index[t] for t in known]].mean(axis=0)
    docs = m['doc_vectors']
    similarity = docs @ q / (np.linalg.norm(docs, axis=1) * np.linalg.norm(q))

    results = pd.DataFrame({'document_number': m['doc_numbers'], 'similarity': similarity.round(5)})
    info = pd.read_csv(ROOT / 'data' / 'fedreg_banking.csv', dtype={'document_number': str})
    results = results.merge(info, on='document_number')
    if agency:
        results = results[results['agency'] == AGENCIES[agency]]
    results = results.sort_values(['similarity', 'document_number'], ascending=[False, True]).head(top)
    return results.reset_index(drop=True), ignored


def main():
    parser = argparse.ArgumentParser(description='Search US banking regulation by topic.')
    parser.add_argument('query', help='short description of what you are looking for, in English')
    parser.add_argument('--top', type=int, default=10, help='number of results (default 10)')
    parser.add_argument('--agency', choices=AGENCIES, help='only show documents from one agency')
    args = parser.parse_args()
    try:
        results, ignored = search(args.query, args.top, args.agency)
    except ValueError as e:
        sys.exit(str(e))
    if ignored:
        print('Ignored (not in vocabulary):', ', '.join(ignored), '\n')
    short = {slug: name.upper() for name, slug in AGENCIES.items()}
    for i, r in results.iterrows():
        print(f"{i + 1:3d}. [{r['similarity']:.3f}] {r['title']}")
        print(f"     {short[r['agency']]} | {r['type']} | {r['publication_date']} | {r['html_url']}")


if __name__ == '__main__':
    main()
