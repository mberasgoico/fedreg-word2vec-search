"""Download US banking-regulation documents from the Federal Register API (no key needed).

Usage: python fetch_fedreg.py    (overwrites data/fedreg_banking.csv and data/fetch_log.csv)
"""
import os
import time
import datetime
import calendar
import requests
import pandas as pd

API_URL = 'https://www.federalregister.gov/api/v1/documents.json'
AGENCIES_URL = 'https://www.federalregister.gov/api/v1/agencies.json'
HEADERS = {'User-Agent': 'fedreg-word2vec-search (educational use)'}
FIELDS = ['document_number', 'title', 'abstract', 'type', 'publication_date', 'html_url', 'agencies']
AGENCIES = ['consumer-financial-protection-bureau',
            'federal-deposit-insurance-corporation',
            'comptroller-of-the-currency',
            'federal-reserve-system',
            'financial-crimes-enforcement-network',
            'national-credit-union-administration']
TARGET_DOCS = 15000   # stop adding years once we have roughly this many documents with abstracts
MIN_DOCS = 5000       # minimum acceptable size
START_YEAR = 2010     # 2015-2026 alone gives only 4,857 docs with abstracts, so we start earlier


def get_json(url, params=None, max_retries=5):
    """GET with a polite pause and exponential backoff on 429 / 5xx errors."""
    for attempt in range(max_retries):
        time.sleep(0.5)
        r = requests.get(url, params=params, headers=HEADERS, timeout=60)
        if r.status_code == 429 or r.status_code >= 500:
            wait = 2 ** (attempt + 1)
            print(f'  HTTP {r.status_code}, retrying in {wait}s')
            time.sleep(wait)
            continue
        r.raise_for_status()
        return r.json()
    raise RuntimeError(f'Giving up after {max_retries} retries: {url}')


def verify_agency_slugs(slugs):
    """Check every target slug exists in the agencies endpoint."""
    known = {a['slug'] for a in get_json(AGENCIES_URL)}
    for s in slugs:
        print(f'{s:42s} {"OK" if s in known else "NOT FOUND"}')
    missing = [s for s in slugs if s not in known]
    if missing:
        raise ValueError(f'Unknown agency slugs: {missing}')


def fetch_range(slug, start, end):
    """Fetch every document of one agency between two dates, following next_page_url."""
    params = [('conditions[agencies][]', slug),
              ('conditions[publication_date][gte]', start),
              ('conditions[publication_date][lte]', end),
              ('per_page', 1000), ('order', 'oldest')] + [('fields[]', f) for f in FIELDS]
    page = get_json(API_URL, params)
    reported = page.get('count', 0)
    results = list(page.get('results', []))
    while page.get('next_page_url'):
        page = get_json(page['next_page_url'])
        results += page.get('results', [])
    return results, reported


def fetch_agency_year(slug, year):
    """One agency-year. If pagination returns less than the reported count, re-query month by month."""
    results, reported = fetch_range(slug, f'{year}-01-01', f'{year}-12-31')
    if len(results) < reported:
        print(f'  {slug} {year}: got {len(results)} of {reported}, splitting into months')
        results = []
        for m in range(1, 13):
            last = calendar.monthrange(year, m)[1]
            r, _ = fetch_range(slug, f'{year}-{m:02d}-01', f'{year}-{m:02d}-{last}')
            results += r
    return results, reported


def fetch_dataset(out_path):
    verify_agency_slugs(AGENCIES)
    rows, log = [], []
    for year in range(START_YEAR, datetime.date.today().year + 1):
        for slug in AGENCIES:
            results, reported = fetch_agency_year(slug, year)
            n_abs = sum(1 for d in results if d.get('abstract'))
            print(f'{year} {slug:42s} reported={reported:5d} retrieved={len(results):5d} with_abstract={n_abs:5d}')
            log.append({'year': year, 'agency': slug, 'reported': reported,
                        'retrieved': len(results), 'with_abstract': n_abs})
            for d in results:
                rows.append({'document_number': d['document_number'], 'title': d.get('title'),
                             'abstract': d.get('abstract'), 'type': d.get('type'), 'agency': slug,
                             'publication_date': d.get('publication_date'), 'html_url': d.get('html_url'),
                             'n_agencies': len(d.get('agencies') or [])})
        # count unique documents with a non-empty abstract so far
        tmp = pd.DataFrame(rows).drop_duplicates('document_number')
        usable = tmp['abstract'].fillna('').str.strip().ne('').sum()
        print(f'--> after {year}: {len(tmp)} unique documents, {usable} with abstracts')
        if usable >= TARGET_DOCS:
            break

    # a document co-issued by several agencies is kept once (first agency queried)
    df = pd.DataFrame(rows).drop_duplicates('document_number', keep='first')
    df = df[['document_number', 'title', 'abstract', 'type', 'agency',
             'publication_date', 'html_url', 'n_agencies']]
    os.makedirs(os.path.dirname(out_path) or '.', exist_ok=True)
    df.to_csv(out_path, index=False)
    pd.DataFrame(log).to_csv(os.path.join(os.path.dirname(out_path) or '.', 'fetch_log.csv'), index=False)
    print(f'Saved {len(df)} documents to {out_path}')
    return df


if __name__ == '__main__':
    fetch_dataset('data/fedreg_banking.csv')
