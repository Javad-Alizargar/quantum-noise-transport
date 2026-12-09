"""Check transport manuscript citations against the DOI registries."""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime, timezone
from hashlib import sha256
from html import unescape
import json
from pathlib import Path
import re
from urllib.request import urlopen
import unicodedata


ROOT = Path(__file__).resolve().parents[1]
LEDGER = ROOT / 'literature' / 'strong_witness_literature.tsv'
PROVENANCE = LEDGER.with_name('strong_witness_literature_provenance.json')
BASE_BIBLIOGRAPHY = ROOT / 'manuscript' / 'opposite_noise_responses_strengthened' / 'references.tex'
AUDIT = LEDGER.with_name('acceptance_revision_reference_audit.tsv')
SUMMARY = AUDIT.with_suffix('.json')

APS_ARTICLE = '10.1103/physreva.79.020305'
FMO_RECORD = '10.5281/zenodo.5110073'
AUTHOR_ARCHIVE = '10.48550/arxiv.1111.1062'
PUBLISHER_CHECKS = {
    '10.1103/2h1t-vbqc': 'https://journals.aps.org/prb/abstract/10.1103/2h1t-vbqc',
    '10.1103/znwb-71hy': 'https://journals.aps.org/prresearch/abstract/10.1103/znwb-71hy',
    '10.1126/sciadv.ady6751': 'https://www.science.org/doi/10.1126/sciadv.ady6751',
    '10.1103/6yk9-17y3': 'https://journals.aps.org/prresearch/abstract/10.1103/6yk9-17y3',
    '10.1038/s42005-025-02310-y': 'https://www.nature.com/articles/s42005-025-02310-y',
    '10.1002/qute.70328': 'https://advanced.onlinelibrary.wiley.com/doi/10.1002/qute.70328',
    '10.1038/s41467-025-67751-z': 'https://www.nature.com/articles/s41467-025-67751-z.pdf',
    '10.1038/s41467-026-73700-1': 'https://www.nature.com/articles/s41467-026-73700-1.pdf',
    '10.1088/1367-2630/16/11/113061': 'https://iopscience.iop.org/article/10.1088/1367-2630/16/11/113061/pdf',
    '10.1103/prxquantum.1.010305': 'https://journals.aps.org/prxquantum/abstract/10.1103/PRXQuantum.1.010305',
    '10.1038/s41467-017-02298-2': 'https://www.nature.com/articles/s41467-017-02298-2',
    APS_ARTICLE: 'https://journals.aps.org/pra/abstract/10.1103/PhysRevA.79.020305',
    FMO_RECORD: 'https://zenodo.org/records/5110073',
    AUTHOR_ARCHIVE: 'https://arxiv.org/abs/1111.1062',
}

NOTES = {
    APS_ARTICLE: 'The APS version of record displays 020305(R). Crossref lists 020305.',
    FMO_RECORD: ('The version DOI resolves to the numerical supplement, registered as a journal article on Zenodo. '
                 'The registry gives publication year 2020 and the corrected archive was updated in 2021.'),
    AUTHOR_ARCHIVE: 'The 2011 arXiv preprint DOI identifies version 2. A journal volume and pages do not apply.',
    '10.1038/s41467-025-67751-z': 'The publisher article was published on 26 January 2026. The DOI suffix contains 025.',
    '10.1038/s42005-025-02310-y': 'A 2026 correction changed only the funding acknowledgments.',
}


def request_record(url):
    with urlopen(url, timeout=30) as response:
        return {'url': url, 'data': json.load(response)}


def load_records(snapshot=None):
    if snapshot:
        responses = json.loads(snapshot.read_text(encoding='utf-8'))
    else:
        registry = json.loads(PROVENANCE.read_text(encoding='utf-8'))['registry']
        urls = [*registry['Crossref'], *registry['DataCite'].values(),
                *(f"https://api.crossref.org/works/{link.split('doi.org/', 1)[1]}"
                  for link in registry['APS publisher'])]
        with ThreadPoolExecutor(max_workers=2) as executor:
            responses = list(executor.map(request_record, urls))
    records = {}
    for response in responses:
        source = response['data']
        if 'message' in source:
            result = source['message']
            for work in result.get('items', [result]):
                records[work['DOI'].casefold()] = ('Crossref', work)
        else:
            work = source['data']['attributes']
            records[work['doi'].casefold()] = ('DataCite', work)
    return records, [response['url'] for response in responses]


def plain_title(value):
    return ' '.join(unescape(re.sub(r'<[^>]+>', '', value)).split())


def authors(entries, given, family):
    return '; '.join(' '.join(x for x in (entry.get(given), entry.get(family)) if x) or entry['name']
                     for entry in entries)


def record_metadata(registry, work):
    if registry == 'DataCite':
        return dict(doi=work['doi'], authors=authors(work['creators'], 'givenName', 'familyName'),
                    title=plain_title(work['titles'][0]['title']), journal=work['publisher'],
                    year=str(work['publicationYear']), volume='', issue='', pages_or_article='')
    return dict(doi=work['DOI'], authors=authors(work['author'], 'given', 'family'),
                title=plain_title(work['title'][0]), journal=work['container-title'][0],
                year=str(work['published']['date-parts'][0][0]), volume=work.get('volume', ''),
                issue=work.get('issue', ''), pages_or_article=work.get('page') or work.get('article-number', ''))


def normalized(value):
    return ' '.join(unicodedata.normalize('NFC', value).split()).casefold()


def author_order(value):
    people = []
    for name in value.split('; '):
        family, comma, given = name.partition(', ')
        people.append(f'{given} {family}' if comma else family)
    return '; '.join(people)


def audit_record(ref, registry, work):
    canonical = record_metadata(registry, work)
    doi = canonical['doi'].casefold()
    candidate = {field: ref[field] for field in canonical}
    if registry == 'DataCite':
        candidate['authors'] = author_order(candidate['authors'])
    if doi == APS_ARTICLE and canonical['pages_or_article'] == '020305':
        canonical['pages_or_article'] = '020305(R)'
    differences = []
    for field, value in canonical.items():
        if normalized(value) != normalized(candidate[field]):
            differences.append(f'{field}: {candidate[field]!r} != {value!r}')
    if differences:
        raise ValueError(f'{doi}: {"; ".join(differences)}')
    canonical['doi'] = ref['doi']
    return canonical


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--bibliography', type=Path, default=BASE_BIBLIOGRAPHY)
    parser.add_argument('--snapshot', type=Path, help='Check an existing captured list of registry responses')
    parser.add_argument('--update-ledger', action='store_true', help='Use canonical author order and verification metadata')
    args = parser.parse_args()
    source = args.bibliography.read_text(encoding='utf-8')
    keys = re.findall(r'\\bibitem\{([^}]+)\}', source)
    with LEDGER.open(encoding='utf-8', newline='') as stream:
        reader = csv.DictReader(stream, delimiter='\t')
        fields = reader.fieldnames
        ledger = {ref['key']: ref for ref in reader}
    records, registry_urls = load_records(args.snapshot)
    if len(keys) != len(set(keys)) or set(keys) != set(ledger):
        raise ValueError('Bibliography and ledger must contain the same distinct records')
    audits = []
    for number, key in enumerate(keys, 1):
        ref = ledger[key]
        doi = ref['doi'].casefold()
        registry, work = records[doi]
        canonical = audit_record(ref, registry, work)
        registry_url = (f'https://api.crossref.org/works/{doi}' if registry == 'Crossref'
                        else f'https://api.datacite.org/dois/{doi}')
        publisher_url = PUBLISHER_CHECKS.get(doi, '')
        audits.append(dict(reference=number, key=key, **canonical, registry=registry,
                           registry_url=registry_url, publisher_check_url=publisher_url,
                           outcome='verified', note=NOTES.get(doi, '')))
        if args.update_ledger:
            ref.update(canonical)
            ref['verified_by'] = f'{registry} and publisher or repository' if publisher_url else registry
            if publisher_url:
                ref['source_url'] = publisher_url
    if args.update_ledger:
        with LEDGER.open('w', encoding='utf-8', newline='') as stream:
            writer = csv.DictWriter(stream, fields, delimiter='\t', lineterminator='\n')
            writer.writeheader()
            writer.writerows(ledger.values())
    with AUDIT.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, list(audits[0]), delimiter='\t', lineterminator='\n')
        writer.writeheader()
        writer.writerows(audits)
    summary = dict(audited_utc=datetime.now(timezone.utc).isoformat(), citation_count=len(audits),
                   bibliography_order=args.bibliography.resolve().relative_to(ROOT).as_posix(),
                   bibliography_sha256=sha256(args.bibliography.read_bytes()).hexdigest(),
                   ledger_sha256=sha256(LEDGER.read_bytes()).hexdigest(),
                   registry_requests=registry_urls, published_2025_2026=[row['doi'] for row in audits
                                                                        if row['year'] in ('2025', '2026')],
                   publisher_or_repository_checks=len(PUBLISHER_CHECKS),
                   fields=['doi', 'author names and order', 'title', 'journal or repository',
                           'year', 'volume', 'issue where provided', 'pages or article locator'])
    SUMMARY.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(f"Verified {len(audits)} unique DOI records, including {len(summary['published_2025_2026'])} from 2025-2026.")


if __name__ == '__main__':
    main()
