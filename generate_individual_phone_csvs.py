import csv
import re
from collections import defaultdict
from pathlib import Path

base = Path('/Volumes/Kensington/AIDS Classs')
infile = base / 'processed_data' / 'comments_sentiment.csv'
outdir = base / 'individual_phone_csvs'
outdir.mkdir(parents=True, exist_ok=True)

MODEL_RE = re.compile(
    r"\b(?:"
    r"Galaxy\s+(?:A\d{2}s?(?:\s*5G)?|S\d{1,2}(?:\s*\+|\+|\s*FE|\s*Ultra)?|M\d{2}|F\d{2})|"
    r"A\d{2}s?(?:\s*5G)?|"
    r"S\d{1,2}(?:\s*\+|\+|\s*FE|\s*Ultra)?|"
    r"iPhone\s*\d{1,2}|"
    r"Pixel\s*\d{1,2}(?:a|XL|\s*XL|\s*Pro|A)?|"
    r"OnePlus\s*(?:\d{1,2}R?|Nord|Open|Ace|CE4|12r|13R)|"
    r"Xiaomi\s*(?:\d{1,2}T?|\d{1,2}t|14T|13T)|"
    r"Redmi\s*(?:\d{1,2}|Note\s*\d+|K\d{2})|"
    r"Poco\s*(?:[FX]\d(?:\s*Pro|pro)?|X\d(?:\s*Pro|pro)?)|"
    r"Honor\s*(?:\d{2,3}\s*Pro?|X\d+[A-Za-z]?|Magic\s*\d?)|"
    r"Nokia\s*(?:\d{1,4}|Lumia\s*\d+)|"
    r"Oppo\s*(?:A\d+|F\d+|Find\s*X\d\s*Ultra?|Reno\s*\d+)|"
    r"Asus\s*ROG(?:\s*Phone)?\s*\d*"
    r")\b",
    flags=re.IGNORECASE,
)


def ns(s: str) -> str:
    return re.sub(r'\s+', ' ', s).strip()


def normalize(raw: str):
    s = ns(raw)
    l = s.lower()

    if l.startswith('galaxy '):
        tail = l.split(' ', 1)[1]
        if re.fullmatch(r'[asfm]\d{1,2}s?(?:\s*5g)?', tail) or re.fullmatch(r's\d{1,2}(?:\+|\s*\+|\s*fe|\s*ultra)', tail):
            return ('Samsung', ns(tail).upper().replace(' +', '+'))

    if re.fullmatch(r'a\d{2}s?(?:\s*5g)?', l):
        return ('Samsung', ns(l).upper())

    if re.fullmatch(r's\d{1,2}(?:\+|\s*\+|\s*fe|\s*ultra)', l):
        return ('Samsung', ns(l).upper().replace(' +', '+'))

    m = re.fullmatch(r'iphone\s*(\d{1,2})', l)
    if m:
        return ('Apple', f'iPhone {m.group(1)}')

    m = re.fullmatch(r'pixel\s*(.+)', l)
    if m:
        model = ns(m.group(1)).replace(' pro', ' Pro').replace(' xl', ' XL')
        return ('Google', f'Pixel {model}')

    m = re.fullmatch(r'oneplus\s*(.+)', l)
    if m:
        return ('OnePlus', f"OnePlus {ns(m.group(1)).replace('r', 'R')}")

    m = re.fullmatch(r'xiaomi\s*(.+)', l)
    if m:
        return ('Xiaomi', f"Xiaomi {ns(m.group(1)).upper()}")

    m = re.fullmatch(r'redmi\s*(.+)', l)
    if m:
        return ('Redmi', f"Redmi {ns(m.group(1)).title()}")

    m = re.fullmatch(r'poco\s*(.+)', l)
    if m:
        model = ns(m.group(1)).upper().replace('PRO', 'Pro')
        return ('Poco', f'Poco {model}')

    m = re.fullmatch(r'honor\s*(.+)', l)
    if m:
        return ('Honor', f"Honor {ns(m.group(1)).title()}")

    m = re.fullmatch(r'oppo\s*(.+)', l)
    if m:
        return ('Oppo', f"Oppo {ns(m.group(1)).title()}")

    m = re.fullmatch(r'nokia\s*(.+)', l)
    if m:
        return ('Nokia', f"Nokia {ns(m.group(1)).title()}")

    m = re.fullmatch(r'asus\s*rog(?:\s*phone)?\s*(\d*)', l)
    if m:
        num = m.group(1)
        model = f'ROG Phone {num}'.strip()
        return ('Asus', model)

    return None


# Collect all comments by brand-model
data = defaultdict(lambda: {'pos': [], 'neg': []})

with infile.open('r', encoding='utf-8', newline='') as f:
    reader = csv.DictReader(f)
    for row in reader:
        sentiment = (row.get('sentiment_label') or '').lower()
        if sentiment not in {'positive', 'negative'}:
            continue

        text = row.get('clean_text') or row.get('text') or ''
        mentions = set()
        for match in MODEL_RE.finditer(text):
            nm = normalize(match.group(0))
            if nm:
                mentions.add(nm)

        if not mentions:
            continue

        for key in mentions:
            if sentiment == 'positive':
                data[key]['pos'].append(text)
            else:
                data[key]['neg'].append(text)


# Generate individual CSVs
file_count = 0
for (brand, model), d in sorted(data.items()):
    total_pos = len(d['pos'])
    total_neg = len(d['neg'])
    total = total_pos + total_neg

    if total == 0:
        continue

    pos_pct = round((100 * total_pos) / total, 1)
    neg_pct = round((100 * total_neg) / total, 1)

    # Generate safe filename
    filename = f"{brand}_{model.replace(' ', '_').replace('+', 'Plus')}.csv"
    filepath = outdir / filename

    # Build rows: one for each comment
    rows = []
    for comment in d['pos']:
        rows.append({
            'Brand': brand,
            'Model': model,
            'Sentiment': 'Positive',
            'Comment': comment,
            'Positive PCT': pos_pct,
            'Negative PCT': neg_pct,
        })
    for comment in d['neg']:
        rows.append({
            'Brand': brand,
            'Model': model,
            'Sentiment': 'Negative',
            'Comment': comment,
            'Positive PCT': pos_pct,
            'Negative PCT': neg_pct,
        })

    # Write CSV
    with filepath.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(
            f,
            fieldnames=['Brand', 'Model', 'Sentiment', 'Comment', 'Positive PCT', 'Negative PCT'],
        )
        writer.writeheader()
        writer.writerows(rows)

    file_count += 1

print(f'Created {file_count} individual CSVs in {outdir}')
