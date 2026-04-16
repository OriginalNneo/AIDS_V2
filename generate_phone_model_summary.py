import csv
import re
from collections import Counter, defaultdict
from pathlib import Path

base = Path('/Volumes/Kensington/AIDS Classs')
infile = base / 'processed_data' / 'comments_sentiment.csv'
outfile = base / 'processed_data' / 'phone_model_sentiment_summary.csv'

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

STOPWORDS = {
    'the','a','an','and','or','to','of','for','on','in','is','it','this','that','with','my','your','our','at',
    'from','as','are','was','be','have','has','had','so','but','if','not','very','just','phone','galaxy','samsung',
    'oneplus','pixel','xiaomi','redmi','poco','honor','oppo','nokia','iphone','asus','rog','pro','ultra','fe','plus',
    'g','5g','series','model','review','video','using','use','used','buy','bought','got','really','still','more','less'
}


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


def tokens(text: str):
    words = re.findall(r"[a-zA-Z][a-zA-Z0-9+]{2,}", text.lower())
    return [w for w in words if w not in STOPWORDS and not re.fullmatch(r'[as]\d{1,2}s?', w)]


stats = defaultdict(lambda: {'pos': 0, 'neg': 0, 'kwp': Counter(), 'kwn': Counter(), 'pp': [], 'pn': []})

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

        like_count = int(row.get('like_count') or 0)
        tk = tokens(text)

        for key in mentions:
            d = stats[key]
            if sentiment == 'positive':
                d['pos'] += 1
                d['kwp'].update(tk)
                d['pp'].append((like_count, text))
            else:
                d['neg'] += 1
                d['kwn'].update(tk)
                d['pn'].append((like_count, text))


rows = []
for (brand, model), d in stats.items():
    total = d['pos'] + d['neg']
    if total == 0:
        continue

    pos_pct = round((100 * d['pos']) / total, 1)
    neg_pct = round((100 * d['neg']) / total, 1)

    pos_text = max(d['pp'], default=(0, ''), key=lambda x: x[0])[1]
    neg_text = max(d['pn'], default=(0, ''), key=lambda x: x[0])[1]

    def short(s: str, n: int = 135):
        s = ns(s)
        return s if len(s) <= n else s[:n - 3] + '...'

    review = f"Pos: {short(pos_text)}" if pos_text else ''
    if neg_text:
        review = (review + ' | ' if review else '') + f"Neg: {short(neg_text)}"

    rows.append({
        'Brand': brand,
        'Model name': model,
        'Sentiment (Positive, Negative)': f"{d['pos']}, {d['neg']}",
        'Positive pct': pos_pct,
        'Negative pct': neg_pct,
        'Review': review,
        'Key Words': ', '.join([w for w, _ in d['kwp'].most_common(5)]),
        'Key words': ', '.join([w for w, _ in d['kwn'].most_common(5)]),
    })

rows.sort(key=lambda r: (r['Brand'].lower(), r['Model name'].lower()))

with outfile.open('w', encoding='utf-8', newline='') as f:
    writer = csv.DictWriter(
        f,
        fieldnames=[
            'Brand',
            'Model name',
            'Sentiment (Positive, Negative)',
            'Positive pct',
            'Negative pct',
            'Review',
            'Key Words',
            'Key words',
        ],
    )
    writer.writeheader()
    writer.writerows(rows)

print(f'Wrote {len(rows)} rows to {outfile}')
