"""Render ../technical_specs.md from technical_specs.template.md.

The template holds the prose. A line of the form
    {{table:NAME}}
    {{table:NAME @@ cols=first column;another column @@ rows=regex on the first column @@ where=column~regex @@ rename=old>new}}
is replaced by the generated table tables/NAME.md (run make_tables.py first), optionally reduced to some columns
and rows, so that every table in the document comes straight from the saved predictions.
"""
import os, re

SRC = os.path.dirname(os.path.abspath(__file__))
PACKET = os.path.dirname(SRC)
SPLIT = re.compile(r'(?<!\\)\|')


def load_table(name):
    lines = [l.rstrip('\n') for l in open(os.path.join(PACKET, 'tables', name + '.md'), encoding='utf-8')]
    body = [l for l in lines if l.startswith('|')]
    cells = lambda l: [c.strip() for c in SPLIT.split(l.strip().strip('|'))]
    return cells(body[0]), cells(body[1]), [cells(l) for l in body[2:]]


def render(spec):
    parts = [p.strip() for p in spec.split('@@')]
    opts = dict(p.split('=', 1) for p in parts[1:])
    header, align, rows = load_table(parts[0])
    plain = [h.replace('\\|', '|') for h in header]
    if 'rows' in opts:
        rows = [r for r in rows if re.search(opts['rows'], r[0])]
    if 'where' in opts:
        col, rx = opts['where'].split('~', 1)
        rows = [r for r in rows if re.search(rx, r[plain.index(col)])]
    if 'cols' in opts:
        want = [c.strip() for c in opts['cols'].split(';')]
        missing = [c for c in want if c not in plain]
        assert not missing, f'{parts[0]}: no column {missing}; have {plain}'
        ix = [plain.index(c) for c in want]
        header, align, rows = [header[i] for i in ix], [align[i] for i in ix], [[r[i] for i in ix] for r in rows]
    if 'rename' in opts:
        ren = dict(p.split('>', 1) for p in opts['rename'].split(';'))
        header = [ren.get(h.replace('\\|', '|'), h) for h in header]
    out = ['| ' + ' | '.join(header) + ' |', '|' + '|'.join(align) + '|'] + ['| ' + ' | '.join(r) + ' |' for r in rows]
    return '\n'.join(out)


if __name__ == '__main__':
    text = open(os.path.join(SRC, 'technical_specs.template.md'), encoding='utf-8').read()
    text, n = re.subn(r'^\{\{table:(.+?)\}\}$', lambda m: render(m.group(1)), text, flags=re.M)
    left = re.findall(r'\{\{.*?\}\}', text)
    assert not left, f'unrendered placeholders: {left}'
    open(os.path.join(PACKET, 'technical_specs.md'), 'w', encoding='utf-8').write(text)
    print(f'wrote technical_specs.md with {n} tables, {len(text.splitlines())} lines')
