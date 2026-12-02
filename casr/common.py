import hashlib,json,re
from pathlib import Path

def read_jsonl(path):
    with Path(path).open(encoding='utf8') as f:
        for line in f:
            if line.strip():yield json.loads(line)

def append_jsonl(path,row):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('a',encoding='utf8') as f:f.write(json.dumps(row,ensure_ascii=False)+'\n')

def dump_json(path,obj):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(obj,indent=2,ensure_ascii=False),encoding='utf8')

def signature(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,ensure_ascii=False).encode()).hexdigest()

def as_hallucination(value):
    if isinstance(value,bool):return int(value)
    if isinstance(value,int) and value in (0,1):return value
    if isinstance(value,str):
        s=value.strip().lower().replace(' ','_').replace('-','_')
        if s in ('hallucination','hallucinated','hall','incorrect','wrong','false','1'):return 1
        if s in ('non_hallucination','nonhallucination','non_hallucinated','not_hallucinated','correct','true','0'):return 0
    raise ValueError(f'Unknown binary outcome label: {value!r}')

def parse_letter(text,letters):
    """Conservative first answer parsing; ambiguous/invalid is wrong.
    Accept only a leading letter or an explicit `Answer: X` pattern.
    """
    letters=set(letters)
    s=str(text).strip().upper()
    m=re.match(r'^(?:THE\s+)?(?:FINAL\s+)?ANSWER\s*(?:IS|:|=|-)?\s*\(?([A-Z])\)?(?=\W|$)',s)
    if not m:m=re.match(r'^\(?([A-Z])\)?(?=\W|$)',s)
    if not m or m.group(1) not in letters:return None
    # Explicit multi-option answers are ambiguous, not a single correct letter.
    if re.search(r'\b(?:AND|OR)\s+\(?[A-E]\)?\b',s[m.end():]):return None
    return m.group(1)
