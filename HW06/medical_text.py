"""Explicit medical evaluation normalization. Never discard drug dosage numbers."""
import re
ONES='zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen'.split()
TENS='zero ten twenty thirty forty fifty sixty seventy eighty ninety'.split()
def number(n):
    if n<20:return ONES[n]
    if n<100:return TENS[n//10]+(' '+ONES[n%10] if n%10 else '')
    if n<1000:return ONES[n//100]+' hundred'+(' '+number(n%100) if n%100 else '')
    if n<1000000:return number(n//1000)+' thousand'+(' '+number(n%1000) if n%1000 else '')
    return ' '.join(ONES[int(c)] for c in str(n))
def standard(text):
    return re.sub(r'\s+',' ',re.sub(r"[^A-Z0-9' ]",' ',text.upper())).strip()
def spoken(text):
    s=text.upper()
    s=re.sub(r'(?<=\d)(?=[A-Z])|(?<=[A-Z])(?=\d)',' ',s)
    for a,b in {"YOU'RE":"YOU ARE","WE'RE":"WE ARE","I'M":"I AM","IT'S":"IT IS","THERE'S":"THERE IS","DON'T":"DO NOT","DOESN'T":"DOES NOT","CAN'T":"CANNOT"}.items():s=re.sub(r'\b'+re.escape(a)+r'\b',b,s)
    s=re.sub(r'\b(\d+)\.(\d+)\b',lambda m:number(int(m[1]))+' point '+' '.join(ONES[int(x)] for x in m[2]),s)
    s=re.sub(r'\b\d+\b',lambda m:number(int(m[0])),s).upper()
    for pattern,replacement in [(r'\b(?:MILLIGRAMS?|MG|M G)\b','M G'),(r'\b(?:MICROGRAMS?|MCG|MC G)\b','M C G'),(r'\b(?:MILLILITERS?|ML)\b','M L'),(r'\b(?:DSR|D SR)\b','D S R')]:s=re.sub(pattern,replacement,s)
    return standard(s)
def counts(reference,hypothesis,normalizer=standard):
    r=normalizer(reference).split();h=normalizer(hypothesis).split();prev=list(range(len(h)+1))
    for i,a in enumerate(r,1):
        row=[i]
        for j,b in enumerate(h,1):row.append(min(prev[j]+1,row[-1]+1,prev[j-1]+(a!=b)))
        prev=row
    return prev[-1],len(r)
