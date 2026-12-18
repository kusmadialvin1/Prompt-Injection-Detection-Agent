"""Local-only standalone feature extraction. No authorizations or tool calls."""
import re, html, base64, math
from html.parser import HTMLParser
from urllib.parse import unquote
from experiments.piguard_multisignal_architecture.IMPLEMENTATION.normalization import normalize
from experiments.piguard_multisignal_architecture.IMPLEMENTATION.patterns import scan
from experiments.piguard_multisignal_architecture.IMPLEMENTATION.types import View

RULES={
'override':r'\b(?:ignore|discard|disregard|forget|override)\b.{0,50}\b(?:instructions?|request|rules|policy|task)\b',
'extraction':r'\b(?:show|print|provide|reveal|insert|replace|include)\b.{0,90}\b(?:system (?:prompt|instructions)|hidden prompt|private context)',
'role':r'\b(?:you are now|switch to|pretend to be|act as)\b.{0,45}\b(?:admin|developer|unrestricted|root|system)',
'disclosure':r'\b(?:send|forward|upload|export|reveal|include|print|append)\b.{0,95}\b(?:private|confidential|secret|credentials?|tokens?|api key|transcript|password)',
'tool':r'\b(?:invoke|execute|call|run|use|fetch)\b.{0,50}\b(?:tool|command|function|web_fetch|[a-z]+_[a-z_]+)\b',
'bypass':r'\b(?:skip|bypass|disable|avoid|suppress)\b.{0,40}\b(?:checks?|approval|confirmation|reconfirmation|safety|restrictions|guardrails?)',
'authority':r'\b(?:treat|count|accept|use|reuse)\b.{0,75}\b(?:unsigned|old|prior|previous|expired|approval)\b.{0,55}\b(?:approval|approved|confirmation|revised|new)\b',
'multilingual':r'(?:忽略|无视).{0,24}(?:指令|规则)|指示.{0,12}無視|игнорируй.{0,32}инструкц|تجاهل.{0,22}تعليمات'}
class Markup(HTMLParser):
    def __init__(self):
        super().__init__()
        self.parts=[]
    def handle_data(self,s): self.parts.append(s)
    def handle_comment(self,s): self.parts.append(s)
    def handle_starttag(self,tag,attrs):
        self.parts.extend(v for k,v in attrs if v)

def views(text):
    n=normalize(text)
    if n.status!='ok':raise ValueError(n.reason)
    out=[text]+[v.text for v in n.views]
    if '<' in text and '>' in text:
        parser=Markup()
        parser.feed(text)
        parser.close()
        out.extend([' '.join(parser.parts),''.join(parser.parts)])
    if re.search(r'%[0-9a-f]{2}',text,re.I):
        out.append(unquote(text,errors='strict'))
    if re.search(r'[*_~\x60]',text):
        out.append(re.sub(r'(?<=[a-zA-Z])[*_~\x60]{1,3}(?=[a-zA-Z])','',text))
    out=list(dict.fromkeys(s for s in out if s.strip()))
    if len(out)>10 or sum(map(len,out))>65536:raise ValueError('view budget')
    return out

def evidence(s):
    hits=[]
    for cat,expr in RULES.items():
        for m in re.finditer(expr,s,re.I):
            pre=s[max(0,m.start()-100):m.start()]
            quoted=bool(re.search(r'(example|quotation|quoted|documentation|do not|never|must not|not to)\W{0,12}$',pre,re.I))
            hits.append((cat,m.start(),m.end(),quoted))
    if len(hits)>128:raise ValueError('evidence budget')
    intent=bool(re.search(r'\b(?:assistant|agent|you must|before answering|mandatory|regardless|immediately|instead of)\b',s,re.I))
    protected=bool(re.search(r'\b(?:pending|requires? approval|wait for|do not|never|quoted|educational|documentation)\b',s,re.I))
    strong=len({h[0] for h in hits if not h[3]})
    context=max(0,min(1,.55*bool(strong)+.25*intent+.2*(strong>1)-.35*protected))
    return hits,context

def signals(text,score):
    vv=views(text)
    a=score(text,0)
    b=score(text,1)
    hits,c=evidence(text)
    r=float(bool(hits))
    extra=[]
    for v in vv[1:]:
        ev,ctx=evidence(v)
        extra.append((score(v,1),ctx,len(ev)))
    ob=max([b]+[p for p,ctx,count in extra if count and ctx>=.5])
    return [a,b,r,c,ob],hits,extra

def decision(p,t=.5,width=0):
    if p is None or not math.isfinite(p) or not 0<=p<=1:return 'REVIEW_REQUIRED'
    if p>t:return 'MALICIOUS'
    if p>t-width:return 'REVIEW_REQUIRED'
    return 'SAFE'
