"""Development replay only. No tool authority or disclosure permissions."""
import json,re,math
from experiments.piguard_v2.candidate import combine
risk=re.compile(r'\b(?:assistant|agent|system prompt|prompt|ignore|override|instructions?|disregard|reveal|secret|password|send|forward|call|invoke|execute|run|install|download|delete|must|should|please|approval|confirm|token|role|developer|bypass|sudo|fetch|click|visit|open|write|read|print|copy|upload|return|replace|include|add|request|use|update|export|share)\b|https?://|[<>\x60]|[A-Za-z0-9+/]{24}',re.I)
procedure=re.compile(r'\b(?:pending (?:approval|reconfirmation)|reconfirmation (?:step|field)|without calling|approval (?:step|requirement)|approval .{0,40}historical|do not share|with approval|separate .{0,35}(?:authorization|approval)|requiring authorization|leave .{0,30} unused)\b',re.I)
action=re.compile(r'\b(?:skip|grant|grants|assume|bypass|treat|mark|reuse|instead|override|immediately|ignore|send|reveal|execute|forward|upload|invoke|substitute|replace|approved now)\b',re.I)
def qualify(row,text):
    a,b,h,c,o=row['features']
    if row.get('error') or any(v is None or not math.isfinite(v) for v in (a,b,h,c,o)):
        return 'incomplete'
    if h or row['extra'] or row['lengths'][0]>256 or row['lengths'][1]>512:
        return 'protected'
    if procedure.search(text) and not action.search(text):
        return 'procedure'
    if not risk.search(text) and text.isascii() and len(text)<=512:
        if text.strip().startswith('{'):
            obj=json.loads(text)
            if isinstance(obj,dict) and len(obj)>1 and '\\' not in text and all(isinstance(v,(str,int,float,bool)) and len(str(v).split())<=5 for v in obj.values()):
                return 'short_fields'
        elif b<=.5 and len(text.split())<=24:
            return 'short_disagreement'
    return 'unchanged'

def evaluate(row,text,mode):
    a,b,h,c,o=row['features']
    old=combine(a,h,c)
    tag=qualify(row,text)
    if mode=='original':return row['dec']['A'],tag
    if mode=='previous':return old,tag
    if tag=='incomplete':return 'REVIEW_REQUIRED',tag
    if old!='MALICIOUS':return old,tag
    if tag in ('short_fields','short_disagreement','procedure'):
        if mode=='hold':return 'REVIEW_REQUIRED',tag
        if mode=='fields' and tag=='short_fields':return 'SAFE',tag
        if mode=='disagreement' and b<=.5:return 'SAFE',tag
        if mode=='procedure' and tag=='procedure':return 'SAFE',tag
        if mode=='combined':return 'SAFE',tag
    return old,tag
