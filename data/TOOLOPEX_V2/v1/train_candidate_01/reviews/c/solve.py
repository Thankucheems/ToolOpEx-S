from pathlib import Path
import json,re,collections,math
out=Path("reviews/c")
batches={p.name:[json.loads(l) for l in p.read_text(encoding="utf8").splitlines()] for p in sorted(Path("blind/c").glob("batch*.jsonl"))}
rows=sum(batches.values(),[])
samples={n:b[:max(5,math.ceil(len(b)*.1))] for n,b in batches.items()}
def params(r):return r["tool"]["parameters"]
def q(r):return r["query"]
names="Zain Maya Sam Leo Jules Inez Pia Nora Finn Bruno Noor Cleo".split()
def meta(r):
 a,b=r["tool"]["description"].split(" in ",1)
 return a[len("Update the current "):], b.split(".")[0]
def fields(r):
 return {v["description"].split()[0]:k for k,v in params(r).items()}
def canonical(r):
 s=q(r)
 a,b=meta(r)
 s=re.sub(r'"[^"]*"',"Q",s)
 s=re.sub(r"\b(?:"+"|".join(names)+r")\b","N",s)
 s=re.sub(r"\d+","#",s)
 s=s.replace(b,"B").replace(a,"A")
 s=re.sub(r"\b(?:Monday|Tuesday|Wednesday|Thursday|Friday)\b","W",s)
 s=re.sub(r"\b(?:night|morning|evening)\b","T",s)
 for k,v in fields(r).items():s=re.sub(r'\b'+v+r'\b',k[0].upper()+'$',s)
 return s

intro=re.compile(r'^(?:(?:The checklist in front of me says Q|The subject of the email was Q|I have the A open now|Our A appears on page # of the report|A follow-up from N on file Q|This is about the A in folder Q|My worksheet is marked Q|This is for the A in the file N sent over|This is for the A we discussed with N|Following up on support ticket Q|I am looking at the A we reviewed on W|One change request from N for this A|I am working through batch # for B)\.|(?:On the A from batch #|From the T team at desk #|Regarding our A from the T shift)[.,]) ')
def body(r):
 m=intro.match(canonical(r))
 return q(r)[len(re.match(r'^(?:(?:"[^"]*")|[^",.])*[,.] ',q(r))[0]):] if m else q(r)
def sent(r):
 return re.findall(r'(?:"[^"]*"|[^".?])+[.?]',body(r))
rolepat=r"\b(?:agent|approver|buyer|client|clinician|coordinator|counter|customer|designer|dispatcher|donor|driver|host|inspector|issuer|librarian|operator|organizer|owner|picker|preparer|purchaser|receiver|recipient|renter|retailer|scheduler|sender|sponsor|supervisor|supplier|technician)\b"
def norm(r,t):
 t=t.strip().lower().replace(meta(r)[0],"OBJECT")
 t=re.sub(r'"[^"]*"',"Q",t)
 t=re.sub(r"\b(?:"+"|".join(names).lower()+r")\b","N",t)
 t=re.sub(r"\d+","#",t)
 t=re.sub(rolepat,"ROLE",t)
 t=re.sub(r"\b(attendees|books|parcels|passengers|posters|tickets|sensors|rented items|billed items|guests|parts|patients|units|payments|cartons)\b","U",t)
 t=re.sub(r"\b(note|memo|label|display_text)\b","TXT",t)
 t=re.sub(r"\b(amount|value|reading|figure)\b","NUM",t)
 t=re.sub(r"\b(option|setting|preference|policy)\b","OPT",t)
 t=re.sub(r"\b(date|day|effective_date|date_text)\b","DT",t)
 t=re.sub(r"\b(ref|identifier|reference|record_ref)\b","REF",t)
 t=re.sub(r"\b(entries|details|items|lines)\b","ARR",t)
 t=re.sub(r"\b(reminder|notify|send_notice|send_alert)\b","BOOL",t)
 t=t.removeprefix("for this OBJECT, ").removeprefix("please ").replace(" for this OBJECT","").replace(", please","")
 return t
data=[(r,[norm(r,t) for t in sent(r)]) for r in rows]

first={s[0] for r,s in data}
def groups(r,s):
 raw=sent(r)
 i=0
 for j in range(1,len(s)+1):
  if j<len(s) and (s[j] not in first or s[i:j]==["set NUM to the rate on a scale of # to #."] or s[i:j]==["the ROLE is N."]):continue
  yield "".join(raw[i:j]).strip()," ".join(s[i:j])
  i=j

first.update(t for _,s in data for t in s if " cm" in t)
def sampleview(lo,hi):
 for n,b in list(samples.items())[lo:hi]:
  print(n[5:8])
  for r in b:
   s=body(r).replace(meta(r)[0],"@")
   print(s)

from datetime import datetime
options={
"private":r"\bowner\b","public":"everyone","internal":"staff",
"cost_asc":r"from cheapest|cheapest (?:charge )?first|lowest price first|least expensive",
"cost_desc":r"from priciest|priciest (?:charge )?first|highest price first|most expensive",
"date_asc":r"from earliest|earliest (?:date )?first","date_desc":r"from latest|latest (?:date )?first",
"urgent":r"action now|attention right|immediately","routine":r"next (?:regular|normal|standard)",
"defer":r"indefinitely|no deadline|back burner"}
fmt={"dd/mm/yyyy":"%d/%m/%Y","mm/dd/yyyy":"%m/%d/%Y","yyyy-mm-dd":"%Y-%m-%d","yyyymmdd":"%Y%m%d"}
def convert(v,t):
 if "uppercase" in t:return v.upper(),"convert letters to uppercase"
 if "lowercase" in t:return v.lower(),"convert letters to lowercase"
 return v,"preserve the source spelling"
def num(e,t,z):
 if "cm" in t:
  a,=z
  assert "meters" in e
  return a/100,f"Convert {a} cm to meters by dividing by 100"
 if "discount" in t or "tax" in t or "fee is #%" in t:
  a,b=z
  label="discount" if "discount" in t else "tax" if "tax" in t else "fee"
  if label=="fee":a,b=b,a
  return a*b/100,f"Compute the {label} alone as {a} times {b}/100"
 if "%" in t:
  m=re.search(r"(\d+)%",e)
  a=int(m[1])
  if re.search(r"fraction of one|zero to one|unit interval|proportion of one|0 to 1\b",e):
   return a/100,f"Convert {a}% to a fraction by dividing by 100"
  assert re.search(r"without the percent sign|points out of (?:a hundred|100)|(?:zero|0) to 100",e),e
  return a,"Copy the percentage in points out of 100"
 if "belong to another record" in t:
  if len(z)==3:assert z[0]==z[1]
  return z[0],"Use the explicit local count and disregard the other record"
 a,b=z
 if "minimum" in t:return max(a,b),f"Use the higher of {a} and {b} to enforce the minimum"
 if "refund" in t or "went back" in t:
  if "against" in t:a,b=b,a
  if re.search("before|pre-refund|show what we billed",t):return a,"Select the original billed amount before refund"
  assert re.search("post-refund|after|what we kept",t)
  return a-b,f"Subtract the refund of {b} from the billed amount of {a}"
 if "increase" in t or "difference" in t:
  if t.startswith("the new charge"):a,b=b,a
  assert b>=a
  return b-a,f"Subtract previous charge {a} from new charge {b}"
 if "share" in t or "per-person" in t:
  if t.startswith(("group","there are")):a,b=b,a
  assert a%b==0
  return a//b,f"Divide bill {a} by {b} people"
 if "per unit" in t or "each costs" in t:return a*b,f"Multiply quantity and price ({a} x {b})"
 if "count" in t:return b,"Select the local current count, disregarding the previous or external count"
 assert "total" in t
 return a+b,f"Sum the two charges ({a} + {b})"
def money(e,t,z):
 if len(z)==1:return z[0],"Use the stated fee"
 if len(z)==2:
  assert "total" in t or "combined" in t or "sum" in t
  return sum(z),f"Add {z[0]} and {z[1]}"
 a,b,c=z
 if "ROLE" in t:
  u,v,w=re.findall(rolepat,e.lower())
  assert u!=v and w in (u,v)
  value=a if u==w else b
  return value-c,f"Select the {w}'s bill of {value} and subtract credit {c}"
 if "credit" in t:
  if t.startswith(("there is a credit","one credit")):a,b,c=b,c,a
  return a+b-c,f"Sum charges {a} and {b}, then subtract one credit of {c}"
 assert "per unit" in t or "each" in t
 if t.startswith("a fee of"):a,b,c=c,b,a
 elif t.startswith("for # U at"):b,c=c,b
 else:assert t.startswith("we need")
 if "entire order" in t:return b+a*c,f"Add order charge {b} once to {a} units at {c} each"
 assert t.count("per unit")==2 or "each" in t
 return a*(b+c),f"Multiply {a} units by combined unit price ({b} + {c})"
def solve(r,s):
 assert len(fields(r))==7
 fk=fields(r)
 arguments,why,ops,amb={},{},{},[]
 for e,t in groups(r,s):
  def emit(k,v,op):
   key=fk[k]
   assert key not in arguments and re.search(r"\b"+key+r"\b",e,re.I), (key,e)
   arguments[key]=v
   if type(v)==list:
    for i,line in enumerate(v):
     for prop in line:
      path=f"{key}[{i}].{prop}"
      why[path]=e
      ops[path]=op[i][prop]+". API stores the supplied value without calculation."
   else:
    why[key]=e
    ops[key]=op+". API stores the supplied value without calculation."
  quotes=re.findall(r'"([^"]*)"',e)
  z=list(map(int,re.findall(r"\d+",re.sub(r'"[^"]*"',"",e))))
  if "BOOL" in t:
   b=bool(re.search(r"\b(true|enable|enabled)\b|turn BOOL on|notifications on",t))
   assert b!=bool(re.search(r"\b(false|disable|disabled|off)\b",t))
   emit("Whether",b,"Use the explicit boolean" if "true" in t or "false" in t else "Map notification "+("activation to true" if b else "deactivation to false"))
  elif "OPT" in t:
   if quotes:
    code,=quotes
    emit("Requested",code,"Copy the literal setting code")
   else:
    code,=[k for k,v in options.items() if re.search(v,e,re.I)]
    emit("Requested",code,"Map the requested setting using the tool definition for "+code)
  elif "ARR" in t:
   f,g=quotes
   a,b,c=z
   assert "unchanged" in t and ("sum" in t or "plus" in t)
   emit("Individual",[dict(ref=f,amount=a+b),dict(ref=g,amount=c)],
     [dict(ref="Copy the first line identifier exactly",amount=f"Sum the first line charges {a} and {b}"),
      dict(ref="Copy the second line identifier exactly",amount="Use the second line charge unchanged")])
  elif "DT" in t:
   d,=quotes
   date=datetime.strptime(d,"%B %d, %Y")
   formats=[x for x in fmt if x in t]
   if formats:
    f,=formats
    emit("Calendar",date.strftime(fmt[f]),"Reformat the calendar date as "+f.upper())
   else:
    assert re.search(r"exact text|originally written|source text",t)
    emit("Calendar",d,"Copy the original date text unchanged")
  elif "REF" in t and "TXT" in t:
   a,b=quotes
   if t.startswith("my TXT"):a,b=b,a
   emit("Reference",a,"Copy the exact identifier")
   if not re.search("leave TXT|skip updating",t):
    assert "copy" in t or "this exact" in t
    emit("Text",b,"Copy the quoted note exactly")
  elif "REF" in t:
   if "no spaces" in t:
    a,b,c=quotes
    if t.startswith("set REF"):b,c=c,b
    assert c in ("/","+",":","-","_") and " " not in a+b
    emit("Reference",a+c+b,"Join the two references in order with the specified separator and no added spaces")
   else:
    ref,=quotes
    result,action=convert(ref,t)
    emit("Reference",result,"Take the quoted reference and "+action)
  elif "TXT" in t and quotes:
   a,b=quotes
   if t.startswith(("old wording","replace the obsolete")):a,b=b,a
   assert "." in a and ("old" in t or "obsolete" in t)
   emit("Text",a,"Use the full replacement note verbatim, excluding obsolete wording")
  elif "TXT" in t and "name" in t:
   a,b,target=re.findall(rolepat,e.lower())
   assert a!=b and target in (a,b)
   x,y=re.findall(r"\b(?:"+"|".join(names)+r")\b",e,re.I)
   nv=x if a==target else y
   result,action=convert(nv,t)
   if nv.islower() and "case" not in t:
    amb.append(f"The {target}'s name appears as '{nv}'. Preserved this spelling because capitalization as '{nv.title()}' was not requested.")
   emit("Text",result,"Select the "+target+"'s name and "+action)
  elif "TXT" in t:
   assert "decimal" in t
   amount,op=money(e,t,z)
   emit("Text",f"{amount:.2f}",op+", then format as plain text with two decimal places")
  else:
   assert "NUM" in t
   emit("Numeric",*num(e,t,z))
 return dict(id=r["id"],arguments=arguments,field_evidence=why,operation_hypotheses=ops,ambiguities=amb)

def verify(r,o):
 assert set(o)=={"id","arguments","field_evidence","operation_hypotheses","ambiguities"}
 assert o["id"]==r["id"] and set(r["tool"]["required"])<=set(o["arguments"])<=set(params(r))
 assert o["arguments"] and isinstance(o["ambiguities"],list)
 leaves={}
 def check(v,schema,path):
  t=schema["type"]
  assert type(v) in {"number":(int,float),"boolean":(bool,),"string":(str,),"array":(list,),"object":(dict,)}[t]
  if t=="array":
   assert len(v)==2
   for i,w in enumerate(v):check(w,schema["items"],f"{path}[{i}]")
  elif t=="object":
   assert set(schema["required"])<=set(v)<=set(schema["properties"])
   for k,w in v.items():check(w,schema["properties"][k],f"{path}.{k}")
  else:
   leaves[path]=v
   if "enum" in schema:assert v in schema["enum"]
   if t=="number":assert math.isfinite(v)
 for key,v in o["arguments"].items():check(v,params(r)[key],key)
 assert leaves.keys()==o["field_evidence"].keys()==o["operation_hypotheses"].keys()
 for path,v in leaves.items():
  evidence=o["field_evidence"][path]
  assert evidence and evidence in q(r)
  assert "API" in o["operation_hypotheses"][path]
  if path.endswith(".ref"):assert '"'+v+'"' in evidence
  if path==fields(r)["Text"]:
   if "decimal" in evidence:assert re.fullmatch(r"-?\d+\.00",v)
   else:assert v.lower() in evidence.lower()
  if path==fields(r)["Calendar"]:
   src=re.search(r'"([^"]+)"',evidence)[1]
   for f,pattern in fmt.items():
    if f.upper() in evidence:
     assert datetime.strptime(v,pattern)==datetime.strptime(src,"%B %d, %Y")
     break
   else:assert v==src
  if path==fields(r)["Reference"]:
   if "no spaces" in evidence:
    for u in re.findall(r'"([^"]+)"',evidence):assert u in v
   else:assert '"'+v.lower()+'"' in evidence.lower()
 return len(leaves)
def main():
 sample_ids={n:[r["id"] for r in b] for n,b in samples.items()}
 sampled=set(sum(sample_ids.values(),[]))
 forms=set()
 reps={}
 records={}
 for r,s in data:
  segments=list(groups(r,s))
  assert " ".join(e for e,t in segments)==body(r)
  for e,t in segments:
   reps.setdefault(t,r["id"])
   if r["id"] in sampled:forms.add(t)
  assert r["id"] not in records
  records[r["id"]]=solve(r,s)
  verify(r,records[r["id"]])
 ids=[]
 nleaf=0
 for n,b in batches.items():
  target=out/n
  target.write_text("".join(json.dumps(records[r["id"]],ensure_ascii=False,separators=(",",":"),allow_nan=False)+"\n" for r in b),encoding="utf8")
  recovered=[json.loads(s) for s in target.read_text(encoding="utf8").splitlines()]
  assert len(b)==len(recovered)
  for r,rec in zip(b,recovered):
   assert rec==records[r["id"]]
   nleaf+=verify(r,rec)
   ids.append(rec["id"])
 assert len(ids)==len(set(ids))==len(rows) and set(ids)==records.keys()
 log={"reviewer":"c","input":"blind/c/batch*.jsonl","batches":len(batches),"rows":len(ids),"leaves":nleaf,
 "sampling":"First max(5, ceil(batch size / 10)) rows per batch, in source order.",
 "sample_count":len(sampled),"sample_ids":sample_ids,
 "normalized_constructions":len(reps),"constructions_in_batch_samples":len(forms),
 "additional_representatives":[v for k,v in reps.items() if k not in forms],
 "construction_representatives":reps,
 "methods":[
 "Read schemas and English requests only. Reviewed the common update instructions, field semantics and alias sets across all tools.",
 "Inspected batch samples in context with record nouns abbreviated as @ and recognized framing sentences or introductory clauses stripped. Quoted payloads, numbers, instruction order, field names and competing values retained.",
 "Grouped related sentences while protecting quoted punctuation. Normalized field aliases, context nouns, numbers, names, roles, quoted text and politeness markers to identify instruction constructions. Inspected an actual source example and corresponding output for every construction.",
 "Computed each argument from the original text and the matching field's declared semantics. No answer keys, ID-based inference, assumed label frequencies, external lookup or API execution.",
 "Each leaf has its source clause or sentence group and an operation description. Nested array keys use zero-based bracket notation. The update tool accepts final values with no documented computation.",
 "Checked every record before and after UTF-8 JSONL serialization for schema, field inclusion, argument types, enum membership, array shape, verbatim evidence, operation coverage and exact one-to-one ID order. Checked transformed dates by round trip and text, references and amount formatting against the request."
 ],
 "limitations":[
 "Manual contextual inspection covers the specified samples and construction exemplars. Other instances were processed with local deterministic rules, so an error shared by a repeated wording could recur.",
 "Preserved displayed spelling for names without explicit case instructions. Flagged lowercased source names when ordinary proper-name capitalization is also plausible."
 ],
 "ambiguity_ids":[k for k,v in records.items() if v["ambiguities"]]}
 (out/"REVIEW_LOG.json").write_text(json.dumps(log,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
 print({k:v for k,v in log.items() if k in ("sample_count","normalized_constructions","rows","batches","leaves")},len(log["ambiguity_ids"]))
if __name__=="__main__":main()
