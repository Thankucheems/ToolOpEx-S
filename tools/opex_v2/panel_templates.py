"""Filter equivalent templates before instantiating any held-out requests."""
from difflib import SequenceMatcher
from training_corpus import BASE as DATA,BANK,ROOT,SPLIT,save,digest
from opex_v2.panel_logic import read_bank,CHOICE
from opex_v2.language import templates,MEANING
from opex_v2.release_language import RATE,clear_context
from revise_train import PAIR_TEXT
from collections import defaultdict
import re

FOLDER=DATA/"panels"

EDITS={
"CALIB":{
2:"Would you set the numeric entry to the balance [[after|before]] reimbursement? The charge is {x}, with a partial refund of {y}.",
5:'Could you put the [[converted|original]] text in the date field? The date is "{when}" and {fmt} is an available option.',
6:'Would you enter the [[converted|original]] date text? We have "{when}" with the option to convert it to {fmt}.'},
"DEV":{
5:'Date received as "{when}". Conversion to {fmt} available. Use [[the conversion|the source text]] in the date field.',
6:'A date of "{when}" can be restyled as {fmt}. Enter the [[restyled|untouched]] version as the date.',
10:"Contact alerts for this {job}. Turn email [[on|off]].",
19:'Retire "{old}". The replacement reference is "{tag}", exactly as shown.',
23:'Print this caption intact, punctuation included: "{text}".',
39:'Build the reference from these parts without gaps. First "{tag}", next the separator "{sep}", last "{old}".',
41:'Print the fee of {x} as the caption. Two digits after the decimal point, no currency sign.',
42:'Caption required for charge {x}. Format as a number only, to two decimal places.',
45:'Contact to list in {casing} by name — the {left}. Staffing notes show {a} as {left} and {b} as {right}.',
46:'{b} serves as the {right}. Our {left} is {a}. List the {left} as contact by name, using {casing}.'},
"ANALYSIS":{
5:'We can change "{when}" to {fmt} if we want. For the date field, I want [[the new notation|the wording I supplied]].',
1:"I got {y} back on a charge of {x}. I'd like the numeric entry to show what I [[ended up paying|paid at the outset]].",
6:'My copy says "{when}". The export option is {fmt}. For the date, go with [[the export version|my original wording]].',
7:"For the numeric entry, I'd like my {pct}% rate expressed [[on a scale of zero to one|on a scale of zero to 100]].",
8:"I've got {pct}% here. Can you fill the numeric entry with [[the decimal equivalent|the points out of a hundred]]?",
9:"I need the contact to [[get|skip]] the notification by email for this {job}. Set that option for me.",
11:"I'd like the name of our [[{left}|{right}]] as the contact. That's {a} for the {left} and {b} for the {right}.",
12:"My {right} is {b}, while {a} is my {left}. For the contact, let's go with the name of the [[{left}|{right}]].",
13:"I took two readings, first {x}, then {y}. Could the numeric entry show the result of [[subtracting the first from the second|subtracting the second from the first]] with its sign?",
19:'My reference has changed from "{old}" to "{tag}". Can you copy the new one exactly?',
21:"I'm tracking two jobs. I counted {y} on the other one and {x} on this one. Use this one's count for the numeric entry.",
25:"I want to keep this {job} private. Limit reading to the owner alone.",
26:"Can you restrict who sees this {job}? Nobody except its owner should have access.",
35:"My {measure} measures {x} centimetres. I'd like the numeric entry in metres.",
37:"The estimate is {x}, but there's a minimum bill of {y}. Put what I'd actually be charged in the numeric entry.",
39:'I want a single reference starting with "{tag}" and ending with "{old}". Connect them with one "{sep}" without spaces.',
41:"I've got a fee of {x}. For my printed caption, use the figure alone, keeping two digits after the decimal point.",
42:"Can the caption show just the fee of {x}? Use two decimal places and leave off the currency sign.",
45:"The {right} here is {b}, and {a} is the {left}. Can you list the {left} as contact using their name in {casing}?",
46:"I'd like the {left}'s name as the contact in {casing}. That's {a} for the {left} and {b} for the {right}."}}


def edited(part):
    bank=read_bank(FOLDER/part,part)
    lines=(FOLDER/part/"patterns.tsv").read_text("utf-8-sig").splitlines()
    if part=="CONFIRM" and (FOLDER/part/"reword.tsv").exists():
        changes={int(i):t for i,t in [line.split("\t") for line in
            (FOLDER/part/"reword.tsv").read_text("utf-8-sig").splitlines()]}
    else:changes=EDITS.get(part,{})
    for i,q in changes.items():
        kind,phrase=lines[i-1].split("\t")
        j=bank[kind].index(phrase)
        assert set(re.findall(r"\{(\w+)\}",phrase))-{"job"}==set(re.findall(r"\{(\w+)\}",q))-{"job"},(part,i)
        assert len(CHOICE.findall(phrase))==len(CHOICE.findall(q))
        bank[kind][j]=q
    return bank


def normalize(text):
    # Compare word order, independent of punctuation, case and placeholder aliases.
    return re.findall(r"\w+",re.sub(r"\{\w+\}"," SLOT ",text).lower())


def compare():
    previous=defaultdict(list)
    train_patterns=templates(BANK)
    for k,variants in train_patterns.items():
        for loc,phrase in variants:
            if k in MEANING or k=="alert":phrase=clear_context(phrase)
            for t in [phrase,PAIR_TEXT.get(loc,phrase)]:
                previous[k].append(("TRAIN",loc,normalize(t)))
    for t in RATE:previous["rate"].append(("TRAIN","rate",normalize(t)))
    hits=[]
    for part in SPLIT["partitions"][1:]:
        bank=edited(part)
        lines=(FOLDER/part/"patterns.tsv").read_text("utf-8-sig").splitlines()
        index=defaultdict(int)
        for i,line in enumerate(lines,1):
            k=line.split("\t")[0]
            txt=bank[k][index[k]]
            index[k]+=1
            clean=normalize(txt)
            for prev in previous.values():
                for source,j,other in prev:
                    if part==source or min(len(other),len(clean))*2/(len(other)+len(clean))<=.8:continue
                    if not set(other).intersection(clean):continue
                    m=SequenceMatcher(None,other,clean)
                    if m.quick_ratio()>.8 and m.ratio()>.8:
                        hits.append((part,i,k,source,j,round(m.ratio(),3)))
            previous[k].append((part,i,clean))
    return hits


if __name__=="__main__":print(compare())
