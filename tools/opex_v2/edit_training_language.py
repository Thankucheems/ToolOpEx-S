"""Keep agent drafts immutable. Apply documented edits before generating any instances."""
from pathlib import Path
from collections import Counter
from string import Formatter

folder=Path(__file__).resolve().parents[2]/"data/TOOLOPEX_V2/v1/language_train"
edits={
"a":{
2:'Of the {x} we billed, {y} went back. I need {number} to show what we [[kept|billed]].',
4:'Can you file "{tag}" under {code} [[in {casing}|as received]]?',
6:'I have "{when}" here. Fill in {date} [[using {fmt}|using that exact text]].',
8:'Use {number} for the rate of {pct}%. I want [[the fraction of one|the points out of 100]].',
10:'Switch notifications [[on|off]] via {notice} for "{tag}".',
12:'{b} is the {right} and {a} is the {left} here. Put the name of the [[{left}|{right}]] in {text}.',
14:'My note reads "{note}". [[Copy that into {text}|Leave {text} alone]] and file "{tag}" under {code}.',
18:'I counted {y} {units} elsewhere and {x} on this {record}. Can {number} show the local count?',
46:'We owe {x} for one service and {y} for another. I need the bill total in {number}.',
50:'There are {y} of us going in equally on a bill of {x}. Enter my share in {number}.',
52:'It used to cost {y}. Now it costs {x}. How much more is that? Enter the difference in {number}.',
64:'{b} is our {right} and {a} is our {left}. Fill {text} with the name of our {left} in {casing}.',
},
"b":{
1:'Initial fee {x}, refund {y}. Log the [[post-refund|pre-refund]] amount under {number}.',
2:'Refund of {y} against {x}. Set {number} to the amount [[after|before]] that adjustment.',
3:'Ref "{tag}". Enter it in {code} [[in {casing}|as printed]].',
4:'File the [[{casing}|unchanged]] form of "{tag}" under {code}.',
5:'Source date "{when}". For {date}, [[use {fmt}|keep the source text]].',
6:'Update {date} [[with the {fmt} equivalent of|with the exact text of]] "{when}".',
7:'Rate {pct}%. Log [[its decimal equivalent|its percentage points]] under {number}.',
8:'Enter the rate in {number} on a scale of [[0 to 1|0 to 100]]. Rate today is {pct}%.',
9:'Ref "{tag}". Turn {notice} [[on|off]].',
12:'{right} — {b}. {left} — {a}. File the [[{left}|{right}]] name under {text}.',
14:'Set {code} to "{tag}". Note on file for review is "{note}". [[Copy it to {text}|Skip updating {text}]].',
15:'Keep the reference intact. Use "{tag}" for {code}.',
19:'Old wording "{old}". Replace {text} with "{note}" exactly.',
21:'Use "{word}" for {mode} exactly as supplied.',
23:'Write {truth} into {notice}.',
25:'Open up access to everyone for "{tag}" via {mode}.',
45:'Bill components {x} and {y}. Log the grand total under {number}.',
49:'Group of {y}, bill of {x}. Use {number} for the per-person amount on an even split.',
51:'Previous charge {y}, current charge {x}. Record the size of the increase in {number}.',
53:'Minimum payable {y}. Our formula gives {x}. Apply the minimum and enter the amount due in {number}.',
59:'Fee {x}. Enter only the figure to two decimal places in {text}.',
61:'Charges {x} and {y}. Use {text} for their total, bare amount to two places after the decimal point.',
64:'{right} is {b}, {left} is {a}. Fill {text} with the name of the {left} in {casing}.',
65:'One credit of {z} offsets charges of {x} and {y}. Log the balance under {text}, two decimal places and no currency sign.',
},
"c":{
7:'Could you put our {pct}% rate in {number} [[as a fraction of one|as points out of 100]]?',
8:'Please express {pct}% in {number} [[relative to one|relative to a hundred]].',
17:'We had {y} {units} last time. This {record} has {x} {units}. Would you put the current count in {number}?',
19:'Could you update {text} with the exact wording "{note}"? The old version was "{old}".',
31:'The least expensive charge should appear at the top for "{tag}". Can you change {mode} accordingly?',
39:'For "{tag}", we need someone on this before anything else. Could you adjust {mode} to get it handled immediately?',
42:'Please set {mode} for "{tag}" so it goes through on the next standard pass with everything else.',
47:'We need {y} units and each costs {x}. Would you fill in {number} with what we owe for all of them?',
62:'I need the combined cost of {x} and {y} in {text}. Could you use just the amount and keep two digits after the decimal point?',
66:'There is a credit of {z} to apply once against the two charges of {x} and {y}. Could you fill {text} with the amount left to pay, just the number with two decimal places?',
}}


def main():
    target=folder/"revised"
    target.mkdir(exist_ok=True)
    for f in sorted(folder.glob("*.tsv")):
        out=[]
        for i,line in enumerate(f.read_text("utf-8-sig").splitlines(),1):
            k,p=line.split("\t")
            if f.stem=="a":
                p=p.replace("{record}","this {record}").replace("this this ","this ")
            p=edits[f.stem].get(i,p).replace("]] person's exact name","]]'s exact name")
            out.append(k+"\t"+p)
        with (target/f.name).open("x",encoding="utf8",newline="\n") as fp:
            fp.write("\n".join(out)+"\n")


if __name__=="__main__":
    main()
