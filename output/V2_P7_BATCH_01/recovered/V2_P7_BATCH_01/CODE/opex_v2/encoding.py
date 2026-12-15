"""One visible input path and separate teacher-forcing targets."""
from dataclasses import dataclass
import json
from pathlib import Path
from tokenizers import Tokenizer

from .io import load
from .schema import pointer, schema
from .prefix import Prefix

DATE = "13 Dec 2026"
EOT = 128009
STOPS = (128001,128008,128009)


def serialize(x):
    return json.dumps(x,ensure_ascii=False,allow_nan=False,sort_keys=True,separators=(", ",": "))


def byte_alphabet():
    plain = list(range(33,127))+list(range(161,173))+list(range(174,256))
    escaped = [b for b in range(256) if b not in plain]
    return {chr(b):b for b in plain} | {chr(256+i):b for i,b in enumerate(escaped)}


def describe(spec, path=""):
    props = spec.get("properties",{})
    for key,child in props.items():
        child_path = pointer(path,key)
        details = {k:v for k,v in child.items() if k not in ("properties","items")}
        details["presence"] = ("unknown" if "required" not in spec else
                               "required" if key in spec["required"] else "optional")
        yield child_path,details
        yield from describe(child,child_path)
    if "items" in spec:
        elem = spec["items"]
        yield path+"/*",{k:v for k,v in elem.items() if k not in ("properties","items")}
        yield from describe(elem,path+"/*")


@dataclass
class Prompt:
    ids: list
    spans: dict
    spec: dict
    warnings: list
    text: str

    def field(self, path):
        """Map instance indices through schema, preserving numeric object keys."""
        if path is None:
            return None
        key, obj, closest = "",self.spec,None
        for token in path.split("/")[1:]:
            if obj.get("type") == "array":
                key += "/*"
                obj = obj.get("items",{})
            else:
                key += "/"+token
                obj = obj.get("properties",{}).get(token.replace("~1","/").replace("~0","~"),{})
            if key in self.spans:
                closest = key
        return closest


class Codec:
    def __init__(self, folder):
        folder = Path(folder)
        self.tok = Tokenizer.from_file(str(folder/"tokenizer.json"))
        cfg = load(folder/"tokenizer_config.json")
        self.template = cfg["chat_template"]
        chars = byte_alphabet()
        self.special = {int(i) for i,v in cfg["added_tokens_decoder"].items() if v["special"]}
        self.pieces = {i:bytes(chars[c] for c in word)
                       for word,i in self.tok.get_vocab().items() if i not in self.special}
        if set(STOPS)-self.special:
            raise ValueError("unexpected stop IDs")

    def prompt(self,tool,query):
        spec,warnings = schema(tool)
        head = ("Return only a JSON object containing the arguments for the given tool. "
                "Use the request and the field descriptions. Do not include the tool name.\n"
                "Tool: "+serialize(tool["name"])+"\nDescription: "+serialize(tool.get("description",""))+
                "\nFields (JSON Pointer paths, * denotes an array element):\n")
        ranges = {}
        for path,details in describe(spec):
            line = serialize(path)+" "+serialize(details)
            if path in ranges:
                raise ValueError("duplicate schema path")
            ranges[path] = (len(head),len(head)+len(line))
            head += line+"\n"
        content = head+"Request: "+query.strip()
        # Frozen single-user rendering of the registered template. Check against HF on server.
        prefix = ("<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n"
                  "Cutting Knowledge Date: December 2023\nToday Date: "+DATE+
                  "\n\n<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n")
        text = prefix+content+"<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
        encoded = self.tok.encode(text,add_special_tokens=False)
        actual = [i for i in encoded.ids if i in self.special]
        if actual != [128000,128006,128007,128009,128006,128007,128009,128006,128007]:
            raise ValueError("untrusted special token")
        # Offsets for added tokens vary across tokenizer backends. Rebuild spans
        # from the exact decoded bytes, including literal special-token strings.
        pieces = [self.pieces[i] if i in self.pieces else self.tok.id_to_token(i).encode()
                  for i in encoded.ids]
        if b"".join(pieces) != text.encode():
            raise ValueError("prompt byte round trip")
        offsets, cursor = [], 0
        for piece in pieces:
            offsets.append((cursor,cursor+len(piece)))
            cursor += len(piece)
        spans = {}
        for path,(begin,end) in ranges.items():
            left = len(prefix.encode()) + len(head[:begin].encode())
            right = left + len(head[begin:end].encode())
            idx = [i for i,(a,b) in enumerate(offsets) if b>left and a<right]
            if not idx:
                raise ValueError("missing field tokens")
            spans[path] = (idx[0],idx[-1]+1)
        return Prompt(encoded.ids,spans,spec,warnings,text)

    def answer(self,arguments):
        text = serialize(arguments)
        ids = self.tok.encode(text,add_special_tokens=False).ids
        if self.special.intersection(ids) or b"".join(self.pieces[i] for i in ids)!=text.encode():
            raise ValueError("answer round trip")
        return ids+[EOT]

    def trajectory(self,prompt,ids):
        """Entry i belongs to logits at len(prompt)-1+i, before consuming ids[i]."""
        parser = Prefix(prompt.spec)
        trace = []
        for i,token in enumerate(ids):
            path,state = parser.route()
            trace.append((path,prompt.field(path),state))
            if token in STOPS:
                if not parser.complete or i != len(ids)-1:
                    raise ValueError("early termination")
            else:
                parser = parser.advance(self.pieces[token])
        if not ids or ids[-1] not in STOPS:
            raise ValueError("missing EOS")
        return trace
