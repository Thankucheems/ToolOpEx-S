"""Incremental JSON recognizer. Routing is a pure function of the consumed prefix."""
import codecs
import json
import re
from dataclasses import dataclass, replace
from decimal import Decimal, InvalidOperation
from .schema import pointer, valid

SPACE = " \t\r\n"
NUMBER = re.compile(r"-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?")
PARTIAL = re.compile(r"-?(?:(?:0|[1-9][0-9]*)(?:\.[0-9]*)?(?:[eE][+-]?[0-9]*)?)?")
KINDS = ("any","string","number","integer","boolean","null","array","object")


class Invalid(ValueError):
    pass


@dataclass(frozen=True)
class Frame:
    spec: dict
    path: str
    array: bool
    used: frozenset = frozenset()
    index: int = 0


class Prefix:
    def __init__(self, spec):
        self.spec, self.path = spec, ""
        self.stack = ()
        self.mode = "value"
        self.buf = ""
        self.pending = b""
        self.escape = 0
        self.choices = None

    def route(self):
        if not self.path or self.mode not in ("value","array_first","str","number","literal"):
            return None, 0
        kind = self.spec.get("type","any")
        if kind in ("object","array"):
            return None, 0
        state = 1 + KINDS.index(kind) + 8*int(self.mode in ("str","number","literal"))
        return self.path, state

    @property
    def complete(self):
        return self.mode == "done" and not self.pending

    def advance(self, data):
        # All mutable transitions are on the trial copy, including the frame stack.
        nxt = Prefix.__new__(Prefix)
        nxt.__dict__ = self.__dict__.copy()
        try:
            chunk = self.pending + data
            text, n = codecs.utf_8_decode(chunk,"strict",False)
            nxt.pending = chunk[n:]
            for c in text:
                nxt._step(c)
            if nxt.pending and (nxt.mode not in ("key","str") or nxt.escape):
                raise Invalid("UTF-8 outside string")
            if nxt.pending and nxt.choices is not None:
                prefix = nxt.buf.encode() + nxt.pending
                if not any(x.encode().startswith(prefix) for x in nxt.choices):
                    raise Invalid("unreachable UTF-8 prefix")
            return nxt
        except (UnicodeError, json.JSONDecodeError, OverflowError, InvalidOperation) as exc:
            raise Invalid("invalid token") from exc

    def _finish(self):
        self.buf = ""
        self.choices = None
        self.mode = "after" if self.stack else "done"
        self.path = ""

    def _close(self):
        f = self.stack[-1]
        if not f.array and not set(f.spec.get("required",())) <= f.used:
            raise Invalid("missing required")
        self.stack = self.stack[:-1]
        self._finish()

    def _element(self):
        f = self.stack[-1]
        self.path = pointer(f.path,f.index)
        self.spec = f.spec.get("items",{})
        self.stack = self.stack[:-1]+(replace(f,index=f.index+1),)

    def _start_string(self, key, choices):
        self.mode = "key" if key else "str"
        self.buf = '"'
        self.choices = None if choices is None else tuple(
            json.dumps(x,ensure_ascii=False) for x in choices if isinstance(x,str))
        if self.choices == ():
            raise Invalid("no strings")

    def _string(self,c):
        self.buf += c
        if self.choices is not None and not any(x.startswith(self.buf) for x in self.choices):
            raise Invalid("invalid key or enum")
        if self.escape > 0:
            if c not in "0123456789abcdefABCDEF":
                raise Invalid("hex")
            self.escape -= 1
        elif self.escape == -1:
            if c not in '"\\/bfnrtu':
                raise Invalid("escape")
            self.escape = 4 if c=="u" else 0
        elif c=="\\":
            self.escape = -1
        elif ord(c)<32:
            raise Invalid("control")
        elif c=='"':
            x = json.loads(self.buf)
            if not valid(x,{}):
                raise Invalid("invalid scalar")
            if self.mode == "key":
                f = self.stack[-1]
                if x in f.used:
                    raise Invalid("duplicate")
                self.stack = self.stack[:-1]+(replace(f,used=f.used|{x}),)
                self.spec = f.spec.get("properties",{}).get(x,{})
                self.path = pointer(f.path,x)
                self.mode,self.buf,self.choices = "colon","",None
            else:
                if not valid(x,self.spec):
                    raise Invalid("string mismatch")
                self._finish()

    def _number(self,c):
        if c in "0123456789.eE+-":
            self.buf += c
            if not PARTIAL.fullmatch(self.buf) or ".e" in self.buf.lower():
                raise Invalid("number prefix")
            if self.spec.get("type") == "integer" and not re.fullmatch(r"-?\d*(?:\.0*)?",self.buf):
                raise Invalid("integer grammar")
            if "enum" in self.spec and not any(
                    json.dumps(v).startswith(self.buf) for v in self.spec["enum"]):
                raise Invalid("numeric enum")
            return
        if not NUMBER.fullmatch(self.buf) or not valid(Decimal(self.buf),self.spec):
            raise Invalid("incomplete number")
        self._finish()
        self._step(c)

    def _step(self,c):
        if self.mode in ("key","str"):
            return self._string(c)
        if self.mode == "number":
            return self._number(c)
        if self.mode == "literal":
            self.buf += c
            if not any(x.startswith(self.buf) for x in self.choices):
                raise Invalid("literal")
            if self.buf in self.choices:
                self._finish()
            return
        if c in SPACE:
            return
        if self.mode == "after":
            f = self.stack[-1]
            if c == ("]" if f.array else "}"):
                return self._close()
            if c != ",":
                raise Invalid("expected separator")
            if f.array:
                self._element()
                self.mode = "value"
            else:
                if "properties" in f.spec and f.used >= f.spec["properties"].keys():
                    raise Invalid("no remaining keys")
                self.mode = "need_key"
            return
        if self.mode in ("object_first","need_key"):
            if c=="}" and self.mode=="object_first":
                return self._close()
            if c!='"':
                raise Invalid("expected key")
            f = self.stack[-1]
            keys = f.spec.get("properties")
            return self._start_string(True,None if keys is None else keys.keys()-f.used)
        if self.mode == "colon":
            if c != ":":
                raise Invalid("colon")
            self.mode = "value"
            return
        if self.mode == "array_first" and c=="]":
            return self._close()
        if self.mode not in ("value","array_first"):
            raise Invalid("extra text")
        t = self.spec.get("type","any")
        if (c=="{" and t in ("object","any")) or (c=="[" and t in ("array","any")):
            if "enum" in self.spec:
                raise Invalid("unsupported container enum")
            self.stack += (Frame(self.spec,self.path,c=="["),)
            self.mode = "array_first" if c=="[" else "object_first"
            if c=="[":
                self._element()
            else:
                self.path = ""
            return
        if c=='"' and t in ("string","any"):
            return self._start_string(False,self.spec.get("enum"))
        if c in "-0123456789" and t in ("number","integer","any"):
            self.mode = "number"
            return self._number(c)
        self.choices = tuple(x for x in ("true","false","null") if valid(json.loads(x),self.spec))
        self.mode = "literal"
        return self._step(c)
