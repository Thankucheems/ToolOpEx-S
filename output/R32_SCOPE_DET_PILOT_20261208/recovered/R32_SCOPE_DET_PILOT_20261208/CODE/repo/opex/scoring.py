"""opex-score-v2: validity-gated JSON scores, explicit types/default policy.

Legacy scores remain untouched in operation_pyramid.scoring.
"""
import json
import math

VERSION = 'opex-score-v2'


def pairs_unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError('Duplicate JSON key: ' + key)
        result[key] = value
    return result


def reject_constant(value):
    raise ValueError('Nonfinite JSON literal: ' + value)


def decode(text):
    value = json.loads(text, object_pairs_hook=pairs_unique, parse_constant=reject_constant)
    def finite(x):
        if isinstance(x, float) and not math.isfinite(x):
            raise ValueError('Nonfinite JSON number')
        if isinstance(x, dict):
            for v in x.values(): finite(v)
        if isinstance(x, list):
            for v in x: finite(v)
    finite(value)
    if not isinstance(value, dict):
        raise ValueError('Top level must be an object')
    return value


def parse(text):
    """Full output first; otherwise first balanced object outside JSON strings."""
    try:
        return decode(text.strip()), True, None
    except (ValueError, TypeError) as exc:
        error = str(exc)
    depth, start, quoted, escaped = 0, None, False, False
    for index, char in enumerate(text or ''):
        if quoted:
            if escaped: escaped = False
            elif char == '\\': escaped = True
            elif char == '"': quoted = False
            continue
        if char == '"': quoted = True
        elif char == '{':
            if depth == 0: start = index
            depth += 1
        elif char == '}' and depth:
            depth -= 1
            if depth == 0:
                try:
                    return decode(text[start:index + 1]), False, None
                except ValueError as exc:
                    return None, False, str(exc)
    return None, False, error


def equal(left, right, strict=True):
    # JSON has one numeric category for semantic comparison, but bool is separate.
    if not strict and type(left) in (int, float) and type(right) in (int, float):
        return left == right
    if type(left) is not type(right): return False
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(equal(left[k], right[k], strict) for k in left)
    if isinstance(left, list):
        return len(left) == len(right) and all(equal(a,b,strict) for a,b in zip(left,right))
    return left == right


def semantic(pred, gold, schema):
    for field in pred.keys() | gold.keys():
        if field in pred and field in gold:
            if not equal(pred[field], gold[field], strict=False): return False
        else:
            spec = schema.get(field, {})
            value = pred[field] if field in pred else gold[field]
            if not isinstance(spec, dict) or 'default' not in spec: return False
            if not equal(value, spec['default'], strict=False): return False
    return True


def program_layer(pred, schema):
    return {k:v for k,v in pred.items() if k in schema and not (
        isinstance(schema[k],dict) and 'default' in schema[k]
        and equal(v,schema[k]['default'],strict=False))}


def evaluate(text, gold, schema):
    raw, full, error = parse(text)
    valid = raw is not None
    processed = program_layer(raw,schema) if valid else None
    return dict(version=VERSION, valid=valid, full_json_object=full,
                parse_error=error, parsed=raw, processed=processed,
                raw_typed_exact=valid and equal(raw,gold),
                raw_semantic=valid and semantic(raw,gold,schema),
                p1_typed_exact=valid and equal(processed,gold),
                p1_semantic=valid and semantic(processed,gold,schema),
                field_set_exact=valid and raw.keys()==gold.keys(),
                missing=sorted(gold.keys()-raw.keys()) if valid else sorted(gold),
                extra=sorted(raw.keys()-gold.keys()) if valid else [],
                correct_fields=[k for k in gold if valid and k in raw and equal(raw[k],gold[k])])
