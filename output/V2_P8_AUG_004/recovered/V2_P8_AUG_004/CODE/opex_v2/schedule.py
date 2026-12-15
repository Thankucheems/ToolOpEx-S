"""Shared, shape-only partitioning. The effective batch and update order stay fixed."""
def shape(batch):
    a=max(len(s.answer) for s in batch)
    return max(len(s.prompt) for s in batch)+a-1,a


def width(batch):
    length,answer=shape(batch)
    for w in (8,4,2):
        if w*(length+answer)<=2240 and w*answer<=384:return min(len(batch),w)
    return 1
