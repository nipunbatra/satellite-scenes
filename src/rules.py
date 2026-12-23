"""Count generation rules per version from the source: dead branches of the version flag are removed first."""
import ast,sys,json,pathlib
class Prune(ast.NodeTransformer):
    def __init__(s,v): s.v=v
    def val(s,t):
        if isinstance(t,ast.BoolOp) and isinstance(t.op,ast.And): return False if any(s.val(x) is False for x in t.values) else None
        if isinstance(t,ast.Compare) and isinstance(t.left,ast.Name) and t.left.id=='V' and len(t.ops)==1 and isinstance(t.comparators[0],ast.Constant):
            c=t.comparators[0].value;o=t.ops[0];return s.v>=c if isinstance(o,ast.GtE) else s.v<c if isinstance(o,ast.Lt) else None
        return None
    def visit_If(s,n):
        s.generic_visit(n);k=s.val(n.test)
        return n if k is None else (n.body if k else n.orelse)
    def visit_IfExp(s,n):
        s.generic_visit(n);k=s.val(n.test);return n if k is None else (n.body if k else n.orelse)
def count(path,v):
    t=Prune(v).visit(ast.parse(open(path).read()));gens=('r','R','pr','tr','kr','b','f','rng','cr','G6');draw=0;st=0
    for n in ast.walk(t):
        if isinstance(n,ast.stmt): st+=1
        if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and isinstance(n.func.value,ast.Name) and n.func.value.id in gens and n.func.attr in('random','uniform','normal','integers','choice','lognormal','shuffle'): draw+=1
    return dict(draws=draw,statements=st)
if __name__=='__main__':
    for k,f in(('port',lambda v:'port.py'),('farm',lambda v:'farm.py' if v<.3 else 'fields.py')): print(k,{v:count(f(v),v) for v in(.1,.3,.4,.5)})
