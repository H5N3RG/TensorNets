"""Lossless, inert source projection for ordinary Python.

Nodes describe source expressions, not an executable graph. A field points to
one AST expression in one revision. Updating a field splices only its original
UTF-8 span and verifies that the entire resulting AST is the intended edit.
No imports, evaluation, source regeneration or Torch-specific schemas.
"""
from __future__ import annotations

import ast
import hashlib
import copy
import re
from pathlib import Path
import sys
import weakref

MAX_FIELD = 8192
MAX_FIELDS = 64
PAGE_SIZE = 24


def _span(node):
    return node.lineno, node.col_offset, node.end_lineno, node.end_col_offset


class Projection:
    def __init__(self, source):
        self.source = source
        self.raw = source.encode("utf-8")
        self.lines = [0]
        for newline in re.finditer(rb"\r\n|\r|\n",self.raw):
            self.lines.append(newline.end())
        self.tree = ast.parse(source)
        self.nodes = {}
        self.calls = {}
        self.fields = {}
        self._walk(self.tree, None, ())
        self.rows = sorted(self.nodes.values(), key=lambda row: (row["line"], row["column"], row["id"]))

    def offsets(self, node):
        a,b,c,d = _span(node)
        return self.lines[a-1]+b, self.lines[c-1]+d

    def segment(self, node):
        a,b = self.offsets(node)
        return self.raw[a:b].decode("utf-8")

    def _row(self, node, kind, name, fields, parent, scope):
        a,b,c,d = _span(node)
        nid = f"{kind}:{a}:{b}:{c}:{d}"
        result = []
        for field_id, label, value in fields[:MAX_FIELDS]:
            before = self.segment(value)
            if len(before.encode()) > MAX_FIELD:
                result.append({"id":field_id,"label":label,"source":before[:160]+"…","editable":False})
                continue
            self.fields[(nid,field_id)] = value
            result.append({"id":field_id,"label":label,"source":before,"editable":True,
                           "kind":"literal" if isinstance(value,ast.Constant) else "expression"})
        self.nodes[nid] = {"id":nid,"kind":kind,"name":name[:180],"line":a,"column":b,
                           "end_line":c,"end_column":d,"scope":" / ".join(scope),
                           "parent":parent,"fields":result,"field_count":len(fields)}
        if kind == "call":
            self.calls[(a,b,c,d)] = nid
        return nid

    def _walk(self, node, parent, scope):
        if isinstance(node, ast.Call):
            fields = [("callable","Callable",node.func)]
            for i,arg in enumerate(node.args):
                fields.append((f"arg:{i}",f"*argument {i+1}" if isinstance(arg,ast.Starred) else f"Argument {i+1}",
                               arg.value if isinstance(arg,ast.Starred) else arg))
            for i,kw in enumerate(node.keywords):
                fields.append((f"kw:{i}",kw.arg or "**kwargs",kw.value))
            parent = self._row(node,"call",self.segment(node.func),fields,parent,scope)
        elif isinstance(node,(ast.Assign,ast.AnnAssign)) and node.value is not None and not isinstance(node.value,ast.Call):
            targets=node.targets if isinstance(node,ast.Assign) else [node.target]
            parent = self._row(node,"assignment"," = ".join(self.segment(t) for t in targets),
                               [("value","Value",node.value)],parent,scope)
        elif isinstance(node,(ast.FunctionDef,ast.AsyncFunctionDef)):
            positional=node.args.posonlyargs+node.args.args
            fields=[(f"default:{i}",arg.arg,value) for i,(arg,value) in enumerate(zip(positional[-len(node.args.defaults):] if node.args.defaults else [],node.args.defaults))]
            fields += [(f"kwdefault:{i}",arg.arg,value) for i,(arg,value) in enumerate(zip(node.args.kwonlyargs,node.args.kw_defaults)) if value is not None]
            if fields:
                parent=self._row(node,"defaults",node.name,fields,parent,scope)
            scope=(*scope,node.name)
        elif isinstance(node,ast.ClassDef):
            scope=(*scope,node.name)
        for child in ast.iter_child_nodes(node):
            self._walk(child,parent,scope)

    def page(self, *, query="", offset=0, node=None):
        if node is not None:
            row=self.nodes.get(node)
            if row is None:raise ValueError("Source expression is no longer present")
            return {"nodes":[row],"total":1,"offset":0,"limit":1}
        query=query.strip().casefold()
        rows=[r for r in self.rows if not query or query in (" ".join([r["name"],r["scope"],r["kind"],*(f["label"] for f in r["fields"])]).casefold())]
        return {"nodes":rows[offset:offset+PAGE_SIZE],"total":len(rows),"offset":offset,"limit":PAGE_SIZE}

    def replace(self, node_id, field_id, before, replacement):
        target=self.fields.get((node_id,field_id))
        if target is None:raise ValueError("Unknown or non-editable source field")
        actual=self.segment(target)
        if before!=actual:raise ValueError("Source field changed; reload")
        if not isinstance(replacement,str) or not replacement.strip() or len(replacement.encode())>MAX_FIELD:
            raise ValueError("Enter one Python expression (up to 8 KiB)")
        if replacement==actual:return self.source
        try:
            new_node=ast.parse(replacement.strip(),mode="eval").body
        except SyntaxError as exc:
            raise ValueError("Invalid Python expression: "+exc.msg) from exc
        memo={}
        original_tree=copy.deepcopy(self.tree,memo)
        target_copy=memo[id(target)]
        class Substitute(ast.NodeTransformer):
            def generic_visit(self, node):
                if node is target_copy:return new_node
                return super().generic_visit(node)
        expected=ast.dump(Substitute().visit(original_tree),include_attributes=False)
        start,end=self.offsets(target)
        # Parentheses are only added if required to preserve expression context.
        # For example replacing the operand of a multiplication with an addition.
        for value in (replacement.strip(),"("+replacement.strip()+")"):
            candidate=(self.raw[:start]+value.encode("utf-8")+self.raw[end:]).decode("utf-8")
            try:
                parsed=ast.parse(candidate)
                if ast.dump(parsed,include_attributes=False)!=expected:continue
                compile(candidate,"<project>","exec")
            except (SyntaxError,ValueError,TypeError):
                continue
            return candidate
        raise ValueError("Edit would change surrounding Python syntax or semantics; use the Python editor")


class SourceLocator:
    """Map real stack frames to exact AST call spans in the approved sources.

    Call positions are CPython bytecode source positions, not name matching.
    An unresolved/indirect call is not a writable binding. No runtime values
    are evaluated or captured.
    """
    def __init__(self, root, files):
        self.root=Path(root).resolve()
        self.by_path={}
        self.positions=weakref.WeakKeyDictionary()
        for filename,source in files.items():
            try:
                proj=Projection(source)
                self.by_path[str(self.root/filename)]=(filename,proj.calls,hashlib.sha256(source.encode()).hexdigest())
            except (SyntaxError,ValueError,RecursionError):
                continue

    def frame(self, frame):
        record=self.by_path.get(frame.f_code.co_filename)
        if record is None:return None
        name,calls,digest=record
        try:
            positions=self.positions.get(frame.f_code)
            if positions is None:
                positions=list(frame.f_code.co_positions())
                self.positions[frame.f_code]=positions
            # CPython wordcode has two-byte instruction units, including caches.
            if sys.implementation.name!="cpython" or frame.f_lasti<0:return None
            line,end_line,col,end_col=positions[frame.f_lasti//2]
            nid=calls.get((line,col,end_line,end_col))
            if nid:return {"file":name,"node":nid,"line":line,"sha256":digest}
        except (AttributeError,IndexError,TypeError):
            pass
        return None

    def nearest(self, frame, limit=64):
        for _ in range(limit):
            if frame is None:break
            found=self.frame(frame)
            if found:return found
            frame=frame.f_back
        return None

    def constructor(self, module, frame, limit=64):
        # Only a direct project caller of this object's __init__ is eligible.
        # A parent model calling a library factory is NOT the child's constructor.
        found_init=False
        for _ in range(limit):
            if frame is None:break
            if frame.f_code.co_name=="__init__" and frame.f_locals.get("self") is module:
                found_init=True
            elif found_init:
                return self.frame(frame)
            frame=frame.f_back
        return None
