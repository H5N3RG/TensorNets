"""One CLI command contract, compact terminal output and unchanged JSON data."""
import json
import sys

def light(args):
    chosen=getattr(args,"output_mode",None)
    if chosen:return chosen=="light"
    return not getattr(args,"json",False) and sys.stdout.isatty()

def confirm(prompt,yes=False):
    if yes:return
    if not sys.stdin.isatty():raise ValueError("Confirm this action interactively or pass --yes")
    print(prompt+" [y/N] ",end="",file=sys.stderr,flush=True)
    if sys.stdin.readline().strip().lower() not in ("y","yes","j","ja"):
        raise ValueError("Cancelled")

def _value(value,limit=140):
    if value is None:return "—"
    if isinstance(value,bool):return "yes" if value else "no"
    if isinstance(value,dict):return f"{len(value)} fields"
    if isinstance(value,list):return f"{len(value)} items"
    text=str(value).replace("\n"," ").replace("\r"," ")
    return text if len(text)<=limit else text[:limit-1]+"…"

def _row(row,fields):
    return " · ".join(f"{key}: {_value(row[key],240 if key in ('id','run_id','workflow_id','event_id','ref','package') else 140)}" for key in fields if key in row and row[key] is not None)

def _table(title,rows,fields):
    if not isinstance(rows,list):return
    print(f"{title} ({len(rows)})")
    for row in rows[:30]:
        print("  "+(_row(row,fields) or "entry") if isinstance(row,dict) else "  "+_value(row))
    if len(rows)>30:print(f"  … {len(rows)-30} more; use --json for all")

def emit(value,args,group=None,action=None,*,always_json=False):
    if always_json or not light(args):
        print(json.dumps(value,ensure_ascii=False,indent=2));return
    group=group or getattr(args,"command","")
    action=action or getattr(args,"action","")
    if not isinstance(value,dict):
        if isinstance(value,list):_table(group or "Results",value,("id","name","status","message","ref","run_id"))
        else:print(_value(value))
        return
    if "ready" in value:
        print("READY" if value["ready"] else "BLOCKED")
        for issue in (*value.get("errors",[]),*value.get("blockers",[]),*value.get("warnings",[])):
            print("  "+(_row(issue,("node","message","reason")) if isinstance(issue,dict) else _value(issue,250)))
        for key,row in value.get("placements",{}).items():print(f"  {key}: {_value(row.get('worker'))}")
        if value.get("ready") and group=="workflow" and action=="preflight":print("  Next: tns workflow run")
    if group=="workflow":
        if "project" in value:
            p=value["project"];print(_row(p,("id","name","revision")))
            for n in p.get("files",{}):print("  "+n)
        if "projects" in value:_table("Python projects",value["projects"],("id","name","revision"))
        if "executions" in value:_table("Executions",value["executions"],("event_id","status","message"))
        if "event_id" in value:print(_row(value,("event_id","phase","message")))
        if "trace" in value and value["trace"]:print("Observed operations: "+str(value["trace"].get("total_observed_ops",0)))
        return
    fields=("id","run_id","workflow_id","event_id","ref","folder","name","label","title","status","phase","worker","node","type","format","created_at","message","tokenizer","base_run","base_available","bytes","stored_bytes","target_bytes","tokens","files_done","files_total")
    printed=False
    for name in ("local_models","adapters","folders","runs","files","sources","builds","preparations","jobs","receipts","offers","applications","members","results","profiles","saved","events","nodes"):
        rows=value.get(name)
        if isinstance(rows,list):_table(name.replace("_"," ").title(),rows,fields);printed=True
    for name in ("run","active","pipeline","job","preparation","corpus","artifact"):
        row=value.get(name)
        if isinstance(row,dict):
            line=_row(row,fields)
            if line:print(f"{name.title()}: {line}");printed=True
    line=_row(value,("run_id","event_id","workflow_id","id","ref","model","status","phase","type","worker","node","message","created_at","enabled","broker_url","deleted","ok"))
    if line:print(line);printed=True
    if not printed and "ready" not in value:
        keys=[k for k,v in value.items() if not isinstance(v,(dict,list)) and not any(x in k.lower() for x in ("token","secret","credential","password"))]
        if keys:print(_row(value,keys[:8]))
        else:print(f"{group} {action}: {_value(value)}")
    if action not in ("run","stop") and group:print("  Details: tns --json "+group+" "+action)
