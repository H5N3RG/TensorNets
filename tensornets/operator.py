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

def package_status(row):
    if row.get("error"):return "Invalid draft"
    if row.get("missing_dependencies"):return "Missing dependencies: "+", ".join(row["missing_dependencies"])
    if row.get("ready"):return "Approved"
    if row.get("review_declined"):return "Revoked"
    return "Needs approval"

def package_summary(row,*,detail=False,source=False):
    manifest=row.get("manifest",{})
    print(f"{row.get('package','?')}  {manifest.get('version','draft')}  [{package_status(row)}]")
    if row.get("error"):print("  "+_value(row["error"],240));return
    if detail:
        print(f"  {manifest.get('label','')} · SDK {manifest.get('api_version','?')} · {manifest.get('role','')}")
        print("  Inputs: "+(", ".join(f"{k}: {v}" for k,v in manifest.get("inputs",{}).items()) or "none"))
        print("  Outputs: "+(", ".join(f"{k}: {v}" for k,v in manifest.get("outputs",{}).items()) or "none"))
        print("  Parameters: "+(", ".join(manifest.get("parameters",{})) or "none"))
        print("  Digest: "+row.get("digest",""))
    if source:
        for name,value in row.get("files",{}).items():
            print(f"\n--- {name} ---\n{value}")
    if not row.get("trusted") and not row.get("review_declined"):
        print("  Next: tns approve "+row["package"])

def review_summary(review):
    package_summary(review,detail=True)
    print("  Files in exact revision:")
    for item in review.get("review_files",[]):print(f"    {item['path']} ({item['bytes']} B)")
    print("Approved Python runs with your OS-user permissions. Review all package files before approving.",file=sys.stderr)

def emit(value,args,group=None,action=None,*,always_json=False):
    if always_json or not light(args):
        print(json.dumps(value,ensure_ascii=False,indent=2));return
    group=group or getattr(args,"command","")
    action=action or getattr(args,"action","")
    if group=="custom-node":
        if action=="list":
            rows=value if isinstance(value,list) else value.get("packages",[])
            print(f"Custom nodes ({len(rows)})")
            for row in rows:package_summary(row)
            if not rows:print("  Create: tns cn scaffold <package>")
        elif isinstance(value,dict) and ("manifest" in value or "files" in value or "error" in value):
            package_summary(value,detail=action=="inspect",source=getattr(args,"source",False))
        elif isinstance(value,dict):
            print(_row(value,("package","passed","trusted","deleted","requested","exported","filename")) or "Done")
            if "outputs" in value:print("  Outputs: "+_value(json.dumps(value["outputs"],ensure_ascii=False),300))
        return
    if not isinstance(value,dict):
        if isinstance(value,list):_table(group or "Results",value,("id","name","status","message","ref","run_id"))
        else:print(_value(value))
        return
    if "ready" in value:
        print("READY" if value["ready"] else "BLOCKED")
        for issue in (*value.get("errors",[]),*value.get("blockers",[]),*value.get("warnings",[])):
            print("  "+(_row(issue,("node","message","reason")) if isinstance(issue,dict) else _value(issue,250)))
        for key,row in value.get("placements",{}).items():print(f"  {key}: {_value(row.get('worker'))}")
        if value.get("ready") and group=="graph" and action=="preflight":print("  Next: tns graph run")
    if group=="graph" and ("workflow_id" in value or "workflows" in value):
        print(_row(value,("name","workflow_id","node_count","edge_count")) or "Graph")
        if action=="list":_table("Workflows",value.get("workflows",[]),("id","name","node_count","edge_count"))
        elif action=="get":
            if value.get("node"):_table("Node",[value["node"]],("id","label","operation","kind"))
            if value.get("contract"):
                c=value["contract"];print(_row(c,("label","role","custom_ready")))
                print("  Inputs: "+", ".join(c.get("inputs",{})));print("  Outputs: "+", ".join(c.get("outputs",{})))
            rows=value.get("nodes",value.get("graph",{}).get("nodes",[]));_table("Nodes",rows,("id","label","operation","kind"))
            for issue in value.get("diagnostics",[]):print("  "+_row(issue,("node","message")))
        print("  Full contracts and revisions: tns --json graph "+action)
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
