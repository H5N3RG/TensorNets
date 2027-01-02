import time
import config
import server_state as state
from test_python_workflows import workspace

def setup_workspace(workspace,tmp_path,monkeypatch):
    client,hdr=workspace
    import server_data,server_corpus,server_preprocessing
    monkeypatch.setattr(config,"ROOT",tmp_path)
    for k,v in {"pipeline":None,"active_run_id":None,"merge_running":False,"preparing_jobs":{},"result":{},"curves":{},"worker_errors":{}}.items():monkeypatch.setattr(state,k,v)
    monkeypatch.setattr(server_corpus,"_peers",{})
    monkeypatch.setattr(server_preprocessing,"_active",{})
    state.settings["workers"]={"graph-worker":{"enabled":True,"slot":None}}
    state.settings["hardware"].update(device="cpu",merge_device="cpu",precision="fp32")
    state.nodes["graph-worker"]={"device":"cpu","protocol":14,"seen":time.time()+10000,"capabilities":{"backend":"cpu","protocol":14,"transformers_version":"5.27.1"}}
    library=server_data.root();library.mkdir(exist_ok=True,parents=True)
    (library/"graph.txt").write_text("Tiny reproducible graph training corpus. The sun rises. The birds sing. " * 420)
    return client,hdr
