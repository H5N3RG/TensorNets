"""One real CPU training job through the coordinator + worker + Responses chat."""
import json
import time
from types import SimpleNamespace

import agent
import node
import server_agent
import server_state
from test_agent_interrupt import MockResponses, _call, _post, _sse, _wait
from test_harness_pipeline_wait import isolated  # pytest fixture


def test_agent_wakes_only_after_real_worker_checkpoint_and_done(isolated, monkeypatch):
    client, headers = isolated
    server_state.settings["providers"] = [{"name":"chatgpt","type":"chatgpt_oauth","model":"mock-model",
                                          "base_url":"https://example.invalid/v1","enabled":True}]
    def respond(latest):
        if latest == "Train a tiny trunk and report on completion.":
            return _sse(_call("call_train", "tns start --type trunk --node worker-a --steps 2"))
        assert "terminal events" in latest
        assert '"status": "completed"' in latest
        return _sse(text="The real worker checkpoint is complete.")
    mock = MockResponses(respond)
    monkeypatch.setattr(agent.urllib.request,"urlopen",mock)
    monkeypatch.setattr(agent.agent_auth,"resolve_credentials",lambda _:("mock-secret","oauth"))
    sid = _post(client,headers,"/api/agent/sessions",{"provider":"chatgpt","autonomy_mode":"ask"})["id"]
    path = "/api/agent/sessions/"+sid
    other = _post(client,headers,"/api/agent/sessions",{"provider":"chatgpt","autonomy_mode":"ask"})["id"]
    _post(client,headers,path+"/message",{"content":"Train a tiny trunk and report on completion."})
    sess=_wait(client,headers,sid,"awaiting_approval")
    assert len(mock.payloads)==1
    assert not server_state.jobs
    _post(client,headers,path+"/approve",{"approve":True,"approval_id":sess["pending_approval"]["approval_id"]})
    waiting=_wait(client,headers,sid,"waiting_for_jobs")
    job=client.post("/api/poll",headers=headers,json={"name":"worker-a","protocol":3,"device":"cpu"}).get_json()["job"]
    assert job and job["event_id"]==waiting["job_wake"]["pending"][0]["event_id"]
    monkeypatch.setattr(node,"a",SimpleNamespace(name="worker-a",server="http://local",precision="fp32"))
    monkeypatch.setattr(node,"dev","cpu")
    monkeypatch.setattr(node,"worker_swarm",lambda _:None)
    def worker_call(route,body=None,*args,**kwargs):
        # Actual Flask artifact upload/progress handlers, including the verified
        # checkpoint commit. Mock only the local transport to avoid a socket.
        upload_headers={**headers, "X-TNS-Job-Id":job["job_id"], "X-TNS-Event-Id":job["event_id"],
                        **kwargs.get("headers",{})}
        if body is None:
            resp=client.get(route,headers=upload_headers)
        elif isinstance(body,dict):
            resp=client.post(route,json=body,headers=upload_headers)
        else:
            resp=client.post(route,data=body,headers=upload_headers)
        assert resp.status_code==200,resp.data
        return resp.data
    monkeypatch.setattr(node,"call",worker_call)
    node.run(job)
    assert (server_state.RUN/job["run_id"]/"trunk.pt").is_file()
    # Actual upload alone is not the job-completion event.
    assert client.get(path,headers=headers).get_json()["session"]["status"]=="waiting_for_jobs"
    assert len(mock.payloads)==1
    done={"name":"worker-a","job_id":job["job_id"],"event_id":job["event_id"]}
    assert client.post("/api/job-done",json=done,headers=headers).status_code==200
    finished=_wait(client,headers,sid,"idle")
    assert len(mock.payloads)==2
    assert finished["messages"][-1]["content"]=="The real worker checkpoint is complete."
    assert any(m["role"]=="event" for m in finished["messages"])
    # A duplicate worker completion cannot call the model again, and another
    # session never receives a job it neither launched nor subscribed to.
    assert client.post("/api/job-done",json=done,headers=headers).status_code==200
    time.sleep(.15)
    assert len(mock.payloads)==2
    assert client.get("/api/agent/sessions/"+other,headers=headers).get_json()["session"]["messages"]==[]
