"""Coordinator and control panel:  python server.py --host <Tailscale-IP>"""
import argparse
import copy
import os
import signal
import socket
import threading

from flask import Flask
from waitress import create_server

import config
if __name__ == "__main__":
    config.require_network_layout()

import broker
from tensornets.network import radar
import server_agent
import server_auth
from tensornets.network import server_federation
from tensornets.network import server_board
import server_openai
import server_routes
import server_state
import server_training
import server_uploads
from tensornets.network import server_workers


server_training.detect_initial_run()
server_state.restore_persisted_history()

app = Flask(__name__, static_folder=None)
app.config["MAX_CONTENT_LENGTH"] = 50_000_000
app.request_class = server_uploads.UploadRequest

server_state.radar_manager = radar.RadarManager(
    get_config=lambda: copy.deepcopy(server_state.settings),
    save_config=config.save,
    on_event=lambda msg, lvl="INFO": server_state.event("Radar", msg, lvl),
    on_outbound_approved=server_workers._on_radar_outbound_approved,
    on_inbound_changed=server_workers._sync_radar_peer_worker,
)
server_workers._sync_all_approved_radar_workers()

server_state.lan_radar = radar.LanRadar(
    server_workers._lan_beacon_payload,
    port=server_state.settings.get("firewall", {}).get("lan_discovery_port", 8709),
    on_event=lambda msg, lvl="INFO": server_state.event("Radar", msg, lvl),
)

broker.register_broker_routes(
    app,
    server_state.broker_service,
    enabled_fn=lambda: bool(server_state.settings["roles"].get("broker", False)),
    peer_auth_fn=lambda pid, psec: server_state.radar_manager.verify_peer_request(pid, psec),
)

server_state.federation = server_federation.FederationClient()

server_federation.register_routes(app)
server_openai.register_routes(app)
server_agent.register_routes(app)
server_routes.register_routes(app)


DEFAULT_THREADS = 16


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default=None)
    ap.add_argument("--port", type=int, default=None)
    ap.add_argument("--print-token", action="store_true", help="Explicitly display the token in the terminal")
    ap.add_argument("--no-local-worker", action="store_true", help="Run as coordinator only")
    ap.add_argument("--local-worker-name", default=f"{socket.gethostname()} (lokal)")
    ap.add_argument("--local-worker-device", type=str, default="auto", help="auto, cpu, cuda, cuda:<index>, xpu, xpu:<index>, mps or vulkan:<index>")
    a = ap.parse_args()
    server_state.local_worker_name = server_training.valid_name(a.local_worker_name)
    if a.no_local_worker:
        server_state.settings["roles"]["worker"] = False
    try:
        a.local_worker_device = config.validate_device_pref(a.local_worker_device, "--local-worker-device")
    except ValueError as ex:
        ap.error(str(ex))
    if a.local_worker_device != "auto":
        server_state.settings["hardware"]["device"] = a.local_worker_device
    cfg = config.load()
    config.training_data_dir()
    import server_model_import
    server_model_import.root().mkdir(parents=True,exist_ok=True)
    config.ensure_instance_identity(cfg)
    server_state.settings["instance"] = cfg["instance"]
    server_state.settings["firewall"] = cfg["firewall"]
    host = a.host if a.host is not None else cfg["network"]["bind_host"]
    port = a.port if a.port is not None else cfg["network"]["port"]
    server_state.active_address.update({"bind_host": host, "port": port})
    active_roles = [name for name, enabled in (("Coordinator", server_state.settings["roles"].get("coordinator")), ("Worker", server_state.settings["roles"].get("worker")), ("Broker", server_state.settings["roles"].get("broker"))) if enabled]
    roles_label = " + ".join(active_roles) if active_roles else "Panel only"
    print(f"Panel: http://{cfg['network']['advertise_host']}:{port} (Bind: {host}:{port}, Roles: {roles_label})", flush=True)
    if a.print_token:
        print(f"Token: {server_state.TOKEN}", flush=True)
    if server_state.settings["roles"].get("coordinator") and not server_training.corpus_ready():
        print("No corpus found; upload one in the panel.", flush=True)
    # Bind first; do not spawn a local worker if the service port is unusable.
    server = server_uploads.create_http_server(create_server, app, host=host, port=port, threads=DEFAULT_THREADS)
    server_state.event("Instance", f"TensorNets started · {host}:{port}")
    server_agent.restore_job_wakes()
    stop = threading.Event()
    thread = None

    def terminate(_signal, _frame):
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, terminate)
    fed_thread = None
    board_thread = None
    try:
        thread = threading.Thread(target=server_workers.run_local_worker, args=(stop, host, port, server_state.local_worker_name, a.local_worker_device), daemon=True)
        thread.start()
        fed_thread = threading.Thread(target=server_federation.run_federation_loop, args=(stop,), daemon=True)
        fed_thread.start()
        board_thread = threading.Thread(target=server_board.run_board_loop, args=(stop,), daemon=True)
        board_thread.start()
        if server_state.settings["firewall"].get("lan_discovery", True) and os.environ.get("TN_NO_LAN_RADAR") != "1":
            server_state.lan_radar.start(port=server_state.settings["firewall"].get("lan_discovery_port", 8709))
        server.run()
    finally:
        stop.set()
        import server_workflows
        server_workflows.shutdown()
        server_state.lan_radar.stop()
        server_state.radar_manager.stop_all_pollers()
        if thread is not None:
            thread.join(timeout=6)
        if board_thread is not None:
            board_thread.join(timeout=3)
        if fed_thread is not None:
            fed_thread.join(timeout=3)
        server.close()
