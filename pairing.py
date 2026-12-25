"""One-shot, explicitly opened pairing window for private LAN/Tailnet workers.
The worker derives the coordinator IP from the TCP peer, not an arbitrary URL.
This is not a WAN protocol; traffic is HTTP, or protected by the Tailnet.
"""
import http.client
import ipaddress
import json
import secrets
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
import config

PAIR_FILE = config.STATE / 'worker-pairing.json'
NETWORKS = tuple(ipaddress.IPv4Network(n) for n in ('10.0.0.0/8','172.16.0.0/12','192.168.0.0/16','100.64.0.0/10','127.0.0.0/8'))


def private_ipv4(value):
    ip = ipaddress.IPv4Address(value)
    if not any(ip in net for net in NETWORKS):
        raise ValueError('Nur private LAN-/Tailnet-IPv4-Adressen zulässig.')
    return str(ip)


def endpoint(value):
    host, sep, port = value.strip().rpartition(':')
    if not sep or not port.isdecimal() or not 1 <= int(port) <= 65535:
        raise ValueError('Worker-Adresse als IPv4:Port angeben (z. B. 192.168.8.165:8700).')
    return private_ipv4(host), int(port)


def request(host, port, path, body=None, source=None, token=None):
    connection = http.client.HTTPConnection(host, port, timeout=5,
        source_address=(source,0) if source and source!='0.0.0.0' else None)
    try:
        raw = json.dumps(body).encode() if body is not None else None
        headers={'Content-Type':'application/json'} if raw is not None else {}
        if token is not None: headers['X-Token']=token
        connection.request('POST' if raw is not None else 'GET',path,body=raw,headers=headers)
        r = connection.getresponse(); data = r.read(16385)
        if len(data)>16384: raise ValueError('Worker-Antwort zu groß.')
        result=json.loads(data)
        if r.status != 200: raise ValueError(result.get('error','Worker hat Pairing abgelehnt.'))
        return result
    finally: connection.close()


def inspect(address, source):
    host,port=endpoint(address)
    try: result=request(host,port,'/pairing/info',source=source)
    except (OSError,http.client.HTTPException,ValueError) as e:
        raise ValueError(f'Worker {host}:{port} nicht bereit: {e}') from e
    if result.get('protocol') != 'tensornets-pair-v1' or not isinstance(result.get('nonce'),str):
        raise ValueError('Keine TensorNets-Pairing-Gegenstelle.')
    return host,port,result


def accept(host,port,nonce,coordinator_port,token,source):
    return request(host,port,'/pairing/accept',{'nonce':nonce,'port':coordinator_port,'token':token},source)


def load_worker():
    if not PAIR_FILE.exists(): return None
    return json.loads(PAIR_FILE.read_text(encoding='utf-8'))


def listen(address,name,device,timeout=300,allow_coordinator=None,re_pair=False,on_ready=None):
    if not re_pair and PAIR_FILE.exists(): return load_worker()
    host,port=endpoint(address)
    allowed=private_ipv4(allow_coordinator) if allow_coordinator else None
    deadline=time.monotonic()+timeout
    nonce=secrets.token_urlsafe(24)
    accepted=None
    class H(BaseHTTPRequestHandler):
        def log_message(self,*a): pass
        def setup(self):
            super().setup();self.connection.settimeout(4)
        def respond(self,code,body):
            b=json.dumps(body).encode();self.send_response(code);self.send_header('Content-Type','application/json');self.send_header('Cache-Control','no-store');self.send_header('Content-Length',str(len(b)));self.end_headers();self.wfile.write(b)
        def allowed(self):
            try: peer=private_ipv4(self.client_address[0])
            except ValueError: return False
            return time.monotonic()<deadline and (not allowed or peer==allowed)
        def do_GET(self):
            if self.path!='/pairing/info': return self.respond(404,{'error':'unbekannt'})
            if not self.allowed(): return self.respond(403,{'error':'Pairing-Fenster geschlossen oder Gegenstelle nicht freigegeben.'})
            self.respond(200,{'protocol':'tensornets-pair-v1','name':name,'device':device,'nonce':nonce})
        def do_POST(self):
            nonlocal accepted
            if self.path!='/pairing/accept': return self.respond(404,{'error':'unbekannt'})
            if not self.allowed(): return self.respond(403,{'error':'Pairing nicht erlaubt.'})
            try:
                n=int(self.headers.get('Content-Length',0))
                if not 0<n<=4096: raise ValueError('Ungültige Länge')
                data=json.loads(self.rfile.read(n)); tok=data['token']; p=data['port']
                if not isinstance(data['nonce'],str) or not secrets.compare_digest(data['nonce'],nonce): raise ValueError('Nonce')
                if type(p) is not int or not 1<=p<=65535: raise ValueError('Port')
                if not isinstance(tok,str) or not 12<=len(tok)<=256 or not tok.isascii() or not all(32<ord(c)<127 for c in tok): raise ValueError('Token')
                peer=private_ipv4(self.client_address[0])
                # No caller-supplied host: only the requesting TCP peer can become coordinator.
                candidate={'server':f'http://{peer}:{p}','token':tok,'name':name}
                config.write_atomic(PAIR_FILE,json.dumps(candidate)+'\n')
                accepted=candidate
                self.respond(200,{'name':name,'device':device,'paired':True})
            except (ValueError,TypeError,KeyError): self.respond(400,{'error':'Ungültige Kopplungsanfrage.'})
    with HTTPServer((host,port),H) as httpd:
        httpd.timeout=.5
        if on_ready: on_ready()
        print(f'Pairing bereit: {host}:{port} für {timeout}s. Nur im vertrauenswürdigen LAN/Tailnet benutzen.',flush=True)
        if allowed: print(f'Nur Coordinator {allowed} wird akzeptiert.',flush=True)
        while accepted is None and time.monotonic()<deadline: httpd.handle_request()
    if accepted is None: raise TimeoutError('Pairing-Fenster abgelaufen. Worker erneut starten.')
    return accepted
