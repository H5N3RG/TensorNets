import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
PY=sys.executable

class SetupTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp=tempfile.TemporaryDirectory(); cls.root=Path(cls.tmp.name)/'checkout with space'; cls.root.mkdir()
        for p in ROOT.iterdir():
            if p.is_file(): shutil.copy2(p,cls.root/p.name)
        shutil.copytree(ROOT / "tensornets", cls.root / "tensornets", ignore=shutil.ignore_patterns("__pycache__"))
        cls.env={**os.environ,'PYTHON':PY,'XDG_CONFIG_HOME':str(Path(cls.tmp.name)/'xdg'),'OMP_NUM_THREADS':'2','MKL_NUM_THREADS':'2'}
        cls.env.pop('TN_TOKEN',None)
        with socket.socket() as sock:
            sock.bind(('127.0.0.1',0)); cls.port=sock.getsockname()[1]
        cls.base=f'http://127.0.0.1:{cls.port}'
        cls.setup_out=subprocess.check_output(['bash','setup.sh','--no-install','--init-only','--host','127.0.0.1','--port',str(cls.port)],cwd=cls.root,env=cls.env,text=True,stderr=subprocess.STDOUT)
        cls.token=(cls.root/'.tensornets/token').read_text().strip()
    @classmethod
    def tearDownClass(cls): cls.tmp.cleanup()
    def request(self,path,body=None,token=True):
        raw=body if isinstance(body,bytes) else json.dumps(body).encode() if body is not None else None
        req=urllib.request.Request(self.base+path,data=raw,headers={'X-Token':self.token} if token else {})
        try:
            with urllib.request.urlopen(req,timeout=10) as r: return r.status,json.loads(r.read())
        except urllib.error.HTTPError as e: return e.code,json.loads(e.read())
    def start_server(self):
        self.proc=subprocess.Popen([PY,'-u','server.py'],cwd=self.root,env=self.env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
        for _ in range(100):
            if self.proc.poll() is not None: self.fail(self.proc.stdout.read())
            try:
                if self.request('/api/state')[0]==200: return
            except (OSError,urllib.error.URLError): time.sleep(.1)
        self.fail('server failed to start')
    def stop_server(self):
        if self.proc.poll() is None: self.proc.terminate()
        self.proc.wait(timeout=10);self.proc.stdout.close()
    def test_setup_idempotent_and_unit(self):
        self.assertIn(self.token,self.setup_out)
        self.assertEqual((self.root/'.tensornets/token').stat().st_mode & 0o777,0o600)
        subprocess.check_output(['bash','setup.sh','--no-install','--init-only'],cwd=self.root,env=self.env,stderr=subprocess.STDOUT)
        self.assertEqual((self.root/'.tensornets/token').read_text().strip(),self.token)
        subprocess.check_output([PY,'setup_config.py','--python',PY,'--systemd'],cwd=self.root,env=self.env,stderr=subprocess.STDOUT)
        unit=Path(self.env['XDG_CONFIG_HOME'])/'systemd/user/tensornets.service'
        self.assertTrue(unit.exists());self.assertNotIn(self.token,unit.read_text());self.assertIn('checkout with space',unit.read_text())
        # Verify the setup entry point invokes the expected user-service actions.
        bin_dir=Path(self.tmp.name)/'bin'; bin_dir.mkdir(exist_ok=True)
        log=Path(self.tmp.name)/'systemctl.log'
        stub=bin_dir/'systemctl'; stub.write_text('#!/bin/sh\nprintf "%s\\n" "$*" >> "$TN_SYSTEMCTL_TEST_LOG"\nexit 0\n');stub.chmod(0o755)
        subprocess.check_output(['bash','setup.sh','--no-install','--systemd'],cwd=self.root,env={**self.env,'PATH':str(bin_dir)+os.pathsep+self.env['PATH'],'TN_SYSTEMCTL_TEST_LOG':str(log)},stderr=subprocess.STDOUT)
        self.assertEqual(log.read_text().splitlines(),['--user daemon-reload','--user enable --now tensornets.service','--user is-active tensornets.service'])
    def test_systemd_unit_working_directory_is_unquoted(self):
        # systemd treats quotes in WorkingDirectory= as literal path characters ("not absolute").
        unit_root = Path(self.tmp.name) / 'unit 100% dir'
        unit_root.mkdir(exist_ok=True)
        for f in ROOT.iterdir():
            if f.is_file():
                shutil.copy2(f, unit_root / f.name)
        shutil.copytree(ROOT / "tensornets", unit_root / "tensornets", ignore=shutil.ignore_patterns("__pycache__"))
        xdg = Path(self.tmp.name) / 'xdg-unit'
        env = {**self.env, 'XDG_CONFIG_HOME': str(xdg)}
        subprocess.check_output([PY, 'setup_config.py', '--python', PY, '--systemd'], cwd=unit_root, env=env, stderr=subprocess.STDOUT)
        lines = (xdg / 'systemd/user/tensornets.service').read_text().splitlines()
        workdir = next(line for line in lines if line.startswith('WorkingDirectory='))
        execstart = next(line for line in lines if line.startswith('ExecStart='))
        value = workdir.split('=', 1)[1]
        self.assertTrue(value.startswith('/'), workdir)
        self.assertFalse(value.startswith('"') or value.endswith('"'), workdir)
        self.assertNotIn('"', value)
        self.assertIn('unit 100%% dir', value)
        self.assertNotIn('100% dir', value)
        self.assertTrue(execstart.split('=', 1)[1].startswith('"'), execstart)
        self.assertIn(' -u "', execstart)
        self.assertTrue(execstart.rstrip().endswith('"'), execstart)
        if shutil.which('systemd-analyze'):
            check = subprocess.run(['systemd-analyze', 'verify', str(xdg / 'systemd/user/tensornets.service')], capture_output=True, text=True)
            if not (check.returncode and ('Read-only file system' in check.stderr or 'Permission denied' in check.stderr)):
                self.assertEqual(check.returncode, 0, check.stderr)
                self.assertNotIn('not absolute', check.stderr)

    def test_systemd_verify(self):
        if not shutil.which('systemd-analyze'): self.skipTest('systemd-analyze is unavailable')
        subprocess.check_output([PY,'setup_config.py','--python',PY,'--systemd'],cwd=self.root,env=self.env,stderr=subprocess.STDOUT)
        unit=Path(self.env['XDG_CONFIG_HOME'])/'systemd/user/tensornets.service'
        check=subprocess.run(['systemd-analyze','verify',str(unit)],capture_output=True,text=True)
        if check.returncode and ('Read-only file system' in check.stderr or 'Permission denied' in check.stderr):
            self.skipTest('The systemd verifier requires a writable /run here')
        self.assertEqual(check.returncode,0,check.stderr)
    def test_direct_pairing(self):
        worker_root=Path(self.tmp.name)/'separate worker';worker_root.mkdir(exist_ok=True)
        for p in ROOT.iterdir():
            if p.is_file():shutil.copy2(p,worker_root/p.name)
        shutil.copytree(ROOT / "tensornets", worker_root / "tensornets", ignore=shutil.ignore_patterns("__pycache__"))
        with socket.socket() as sock:
            sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
        address=f'127.0.0.1:{port}';self.start_server()
        worker=subprocess.Popen([PY,'-u','node.py','--listen',address,'--name','pair-test','--device','cpu','--once','--pair-timeout','20','--allow-coordinator','127.0.0.1'],cwd=worker_root,env=self.env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
        try:
            for _ in range(100):
                if worker.poll() is not None:self.fail(worker.stdout.read())
                try:
                    with urllib.request.urlopen(f'http://{address}/pairing/info',timeout=1) as r:
                        if r.status==200:break
                except (OSError,urllib.error.URLError):time.sleep(.1)
            else:self.fail('Worker listener not ready')
            self.assertEqual(self.request('/api/pair',{'address':'8.8.8.8:8700'})[0],400)
            self.assertEqual(self.request('/api/pair',{'address':address},token=False)[0],403)
            code,paired=self.request('/api/pair',{'address':address});self.assertEqual(code,200,paired);self.assertEqual(paired['name'],'pair-test')
            output=worker.communicate(timeout=20)[0];self.assertEqual(worker.returncode,0,output)
            w=self.request('/api/state')[1]['nodes']['pair-test'];self.assertEqual(w['endpoint'],address);self.assertTrue(w['online']);self.assertFalse(w['enabled'])
            file=worker_root/'.tensornets/worker-pairing.json';self.assertEqual(file.stat().st_mode & 0o777,0o600);self.assertEqual(json.loads(file.read_text())['server'],self.base)
            self.assertEqual(self.request('/api/worker',{'name':'pair-test','slot':None,'enabled':True})[0],200)
            resumed=subprocess.check_output([PY,'node.py','--device','cpu','--once'],cwd=worker_root,env=self.env,stderr=subprocess.STDOUT,timeout=20)
            self.assertIn(b"'slot': None",resumed);self.assertEqual(self.request('/api/state')[1]['nodes']['pair-test']['endpoint'],address)
            with self.assertRaises((urllib.error.URLError,OSError)):urllib.request.urlopen(f'http://{address}/pairing/info',timeout=1)
        finally:
            if worker.poll() is None:worker.terminate();worker.wait(timeout=10)
            worker.stdout.close();self.stop_server()
    def test_runtime_roles_and_panel_pairing(self):
        peer_root=Path(self.tmp.name)/'second instance';peer_root.mkdir(exist_ok=True)
        for p in ROOT.iterdir():
            if p.is_file():shutil.copy2(p,peer_root/p.name)
        shutil.copytree(ROOT / "tensornets", peer_root / "tensornets", ignore=shutil.ignore_patterns("__pycache__"))
        with socket.socket() as sock:
            sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
        address=f'127.0.0.1:{port}';self.start_server()
        subprocess.check_output([PY,'setup_config.py','--host','127.0.0.1','--port',str(port),'--python',PY],cwd=peer_root,env=self.env,stderr=subprocess.STDOUT)
        peer_token=(peer_root/'.tensornets/token').read_text().strip()
        peer=subprocess.Popen([PY,'-u','server.py','--local-worker-name','peer-local'],cwd=peer_root,env=self.env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
        def call(path,body=None,auth=True):
            req=urllib.request.Request('http://'+address+path,data=None if body is None else json.dumps(body).encode(),headers={'X-Token':peer_token} if auth else {})
            try:
                with urllib.request.urlopen(req,timeout=5) as r:return r.status,json.loads(r.read())
            except urllib.error.HTTPError as e:return e.code,json.loads(e.read())
        def wait_until(fn,timeout=20):
            for _ in range(int(timeout*5)):
                try:
                    r=fn()
                    if r:return r
                except (OSError,urllib.error.URLError):pass
                time.sleep(.2)
            self.fail('condition not reached')
        try:
            wait_until(lambda:call('/api/roles')[0]==200)
            self.assertEqual(call('/pairing/info',auth=False)[0],403)
            self.assertEqual(call('/api/roles',{'coordinator':False,'worker':True,'target':'remote','device':'cpu'})[0],200)
            self.assertEqual(call('/api/poll',{'name':'not-coordinator','slot':0,'device':'cpu'})[0],409)
            wait_until(lambda:call('/api/roles')[1]['worker_runtime']['phase']=='waiting_pair')
            self.assertEqual(call('/api/remote',{'address':f'127.0.0.1:{self.port}','token':''})[0],200)
            code,paired=self.request('/api/pair',{'address':address});self.assertEqual(code,200,paired)
            name=paired['name']
            wait_until(lambda:self.request('/api/state')[1]['nodes'].get(name,{}).get('online'))
            self.assertEqual(self.request('/api/state')[1]['nodes'][name]['endpoint'],address)
            self.assertEqual(call('/pairing/info',auth=False)[0],200)
            # Worker-initiated join authenticates with the coordinator token and reuses registration.
            self.assertEqual(call('/api/remote',{'address':f'127.0.0.1:{self.port}','token':self.token})[0],200)
            self.assertEqual(call('/api/remote',{'address':f'127.0.0.1:{self.port}','token':'wrong-token-123456'})[0],400)
            self.assertEqual(call('/api/roles',{'coordinator':True,'worker':True,'target':'local','device':'cpu'})[0],200)
            wait_until(lambda:call('/api/state')[1]['nodes'].get('peer-local',{}).get('online') and call('/api/roles')[1]['worker_runtime']['target']=='http://'+address)
            self.assertEqual(call('/api/roles')[1]['roles']['coordinator'],True)
            self.assertEqual(call('/api/roles',{'coordinator':True,'worker':False,'target':'local','device':'cpu'})[0],200)
            wait_until(lambda:call('/api/roles')[1]['worker_runtime']['phase']=='disabled')
            self.assertEqual(json.loads((peer_root/'.tensornets/config.json').read_text())['roles']['worker'],False)
        finally:
            if peer.poll() is None:peer.terminate();peer.wait(timeout=10)
            peer.stdout.close();self.stop_server()
    def test_panel_and_worker_roundtrip(self):
        self.start_server()
        try:
            self.assertEqual(self.request('/api/state',token=False),(403,{'error':'Invalid token'}))
            with urllib.request.urlopen(self.base,timeout=10) as response:
                html=response.read().decode('utf-8')
            self.assertIn('<html lang="en">',html)
            self.assertIn('Evaluate &amp; merge experts',html)
            self.assertIn('Compare trunk and merged model',html)
            self.assertFalse(self.request('/api/state')[1]['corpus_ready'])
            self.assertEqual(self.request('/api/corpus-upload',b'x')[0],400)
            self.assertEqual(self.request('/api/corpus-upload',b'learn language. '*2000)[0],200)
            self.assertEqual(self.request('/api/config',{'bind_host':'127.0.0.1','port':self.port,'advertise_host':'hal.local','wan_ip':'','masterservers':['https://master.example.org'],'masterserver_index':0})[0],200)
            self.assertFalse(self.request('/api/config')[1]['restart_required'])
            # Worker CLI joins without specifying a slot.
            subprocess.check_output([PY,'node.py',self.base,'--name','test-worker','--once','--device','cpu'],cwd=self.root,env={**self.env,'TN_TOKEN':self.token},stderr=subprocess.STDOUT,timeout=30)
            worker=self.request('/api/state')[1]['nodes']['test-worker'];self.assertFalse(worker['enabled']);self.assertIsNone(worker['slot'])
            self.assertEqual(self.request('/api/start',{'type':'trunk','node':'test-worker','steps':1})[0],409)
            self.assertEqual(self.request('/api/worker',{'name':'test-worker','slot':None,'enabled':True})[0],200)
            self.assertEqual(self.request('/api/start',{'type':'trunk','node':'test-worker','steps':1})[0],200)
            # Run a genuine CPU training iteration and upload resulting weights.
            subprocess.check_output([PY,'node.py',self.base,'--name','test-worker','--once','--device','cpu'],cwd=self.root,env={**self.env,'TN_TOKEN':self.token},stderr=subprocess.STDOUT,timeout=90)
            state=self.request('/api/state')[1];self.assertIn('trunk',state['files']);self.assertIn('trunk',state['curves']);self.assertFalse(state['nodes']['test-worker']['busy']);self.assertEqual(state['training']['experts'],[]);first_run=state['run_id']
            self.assertEqual(self.request('/api/corpus-upload?replace=yes',b'new text '*3000)[0],409)
            # The coordinator itself is a supervised ordinary worker, initially disabled.
            for _ in range(60):
                local=[(n,v) for n,v in self.request('/api/state')[1]['nodes'].items() if v.get('local_worker') and v.get('online')]
                if local:break
                time.sleep(.2)
            self.assertEqual(len(local),1); local_name,local_state=local[0]
            self.assertFalse(local_state['enabled']);self.assertIsNone(local_state['slot'])
            self.assertEqual(self.request('/api/worker',{'name':local_name,'slot':None,'enabled':True})[0],200)
            self.assertEqual(self.request('/api/start',{'type':'dense','node':local_name,'steps':1,'new_run':True})[0],200)
            for _ in range(180):
                state=self.request('/api/state')[1]
                if state['run_id']!=first_run and 'trunk' in state['files'] and not state['nodes'][local_name]['busy']:break
                time.sleep(.25)
            self.assertIn('trunk',state['files']); self.assertIn('trunk',state['curves']);self.assertIsNone(state['nodes'][local_name]['busy']);self.assertNotEqual(state['run_id'],first_run);self.assertTrue((self.root/'run'/first_run/'trunk.pt').is_file())
            # Preserve the existing worker identity and model IDs across localization.
            self.assertEqual(local_name,socket.gethostname()+' (lokal)')
            labels={m['id']:m['label'] for m in state['inference_models']}
            self.assertEqual(labels['trunk'],'Dense model (checkpoint)')
            self.assertNotIn('expert0',labels)
            self.assertEqual(self.request('/api/infer',{'model':'trunk','prompt':'learn','max_bytes':4,'temperature':0})[0],200)
            self.assertNotEqual(self.request('/api/infer',{'model':'expert0','prompt':'learn','max_bytes':4,'temperature':0})[0],200)
            self.assertEqual(self.request('/api/infer',{'model':'trunk','prompt':'learn'},token=False)[0],403)
            self.assertEqual(self.request('/api/start',{'type':'export'})[0],200)
            for _ in range(600):
                state=self.request('/api/state')[1]
                if not state['merge_running']:break
                time.sleep(.2)
            self.assertFalse(state['merge_running']);self.assertTrue(state['result']['status'].startswith('Done'),state['result'])
            self.assertTrue(state.get('run_id'));snapshot=self.root/'run'/state['run_id']/'merged.safetensors';self.assertTrue(snapshot.is_file())
            code,generated=self.request('/api/infer',{'model':'merged','prompt':'learn','max_bytes':8,'temperature':0});self.assertEqual(code,200,generated);self.assertEqual(generated['generated_bytes'],8)
            req=urllib.request.Request(self.base+'/api/model',headers={'X-Token':self.token})
            with urllib.request.urlopen(req,timeout=10) as res:self.assertEqual(res.read(),snapshot.read_bytes())
            code,log=self.request('/api/logs');self.assertEqual(code,200)
            self.assertTrue(any(e['level']=='TRAIN' and 'Loss' in e['message'] for e in log['events']))
            self.assertTrue(any(e['source']=='Merge' and 'Safetensors saved' in e['message'] for e in log['events']))
            self.assertTrue(any(e['source']=='Inference' for e in log['events']))
            self.assertNotIn(self.token,json.dumps(log));self.assertEqual(self.request('/api/logs',token=False)[0],403)
            self.assertFalse(self.request('/api/logs?after='+str(log['cursor']))[1]['events'])



        finally:self.stop_server()
        self.start_server()
        try:
            self.assertEqual(self.request('/api/config')[1]['network']['masterserver_index'],0)
            w=self.request('/api/state')[1]['nodes']['test-worker'];self.assertIsNone(w['slot']);self.assertTrue(w['enabled']);self.assertFalse(w['online'])
            self.assertIsNone(self.request('/api/poll',{'name':'test-worker','slot':0,'device':'cpu','protocol':12})[1]['assignment']['slot'])
        finally:self.stop_server()

if __name__=='__main__': unittest.main()
