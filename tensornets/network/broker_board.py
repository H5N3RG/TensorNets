"""Opt-in broker bulletin board. Metadata only; a decision is not a training lease.

The legacy Broker token admits a new member, but cannot act as any other
member. Subsequent requests use a randomly issued, per-member bearer secret.
No history or capability report is a cryptographic proof of useful work.
"""
import copy
import hashlib
import math
import secrets
import threading
import time
from urllib.parse import urlsplit


def _text(value, label, limit):
    if not isinstance(value, str) or not value.strip() or len(value) > limit or any(ord(c)<32 or ord(c)==127 for c in value):
        raise ValueError(f"{label} must be 1..{limit} printable characters")
    return value.strip()


def _number(value, label, low, high):
    if type(value) not in (int,float) or not low<=value<=high or not math.isfinite(value):
        raise ValueError(f"Invalid {label}")
    return value


def _roles(value):
    if not isinstance(value,list) or not value or len(value)!=len(set(value)) or not set(value)<= {"worker","coordinator"}:
        raise ValueError("Select worker and/or coordinator membership")
    return sorted(value)


def _url(value):
    value=_text(value,"Coordinator contact URL",1024)
    parsed=urlsplit(value)
    if parsed.scheme not in ("http","https") or not parsed.hostname or parsed.username or parsed.password or parsed.path not in ("","/") or parsed.query or parsed.fragment:
        raise ValueError("Contact URL must be an HTTP(S) origin without credentials")
    _=parsed.port
    if any(c.isspace() for c in value):raise ValueError("Invalid contact URL")
    return value.rstrip("/")


def _caps(data):
    if not isinstance(data,dict):raise ValueError("Invalid hardware report")
    result={}
    if data.get("backend") in ("cpu","cuda","rocm","xpu","mps","vulkan"):
        result["backend"]=data["backend"]
    for k in ("vram_gb","ram_gb"):
        if data.get(k) is not None:result[k]=_number(data[k],k,0,1e6)
    return result


def _requirements(value):
    # Reject every unpublished field: graph source, dataset paths, secrets,
    # worker names and arbitrary payloads never enter the board.
    if not isinstance(value,list) or not 1<=len(value)<=64:raise ValueError("Invalid trainer requirements")
    result=[]
    fields={"architecture","parameters","context","batch_size","steps","precision","specialists","weight_bytes_lower_bound"}
    for row in value:
        if not isinstance(row,dict) or set(row)!=fields:raise ValueError("Invalid trainer requirements")
        if row["architecture"] not in ("modern","qwen3","flexolmo") or row["precision"] not in ("auto","fp32","fp16","bf16"):raise ValueError("Unsupported architecture or precision")
        result.append({k:row[k] if k in ("architecture","precision") else _number(row[k],k,0 if k=="specialists" else 1,10**18) for k in fields})
    return result


class BulletinBoard:
    """An ephemeral, bounded broker-side board independent of legacy leases."""
    def __init__(self, clock=None, timeout=None):
        self.clock=clock or time.time
        self.timeout=timeout or (lambda:60)
        self.lock=threading.RLock()
        self.members={}
        self.offers={}
        self.applications={}

    def _active(self,m):
        return m["enabled"] and self.clock()-m["seen"]<=self.timeout()

    def _member(self, member_id, secret):
        m=self.members.get(member_id)
        if not m or not m["enabled"] or not isinstance(secret,str) or len(secret)>256 or not secrets.compare_digest(m["secret_hash"],hashlib.sha256(secret.encode()).hexdigest()):
            raise PermissionError("Invalid board member credentials")
        return m

    def _public_member(self,m):
        return {"id":m["id"],"name":m["name"],"online":self._active(m),"roles":m["roles"],"capabilities":m["capabilities"],"capability_source":"member-reported","reliability":"unverified","accepted_assignments":sum(a["worker"]==m["id"] and a["status"]=="accepted" for a in self.applications.values())}

    def join(self,body):
        if set(body)!={"name","roles","capabilities","contact_url"}:raise ValueError("Invalid board registration")
        roles=_roles(body["roles"])
        name=_text(body["name"],"Member name",64)
        caps=_caps(body["capabilities"])
        url=_url(body["contact_url"]) if "coordinator" in roles else ""
        with self.lock:
            if len(self.members)>=2048:raise ValueError("Board member limit reached")
            mid="member-"+secrets.token_hex(16);token=secrets.token_urlsafe(32)
            m={"id":mid,"name":name,"roles":roles,"capabilities":caps,"contact_url":url,"secret_hash":hashlib.sha256(token.encode()).hexdigest(),"seen":self.clock(),"enabled":True}
            self.members[mid]=m
            return {"member":self._public_member(m),"credential":token}

    def _expire(self):
        for a in self.applications.values():
            offer=self.offers[a["offer_id"]]
            if a["status"] in ("pending","accepted") and (self.clock()>=offer["expires_at"] or offer["status"]!="open" or not self._active(self.members[offer["owner"]]) or not self._active(self.members[a["worker"]])):
                a.update(status="expired",updated_at=self.clock())

    def _withdraw(self,o):
        o["status"]="withdrawn"
        for a in self.applications.values():
            if a["offer_id"]==o["id"] and a["status"] in ("pending","accepted"):
                a.update(status="withdrawn",updated_at=self.clock())

    def operate(self, mid, secret, body):
        if not isinstance(body,dict):raise ValueError("Invalid board action")
        action=body.get("action")
        with self.lock:
            m=self._member(mid,secret)
            self._expire()
            m["seen"]=self.clock()
            if action=="heartbeat":
                if set(body)!={"action","roles","capabilities"}:raise ValueError("Invalid heartbeat")
                roles=body["roles"]
                if not isinstance(roles,list) or not set(roles)<=set(m["roles"]):raise ValueError("New permissions require a new explicit registration")
                m["roles"]=sorted(set(roles));m["capabilities"]=_caps(body["capabilities"])
                if "coordinator" not in m["roles"]:
                    for o in self.offers.values():
                        if o["owner"]==mid and o["status"]=="open":self._withdraw(o)
                if "worker" not in m["roles"]:
                    for a in self.applications.values():
                        if a["worker"]==mid and a["status"] in ("pending","accepted"):a.update(status="withdrawn",updated_at=self.clock())
            elif action=="leave":
                if set(body)!={"action"}:raise ValueError("Invalid leave")
                m["enabled"]=False
                for o in self.offers.values():
                    if o["owner"]==mid and o["status"]=="open":self._withdraw(o)
                for a in self.applications.values():
                    if a["worker"]==mid and a["status"] in ("pending","accepted"):a.update(status="withdrawn",updated_at=self.clock())
                return {"left":True}
            elif action=="publish":
                if "coordinator" not in m["roles"]:raise PermissionError("Coordinator membership required")
                if set(body)!={"action","title","revision","requirements","slots","ttl_hours"}:raise ValueError("Invalid job offer")
                if len(self.offers)>=4096:raise ValueError("Board offer limit reached")
                title=_text(body["title"],"Offer title",120)
                rev=body["revision"]
                if not isinstance(rev,str) or len(rev)!=64 or any(c not in "0123456789abcdef" for c in rev):raise ValueError("Invalid workflow revision")
                requirements=_requirements(body["requirements"])
                slots=body["slots"]
                if type(slots)is not int or not 1<=slots<=64:raise ValueError("Slots must be 1..64")
                ttl=_number(body["ttl_hours"],"offer duration",1,168)
                oid="offer-"+secrets.token_hex(12)
                self.offers[oid]={"id":oid,"owner":mid,"title":title,"revision":rev,"requirements":requirements,"slots":slots,"created_at":self.clock(),"expires_at":self.clock()+ttl*3600,"status":"open"}
            elif action=="apply":
                if "worker" not in m["roles"]:raise PermissionError("Worker membership required")
                if set(body)!={"action","offer_id"}:raise ValueError("Invalid application")
                o=self.offers.get(body["offer_id"])
                if not o or o["owner"]==mid or o["status"]!="open" or o["expires_at"]<=self.clock() or not self._active(self.members[o["owner"]]):raise ValueError("Offer is not available")
                if sum(x["offer_id"]==o["id"] and x["status"]=="accepted" for x in self.applications.values())>=o["slots"]:raise ValueError("All offer slots accepted")
                if len(self.applications)>=8192:raise ValueError("Board application limit reached")
                if any(a["offer_id"]==o["id"] and a["worker"]==mid for a in self.applications.values()):raise ValueError("Already applied to this offer")
                aid="application-"+secrets.token_hex(12)
                self.applications[aid]={"id":aid,"offer_id":o["id"],"worker":mid,"status":"pending","created_at":self.clock(),"updated_at":self.clock()}
            elif action=="decide":
                if set(body)!={"action","application_id","accept"} or type(body["accept"])is not bool:raise ValueError("Invalid application decision")
                a=self.applications.get(body["application_id"])
                if not a or self.offers[a["offer_id"]]["owner"]!=mid or "coordinator" not in m["roles"]:raise PermissionError("Offer owner must decide")
                o=self.offers[a["offer_id"]]
                if a["status"]!="pending":raise ValueError("Application is no longer pending")
                if body["accept"] and sum(x["offer_id"]==o["id"] and x["status"]=="accepted" for x in self.applications.values())>=o["slots"]:raise ValueError("All offer slots accepted")
                a.update(status="accepted" if body["accept"] else "declined",updated_at=self.clock())
            elif action=="withdraw":
                if set(body)!={"action","offer_id"}:raise ValueError("Invalid withdrawal")
                o=self.offers.get(body["offer_id"])
                if not o or o["owner"]!=mid or "coordinator" not in m["roles"]:raise PermissionError("Offer owner must withdraw")
                self._withdraw(o)
            elif action=="cancel":
                if set(body)!={"action","application_id"}:raise ValueError("Invalid cancellation")
                a=self.applications.get(body["application_id"])
                if not a or a["worker"]!=mid:raise PermissionError("Applicant must cancel")
                if a["status"] not in ("pending","accepted"):raise ValueError("Application is no longer active")
                a.update(status="withdrawn",updated_at=self.clock())
            elif action!="status" or set(body)!={"action"}:raise ValueError("Unknown board action")
            return self.snapshot(mid)

    def admin_snapshot(self):
        """Host sees public board listings, not private member credentials or contacts."""
        with self.lock:return self.snapshot(None)

    def snapshot(self,mid):
        self._expire()
        offers=[]
        for o in self.offers.values():
            open_now=o["status"]=="open" and self.clock()<o["expires_at"] and self._active(self.members[o["owner"]])
            if not open_now and o["owner"]!=mid:continue
            offers.append({**o,"open":open_now,"coordinator":self.members[o["owner"]]["name"],"accepted":sum(a["offer_id"]==o["id"] and a["status"]=="accepted" for a in self.applications.values())})
        apps=[]
        for a in self.applications.values():
            o=self.offers[a["offer_id"]]
            if o["owner"]!=mid and a["worker"]!=mid:continue
            row={**a,"title":o["title"],"coordinator":self.members[o["owner"]]["name"],"worker_name":self.members[a["worker"]]["name"]}
            if a["worker"]==mid and a["status"]=="accepted":row["contact_url"]=self.members[o["owner"]]["contact_url"]
            apps.append(row)
        return copy.deepcopy({"member":self._public_member(self.members[mid]) if mid else None,"members":[self._public_member(x) for x in self.members.values() if x["enabled"]],"offers":offers,"applications":apps,"certificate_status":"not_issued"})
