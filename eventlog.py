"""Bounded per-instance event log, intended for the authenticated dashboard."""
from collections import deque
from datetime import datetime, timezone
import secrets
import threading


class EventLog:
    def __init__(self, capacity=1000, secret=''):
        self.events=deque(maxlen=capacity)
        self.seq=0
        self.epoch=secrets.token_hex(8)
        self.lock=threading.Lock()
        self.secret=secret

    def clean(self,value,maximum):
        value=str(value)
        if self.secret:value=value.replace(self.secret,'[redacted]')
        return ''.join(c if c.isprintable() else ' ' for c in value)[:maximum]

    def add(self,level,source,message):
        with self.lock:
            self.seq+=1
            entry = {'id':self.seq,'time':datetime.now(timezone.utc).isoformat(timespec='milliseconds'),
                'level':level if level in ('INFO','WARN','ERROR','TRAIN') else 'INFO','source':self.clean(source,80),'message':self.clean(message,600)}
            self.events.append(entry)
        return dict(entry)

    def read(self,after=0,limit=250):
        if type(after) is not int or after<0:raise ValueError('Invalid log cursor')
        with self.lock:
            oldest=self.events[0]['id'] if self.events else self.seq+1
            reset=after>self.seq
            if reset:after=0
            entries=[e for e in self.events if e['id']>after][:limit]
            return {'epoch':self.epoch,'events':entries,'cursor':entries[-1]['id'] if entries else min(after,self.seq),'dropped':max(0,oldest-1-after),'reset':reset,'latest':self.seq}
