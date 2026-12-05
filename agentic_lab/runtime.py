"""Durable DAG runner. The variable names had coffee; the state machine did not."""
from dataclasses import dataclass, asdict
import copy
import fcntl
import hashlib
import json
from pathlib import Path
import sqlite3


def canonical(thing): return json.dumps(thing,sort_keys=True,separators=(',',':'),allow_nan=False)
def digest(thing): return hashlib.sha256(canonical(thing).encode()).hexdigest()

@dataclass(frozen=True)
class Step:
    name: str
    tool: str
    dependencies: tuple=()
    args: dict|None=None
    attempts: int=2
    when: tuple|None=None  # (dependency name, boolean output field)

@dataclass(frozen=True)
class Tool:
    call: object
    version: str='1'
    replay_safe: bool=True

class Runtime:
    def __init__(self, path, steps, toolbox, *, budget=8):
        if type(budget) is not int or budget<1: raise ValueError('budget must be positive')
        self.path=Path(path).resolve(); self.steps=copy.deepcopy(tuple(steps)); self.tools=dict(toolbox); self.budget=budget
        names=[s.name for s in self.steps]
        if not names or len(names)!=len(set(names)): raise ValueError('Duplicate or empty plan')
        for s in self.steps:
            if not isinstance(s.name,str) or not s.name or s.tool not in self.tools: raise ValueError('Unknown tool or invalid step')
            if not self.tools[s.tool].replay_safe: raise ValueError('This runtime only accepts replay-safe tools')
            if type(s.attempts) is not int or s.attempts<1: raise ValueError('Invalid retry limit')
            if len(set(s.dependencies))!=len(s.dependencies) or any(d not in names for d in s.dependencies): raise ValueError('Bad dependencies')
            if s.when and (len(s.when)!=2 or s.when[0] not in s.dependencies): raise ValueError('Guard must reference a dependency')
            canonical(s.args)
        done=set()
        while len(done)<len(names):
            ready=[s.name for s in self.steps if s.name not in done and set(s.dependencies)<=done]
            if not ready: raise ValueError('Cyclic plan')
            done.update(ready)
        self.fingerprint=digest({'steps':[asdict(s) for s in self.steps], 'budget':budget,
                                 'tools':{s.tool:self.tools[s.tool].version for s in self.steps}})
        self.path.parent.mkdir(parents=True,exist_ok=True)

    def _event(self, db, step, kind, payload=None):
        db.execute('insert into events(step,kind,payload) values(?,?,?)',(step,kind,canonical(payload)))

    def advance(self, *, max_calls=None):
        if max_calls is not None and (type(max_calls) is not int or max_calls<1): raise ValueError('Invalid slice limit')
        # One conductor, please. SQLite records history; flock keeps two batons apart.
        with self.path.with_suffix(self.path.suffix+'.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            with sqlite3.connect(self.path) as db:
                db.execute('create table if not exists run(fingerprint text primary key, used integer)')
                db.execute('create table if not exists steps(name text primary key,status text,attempts integer,result text,error text)')
                db.execute('create table if not exists events(seq integer primary key autoincrement,step text,kind text,payload text)')
                old=db.execute('select fingerprint from run').fetchone()
                if old and old[0]!=self.fingerprint: raise ValueError('Plan or tool version changed; use a new run database')
                if not old:
                    db.execute('insert into run values(?,0)',(self.fingerprint,))
                    db.executemany('insert into steps values(?,"pending",0,null,null)',[(s.name,) for s in self.steps])
                    db.commit()
                # A crash can leave a committed start with no committed finish.
                for name, in db.execute('select name from steps where status="running"').fetchall():
                    db.execute('update steps set status="pending" where name=?',(name,)); self._event(db,name,'recovered')
                db.commit(); calls=0
                while True:
                    snapshot={r[0]:{'status':r[1],'attempts':r[2],'result':json.loads(r[3]) if r[3] else None,'error':r[4]}
                              for r in db.execute('select * from steps')}
                    used=db.execute('select used from run').fetchone()[0]
                    ready=[s for s in self.steps if snapshot[s.name]['status']=='pending'
                           and all(snapshot[d]['status'] in ('succeeded','skipped') for d in s.dependencies)]
                    if not ready: break
                    s=ready[0]; state=snapshot[s.name]
                    inputs={d:copy.deepcopy(snapshot[d]['result']) for d in s.dependencies}
                    if s.when:
                        flag=(inputs[s.when[0]] or {}).get(s.when[1])
                        if type(flag) is not bool: raise ValueError('Guard output must be an explicit boolean')
                        if not flag:
                            db.execute('update steps set status="skipped" where name=?',(s.name,));self._event(db,s.name,'skipped');db.commit();continue
                    if state['attempts']>=s.attempts:
                        db.execute('update steps set status="failed" where name=?',(s.name,));self._event(db,s.name,'exhausted');db.commit();continue
                    if used>=self.budget or (max_calls is not None and calls>=max_calls): break
                    db.execute('update run set used=used+1')
                    db.execute('update steps set status="running",attempts=attempts+1 where name=?',(s.name,))
                    self._event(db,s.name,'started',{'attempt':state['attempts']+1});db.commit();calls+=1
                    try:
                        # Retry key survives crashes. Tool authors must honor replay safety.
                        key=digest({'plan':self.fingerprint,'step':s.name})
                        result=self.tools[s.tool].call(copy.deepcopy(s.args or {}),inputs,key)
                        frozen=canonical(result)
                    except Exception as oops:
                        status='pending' if state['attempts']+1<s.attempts else 'failed'
                        db.execute('update steps set status=?,error=? where name=?',(status,type(oops).__name__+': '+str(oops),s.name))
                        self._event(db,s.name,'retry' if status=='pending' else 'failed');db.commit()
                    else:
                        db.execute('update steps set status="succeeded",result=?,error=null where name=?',(frozen,s.name))
                        self._event(db,s.name,'succeeded',{'result_sha256':digest(result)});db.commit()
                rows={r[0]:{'status':r[1],'attempts':r[2],'result':json.loads(r[3]) if r[3] else None,'error':r[4]}
                      for r in db.execute('select * from steps')}
                used=db.execute('select used from run').fetchone()[0]
                status='completed' if all(r['status'] in ('succeeded','skipped') for r in rows.values()) else 'failed' if any(r['status']=='failed' for r in rows.values()) else 'budget_exhausted' if used>=self.budget else 'paused'
                return {'status':status,'used_calls':used,'steps':rows,'events':[dict(seq=a,step=b,kind=c,payload=json.loads(d)) for a,b,c,d in db.execute('select * from events order by seq')]}
