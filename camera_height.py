"""Camera 2 height control; open-loop position, never moves automatically on startup."""
import json, os, threading, time
from pathlib import Path

class Settings:
    def __init__(self, path, defaults, spec):
        self.path = Path(path)
        self.data = {'inspection': dict(defaults), 'camera2': {'dir_pin':24,'step_pin':18,'enable_pin':4,'up_level':0,'speed':80,'jog_steps':100,'presets':{'12 oz':0,'16 oz':3300,'19.2 oz':6600},'selected':'12 oz','last_position':None}}
        try:
            raw=json.loads(self.path.read_text())
            for key,_,_,lo,hi in spec:
                v=raw.get('inspection',{}).get(key,defaults[key]); self.data['inspection'][key]=type(defaults[key])(v) if isinstance(v,(int,float)) and lo<=v<=hi else defaults[key]
            for a,b in [('MIN_CONTOUR_AREA','MAX_CONTOUR_AREA'),('MIN_CAN_RADIUS','MAX_CAN_RADIUS'),('OUTER_MIN_AREA','OUTER_MAX_AREA'),('OUTER_MIN_RADIUS','OUTER_MAX_RADIUS')]:
                if self.data['inspection'][a]>=self.data['inspection'][b]: self.data['inspection'][a],self.data['inspection'][b]=defaults[a],defaults[b]
            # Preserve Camera 1 calibration separately; never reuse its positions on Motor 2.
            if isinstance(raw.get('camera1'),dict): self.data['camera1']=raw['camera1']
            c=raw.get('camera2',{}); d=self.data['camera2']
            for k in ('speed','jog_steps','last_position'):
                if k in c: d[k]=c[k]
            for k in d['presets']:
                v=c.get('presets',{}).get(k)
                if type(v) is int and -3000 <= v <= 12000: d['presets'][k]=v
            if c.get('selected') in d['presets']: d['selected']=c['selected']
        except FileNotFoundError: pass
        except Exception as exc: print('[SETTINGS] Invalid settings:',exc,flush=True)
        self.lock=threading.Lock()
        self.pending=None; self.error=None; self.wake=threading.Event(); self.closing=False
        self.writer=threading.Thread(target=self._writer,daemon=True,name='settings-writer'); self.writer.start()
    def save(self):
        with self.lock:
            self.pending=json.dumps(self.data,indent=2)
        self.wake.set()
    def _writer(self):
        while True:
            self.wake.wait(); self.wake.clear()
            with self.lock:
                payload=self.pending; self.pending=None
            if payload is not None:
                try:
                    tmp=self.path.with_suffix('.tmp')
                    with tmp.open('w') as f:
                        f.write(payload); f.flush(); os.fsync(f.fileno())
                    os.replace(tmp,self.path); self.error=None
                except OSError as exc:
                    self.error=str(exc); print('[SETTINGS ERROR]',exc,flush=True)
            with self.lock:
                if self.closing and self.pending is None: return
    def close(self):
        self.save(); self.closing=True; self.wake.set(); self.writer.join(timeout=3)

class CameraHeight:
    def __init__(self, gpio, chip, settings, reserved):
        self.gpio,self.chip,self.settings=gpio,chip,settings
        self.c=settings.data['camera2']; self.position=None; self.busy=False; self.message='Confirm physical reference first'; self.cancel=threading.Event(); self.thread=None; self.claimed=[]; self.ready=False
        self.requested_steps=0; self.commanded_steps=0
        self.pins=[4,18,24,21,22,27]  # DEV_Config.h: EN, STEP, DIR, M0, M1, M2
        self.c.update(enable_pin=4,step_pin=18,dir_pin=24,up_level=0)
        if any(type(p) is not int or not 0<=p<=27 or p in reserved for p in self.pins) or len(set(self.pins))!=6 or self.c['up_level'] not in (0,1):
            self.message='Invalid motor GPIO config'; return
        self.c['speed']=max(0,min(100,int(self.c['speed']))); self.c['jog_steps']=max(100,min(9000,int(self.c['jog_steps'])))
        try:
            for pin,level in zip(self.pins,(0,0,0,0,0,0)):
                rc=gpio.gpio_claim_output(chip,pin,level)
                if rc is not None and rc<0: raise RuntimeError(f"GPIO {pin} claim: {rc}")
                self.claimed.append(pin)
            self.ready=True
        except Exception as exc:
            self.message=f'Motor GPIO {pin} unavailable'; print(f'[MOTOR] GPIO {pin}: {exc}',flush=True); self.close()
    def write(self,p,v):
        rc=self.gpio.gpio_write(self.chip,p,v)
        if rc is not None and rc<0: raise RuntimeError(f"GPIO {p} write: {rc}")
    def persist(self):
        self.c['last_position']=self.position; self.settings.save()
    def reference(self):
        if not self.ready or self.busy: return
        self.position=self.c['presets'][self.c['selected']]; self.persist(); self.message='Reference confirmed (estimated)'
    def save_preset(self):
        if self.busy or self.position is None: self.message='Reference and stop first'; return
        self.c['presets'][self.c['selected']]=self.position; self.persist(); self.message='Preset saved'
    def goto(self):
        if self.position is None: self.message='Confirm physical reference first'; return
        self.move(self.c['presets'][self.c['selected']]-self.position)
    def move(self,delta):
        if not self.ready or self.busy or not delta: return
        requested=max(-9000,min(9000,int(delta)))
        delta=requested
        if self.position is not None:
            delta=max(-3000-self.position,min(12000-self.position,delta))
        if not delta:
            self.message='Software travel limit'
            print('[MOTOR] Travel limit: no movement',flush=True)
            return
        self.requested_steps=abs(delta)
        self.commanded_steps=0
        self.limited=(delta!=requested)
        self.cancel.clear(); self.busy=True
        self.message=f'Moving 0/{self.requested_steps} steps'
        print(f'[MOTOR] Requested {abs(requested)}, scheduled {abs(delta)} steps; '
              f'direction={"UP" if delta>0 else "DOWN"}; reference={self.position}',flush=True)
        self.thread=threading.Thread(target=self._run,args=(delta,),daemon=True); self.thread.start()
    def _run(self,delta):
        en,step,direction=self.pins[:3]; sign=1 if delta>0 else -1
        # Match GTK percent-to-speed conversion, and HR8825 microsecond timing.
        delay=(1100-(53+int(self.c['speed']*.30+.5))*10)/1e6
        try:
            # Match HR8825_TurnStep and HR8825_Stop in batches of four.
            remaining=abs(delta)
            while remaining and not self.cancel.is_set():
                self.write(en,1)
                self.write(direction,0 if sign>0 else 1)
                for _ in range(min(4,remaining)):
                    if self.cancel.is_set(): break
                    self.write(step,1); time.sleep(delay); self.write(step,0)
                    if self.position is not None: self.position+=sign
                    remaining-=1
                    self.commanded_steps+=1
                    time.sleep(delay)
                self.write(en,0)
                self.message=f'Moving {self.commanded_steps}/{self.requested_steps} steps'
            reason='Stopped' if self.cancel.is_set() else ('Travel limit' if self.limited else 'Complete')
            self.message=f'{reason}: {self.commanded_steps}/{self.requested_steps} steps'
            print(f'[MOTOR] {self.message}',flush=True)
        except Exception as exc:
            self.position=None; self.message='Motor error - reference lost'; print('[MOTOR]',exc,flush=True)
        finally:
            try: self.write(en,0); self.write(step,0)
            except Exception: self.position=None; self.message='GPIO stop error'
            try: self.persist()
            except OSError as exc: self.message='Settings save failed'; print(exc,flush=True)
            self.busy=False
    def stop(self): self.cancel.set()
    def close(self):
        self.stop()
        if self.thread: self.thread.join(timeout=2)
        if self.thread and self.thread.is_alive(): return
        if self.claimed:
            try: self.write(self.pins[0],0)
            except Exception: pass
        for p in reversed(self.claimed):
            try: self.gpio.gpio_free(self.chip,p)
            except Exception: pass
        self.claimed=[]; self.ready=False
