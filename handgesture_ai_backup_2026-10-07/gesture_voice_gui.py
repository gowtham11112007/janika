"""
GestureVoice PRO v7 — Communication App
Purpose: Help people who cannot speak communicate through hand gestures.
Each gesture → spoken phrase. No system commands. Simple, clear, fast.

Tabs:
  🎥 Live      — real-time detection + sentence builder
  🎓 Train     — 5-round guided training wizard
  📢 Phrases   — map each gesture to a spoken phrase
  📚 Database  — manage trained gestures
"""

import cv2, time, datetime, threading, subprocess, platform, os, sys, queue
from collections import deque
from PIL import Image
import customtkinter as ctk

from gesture_voice import HandTracker, FaceTracker, FACE_KEY_LANDMARKS
from ml_sequence import DynamicGestureModel, SEQ_LENGTH
from phrase_store import PhraseStore, COMMON_PHRASES
import config

# ─── Constants ───────────────────────────────────────────────────────────────
CONFIDENCE_FLOOR  = 0.82
FREEZE_SECONDS    = 1.8
ROUNDS_PER_ACTION = 5
IS_MAC = platform.system() == "Darwin"

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

C = {
    "bg":    "#0f0f0f", "panel": "#181818", "card":  "#222222",
    "green": "#00ffcc", "blue":  "#3498db", "red":   "#e74c3c",
    "orange":"#f39c12", "gray":  "#7f8c8d", "text":  "#e0e0e0",
    "dim":   "#888888",
}

class Point:
    __slots__ = ("x","y")
    def __init__(self, x=0.0, y=0.0): self.x=x; self.y=y

DUMMY_HAND = [Point()]*21
DUMMY_FACE = [Point()]*13


# ─── Camera ──────────────────────────────────────────────────────────────────
def ensure_camera_access(pump=None) -> bool:
    """Settle camera permission before OpenCV ever touches the device.

    OpenCV requests access from a thread that does not hold the GIL, which
    kills the interpreter outright, so ask through AVFoundation instead.
    macOS pins the prompt to the requesting app's window, so this must run
    once the window is up — `pump` keeps the UI alive while we wait.
    """
    if not IS_MAC: return True
    try: import AVFoundation
    except ImportError: return True        # no pyobjc — let OpenCV try

    video=AVFoundation.AVMediaTypeVideo
    status=AVFoundation.AVCaptureDevice.authorizationStatusForMediaType_(video)

    if status==0:                          # notDetermined → show the prompt
        print("[camera] requesting access…", flush=True)
        AVFoundation.AVCaptureDevice.requestAccessForMediaType_completionHandler_(
            video, lambda granted: None)
        deadline=time.time()+120
        while time.time()<deadline:
            status=AVFoundation.AVCaptureDevice.authorizationStatusForMediaType_(video)
            if status!=0: break
            if pump:
                try: pump()
                except Exception: pass
            time.sleep(0.1)

    if status==3: return True              # authorized

    print(f"[camera] access denied (status {status})", flush=True)
    subprocess.run(["osascript","-e",
        'display alert "GestureVoice needs camera access" message '
        '"Open System Settings > Privacy & Security > Camera and turn on '
        'GestureVoice, then launch the app again." as critical'])
    return False


class CameraThread:
    def __init__(self, src=config.CAMERA_INDEX):
        self.cap = cv2.VideoCapture(src)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self._lk = threading.Lock()
        self.ret=False; self.frame=None; self.running=True
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while self.running:
            ret, frame = self.cap.read()
            if ret:
                with self._lk: self.ret=True; self.frame=cv2.flip(frame,1)
            time.sleep(0.006)

    def read(self):
        with self._lk: return self.ret, (None if self.frame is None else self.frame.copy())

    def release(self): self.running=False; time.sleep(0.12); self.cap.release()


# ─── Processor thread ────────────────────────────────────────────────────────
class ProcessorThread:
    def __init__(self, camera, ml, result_q, cmd_q, show_skel):
        self.camera=camera; self.ml=ml
        self.result_q=result_q; self.cmd_q=cmd_q; self.show_skel=show_skel
        self.tracker=HandTracker(); self.face_tracker=FaceTracker()
        self.seq_buf=[deque(maxlen=SEQ_LENGTH), deque(maxlen=SEQ_LENGTH)]
        self._ts=0; self._freeze=0.0
        self.rec_state="idle"; self.rec_frames=0; self.rec_buf=[]; self.rec_action=""
        self.live_angles=[0.0]*5
        self.running=True
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while self.running:
            ret, frame = self.camera.read()
            if not ret or frame is None: time.sleep(0.02); continue

            now=time.time(); self._ts+=33
            try:
                cmd=self.cmd_q.get_nowait()
                if cmd[0]=="start_rec":
                    self.rec_state="recording"; self.rec_frames=60
                    self.rec_buf=[]; self.rec_action=cmd[1]
                elif cmd[0]=="stop_rec":
                    self.rec_state="idle"
            except queue.Empty: pass

            rgb=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            hr=self.tracker.process_rgb(rgb, self._ts)
            fr=self.face_tracker.process_rgb(rgb, self._ts)

            face_pts=DUMMY_FACE
            if fr.face_landmarks:
                fl=fr.face_landmarks[0]
                face_pts=[Point(fl[i].x, fl[i].y) for i in FACE_KEY_LANDMARKS]

            n_hands=len(hr.hand_landmarks) if hr.hand_landmarks else 0
            fired=False; pred=""; conf=0.0

            for hi in range(min(n_hands,2)):
                h_lms=hr.hand_landmarks[hi]
                hand_pts=[Point(lm.x,lm.y) for lm in h_lms]
                combined=hand_pts+face_pts

                if self.show_skel.get(): self.tracker.draw_landmarks(frame, h_lms)
                self.seq_buf[hi].append(combined)

                if hi==0:
                    from ml_sequence import _FINGER_TRIPLETS, _angle
                    self.live_angles=[_angle(hand_pts[a],hand_pts[b],hand_pts[c])
                                      for a,b,c in _FINGER_TRIPLETS]

                if hi==0 and self.rec_state=="recording":
                    self.rec_buf.append(combined)
                    continue

                if (self.rec_state=="idle" and now>=self._freeze
                        and len(self.seq_buf[hi])==SEQ_LENGTH and self.ml.is_trained):
                    p,c=self.ml.predict(list(self.seq_buf[hi]))
                    if c>conf: pred,conf=p,c
                    if c>=CONFIDENCE_FLOOR and p!="Unknown":
                        fired=True; pred,conf=p,c
                        self._freeze=now+FREEZE_SECONDS
                        for b in self.seq_buf: b.clear()
                        break

            if n_hands==0:
                for b in self.seq_buf: b.clear()
                self.live_angles=[0.0]*5

            if self.rec_state=="recording":
                self.rec_frames -= 1
                if self.rec_frames <= 0:
                    self.rec_state = "idle"
                    self.result_q.put({"type": "rec_done", "buffer": self.rec_buf, "action": self.rec_action})

            while self.result_q.qsize()>3:
                try: self.result_q.get_nowait()
                except queue.Empty: break

            self.result_q.put({
                "type":"frame","frame":frame,"n_hands":n_hands,
                "pred":pred,"conf":conf,"fired":fired,
                "rec_left":self.rec_frames if self.rec_state=="recording" else 0,
            })

    def release(self):
        self.running=False; time.sleep(0.15)
        self.tracker.release(); self.face_tracker.release()


# ─── Voice ───────────────────────────────────────────────────────────────────
class Voice:
    def __init__(self):
        self._last={}; self._lk=threading.Lock()
        self._procs=set()          # live `say` subprocesses
        self._closed=False

    def speak(self, key, text, force=False):
        if self._closed: return
        now=time.time()
        with self._lk:
            if not force and now-self._last.get(key,0)<config.COOLDOWN_SECONDS: return
            self._last[key]=now
        threading.Thread(target=self._say, args=(text,), daemon=True).start()

    def _say(self, text):
        try:
            if IS_MAC:
                if self._closed: return
                p=subprocess.Popen(["say","-r","165",text])
                with self._lk: self._procs.add(p)
                try: p.wait()
                finally:
                    with self._lk: self._procs.discard(p)
            else:
                import pyttsx3; e=pyttsx3.init(); e.say(text); e.runAndWait()
        except Exception as e: print(f"[TTS] {e}")

    def shutdown(self):
        """Stop speaking immediately so nothing outlives the window."""
        self._closed=True
        with self._lk: procs=list(self._procs); self._procs.clear()
        for p in procs:
            try:
                p.terminate()
                try: p.wait(timeout=0.4)
                except Exception: p.kill()
            except Exception: pass


# ─── Main App ─────────────────────────────────────────────────────────────────
class App(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("GestureVoice PRO")
        self.geometry("1480x920"); self.minsize(1100,720)
        self.protocol("WM_DELETE_WINDOW", self._close)
        # Route Cmd-Q and the Dock's Quit through the same cleanup as the red X.
        try: self.createcommand("::tk::mac::Quit", self._close)
        except Exception: pass
        self.bind_all("<Command-q>", lambda _e: self._close())
        self.configure(fg_color=C["bg"])

        self.voice=Voice()
        self.ml=DynamicGestureModel()
        self.phrases=PhraseStore()

        self._rq=queue.Queue(maxsize=6)
        self._cq=queue.Queue(maxsize=3)
        self.show_skel=ctk.BooleanVar(value=True)
        self.is_muted=ctk.BooleanVar(value=False)
        self._sentence=[]

        # Training state
        self._wiz_state="idle"; self._wiz_round=0
        self._wiz_count=0; self._wiz_action=""; self._wiz_total=0

        self.camera=None; self.processor=None

        ok,msg=self.ml.train(); print(f"[ML] {msg}")
        self._build()

        # The window has to exist and be frontmost before we ask for the
        # camera: macOS hangs the permission prompt off the requesting app,
        # and silently refuses when that app has nothing on screen yet.
        self.update()
        try:
            from AppKit import NSApp
            NSApp().activateIgnoringOtherApps_(True)
        except Exception: pass
        self.after(200, self._start_capture)

    def _start_capture(self):
        """Ask for the camera, then bring the pipeline up."""
        if not ensure_camera_access(pump=self.update):
            self._close(); return
        self.camera=CameraThread()
        self.processor=ProcessorThread(self.camera,self.ml,self._rq,self._cq,self.show_skel)
        self._poll()

    # ── Polling ────────────────────────────────────────────────────────────
    def _poll(self):
        for _ in range(4):
            try: item=self._rq.get_nowait()
            except queue.Empty: break
            if item.get("type")=="rec_done":
                self._wiz_round_done(item["buffer"],item["action"])
            elif item.get("type")=="frame":
                self._render(item)
        self._poll_id=self.after(22, self._poll)

    def _render(self, r):
        self._h1.configure(text=f"Hand 1  {'🟢' if r['n_hands']>=1 else '⚫'}",
            text_color=C["green"] if r['n_hands']>=1 else C["dim"])
        self._h2.configure(text=f"Hand 2  {'🟢' if r['n_hands']>=2 else '⚫'}",
            text_color=C["green"] if r['n_hands']>=2 else C["dim"])

        self._conf_bar.set(r["conf"])
        self._conf_lbl.configure(text=f"{r['conf']:.0%}" if r["conf"]>0.01 else "")

        for i,bar in enumerate(self._finger_bars):
            bar.set(self.processor.live_angles[i])

        if r["fired"] and r["pred"]: self._on_gesture(r["pred"],r["conf"])
        if self._wiz_state=="recording" and r["rec_left"]>0:
            self._wiz_prog.set(1.0-r["rec_left"]/60.0)

        frame=r.get("frame")
        if frame is not None:
            tw=self._vid.winfo_width(); th=self._vid.winfo_height()
            if tw>100 and th>100:
                h,w=frame.shape[:2]
                scale=max(tw/w, th/h)
                nw,nh=int(w*scale),int(h*scale)
                resized=cv2.resize(frame,(nw,nh),interpolation=cv2.INTER_LINEAR)
                x0=(nw-tw)//2; y0=(nh-th)//2
                cropped=resized[y0:y0+th, x0:x0+tw]
                pil=Image.fromarray(cv2.cvtColor(cropped,cv2.COLOR_BGR2RGB))
                img=ctk.CTkImage(pil,pil,size=(tw,th))
                self._vid_lbl.configure(image=img,text="",width=tw,height=th)
                self._vid_lbl.image=img

    # ── Gesture fire ──────────────────────────────────────────────────────
    def _on_gesture(self, label, conf):
        phrase=self.phrases.get(label)
        self._sentence.append(phrase)
        self._update_sent()
        # Big overlay display
        self._big_lbl.configure(text=phrase, text_color=C["green"])
        self._big_lbl.place(relx=0.5, rely=0.88, anchor="s")
        self._log(f"✅ [{label}] → \"{phrase}\"  ({conf:.0%})")
        if not self.is_muted.get():
            self.voice.speak(label, phrase)
        self.after(2800, lambda: self._big_lbl.place_forget())

    # ── Sentence builder ──────────────────────────────────────────────────
    def _update_sent(self):
        self._sent_lbl.configure(
            text=" ".join(self._sentence) if self._sentence else "—")

    def _speak_sent(self):
        t=" ".join(self._sentence)
        if t:
            self.voice.speak("__sent__",t,force=True)
            self._log(f"🗣 Full sentence: {t}")

    def _undo(self):
        if self._sentence: self._sentence.pop(); self._update_sent()

    def _clear_sent(self): self._sentence.clear(); self._update_sent()

    # ── Emergency ─────────────────────────────────────────────────────────
    def _sos(self):
        msg="Help! I need assistance!"
        self._log("🚨 SOS TRIGGERED")
        self._big_lbl.configure(text="🚨 HELP!", text_color=C["red"])
        self._big_lbl.place(relx=0.5, rely=0.88, anchor="s")
        for _ in range(3):
            self.voice.speak(f"sos{time.time()}", msg, force=True)
            time.sleep(0.08)
        self.after(4000, lambda: self._big_lbl.place_forget())

    # ── Log ───────────────────────────────────────────────────────────────
    def _log(self, msg):
        try:
            self._log_box.configure(state="normal")
            ts=datetime.datetime.now().strftime("%H:%M:%S")
            self._log_box.insert("end",f"[{ts}] {msg}\n")
            self._log_box.see("end"); self._log_box.configure(state="disabled")
        except: pass

    def _export_log(self):
        try:
            self._log_box.configure(state="normal")
            txt=self._log_box.get("1.0","end")
            self._log_box.configure(state="disabled")
            path=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                f"conversation_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.txt")
            open(path,"w").write(txt)
            self._log(f"📄 Saved → {os.path.basename(path)}")
        except Exception as e: self._log(f"Export failed: {e}")

    # ── Training wizard ───────────────────────────────────────────────────
    def _wiz_start(self):
        name=self._wiz_entry.get().strip()
        if not name: self._wiz_status("⚠ Enter a gesture name first!", C["red"]); return
        if self._wiz_state!="idle": return
        self._wiz_action=name; self._wiz_round=0; self._wiz_total=0
        self._wiz_btn.configure(state="disabled")
        self._wiz_next_round()

    def _wiz_next_round(self):
        self._wiz_round+=1
        if self._wiz_round>ROUNDS_PER_ACTION: self._wiz_finish(); return
        self._wiz_status(
            f"Round {self._wiz_round}/{ROUNDS_PER_ACTION}  — get ready!", C["orange"])
        self._wiz_state="countdown"; self._wiz_count=3; self._wiz_do_count()

    def _wiz_do_count(self):
        if self._wiz_count>0:
            self._overlay.configure(text=str(self._wiz_count), text_color=C["orange"])
            self._overlay.place(relx=0.5, rely=0.42, anchor="center")
            self._wiz_round_lbl.configure(
                text=f"Round {self._wiz_round} of {ROUNDS_PER_ACTION}")
            self._wiz_count-=1; self.after(1000, self._wiz_do_count)
        else:
            self._overlay.configure(text="GO!", text_color=C["green"])
            self._overlay.place(relx=0.5, rely=0.42, anchor="center")
            self._wiz_state="recording"; self._wiz_prog.set(0)
            self._cq.put(("start_rec", self._wiz_action))

    def _wiz_round_done(self, buf, action):
        saved=0
        for i in range(len(buf)-SEQ_LENGTH):
            if self.ml.save_sequence(buf[i:i+SEQ_LENGTH], action): saved+=1
        self._wiz_total+=saved
        self._wiz_status(f"Round {self._wiz_round} ✔  {saved} clips saved", C["green"])
        self._wiz_state="between"; self._overlay.place_forget()
        self._wiz_prog.set(1.0)
        self._log(f"🎬 '{action}' round {self._wiz_round}: {saved} seqs")
        if self._wiz_round<ROUNDS_PER_ACTION:
            self.after(1400, self._wiz_next_round)
        else:
            self.after(600, self._wiz_finish)

    def _wiz_finish(self):
        ok,msg=self.ml.train()
        self._wiz_state="idle"; self._overlay.place_forget()
        self._wiz_btn.configure(state="normal")
        self._wiz_status(
            f"✅ Done! {self._wiz_total} clips.\n{msg}" if ok else f"⚠ {msg}",
            C["green"] if ok else C["orange"])
        self._log(f"🧠 Trained after '{self._wiz_action}'")
        self._refresh_lib()
        # Auto jump to Phrases to assign what this gesture will say
        self._tab("Phrases")
        self._phrase_select(self._wiz_action)

    def _wiz_status(self, msg, color=None):
        self._wiz_lbl.configure(text=msg, text_color=color or C["text"])

    def _test_model(self):
        self._wiz_lbl.configure(
            text=self.ml.accuracy_report(),
            text_color=C["green"])

    # ── Phrase panel helpers ───────────────────────────────────────────────
    def _phrase_populate_picker(self):
        """Rebuild the clickable gesture list in the Phrases tab."""
        for w in self._phrase_picker.winfo_children(): w.destroy()
        stats=self.ml.get_dataset_stats()
        if not stats:
            ctk.CTkLabel(self._phrase_picker,
                text="No gestures trained yet.\nGo to Train Wizard first.",
                text_color=C["dim"], justify="center",
                font=ctk.CTkFont(size=13)).pack(pady=20)
            return
        current=self._phrase_sel_var.get()
        for gesture in sorted(stats.keys()):
            phrase=self.phrases.get(gesture)
            is_sel=(gesture==current)
            # Show phrase preview on the button
            preview=phrase[:28]+"…" if len(phrase)>30 else phrase
            btn=ctk.CTkButton(
                self._phrase_picker,
                text=f"  ✋ {gesture}\n  🗣 \"{preview}\"",
                height=52, anchor="w",
                fg_color=C["blue"] if is_sel else C["card"],
                hover_color=C["blue"],
                font=ctk.CTkFont(size=13),
                command=lambda g=gesture: self._phrase_select(g)
            )
            btn.pack(fill="x", padx=6, pady=3)

    def _phrase_select(self, gesture):
        """Load a gesture's current phrase into the editor."""
        self._phrase_sel_var.set(gesture)
        current_phrase=self.phrases.get(gesture)
        # If phrase == gesture name it means it hasn't been customised yet
        self._phrase_input.delete("1.0","end")
        if current_phrase != gesture:
            self._phrase_input.insert("1.0", current_phrase)
        self._phrase_status.configure(text=f"Editing: {gesture}", text_color=C["green"])
        self._phrase_populate_picker()

    def _phrase_save(self):
        gesture=self._phrase_sel_var.get().strip()
        if not gesture or gesture=="— pick a gesture —":
            self._phrase_status.configure(
                text="⚠ Tap a gesture from the list first", text_color=C["red"]); return
        phrase=self._phrase_input.get("1.0","end").strip()
        if not phrase:
            self._phrase_status.configure(
                text="⚠ Type a phrase to assign", text_color=C["red"]); return
        self.phrases.set(gesture, phrase)
        self._phrase_status.configure(
            text=f"✅ Saved!  \"{phrase}\"", text_color=C["green"])
        self._log(f"📢 Phrase set: [{gesture}] → \"{phrase}\"")
        self._phrase_populate_picker()

    def _phrase_quick(self, text):
        """Fill the phrase input with a preset suggestion."""
        self._phrase_input.delete("1.0","end")
        self._phrase_input.insert("1.0", text)

    # ── Library ───────────────────────────────────────────────────────────
    def _refresh_lib(self):
        for w in self._lib_scroll.winfo_children(): w.destroy()
        stats=self.ml.get_dataset_stats()
        if not stats:
            ctk.CTkLabel(self._lib_scroll, text="Database empty.",
                text_color=C["dim"]).pack(pady=26); return
        for action,cnt in sorted(stats.items()):
            phrase=self.phrases.get(action)
            qcol=C["green"] if cnt>=10 else C["orange"] if cnt>=5 else C["red"]
            row=ctk.CTkFrame(self._lib_scroll, fg_color=C["card"], corner_radius=8)
            row.pack(fill="x",pady=4,padx=4)
            left=ctk.CTkFrame(row,fg_color="transparent"); left.pack(side="left",fill="x",expand=True,padx=12,pady=10)
            ctk.CTkLabel(left,text=f"✋  {action}",font=ctk.CTkFont(weight="bold",size=14)).pack(anchor="w")
            ctk.CTkLabel(left,text=f"🗣  \"{phrase}\"",text_color=C["green"],
                font=ctk.CTkFont(size=12)).pack(anchor="w")
            ctk.CTkLabel(left,text=f"{cnt} sequences",text_color=qcol,
                font=ctk.CTkFont(size=11)).pack(anchor="w")
            ctk.CTkButton(row,text="🗑",width=42,fg_color=C["red"],hover_color="#c0392b",
                command=lambda a=action: self._del_action(a)).pack(side="right",padx=12,pady=10)

    def _del_action(self, name):
        self.ml.delete_action(name); self.phrases.remove(name); self._refresh_lib()

    def _clear_all(self): self.ml.clear_all(); self._refresh_lib()

    # ── Build UI ──────────────────────────────────────────────────────────
    def _build(self):
        self.grid_rowconfigure(1,weight=1); self.grid_columnconfigure(0,weight=1)

        # Navbar
        nav=ctk.CTkFrame(self,height=66,corner_radius=0,fg_color="#0a0a0a")
        nav.grid(row=0,column=0,sticky="ew"); nav.grid_propagate(False)
        ctk.CTkLabel(nav,text="✋  GestureVoice",
            font=ctk.CTkFont(size=20,weight="bold"),text_color=C["green"]).pack(side="left",padx=24)
        ctk.CTkButton(nav,text="🚨 SOS",width=84,height=34,
            fg_color=C["red"],hover_color="#c0392b",
            font=ctk.CTkFont(weight="bold"),command=self._sos).pack(side="right",padx=12,pady=16)
        nbf=ctk.CTkFrame(nav,fg_color="transparent"); nbf.pack(side="right",padx=6,pady=14)
        self._nb={}
        for name,txt in [("Live","🎥 Live"),("Train","🎓 Train"),
                          ("Phrases","📢 Phrases"),("Library","📚 Database")]:
            b=ctk.CTkButton(nbf,text=txt,width=130,height=34,
                font=ctk.CTkFont(weight="bold"),
                fg_color=C["card"],hover_color="#2c3e50",
                command=lambda n=name: self._tab(n))
            b.pack(side="left",padx=5); self._nb[name]=b

        # Layout
        ctr=ctk.CTkFrame(self,fg_color="transparent")
        ctr.grid(row=1,column=0,sticky="nsew",padx=14,pady=14)
        ctr.grid_columnconfigure(0,weight=3)
        ctr.grid_columnconfigure(1,weight=0,minsize=460)
        ctr.grid_rowconfigure(0,weight=1)

        # Video pane
        vp=ctk.CTkFrame(ctr,corner_radius=14,fg_color="#060606")
        vp.grid(row=0,column=0,sticky="nsew",padx=(0,12)); self._vid=vp
        vp.grid_rowconfigure(0,weight=1); vp.grid_columnconfigure(0,weight=1)
        self._vid_lbl=ctk.CTkLabel(vp,text="Starting camera…",font=ctk.CTkFont(size=16))
        self._vid_lbl.grid(row=0,column=0,sticky="nsew")

        # Big phrase display
        self._big_lbl=ctk.CTkLabel(vp,text="",
            font=ctk.CTkFont(size=44,weight="bold"),
            text_color=C["green"],fg_color="#1a1a1a",corner_radius=12)
        # Hidden initially

        # Countdown overlay
        self._overlay=ctk.CTkLabel(vp,text="",
            font=ctk.CTkFont(size=110,weight="bold"),text_color=C["red"])
        # Hidden initially

        # Dashboard
        dash=ctk.CTkFrame(ctr,corner_radius=14,fg_color=C["panel"])
        dash.grid(row=0,column=1,sticky="nsew"); self._dash=dash
        self._v={}
        self._v["Live"]    = self._mk_live()
        self._v["Train"]   = self._mk_train()
        self._v["Phrases"] = self._mk_phrases()
        self._v["Library"] = self._mk_library()
        self._tab("Live")

    # ── Tab switch ────────────────────────────────────────────────────────
    def _tab(self, name):
        for n,b in self._nb.items():
            b.configure(fg_color=C["blue"] if n==name else C["card"])
        for v in self._v.values(): v.pack_forget()
        self._v[name].pack(fill="both",expand=True)
        if name=="Library": self._refresh_lib()
        if name=="Phrases": self._phrase_populate_picker()

    # ── Live panel ────────────────────────────────────────────────────────
    def _mk_live(self):
        f=ctk.CTkScrollableFrame(self._dash,fg_color="transparent",corner_radius=0)

        # Sentence builder
        sb=self._card(f,"📝  Sentence Builder")
        self._sent_lbl=ctk.CTkLabel(sb,text="—",
            font=ctk.CTkFont(size=19,weight="bold"),
            wraplength=400,justify="left",text_color="#ffffff")
        self._sent_lbl.pack(fill="x",padx=14,pady=(2,10))
        br=ctk.CTkFrame(sb,fg_color="transparent"); br.pack(fill="x",padx=14,pady=(0,12))
        ctk.CTkButton(br,text="🔊 Speak All",fg_color="#27ae60",hover_color="#2ecc71",
            height=38,font=ctk.CTkFont(weight="bold"),command=self._speak_sent).pack(side="left",padx=(0,6))
        ctk.CTkButton(br,text="↩ Undo",fg_color=C["card"],height=38,width=80,
            command=self._undo).pack(side="left",padx=3)
        ctk.CTkButton(br,text="✕ Clear",fg_color=C["gray"],height=38,width=80,
            command=self._clear_sent).pack(side="left",padx=3)

        # Hand detection
        hf=self._card(f,"🖐  Hand Detection")
        hr=ctk.CTkFrame(hf,fg_color="transparent"); hr.pack(fill="x",padx=14,pady=(0,6))
        self._h1=ctk.CTkLabel(hr,text="Hand 1  ⚫",text_color=C["dim"],font=ctk.CTkFont(weight="bold"))
        self._h1.pack(side="left",padx=(0,18))
        self._h2=ctk.CTkLabel(hr,text="Hand 2  ⚫",text_color=C["dim"],font=ctk.CTkFont(weight="bold"))
        self._h2.pack(side="left")
        self._finger_bars=[]
        for nm in ["Thumb","Index","Middle","Ring","Pinky"]:
            r=ctk.CTkFrame(hf,fg_color="transparent"); r.pack(fill="x",padx=14,pady=2)
            ctk.CTkLabel(r,text=nm,width=52,anchor="w",
                text_color=C["dim"],font=ctk.CTkFont(size=12)).pack(side="left")
            bar=ctk.CTkProgressBar(r,height=8,progress_color=C["blue"])
            bar.set(0); bar.pack(side="left",fill="x",expand=True)
            self._finger_bars.append(bar)
        ctk.CTkLabel(hf,text="").pack(pady=2)

        # Confidence
        cf=self._card(f,"📊  Confidence")
        cr=ctk.CTkFrame(cf,fg_color="transparent"); cr.pack(fill="x",padx=14,pady=(0,12))
        self._conf_bar=ctk.CTkProgressBar(cr,height=10,progress_color=C["green"])
        self._conf_bar.set(0); self._conf_bar.pack(side="left",fill="x",expand=True,padx=(0,8))
        self._conf_lbl=ctk.CTkLabel(cr,text="",width=42,text_color=C["green"])
        self._conf_lbl.pack(side="left")

        # Transcript
        ctk.CTkLabel(f,text="💬  Live Transcript",
            font=ctk.CTkFont(size=15,weight="bold"),text_color=C["green"]).pack(pady=(14,3),padx=14,anchor="w")
        self._log_box=ctk.CTkTextbox(f,height=165,fg_color=C["card"],
            text_color=C["text"],font=ctk.CTkFont(size=12))
        self._log_box.pack(fill="x",padx=14,pady=3)
        self._log("System online — waiting for gestures…")
        self._log_box.configure(state="disabled")
        ctk.CTkButton(f,text="📄 Export Conversation",fg_color=C["card"],
            hover_color="#2c3e50",height=32,command=self._export_log).pack(fill="x",padx=14,pady=4)

        # Settings
        ct=self._card(f,"⚙️  Settings")
        ctk.CTkSwitch(ct,text="Show Hand Skeleton",variable=self.show_skel,
            progress_color=C["blue"]).pack(padx=14,pady=(0,6),anchor="w")
        ctk.CTkSwitch(ct,text="Mute Voice Output",variable=self.is_muted,
            progress_color=C["red"]).pack(padx=14,pady=(0,12),anchor="w")
        return f

    # ── Train wizard ──────────────────────────────────────────────────────
    def _mk_train(self):
        f=ctk.CTkFrame(self._dash,fg_color="transparent")
        ctk.CTkLabel(f,text="🎓  Training Wizard",
            font=ctk.CTkFont(size=20,weight="bold")).pack(pady=(22,4))
        self._wiz_round_lbl=ctk.CTkLabel(f,text="",text_color=C["orange"],
            font=ctk.CTkFont(size=14,weight="bold"))
        self._wiz_round_lbl.pack()
        ctk.CTkLabel(f,text="Gesture name (short label):",
            text_color=C["dim"]).pack(anchor="w",padx=36,pady=(12,2))
        self._wiz_entry=ctk.CTkEntry(f,
            placeholder_text="e.g.  wave / thumbs_up / nod",
            height=46,font=ctk.CTkFont(size=15))
        self._wiz_entry.pack(fill="x",padx=36,pady=(0,10))

        tip=ctk.CTkFrame(f,fg_color=C["card"],corner_radius=10)
        tip.pack(fill="x",padx=36,pady=(0,14))
        for icon,t in [
            ("💡","Records 5 rounds automatically"),
            ("✋","Keep hand clearly in frame"),
            ("🔁","Same movement every round"),
            ("👁","Finger bars = detection confirmed"),
            ("📊","10+ sequences = best accuracy"),
        ]:
            r=ctk.CTkFrame(tip,fg_color="transparent"); r.pack(fill="x",padx=10,pady=2)
            ctk.CTkLabel(r,text=icon,width=22,font=ctk.CTkFont(size=14)).pack(side="left")
            ctk.CTkLabel(r,text=t,text_color=C["dim"],
                font=ctk.CTkFont(size=12),anchor="w").pack(side="left",padx=6)
        ctk.CTkLabel(tip,text="").pack(pady=2)

        self._wiz_btn=ctk.CTkButton(f,
            text=f"🎥  Start Recording  ({ROUNDS_PER_ACTION} rounds)",
            height=54,fg_color=C["red"],hover_color="#c0392b",
            font=ctk.CTkFont(weight="bold",size=17),command=self._wiz_start)
        self._wiz_btn.pack(fill="x",padx=36,pady=8)

        self._wiz_prog=ctk.CTkProgressBar(f,height=8,progress_color=C["red"])
        self._wiz_prog.set(0); self._wiz_prog.pack(fill="x",padx=36,pady=6)

        self._wiz_lbl=ctk.CTkLabel(f,text="",text_color=C["green"],
            font=ctk.CTkFont(size=13,weight="bold"),wraplength=360,justify="center")
        self._wiz_lbl.pack(pady=8)

        ctk.CTkButton(f,text="🎯 Test Model Accuracy",height=36,
            fg_color=C["card"],hover_color="#2c3e50",
            command=self._test_model).pack(fill="x",padx=36,pady=4)
        return f

    # ── Phrases panel ────────────────────────────────────────────────────
    def _mk_phrases(self):
        f=ctk.CTkFrame(self._dash,fg_color="transparent")

        ctk.CTkLabel(f,text="📢  Phrase Manager",
            font=ctk.CTkFont(size=20,weight="bold")).pack(pady=(20,2))
        ctk.CTkLabel(f,
            text="Choose a gesture → type what the AI will say out loud.",
            text_color=C["dim"],font=ctk.CTkFont(size=13)).pack(pady=(0,10))

        # ── Step 1: Pick gesture ──
        s1=ctk.CTkFrame(f,fg_color=C["card"],corner_radius=10)
        s1.pack(fill="x",padx=14,pady=(0,8))
        ctk.CTkLabel(s1,text="① Select a gesture",
            font=ctk.CTkFont(size=14,weight="bold")).pack(anchor="w",padx=12,pady=(10,4))
        self._phrase_picker=ctk.CTkScrollableFrame(s1,fg_color="#111111",
            corner_radius=8,height=150)
        self._phrase_picker.pack(fill="x",padx=10,pady=(0,10))

        # Selected gesture label
        self._phrase_sel_var=ctk.StringVar(value="— pick a gesture —")
        ctk.CTkLabel(s1,textvariable=self._phrase_sel_var,
            font=ctk.CTkFont(size=15,weight="bold"),
            text_color=C["green"]).pack(anchor="w",padx=12,pady=(0,8))

        # ── Step 2: Type phrase ──
        s2=ctk.CTkFrame(f,fg_color=C["card"],corner_radius=10)
        s2.pack(fill="x",padx=14,pady=(0,8))
        ctk.CTkLabel(s2,text="② Type the spoken phrase",
            font=ctk.CTkFont(size=14,weight="bold")).pack(anchor="w",padx=12,pady=(10,4))
        self._phrase_input=ctk.CTkTextbox(s2,height=72,font=ctk.CTkFont(size=15),
            fg_color="#111111",text_color=C["text"],corner_radius=8)
        self._phrase_input.pack(fill="x",padx=12,pady=(0,4))

        ctk.CTkButton(s2,text="💾  Save Phrase",height=44,
            fg_color=C["blue"],hover_color="#2980b9",
            font=ctk.CTkFont(weight="bold",size=15),
            command=self._phrase_save).pack(fill="x",padx=12,pady=(4,4))

        self._phrase_status=ctk.CTkLabel(s2,text="",text_color=C["green"],
            font=ctk.CTkFont(size=13),wraplength=400)
        self._phrase_status.pack(pady=(0,10))

        # ── Step 3: Common phrases ──
        s3=ctk.CTkFrame(f,fg_color=C["card"],corner_radius=10)
        s3.pack(fill="x",padx=14,pady=(0,8))
        ctk.CTkLabel(s3,text="③ Or choose a common phrase",
            font=ctk.CTkFont(size=14,weight="bold")).pack(anchor="w",padx=12,pady=(10,4))

        scroll=ctk.CTkScrollableFrame(s3,fg_color="transparent",height=200)
        scroll.pack(fill="x",padx=10,pady=(0,10))
        for category, phrases in COMMON_PHRASES.items():
            ctk.CTkLabel(scroll,text=category,
                font=ctk.CTkFont(size=12,weight="bold"),
                text_color=C["orange"]).pack(anchor="w",padx=4,pady=(8,2))
            row=None
            for i,ph in enumerate(phrases):
                if i%2==0:
                    row=ctk.CTkFrame(scroll,fg_color="transparent"); row.pack(fill="x",padx=2,pady=2)
                ctk.CTkButton(row,text=ph,height=32,
                    fg_color=C["panel"],hover_color=C["blue"],
                    font=ctk.CTkFont(size=12),anchor="w",
                    command=lambda p=ph: self._phrase_quick(p)
                ).pack(side="left",fill="x",expand=True,padx=2)
        return f

    # ── Library panel ─────────────────────────────────────────────────────
    def _mk_library(self):
        f=ctk.CTkFrame(self._dash,fg_color="transparent")
        ctk.CTkLabel(f,text="📚  Database",
            font=ctk.CTkFont(size=20,weight="bold")).pack(pady=(22,4))
        leg=ctk.CTkFrame(f,fg_color=C["card"],corner_radius=8)
        leg.pack(fill="x",padx=14,pady=(0,8))
        for col,txt in [(C["green"],"≥10 seqs ✅"),(C["orange"],"≥5 ⚠️"),(C["red"],"<5 ❌")]:
            ctk.CTkLabel(leg,text=f"● {txt}",text_color=col,
                font=ctk.CTkFont(size=12)).pack(side="left",padx=10,pady=8)
        self._lib_scroll=ctk.CTkScrollableFrame(f,fg_color=C["card"],corner_radius=10)
        self._lib_scroll.pack(fill="both",expand=True,padx=14,pady=6)
        ctk.CTkButton(f,text="🗑️  Clear Entire Database",
            fg_color=C["gray"],hover_color="#95a5a6",height=36,
            command=self._clear_all).pack(fill="x",padx=14,pady=14)
        return f

    # ── Helper ────────────────────────────────────────────────────────────
    def _card(self, parent, title):
        fr=ctk.CTkFrame(parent,fg_color=C["card"],corner_radius=10)
        fr.pack(fill="x",padx=14,pady=(10,4))
        ctk.CTkLabel(fr,text=title,font=ctk.CTkFont(size=14,weight="bold")
            ).pack(anchor="w",padx=14,pady=(10,4))
        return fr

    def _close(self):
        """Full shutdown: stop speech, camera and trackers, then exit the process."""
        if getattr(self, "_closing", False): return
        self._closing=True

        if getattr(self, "_poll_id", None):
            try: self.after_cancel(self._poll_id)
            except Exception: pass

        steps=[self.voice.shutdown]
        if self.processor is not None: steps.append(self.processor.release)
        if self.camera is not None: steps.append(self.camera.release)
        for step in steps:
            try: step()
            except Exception as e: print(f"[shutdown] {step.__qualname__}: {e}")

        try: self.destroy()
        except Exception: pass

        # MediaPipe/OpenCV keep native threads that can stall interpreter exit.
        # Everything on disk is already flushed, so leave immediately.
        sys.stdout.flush(); sys.stderr.flush()
        os._exit(0)


if __name__=="__main__":
    App().mainloop()
