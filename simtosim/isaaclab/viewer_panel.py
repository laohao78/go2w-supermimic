"""Tk control panel for eval_isaac_d1.py --interactive.

Run with the system Python (has tkinter):
  /usr/bin/python3 simtosim/isaaclab/viewer_panel.py

It talks to the Isaac Lab eval process through two JSON files in /tmp:
  /tmp/isaac_d1_control.json  (panel -> eval: cmd, terrain, pause, reset, cam, quit)
  /tmp/isaac_d1_status.json   (eval -> panel: actual velocity, position, result)
"""
from __future__ import annotations

import json
import os
import time
import tkinter as tk
from pathlib import Path

CTRL_PATH = Path("/tmp/isaac_d1_control.json")
STATUS_PATH = Path("/tmp/isaac_d1_status.json")
KINDS = ("flat", "up", "down", "platform", "slope", "rubble")


def main():
  status = {}
  try:
    status = json.loads(STATUS_PATH.read_text())
  except Exception:
    pass

  state = {
    "seq": 0,
    "cmd": list(status.get("cmd", [0.6, 0.0, 0.0])),
    "kind": status.get("kind", "up"),
    "level": int(status.get("level", 5)),
    "reset": 0,
    "paused": bool(status.get("paused", False)),
    "follow": bool(status.get("follow", True)),
    "cam": list(status.get("cam", [0.0, 18.0, 2.8])),
    "quit": False,
  }

  root = tk.Tk()
  root.title("D1 Isaac Lab 控制面板")
  root.geometry("430x640+1430+50")
  root.attributes("-topmost", True)
  root.protocol("WM_DELETE_WINDOW", lambda: on_quit())

  def send():
    state["seq"] += 1
    tmp = CTRL_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(state))
    os.replace(tmp, CTRL_PATH)

  def on_quit():
    state["quit"] = True
    send()
    root.after(120, root.destroy)

  # ---------- status ----------
  info_var = tk.StringVar(value="等待 Isaac Lab ...")
  actual_var = tk.StringVar(value="Cmd  0.00 / 0.00 / 0.00\nActual  0.00 / 0.00 / 0.00")
  pos_var = tk.StringVar(value="x=0.00  y=0.00  z=0.00  t=0.0s")

  tk.Label(root, textvariable=info_var, font=("TkDefaultFont", 11, "bold")
           ).pack(fill="x", padx=10, pady=(8, 2))
  tk.Label(root, textvariable=actual_var, font=("TkFixedFont", 12), justify="left",
           fg="#0a5").pack(fill="x", padx=10)
  tk.Label(root, textvariable=pos_var, font=("TkFixedFont", 10)
           ).pack(fill="x", padx=10, pady=(0, 6))

  # ---------- terrain ----------
  tf = tk.LabelFrame(root, text="地形 / 等级（点击立即传送）", padx=6, pady=4)
  tf.pack(fill="x", padx=8, pady=4)
  kind_buttons = {}

  def set_kind(k):
    if state["kind"] == k:
      return
    state["kind"] = k
    refresh_buttons()
    send()

  def refresh_buttons():
    for k, b in kind_buttons.items():
      b.configure(relief="sunken" if k == state["kind"] else "raised",
                  bg="#cfe8ff" if k == state["kind"] else root.cget("bg"))

  row = tk.Frame(tf)
  row.pack(fill="x")
  for i, k in enumerate(KINDS):
    b = tk.Button(row, text=k, width=8, command=lambda kk=k: set_kind(kk))
    b.grid(row=i // 3, column=i % 3, padx=2, pady=2, sticky="ew")
    kind_buttons[k] = b
  for c in range(3):
    row.columnconfigure(c, weight=1)
  refresh_buttons()

  lvl_row = tk.Frame(tf)
  lvl_row.pack(fill="x", pady=(4, 0))
  level_buttons = {}

  def set_level(lv):
    if state["level"] == lv:
      return
    state["level"] = lv
    refresh_levels()
    send()

  def refresh_levels():
    for lv, b in level_buttons.items():
      b.configure(relief="sunken" if lv == state["level"] else "raised",
                  bg="#cfe8ff" if lv == state["level"] else root.cget("bg"))

  for lv in range(6):
    b = tk.Button(lvl_row, text=f"L{lv}", width=5,
                  command=lambda lv_=lv: set_level(lv_))
    b.pack(side="left", expand=True, fill="x", padx=2)
    level_buttons[lv] = b
  refresh_levels()

  # ---------- velocity ----------
  vf = tk.LabelFrame(root, text="速度指令（body frame, m/s, rad/s）", padx=6, pady=4)
  vf.pack(fill="x", padx=8, pady=4)
  cmd_labels = {}
  cmd_scales = {}

  def make_cmd_row(name, idx, lo, hi, resolution):
    fr = tk.Frame(vf)
    fr.pack(fill="x", pady=1)
    tk.Label(fr, text=name, width=4, anchor="w").pack(side="left")
    val = tk.StringVar(value=f"{state['cmd'][idx]:.2f}")
    cmd_labels[name] = val

    def on_move(v):
      state["cmd"][idx] = round(float(v), 3)
      val.set(f"{state['cmd'][idx]:.2f}")
      send()

    sc = tk.Scale(fr, from_=lo, to=hi, resolution=resolution, orient="horizontal",
                  showvalue=False, length=260, command=on_move)
    sc.set(state["cmd"][idx])
    sc.pack(side="left", expand=True, fill="x", padx=4)
    tk.Label(fr, textvariable=val, width=6, font=("TkFixedFont", 10)).pack(side="left")
    cmd_scales[name] = sc

  make_cmd_row("vx", 0, -1.0, 1.0, 0.02)
  make_cmd_row("vy", 1, -0.5, 0.5, 0.02)
  make_cmd_row("wz", 2, -1.0, 1.0, 0.02)

  presets = tk.Frame(vf)
  presets.pack(fill="x", pady=(3, 0))

  def set_vx(v):
    state["cmd"][0] = v
    cmd_scales["vx"].set(v)
    cmd_labels["vx"].set(f"{v:.2f}")
    send()

  for txt, v in (("0.3", 0.3), ("0.4", 0.4), ("0.6", 0.6), ("1.0", 1.0)):
    tk.Button(presets, text=txt, width=4, command=lambda vv=v: set_vx(vv)
              ).pack(side="left", padx=2)
  tk.Button(presets, text="Stop", width=5,
            command=lambda: stop_all()).pack(side="left", padx=6)

  def stop_all():
    for nm in ("vx", "vy", "wz"):
      state["cmd"][{"vx": 0, "vy": 1, "wz": 2}[nm]] = 0.0
      cmd_scales[nm].set(0.0)
      cmd_labels[nm].set("0.00")
    send()

  # ---------- camera ----------
  cf = tk.LabelFrame(root, text="视角（跟随机器人时生效）", padx=6, pady=4)
  cf.pack(fill="x", padx=8, pady=4)
  follow_var = tk.BooleanVar(value=state["follow"])

  def on_follow():
    state["follow"] = bool(follow_var.get())
    send()

  tk.Checkbutton(cf, text="跟随机器人（关闭后可在视口用鼠标自由看）",
                 variable=follow_var, command=on_follow).pack(anchor="w")

  cam_labels = {}

  def make_cam_row(name, idx, lo, hi, resolution):
    fr = tk.Frame(cf)
    fr.pack(fill="x", pady=1)
    tk.Label(fr, text=name, width=5, anchor="w").pack(side="left")
    val = tk.StringVar(value=f"{state['cam'][idx]:.1f}")
    cam_labels[name] = val

    def on_move(v):
      state["cam"][idx] = round(float(v), 2)
      val.set(f"{state['cam'][idx]:.1f}")
      send()

    sc = tk.Scale(fr, from_=lo, to=hi, resolution=resolution, orient="horizontal",
                  showvalue=False, length=255, command=on_move)
    sc.set(state["cam"][idx])
    sc.pack(side="left", expand=True, fill="x", padx=4)
    tk.Label(fr, textvariable=val, width=5, font=("TkFixedFont", 10)).pack(side="left")

  make_cam_row("左右", 0, -180, 180, 5)
  make_cam_row("俯仰", 1, 0, 80, 1)
  make_cam_row("距离", 2, 1.2, 8.0, 0.1)

  # ---------- buttons ----------
  bf = tk.Frame(root)
  bf.pack(fill="x", padx=8, pady=6)

  pause_btn = tk.Button(bf, text="暂停", width=8)
  pause_btn.pack(side="left", padx=2)

  def toggle_pause():
    state["paused"] = not state["paused"]
    pause_btn.configure(text="继续" if state["paused"] else "暂停")
    send()

  pause_btn.configure(command=toggle_pause)

  def do_reset():
    state["reset"] += 1
    send()

  tk.Button(bf, text="重置本关", width=8, command=do_reset).pack(side="left", padx=2)
  tk.Button(bf, text="退出", width=8, command=on_quit).pack(side="right", padx=2)

  # ---------- poll status ----------
  def poll():
    try:
      st = json.loads(STATUS_PATH.read_text())
      kind = st.get("kind", "?")
      lv = st.get("level", "?")
      res = st.get("result")
      paused = st.get("paused", False)
      info_var.set(f"D1 Isaac Lab   {kind} L{lv}   "
                   + (f"结果: {res}" if res else "运行中")
                   + ("   [已暂停]" if paused else ""))
      c = st.get("cmd", [0, 0, 0])
      a = st.get("actual", [0, 0, 0])
      actual_var.set(f"Cmd    {c[0]:+.2f} / {c[1]:+.2f} / {c[2]:+.2f}\n"
                     f"Actual {a[0]:+.2f} / {a[1]:+.2f} / {a[2]:+.2f}")
      pos_var.set(f"x={st.get('x', 0):+.2f}  y={st.get('y', 0):+.2f}  "
                  f"z={st.get('z', 0):+.2f}  t={st.get('t', 0):.1f}s")
    except Exception:
      pass
    root.after(100, poll)

  send()      # publish initial state (matches current eval state)
  poll()
  root.mainloop()


if __name__ == "__main__":
  main()
