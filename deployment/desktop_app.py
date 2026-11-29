"""
desktop_app.py - the Power-saver check app, for Windows and Linux.

Start it with run_windows.bat or run_linux.sh (or: python desktop_app.py).

How it works:
  1. It waits until one of your apps starts working hard (a CPU spike),
     or until you click "Measure now".
  2. It measures the CPU speed for 5 seconds.
  3. Our model turns that speed into a prediction for Ubuntu's power-saver mode:
     how much energy it would save, and how much longer the job would take.
"""
import platform
import queue
import threading
import time
import tkinter as tk
from tkinter import ttk

import model as m
from measure import SpeedNotAvailable

# Use the measuring code made for this computer
if platform.system() == "Windows":
    import measure_windows as this_computer
elif platform.system() == "Linux":
    import measure_linux as this_computer
else:
    this_computer = None

BREAK_SECONDS = 120     # after measuring an app, leave it alone for 2 minutes
COLORS = {"Worth it": "#1e7b34",
          "Worth it if you're not in a hurry": "#9a6700",
          "Not worth it": "#b42318"}
GREY = "#666666"


class Measurer(threading.Thread):
    """Does the waiting and measuring in the background, so the window never freezes.
    It tells the window what is happening by putting messages in a queue."""

    def __init__(self, messages):
        super().__init__(daemon=True)
        self.messages = messages
        self.watching = True          # the "Watch my apps" checkbox
        self.measure_now = False      # set when you click "Measure now"
        self.last_measured = {}       # app name -> when we last measured it

    def run(self):
        self.messages.put(("status", "Loading the model..."))
        model = m.load_speed_model()

        while True:
            if self.measure_now:
                self.measure_now = False
                self.measure(model, ["Manual check"])
            elif self.watching:
                self.messages.put(("status", "Watching for an app that starts working hard..."))
                apps = this_computer.detect_cpu_spike(skip=self.apps_on_break(),
                                                      stop=self.should_stop_waiting)
                if apps:
                    self.measure(model, apps)
            else:
                self.messages.put(("status", "Paused. Tick the box or click \"Measure now\"."))
                while not (self.watching or self.measure_now):
                    time.sleep(0.2)

    def should_stop_waiting(self):
        return self.measure_now or not self.watching

    def apps_on_break(self):
        now = time.time()
        return {app for app, when in self.last_measured.items() if now - when < BREAK_SECONDS}

    def measure(self, model, apps):
        name = " + ".join(app.removesuffix(".exe") for app in apps)

        def show_progress(second, speed):
            self.messages.put(("status", f"Measuring {name}...  {second}/5 s  ({speed:,.0f} MHz)"))

        show_progress(0, 0)
        try:
            values = this_computer.get_feature_values(on_second=show_progress)
        except SpeedNotAvailable as problem:
            self.watching = False
            self.messages.put(("error", str(problem)))
            return

        speed = values["cpu_freq_mhz_mean"]
        energy, extra_time = m.predict_from_speed(model, speed)
        answer, _, why = m.verdict(energy, extra_time)
        for app in apps:
            self.last_measured[app] = time.time()

        self.messages.put(("result", {
            "time": time.strftime("%H:%M"), "app": name, "speed": speed,
            "energy": energy, "extra_time": extra_time, "answer": answer, "why": why,
            "several_apps": len(apps) > 1,
        }))


class Window:
    def __init__(self, root):
        self.root = root
        root.title("Power-saver check")
        px = lambda n: int(n * root.winfo_fpixels("1i") / 96)    # same size on any screen
        root.minsize(px(500), px(560))
        ttk.Style().configure("Treeview", rowheight=px(24))

        page = ttk.Frame(root, padding=20)
        page.pack(fill="both", expand=True)

        ttk.Label(page, text="Is power-saver mode worth it?",
                  font=("TkDefaultFont", 16, "bold")).pack(anchor="w")
        ttk.Label(page, wraplength=px(460), foreground=GREY,
                  text="Leave this open and use your computer normally. When an app starts "
                       "working hard (a render, an export, a big compression...), we measure "
                       "it for 5 seconds and tell you.").pack(anchor="w", pady=(4, 14))

        # Controls
        controls = ttk.Frame(page)
        controls.pack(fill="x")
        self.watch_box = tk.BooleanVar(value=True)
        ttk.Checkbutton(controls, text="Watch my apps", variable=self.watch_box,
                        command=self.watch_changed).pack(side="left")
        ttk.Button(controls, text="Measure now", command=self.measure_now).pack(side="right")

        self.status = ttk.Label(page, foreground=GREY)
        self.status.pack(anchor="w", pady=(8, 12))

        # Latest answer
        box = ttk.LabelFrame(page, text="Latest check", padding=12)
        box.pack(fill="x")
        self.result_app = ttk.Label(box, font=("TkDefaultFont", 11, "bold"),
                                    text="Nothing measured yet.")
        self.result_app.pack(anchor="w")
        self.result_answer = ttk.Label(box, font=("TkDefaultFont", 14, "bold"))
        self.result_answer.pack(anchor="w", pady=(4, 0))
        self.result_numbers = ttk.Label(box)
        self.result_numbers.pack(anchor="w", pady=(2, 0))
        self.result_note = ttk.Label(box, wraplength=px(440), foreground=GREY)
        self.result_note.pack(anchor="w", pady=(4, 0))

        # Past answers
        ttk.Label(page, text="Past checks").pack(anchor="w", pady=(16, 4))
        self.history = ttk.Treeview(page, columns=("time", "app", "speed", "answer"),
                                    show="headings", height=6)
        for column, title, width in (("time", "Time", 60), ("app", "App", 150),
                                     ("speed", "CPU speed", 90), ("answer", "Answer", 190)):
            self.history.heading(column, text=title, anchor="w")
            self.history.column(column, width=px(width), anchor="w")
        self.history.pack(fill="both", expand=True)

        ttk.Label(page, wraplength=px(460), foreground=GREY, font=("TkDefaultFont", 8),
                  text="The answer is a prediction for Ubuntu's power-saver mode, made from the "
                       "CPU speed with a model trained on one laptop (Dell Inspiron 5502). "
                       "It's most accurate when only one heavy app is running."
                  ).pack(anchor="w", pady=(12, 0))

        # Start measuring in the background
        self.messages = queue.Queue()
        self.measurer = Measurer(self.messages)
        self.measurer.start()
        self.check_messages()

    def watch_changed(self):
        self.measurer.watching = self.watch_box.get()

    def measure_now(self):
        self.measurer.measure_now = True

    def check_messages(self):
        """Every 0.1 s, show what the background measurer has sent."""
        while not self.messages.empty():
            kind, content = self.messages.get()
            if kind == "status":
                self.status.config(text=content, foreground=GREY)
            elif kind == "error":
                self.watch_box.set(False)
                self.status.config(text=content, foreground=COLORS["Not worth it"])
            elif kind == "result":
                self.show_result(content)
        self.root.after(100, self.check_messages)

    def show_result(self, r):
        color = COLORS[r["answer"]]
        numbers = (f"Energy saved {r['energy']:.0f} %   ·   Extra time +{max(r['extra_time'], 0):.0f} %"
                   f"   ·   CPU speed {r['speed']:,.0f} MHz")
        note = r["why"]
        if r["several_apps"]:
            note += " Several apps were busy at once, so this is for all of them together."

        self.result_app.config(text=r["app"])
        self.result_answer.config(text=r["answer"], foreground=color)
        self.result_numbers.config(text=numbers)
        self.result_note.config(text=note)
        self.history.insert("", 0, values=(r["time"], r["app"], f"{r['speed']:,.0f} MHz",
                                           r["answer"]))
        show_popup(self.root, r["app"], r["answer"], color)


def show_popup(root, app, answer, color):
    """A small note in the bottom-right corner of the screen. Closes after 8 s or on click."""
    popup = tk.Toplevel(root)
    popup.overrideredirect(True)          # no title bar
    popup.attributes("-topmost", True)    # above other windows

    frame = tk.Frame(popup, bg="white", highlightthickness=1, highlightbackground="#cccccc",
                     padx=14, pady=10)
    frame.pack()
    tk.Label(frame, text=f"Power-saver check: {app}", bg="white", fg=GREY).pack(anchor="w")
    tk.Label(frame, text=answer, bg="white", fg=color,
             font=("TkDefaultFont", 12, "bold")).pack(anchor="w")

    popup.update_idletasks()
    x = popup.winfo_screenwidth() - popup.winfo_width() - 24
    y = popup.winfo_screenheight() - popup.winfo_height() - 72
    popup.geometry(f"+{x}+{y}")

    def close(event=None):
        if popup.winfo_exists():
            popup.destroy()

    for widget in (popup, frame, *frame.winfo_children()):
        widget.bind("<Button-1>", close)
    root.after(8000, close)


def main():
    if platform.system() == "Windows":
        try:     # sharp text on high-resolution screens
            import ctypes
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception:
            pass

    root = tk.Tk()
    if this_computer is None:
        ttk.Label(root, padding=30, text="Sorry, this app only works on Windows and Linux.").pack()
    else:
        Window(root)
    root.mainloop()


if __name__ == "__main__":
    main()
