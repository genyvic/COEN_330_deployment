#!/usr/bin/env python3
"""
collect_dataset.py - COEN/ELEC 330 project, Dataset A
Early prediction of whether power-saver mode is worth it for a program

Team: Sarah Schlernitzauer, Derek Hetu-Garneau, Yousef Carbon, Jakob Alter,
      Protip Nag, Victoria Genyuk, Zin Bitar

What it does:
  For every job (a program doing a fixed amount of work) and every power mode
  (normal = "balanced", then "power-saver"):
    1. wait 30 s so the CPU cools down, and measure the idle power
    2. start the job under `perf stat` and record what the CPU does in the
       first 5 seconds (these are the model inputs)
    3. let the job finish, and read the RAPL energy counter before and after
       (energy of the whole run, used to make the outputs later)
    4. write one row to the CSV right away (so nothing is lost if it crashes)

  The outputs (energy saved and extra time in power-saver mode) are NOT made
  here. They are made in analysis/preprocessing_dataset_A.ipynb by pairing
  each normal run with the power-saver run of the same job.

This is the cleaned-up version of the scripts we actually used. Our data was
collected in several sessions (first run, power-saver run, extra programs,
then a re-run of the extra jobs that were too short). Here everything is in
one place, with the final version of each job.

Setup (Ubuntu, once):
    sudo apt install linux-tools-common linux-tools-$(uname -r) python3-psutil python3-numpy
    sudo apt install ffmpeg zstd pigz stress-ng gcc g++ make git python3-sklearn python3-pandas
    sudo apt install ngspice iverilog yosys octave gmsh verilator
    sudo apt install tesseract-ocr ghostscript graphviz lz4 brotli ripgrep
    sudo apt install 7zip imagemagick blender libreoffice-writer mpv     # final-exam apps

Before each session: plug in the charger, close everything, then
    bash prepare_session.sh

Run (needs root for RAPL and perf, takes about 14-16 hours for both modes):
    sudo systemd-inhibit --what=sleep:idle python3 collect_dataset.py
    sudo python3 collect_dataset.py --list                 # just show the jobs
    sudo python3 collect_dataset.py --modes normal         # only one mode
    sudo python3 collect_dataset.py --only gzip,xz         # only some jobs/programs

Output files (in --out-dir, default: current folder):
    dataset_normal.csv, dataset_normal_test.csv
    dataset_powersaver.csv, dataset_powersaver_test.csv
The *_test files hold the 5 final-exam apps. We never look at them until the end.
"""

import argparse
import csv
import glob
import os
import random
import signal
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime

import psutil

# ---------------------------------------------------------------- settings
WINDOW_S = 5             # the model only sees the first 5 seconds
COOLDOWN_S = 30          # pause between runs
JOB_TIMEOUT_S = 900      # a job stuck for 15 min gets killed (exit code -9)
SEED = 42                # same random job order in both modes
DATA_DIR = "workdata"    # input files are generated here (about 1 GB)

MODES = {"normal": "balanced", "power-saver": "power-saver"}   # our name -> powerprofilesctl name
OUT_NAMES = {"normal": "dataset_normal", "power-saver": "dataset_powersaver"}

# 13 perf events. Intel with Hyper-Threading has 3 fixed + 4 general counters per
# thread, so we keep 4 "general" ones; with more, perf has to share counters and
# the values become estimates.
PERF_EVENTS = [
    "task-clock", "context-switches", "cpu-migrations",       # software (free)
    "page-faults", "minor-faults", "major-faults",
    "cycles", "instructions", "ref-cycles",                   # fixed counters
    "cache-references", "cache-misses", "branch-misses", "L1-dcache-load-misses",
]

# git refuses repos owned by another user, and we run as root -> trust everything
os.environ.update(GIT_CONFIG_COUNT="1", GIT_CONFIG_KEY_0="safe.directory", GIT_CONFIG_VALUE_0="*")
# ImageMagick 7 is "magick", version 6 only has "convert"
IMAGEMAGICK = shutil.which("magick") or shutil.which("convert")


def col(event):
    """perf event name -> CSV column, e.g. 'L1-dcache-load-misses' -> 'l1_dcache_load_misses'"""
    return event.lower().replace("-", "_")


# =================================================================== input files
WORDS = ("energy power laptop battery cpu cache memory linux python "
         "model data train test value core thread").split()


def make_base_files():
    """A random file (hard to compress) and a text file (easy to compress)."""
    os.makedirs(DATA_DIR, exist_ok=True)
    rnd, txt = os.path.join(DATA_DIR, "random.bin"), os.path.join(DATA_DIR, "text.txt")
    if not os.path.exists(rnd):
        print("Creating random.bin (300 MB)...")
        with open(rnd, "wb") as f:
            for _ in range(300):
                f.write(os.urandom(1024 * 1024))
    if not os.path.exists(txt):
        print("Creating text.txt (400 MB)...")
        rng = random.Random(0)
        with open(txt, "w") as f:
            for _ in range(400):                      # about 1 MB per loop
                w = rng.choices(WORDS, k=150_000)
                f.write("\n".join(" ".join(w[i:i + 12]) for i in range(0, len(w), 12)) + "\n")
    return rnd, txt


# ---- engineering inputs (circuits, Verilog, CAD part)
ENG = os.path.join(DATA_DIR, "eng")

RING_HEADER = """* CMOS ring oscillator
.model nmos1 nmos level=1 vto=0.7 kp=110u
.model pmos1 pmos level=1 vto=-0.7 kp=50u
.subckt inv in out vdd
mp out in vdd vdd pmos1 w=2u l=0.18u
mn out in 0 0 nmos1 w=1u l=0.18u
c1 out 0 5f
.ends
vdd vdd 0 1.8
"""

# FIR filter fed by an LFSR. Used by both Icarus Verilog and Verilator.
FIR_TB = """module fir #(parameter TAPS=32, W=16) (input clk, input signed [W-1:0] x,
                                       output reg signed [2*W+7:0] y);
  reg signed [W-1:0] d [0:TAPS-1];
  reg signed [2*W+7:0] acc;
  integer i;
  initial begin for (i=0;i<TAPS;i=i+1) d[i]=0; y=0; end
  always @(posedge clk) begin
    for (i=TAPS-1;i>0;i=i-1) d[i] <= d[i-1];
    d[0] <= x;
    acc = 0;
    for (i=0;i<TAPS;i=i+1) acc = acc + d[i] * (i*37 % 251 - 125);
    y <= acc;
  end
endmodule

module tb;
  reg clk = 0;
  reg [31:0] lfsr = 32'hACE1, chk = 0;
  wire signed [39:0] y;
  integer n;
  fir #(.TAPS(`TAPS)) dut(.clk(clk), .x(lfsr[15:0]), .y(y));
  initial begin
    for (n=0; n<`CYCLES; n=n+1) begin
      #1 clk=1; #1 clk=0;
      lfsr = {lfsr[30:0], lfsr[31]^lfsr[21]^lfsr[1]^lfsr[0]};
      chk = chk ^ y[31:0];
    end
    $display("checksum %h", chk);
    $finish;
  end
endmodule
"""

PART_GEO = """SetFactory("OpenCASCADE");
Box(1) = {0,0,0, 4,2,1};
Cylinder(2) = {1,1,-0.1, 0,0,1.2, 0.4};
Cylinder(3) = {3,1,-0.1, 0,0,1.2, 0.4};
Sphere(4) = {2,1,1, 0.6};
BooleanDifference{ Volume{1}; Delete; }{ Volume{2,3,4}; Delete; }
"""


def make_engineering_files():
    os.makedirs(ENG, exist_ok=True)
    for n in (51, 101, 201):                       # ring oscillator sizes
        stages = "".join(f"x{i} n{i} n{(i + 1) % n} vdd inv\n" for i in range(n))
        with open(os.path.join(ENG, f"ring{n}.cir"), "w") as f:
            f.write(RING_HEADER + stages)
    with open(os.path.join(ENG, "fir_tb.v"), "w") as f:
        f.write(FIR_TB)
    for n in (16, 32, 48):                         # n parallel 32-bit MAC units for yosys
        with open(os.path.join(ENG, f"mac{n}.v"), "w") as f:
            f.write(f"module top(input clk, input [{32*n-1}:0] a, b, output reg [{64*n-1}:0] p);\n"
                    f"  genvar i;\n  generate for (i=0; i<{n}; i=i+1) begin : g\n"
                    f"    always @(posedge clk) p[64*i+:64] <= a[32*i+:32]*b[32*i+:32] + p[64*i+:64];\n"
                    f"  end endgenerate\nendmodule\n")
    with open(os.path.join(ENG, "part.geo"), "w") as f:
        f.write(PART_GEO)


# ---- inputs for the everyday programs and the final-exam apps
APPS = os.path.join(DATA_DIR, "apps")

SQLITE_BENCH = """import sqlite3, random, sys, os
rows, rounds, path = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
if os.path.exists(path):
    os.remove(path)
db = sqlite3.connect(path)
db.execute("CREATE TABLE sales(id INTEGER PRIMARY KEY, store INT, item INT, qty INT, price REAL)")
rng = random.Random(1)
db.executemany("INSERT INTO sales VALUES (?,?,?,?,?)",
               ((i, rng.randrange(500), rng.randrange(20000), rng.randrange(1, 20),
                 rng.random() * 100) for i in range(rows)))
db.execute("CREATE INDEX idx_item ON sales(item)")
db.commit()
for r in range(rounds):
    db.execute("SELECT store, SUM(qty*price), AVG(price) FROM sales GROUP BY store").fetchall()
    db.execute("SELECT item, COUNT(*) FROM sales WHERE qty > ? GROUP BY item "
               "ORDER BY 2 DESC LIMIT 50", (r % 10,)).fetchall()
    db.execute("SELECT a.store, COUNT(*) FROM sales a JOIN sales b ON a.item = b.item "
               "AND a.id < b.id WHERE a.store = ? GROUP BY a.store", (r,)).fetchall()
db.close()
os.remove(path)
"""

SKLEARN_BENCH = """import sys
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
model, n = sys.argv[1], int(sys.argv[2])
X, y = make_classification(n_samples=n, n_features=30, n_informative=15, random_state=0)
if model == "rf":    # all cores
    RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=0).fit(X, y)
else:                # one core
    GradientBoostingClassifier(n_estimators=150, random_state=0).fit(X, y)
"""

PANDAS_BENCH = """import sys
import numpy as np
import pandas as pd
mode, n = sys.argv[1], int(sys.argv[2])
rng = np.random.default_rng(0)
df = pd.DataFrame({"store": rng.integers(0, 1000, n), "item": rng.integers(0, 50000, n),
                   "qty": rng.integers(1, 20, n), "price": rng.random(n) * 100})
if mode == "groupby":
    for _ in range(4):
        df.groupby(["store", "item"]).agg(total=("qty", "sum"), avg=("price", "mean"))
else:
    items = pd.DataFrame({"item": np.arange(50000), "cat": rng.integers(0, 200, 50000)})
    for _ in range(3):
        m = df.merge(items, on="item")
        m.groupby("cat").price.sum()
        m.sort_values(["cat", "price"])
"""

# two phases that look different on purpose: reading text on 1 core vs matrix math on all cores
PHASES_BENCH = """import sys
import numpy as np
mode, path, k = sys.argv[1], sys.argv[2], int(sys.argv[3])

def load():
    counts = {}
    with open(path) as f:
        for line in f:
            for w in line.split():
                counts[w] = counts.get(w, 0) + 1

def compute():
    a = np.random.default_rng(0).random((2500, 2500))
    s = 0.0
    for _ in range(k):
        s += (a @ a)[0, 0]

if mode == "load_then_compute":
    load(); compute()
else:
    compute(); load()
"""


def make_c_project(path, n_files=400):
    """Fake C project (400 files of loops and math) for make + gcc."""
    src = os.path.join(path, "src")
    os.makedirs(src, exist_ok=True)
    for i in range(n_files):
        funcs = []
        for j in range(12):
            funcs.append(f"""
double f{i}_{j}(double *a, int n) {{
    double s = 0; struct p {{ double x, y; }} pts[64];
    for (int k = 0; k < 64; k++) {{ pts[k].x = a[k % n] * {j + 1}; pts[k].y = k * 0.5; }}
    for (int k = 0; k < n; k++) {{
        if (a[k] > {j}) s += a[k] * pts[k % 64].x; else s -= pts[k % 64].y / (k + 1);
        switch (k % 4) {{ case 0: s *= 1.0001; break; case 1: s += {i}; break;
                         case 2: s -= {j}; break; default: s /= 1.0002; }}
    }}
    return s;
}}""")
        with open(os.path.join(src, f"m{i}.c"), "w") as f:
            f.write("#include <stdio.h>\n" + "\n".join(funcs) + "\n")
    with open(os.path.join(path, "Makefile"), "w") as f:
        f.write("SRC := $(wildcard src/*.c)\nOBJ := $(SRC:.c=.o)\n"
                "all: $(OBJ)\n%.o: %.c\n\tgcc -O2 -c $< -o $@\nclean:\n\trm -f src/*.o\n")


def make_git_repo(path, text_file):
    """Git repo with 40 commits of 200 files, so repack/clone have real work."""
    if os.path.exists(os.path.join(path, ".git")):
        return
    os.makedirs(path, exist_ok=True)
    git = lambda *a: subprocess.run(["git", "-C", path, *a], check=True, capture_output=True)
    git("init", "-q")
    git("config", "user.email", "bench@example.com")
    git("config", "user.name", "bench")
    with open(text_file) as f:
        lines = [next(f) for _ in range(400_000)]
    rng = random.Random(2)
    for c in range(40):
        for k in range(200):
            start = rng.randrange(len(lines) - 300)
            with open(os.path.join(path, f"file{k}.txt"), "w") as f:
                f.writelines(lines[start:start + 300])
        git("add", "-A")
        git("commit", "-q", "-m", f"commit {c}")


def write_postscript(path, pages):
    """Plain text document in Courier, turned into a PDF for Ghostscript and OCR."""
    rng = random.Random(3)
    with open(path, "w") as f:
        f.write("%!PS\n/Courier findfont 11 scalefont setfont\n")
        for _ in range(pages):
            for y in range(760, 40, -14):
                f.write(f"50 {y} moveto ({' '.join(rng.choice(WORDS) for _ in range(9))}) show\n")
            f.write("showpage\n")


def write_graphs(dag_path, net_path):
    """A layered graph for `dot` and a network graph for `neato`."""
    rng = random.Random(4)
    with open(dag_path, "w") as f:
        f.write("digraph G {\n")
        for i in range(1, 2500):
            for _ in range(rng.randint(1, 2)):
                f.write(f"  n{rng.randrange(max(0, i - 60), i)} -> n{i};\n")
        f.write("}\n")
    with open(net_path, "w") as f:
        f.write("graph G {\n")
        for i in range(1, 1200):
            for _ in range(rng.randint(1, 3)):
                f.write(f"  n{rng.randrange(i)} -- n{i};\n")
        f.write("}\n")


def make_app_files(text_file):
    os.makedirs(APPS, exist_ok=True)
    for name, content in (("sqlite_bench.py", SQLITE_BENCH), ("sklearn_bench.py", SKLEARN_BENCH),
                          ("pandas_bench.py", PANDAS_BENCH), ("phases_bench.py", PHASES_BENCH)):
        with open(os.path.join(APPS, name), "w") as f:
            f.write(content)
    if not os.path.exists(os.path.join(APPS, "cproject", "Makefile")):
        print("Creating C project...")
        make_c_project(os.path.join(APPS, "cproject"))
    if shutil.which("git"):
        make_git_repo(os.path.join(APPS, "repo"), text_file)
    if not os.path.exists(os.path.join(APPS, "net.dot")):
        write_graphs(os.path.join(APPS, "dag.dot"), os.path.join(APPS, "net.dot"))

    pdf, ocr = os.path.join(APPS, "doc.pdf"), os.path.join(APPS, "ocr")
    if shutil.which("gs") and not os.path.exists(pdf):
        print("Creating test PDF and scanned pages...")
        write_postscript(os.path.join(APPS, "doc.ps"), 40)
        subprocess.run(["gs", "-q", "-dNOPAUSE", "-dBATCH", "-sDEVICE=pdfwrite", "-o", pdf,
                        os.path.join(APPS, "doc.ps")], check=True)
        os.makedirs(ocr, exist_ok=True)
        subprocess.run(["gs", "-q", "-dNOPAUSE", "-dBATCH", "-sDEVICE=pnggray", "-r300",
                        "-dFirstPage=1", "-dLastPage=20", "-o", os.path.join(ocr, "p%02d.png"), pdf],
                       check=True)

    # inputs for the final-exam apps
    photos = os.path.join(APPS, "photos")
    if IMAGEMAGICK and not os.path.exists(os.path.join(photos, "p29.jpg")):
        print("Creating test photos...")
        os.makedirs(photos, exist_ok=True)
        for i in range(30):                  # 30 noisy 12 MP photos
            subprocess.run([IMAGEMAGICK, "-size", "4000x3000", "plasma:fractal", "-seed", str(i),
                            "+noise", "Gaussian", os.path.join(photos, f"p{i}.jpg")], check=True)
    docs = os.path.join(APPS, "docs")
    if not os.path.exists(os.path.join(docs, "d19.txt")):
        os.makedirs(docs, exist_ok=True)
        with open(text_file) as f:
            for i in range(20):              # 20 documents of 3000 lines
                with open(os.path.join(docs, f"d{i}.txt"), "w") as out:
                    for _ in range(3000):
                        out.write(next(f))
    video = os.path.join(APPS, "video.mp4")
    if shutil.which("ffmpeg") and not os.path.exists(video):
        print("Creating test video...")
        subprocess.run(["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc2=size=1920x1080:rate=30",
                        "-f", "lavfi", "-i", "sine=frequency=440", "-t", "60", "-c:v", "libx264",
                        "-preset", "fast", "-c:a", "aac", video], check=True)


# =================================================================== jobs
def build_jobs(rnd, txt, stress_ops_per_s=None):
    """All jobs: name, family (= program, used to group the test), shell command, split.
    Every job does a FIXED amount of work, so a normal run and a power-saver run of
    the same job can be compared."""
    jobs = []
    has = shutil.which

    def add(name, family, cmd, split="train"):
        jobs.append({"name": name, "family": family, "cmd": cmd, "split": split})

    def rep(cmd, n):
        # run the same command n times in a row, like converting a folder of files.
        # This is how we make short programs last long enough (> 10 s).
        return cmd if n == 1 else f"for i in $(seq {n}); do {cmd}; done"

    R, X, E, A = rnd, txt, ENG, APPS

    # ---- compression: (name, program, command, how many times)
    compress = [
        ("gzip_l1_random", "gzip", f"gzip -1 -c {R} > /dev/null", 3),
        ("gzip_l9_random", "gzip", f"gzip -9 -c {R} > /dev/null", 3),
        ("gzip_l1_text", "gzip", f"gzip -1 -c {X} > /dev/null", 8),
        ("gzip_l6_text", "gzip", f"gzip -6 -c {X} > /dev/null", 2),
        ("gzip_l9_text", "gzip", f"gzip -9 -c {X} > /dev/null", 1),
        ("bzip2_l9_random", "bzip2", f"bzip2 -9 -c {R} > /dev/null", 1),
        ("bzip2_l9_text", "bzip2", f"bzip2 -9 -c {X} > /dev/null", 1),
        ("xz_l1_T1_random", "xz", f"xz -1 -T1 -c {R} > /dev/null", 1),
        ("xz_l1_T0_random", "xz", f"xz -1 -T0 -c {R} > /dev/null", 1),
        ("xz_l6_T1_random", "xz", f"xz -6 -T1 -c {R} > /dev/null", 1),
        ("xz_l6_T0_random", "xz", f"xz -6 -T0 -c {R} > /dev/null", 1),
        ("xz_l1_T1_text", "xz", f"xz -1 -T1 -c {X} > /dev/null", 2),
        ("xz_l1_T0_text", "xz", f"xz -1 -T0 -c {X} > /dev/null", 4),
        ("xz_l3_T0_text", "xz", f"xz -3 -T0 -c {X} > /dev/null", 2),
        ("xz_l6_T0_text", "xz", f"xz -6 -T0 -c {X} > /dev/null", 1),
        ("zstd_l3_text", "zstd", f"zstd -3 -q -c {X} > /dev/null", 20),
        ("zstd_l9_text", "zstd", f"zstd -9 -q -c {X} > /dev/null", 3),
        ("zstd_l15_text", "zstd", f"zstd -15 -q -c {X} > /dev/null", 1),
        ("zstd_l19_random", "zstd", f"zstd -19 -q -c {R} > /dev/null", 1),
        ("lz4_l1_text_v2", "lz4", f"lz4 -1 -q -c {X} > /dev/null", 160),     # v2 = more repeats than our first try
        ("lz4_l12_text", "lz4", f"lz4 -12 -q -c {X} > /dev/null", 3),
        ("brotli_q5_text", "brotli", f"brotli -q 5 -c {X} > /dev/null", 4),
    ]
    for name, family, cmd, n in compress:
        if has(cmd.split()[0]):
            add(name, family, rep(cmd, n))
    if has("brotli"):
        add("brotli_q11_text", "brotli", f"head -c 24M {X} | brotli -q 11 -c > /dev/null")   # q11 is super slow
    if has("pigz"):
        add("pigz_l6_text", "pigz", rep(f"pigz -6 -c {X} > /dev/null", 6))
        add("pigz_l9_random", "pigz", rep(f"pigz -9 -c {R} > /dev/null", 8))

    # ---- simple command-line tools
    add("sha256_x100_text", "hash", rep(f"sha256sum {X} > /dev/null", 100))
    add("sort_x12_text", "sort", rep(f"sort {X} > /dev/null", 12))
    if has("rg"):
        add("ripgrep_literal", "ripgrep", rep(f"rg -c energy {X} > /dev/null", 60))
        add("ripgrep_regex_v2", "ripgrep", rep(f"rg -c '(power|energy) [a-z]+ (cpu|cache)' {X} > /dev/null", 70))

    # ---- numbers in Python (numpy = all cores, plain python = one core)
    for n, k in ((1500, 400), (3000, 60), (5000, 15)):
        add(f"numpy_matmul_{n}", "numpy",
            f"python3 -c \"import numpy as np; a=np.random.rand({n},{n}); s=sum((a@a)[0,0] for _ in range({k}))\"")
    for n in (300_000_000, 600_000_000):
        add(f"python_loop_{n}", "python_loop", f"python3 -c \"sum(i*i for i in range({n}))\"")
    add("sklearn_random_forest", "sklearn", f"python3 {A}/sklearn_bench.py rf 100000")
    add("sklearn_gradient_boosting", "sklearn", f"python3 {A}/sklearn_bench.py gb 40000")
    add("sqlite_small_many_queries", "sqlite", f"python3 {A}/sqlite_bench.py 1000000 40 /tmp/bench1.db")
    add("sqlite_big_few_queries", "sqlite", f"python3 {A}/sqlite_bench.py 3000000 8 /tmp/bench2.db")
    add("pandas_groupby", "pandas", f"python3 {A}/pandas_bench.py groupby 10000000")
    add("pandas_merge_sort", "pandas", f"python3 {A}/pandas_bench.py merge 10000000")
    # these two change behaviour after the start on purpose (like gmsh does by itself)
    add("phases_load_then_compute", "python_phases", f"python3 {A}/phases_bench.py load_then_compute {X} 80")
    add("phases_compute_then_load", "python_phases", f"python3 {A}/phases_bench.py compute_then_load {X} 80")

    # ---- video (synthetic 1080p test video with noise, no input file needed)
    if has("ffmpeg"):
        src = "ffmpeg -nostdin -loglevel error -f lavfi -i testsrc2=size=1920x1080:rate=30 -vf noise=alls=20:allf=t"
        for preset, secs in (("veryfast", 30), ("medium", 10), ("slow", 5)):
            add(f"ffmpeg_x264_{preset}", "video", f"{src} -t {secs} -c:v libx264 -preset {preset} -f null -")
        for preset, secs in (("fast", 20), ("medium", 10)):
            add(f"x265_{preset}", "x265",
                f"{src} -t {secs} -c:v libx265 -preset {preset} -x265-params log-level=error -f null -")

        # Real-time jobs: -re plays the input at normal speed, so the job always takes
        # 45 s whatever the mode. It's still the same work (45 s of video/audio), the CPU
        # just has to work more or less hard to keep up.
        live = "ffmpeg -nostdin -loglevel error -re -f lavfi"
        add("ffmpeg_realtime_720p", "video_realtime",
            f"{live} -i testsrc2=size=1280x720:rate=30 -t 45 -c:v libx264 -preset veryfast -f null -")
        add("ffmpeg_realtime_1080p", "video_realtime",
            f"{live} -i testsrc2=size=1920x1080:rate=30 -t 45 -c:v libx264 -preset veryfast -f null -")
        audio = f"{live} -i anoisesrc=c=pink:r=48000 -t 45 -ac 2"
        add("audio_realtime_opus_v2", "audio_realtime", f"{audio} -c:a libopus -b:a 128k -f null -")
        add("audio_realtime_aac_v2", "audio_realtime", f"{audio} -c:a aac -b:a 192k -f null -")
        for size, rate in (("640x480", "1M"), ("1280x720", "2M")):
            add(f"videocall_realtime_{size.split('x')[1]}p_v2", "videocall_realtime",
                f"{live} -i testsrc2=size={size}:rate=30 -t 45 "
                f"-c:v libvpx -deadline realtime -cpu-used 8 -b:v {rate} -f null -")

    # ---- building code and git
    if has("make") and has("gcc"):
        for j, times in (("1", 1), ("2", 1), ("$(nproc)", 3)):
            jname = "all" if j.startswith("$") else j
            add(f"make_gcc_j{jname}", "make_gcc",
                rep(f"make -s -C {A}/cproject clean && make -s -j{j} -C {A}/cproject", times))
    if has("git"):
        add("git_repack", "git", f"git -C {A}/repo repack -a -d -f -q --depth=20 --window=50")
        add("git_clone", "git", rep(f"rm -rf /tmp/clone && git clone -q --no-local {A}/repo /tmp/clone", 20)
            + "; rm -rf /tmp/clone")

    # ---- engineering software (we're EE/CE students, so we wanted some of our own tools)
    if has("ngspice"):            # circuit simulation
        for n, t in ((51, 6), (101, 3), (201, 3)):
            add(f"ngspice_ring{n}_{t}us", "ngspice",
                f"(cat {E}/ring{n}.cir; printf '.ic v(n0)=0\\n.control\\ntran 10p {t}u uic\\nquit\\n.endc\\n.end\\n') "
                f"> {E}/run_{n}.cir && ngspice -b {E}/run_{n}.cir > /dev/null")
    if has("iverilog"):           # digital simulation (interpreted)
        for taps, cycles in ((16, 1_200_000), (32, 700_000), (64, 400_000)):
            add(f"iverilog_fir{taps}", "iverilog",
                f"iverilog -DTAPS={taps} -DCYCLES={cycles} -o {E}/sim{taps} {E}/fir_tb.v && vvp {E}/sim{taps} > /dev/null")
    if has("verilator"):          # same FIR, but compiled to C++ first (build phase, then simulation)
        for taps, cycles in ((16, 200_000_000), (64, 80_000_000)):
            out = f"/tmp/vl{taps}"
            add(f"verilator_fir{taps}_v2", "verilator",
                f"rm -rf {out} && verilator --binary --timing -Wno-fatal -Wno-lint -Wno-style -DTAPS={taps} "
                f"-DCYCLES={cycles} --top-module tb -Mdir {out} {E}/fir_tb.v > /dev/null "
                f"&& {out}/Vtb > /dev/null && rm -rf {out}")
    if has("yosys"):              # logic synthesis
        for n in (16, 32, 48):
            add(f"yosys_mac{n}", "yosys", f"yosys -q -p 'read_verilog {E}/mac{n}.v; synth -top top; stat' > /dev/null")
    if has("octave"):             # MATLAB-style scripts
        oct = "octave --no-gui --quiet --eval"
        add("octave_fft_filter", "octave", f"{oct} \"x=randn(2^20,1); for k=1:600, y=ifft(fft(x).*fft(x)); end\"")
        add("octave_ode45_lorenz", "octave",
            f"{oct} \"[t,y]=ode45(@(t,y)[10*(y(2)-y(1)); y(1)*(28-y(3))-y(2); y(1)*y(2)-8/3*y(3)],"
            f"[0 500],[1 1 1],odeset('RelTol',1e-8,'AbsTol',1e-10));\"")
        add("octave_sparse_solve", "octave",
            f"{oct} \"n=700; e=ones(n,1); T=spdiags([-e 2*e -e],-1:1,n,n); "
            f"A=kron(speye(n),T)+kron(T,speye(n)); b=ones(n^2,1); for k=1:12, x=A\\\\b; end\"")
    if has("gmsh"):               # 3D meshing (mechanical)
        for size in ("0.035", "0.03", "0.025"):
            add(f"gmsh_mesh_{size}", "gmsh",
                f"gmsh -3 {E}/part.geo -clmax {size} -o {E}/part.msh > /dev/null && rm -f {E}/part.msh")

    # ---- documents, OCR, graphs
    if has("gs"):
        pdf = f"{A}/doc.pdf"
        add("gs_png_r200_v2", "ghostscript", rep(f"gs -q -dNOPAUSE -dBATCH -sDEVICE=png16m -r200 -o /dev/null {pdf}", 10))
        add("gs_raw_r600_threads_v2", "ghostscript",
            rep(f"gs -q -dNOPAUSE -dBATCH -sDEVICE=ppmraw -r600 -dNumRenderingThreads=$(nproc) "
                f"-dBandHeight=200 -o /dev/null {pdf}", 40))
        if has("tesseract"):
            add("tesseract_1thread", "tesseract",
                f"for f in {A}/ocr/p0[1-8].png; do OMP_THREAD_LIMIT=1 tesseract $f stdout > /dev/null 2>&1; done")
            add("tesseract_parallel", "tesseract",
                f"ls {A}/ocr/*.png | xargs -P $(nproc) -I{{}} sh -c 'OMP_THREAD_LIMIT=1 tesseract {{}} stdout > /dev/null 2>&1'")
    if has("dot"):
        add("graphviz_dot_v2", "graphviz", rep(f"dot -Tsvg {A}/dag.dot > /dev/null", 20))
        add("graphviz_neato_v2", "graphviz", rep(f"neato -Tsvg {A}/net.dot > /dev/null", 100))

    # ---- stress-ng: controlled load (1/2/4/all cores at 25-100%), so the model also sees
    # light and medium loads and not only programs that keep the CPU 100% busy.
    # We give it a set number of operations (not a time like "--timeout 45s"), otherwise
    # in power-saver mode it would just do less work in the same time.
    # The speed is measured once at the start (in normal mode) so both modes get exactly
    # the same amount of work.
    # Careful: --cpu-ops is the total for ALL workers, not per worker, so the multi-core
    # ones finish faster. Still a fixed amount of work, so that's fine.
    if has("stress-ng") and stress_ops_per_s:
        for cores, load in ((1, 50), (1, 100), (2, 50), (2, 100), (4, 75), (0, 25), (0, 50), (0, 100)):
            ops = int(stress_ops_per_s * 40 * load / 100)        # ~40 s on one core at full speed
            add(f"stress_ops_cpu{'all' if cores == 0 else cores}_load{load}", "stress_ops",
                f"stress-ng --cpu {cores} --cpu-load {load} --cpu-ops {ops} --quiet")

    # ---- final-exam apps: never used for training, saved in the *_test files
    sevenzip = has("7zz") or has("7z")
    if sevenzip:
        add("7zip_compress", "7zip", rep(f"rm -f /tmp/test.7z; {sevenzip} a -mx=3 -mmt=on -bso0 -bsp0 "
                                         f"/tmp/test.7z {X} {A}/docs", 10) + "; rm -f /tmp/test.7z", split="test")
    if IMAGEMAGICK:
        add("imagemagick_resize", "imagemagick",
            f"rm -rf /tmp/resized && mkdir -p /tmp/resized && for f in {A}/photos/*.jpg; do "
            f"{IMAGEMAGICK} \"$f\" -resize 50% -sharpen 0x1 -quality 85 /tmp/resized/$(basename \"$f\"); done "
            f"&& rm -rf /tmp/resized", split="test")
    if has("blender"):
        add("blender_render", "blender",
            "blender -b --factory-startup --python-expr \"import bpy; s=bpy.context.scene; "
            "s.render.engine='CYCLES'; s.cycles.device='CPU'; s.cycles.samples=768; s.cycles.use_denoising=False; "
            "s.render.resolution_x=1920; s.render.resolution_y=1080; bpy.ops.render.render(write_still=False)\" "
            "> /dev/null", split="test")
    if has("soffice"):
        add("libreoffice_to_pdf", "libreoffice",
            rep(f"rm -rf /tmp/pdfs && soffice --headless --convert-to pdf --outdir /tmp/pdfs {A}/docs/*.txt > /dev/null", 4)
            + "; rm -rf /tmp/pdfs", split="test")
    if has("mpv"):
        add("mpv_play_video", "mpv", f"mpv --no-config --really-quiet --vo=null --ao=null {A}/video.mp4", split="test")
    return jobs


# =================================================================== measuring
def find_rapl_domains():
    """RAPL energy counters, e.g. {'package-0': '/sys/class/powercap/intel-rapl:0', 'psys': ...}"""
    domains = {}
    for d in sorted(glob.glob("/sys/class/powercap/intel-rapl:*")):
        try:
            name = open(f"{d}/name").read().strip()
            open(f"{d}/energy_uj").read()
        except OSError:
            continue
        if name in domains:                     # e.g. two CPU sockets
            name = f"{name}_{d.split(':', 1)[1]}"
        domains[name] = d
    return domains


def read_rapl(domains):
    out = {}
    for name, d in domains.items():
        energy = int(open(f"{d}/energy_uj").read())
        max_range = int(open(f"{d}/max_energy_range_uj").read())
        out[name] = (energy, max_range)
    return out


def rapl_joules(start, end):
    out = {}
    for name, (e0, max_range) in start.items():
        diff = end[name][0] - e0
        if diff < 0:                            # the counter wrapped around
            diff += max_range
        out[name] = diff / 1e6
    return out


def package_joules(j):
    # Only the CPU package. psys already includes the package, so adding it would
    # count the same energy twice (an older version of our script did that...)
    return sum(v for k, v in j.items() if k.startswith("package"))


def battery_info():
    for b in glob.glob("/sys/class/power_supply/BAT*"):
        try:
            return open(f"{b}/status").read().strip(), int(open(f"{b}/capacity").read())
        except OSError:
            pass
    return "unknown", -1


def cpu_temp():
    zones = glob.glob("/sys/class/thermal/thermal_zone*")
    for z in zones:                             # the CPU package sensor if there is one
        try:
            if open(f"{z}/type").read().strip() == "x86_pkg_temp":
                return int(open(f"{z}/temp").read()) / 1000
        except OSError:
            pass
    for z in zones:
        try:
            return int(open(f"{z}/temp").read()) / 1000
        except OSError:
            pass
    return None


def power_profile():
    try:
        return subprocess.run(["powerprofilesctl", "get"], capture_output=True, text=True,
                              timeout=5).stdout.strip() or None
    except Exception:
        return None


def set_power_profile(name):
    subprocess.run(["powerprofilesctl", "set", name], check=True)
    time.sleep(2)
    if power_profile() != name:
        sys.exit(f"Could not switch the power profile to '{name}'.")


def machine_info():
    model = "unknown"
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                model = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    return {"machine": os.uname().nodename, "cpu_model": model, "logical_cpus": os.cpu_count()}


def measure_idle(domains, seconds=5):
    """Idle package power and background CPU use, right before a run."""
    psutil.cpu_percent(None)
    e0, t0 = read_rapl(domains), time.monotonic()
    time.sleep(seconds)
    e1, t1 = read_rapl(domains), time.monotonic()
    return package_joules(rapl_joules(e0, e1)) / (t1 - t0), psutil.cpu_percent(None)


def perf_freq_mhz(cycles, task_clock_ms):
    # average clock while the job was running = cycles / CPU time (not diluted by idle cores)
    if cycles is None or not task_clock_ms:
        return None
    return cycles / (task_clock_ms * 1000)


def parse_perf(path, window):
    """Read `perf stat -I 1000 -x,` output. Lines look like
    1.001234,123456789,,cycles,1000000000,100.00,,   (time, value, unit, event, run time, % counted)
    Returns the total of each event over the window, its value for each second,
    and the lowest '% counted' (below 100 means perf had to share counters)."""
    n_sec = int(round(window))
    per_sec = {e: [0.0] * n_sec for e in PERF_EVENTS}
    seen, min_pct = set(), 100.0
    with open(path) as f:
        for line in f:
            p = line.strip().split(",")
            if line.startswith("#") or len(p) < 6:
                continue
            try:
                t, value = float(p[0]), float(p[1])
            except ValueError:                  # "<not counted>" / "<not supported>"
                continue
            event = p[3].split("/")[-2] if "/" in p[3] else p[3]     # hybrid CPUs: cpu_core/cycles/
            event = event.split(":")[0]
            sec = int(round(t))
            if event in per_sec and 1 <= sec <= n_sec:
                per_sec[event][sec - 1] += value
                seen.add(event)
                try:
                    min_pct = min(min_pct, float(p[5]))
                except ValueError:
                    pass
    totals = {e: (sum(per_sec[e]) if e in seen else None) for e in PERF_EVENTS}
    per_sec = {e: (per_sec[e] if e in seen else [None] * n_sec) for e in PERF_EVENTS}
    return totals, per_sec, min_pct


def sample_processes(parent, acc):
    """Add one sample of all the job's processes (I/O, memory, threads, context switches)."""
    try:
        procs = parent.children(recursive=True)
    except psutil.NoSuchProcess:
        return
    rss = threads = 0
    for c in procs:
        try:
            with c.oneshot():
                io, ctx = c.io_counters(), c.num_ctx_switches()
                rss += c.memory_info().rss
                threads += c.num_threads()
            for key, val in (("read_chars", io.read_chars), ("write_chars", io.write_chars),
                             ("read_bytes", io.read_bytes), ("write_bytes", io.write_bytes),
                             ("read_count", io.read_count), ("write_count", io.write_count),
                             ("ctx_vol", ctx.voluntary), ("ctx_invol", ctx.involuntary)):
                acc[key][c.pid] = max(acc[key].get(c.pid, 0), val)     # counters only go up
        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
            pass
    acc["rss_max"] = max(acc["rss_max"], rss)
    acc["threads_max"] = max(acc["threads_max"], threads)
    acc["procs_max"] = max(acc["procs_max"], len(procs))


def run_job(job, domains):
    """Run one job and return its CSV row (without the tags)."""
    perf_out = tempfile.NamedTemporaryFile(suffix=".csv", delete=False).name
    cmd = ["perf", "stat", "-I", "1000", "-x,", "-e", ",".join(PERF_EVENTS), "-o", perf_out,
           "--", "bash", "-c", job["cmd"]]
    acc = {k: {} for k in ("read_chars", "write_chars", "read_bytes", "write_bytes",
                           "read_count", "write_count", "ctx_vol", "ctx_invol")}
    acc.update(rss_max=0, threads_max=0, procs_max=0)

    psutil.cpu_percent(None)
    e_start, t_start = read_rapl(domains), time.monotonic()
    # stdin=DEVNULL: ffmpeg reads the keyboard by default and quit right away in our
    # first try. start_new_session: lets us kill the whole job if it gets stuck.
    proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                            stderr=subprocess.PIPE, start_new_session=True)
    parent = psutil.Process(proc.pid)

    # first 5 seconds: sample the job's processes 4 times per second
    while time.monotonic() - t_start < WINDOW_S and proc.poll() is None:
        sample_processes(parent, acc)
        time.sleep(0.25)
    e_window, t_window = read_rapl(domains), time.monotonic()
    sys_cpu = psutil.cpu_percent(None)

    # rest of the run
    try:
        _, err = proc.communicate(timeout=JOB_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        _, err = proc.communicate()
        print("   job took too long, killed")
    e_end, t_end = read_rapl(domains), time.monotonic()

    duration = t_end - t_start
    totals, per_sec, min_pct = parse_perf(perf_out, WINDOW_S)
    os.remove(perf_out)

    tc = totals["task-clock"]                   # CPU time in ms
    row = {
        "exit_code": proc.returncode,
        "cpu_util": tc / (WINDOW_S * 1000) if tc is not None else None,   # 1.0 = one core busy
        "system_cpu_pct": sys_cpu,
        "cpu_freq_mhz": perf_freq_mhz(totals["cycles"], tc),
        "perf_min_counted_pct": min_pct,
        "mem_rss_max_mb": acc["rss_max"] / 2**20,
        "threads_max": acc["threads_max"],
        "procs_max": acc["procs_max"],
        "io_read_chars": sum(acc["read_chars"].values()),
        "io_write_chars": sum(acc["write_chars"].values()),
        "io_read_disk_bytes": sum(acc["read_bytes"].values()),
        "io_write_disk_bytes": sum(acc["write_bytes"].values()),
        "io_read_calls": sum(acc["read_count"].values()),
        "io_write_calls": sum(acc["write_count"].values()),
        "ctx_voluntary": sum(acc["ctx_vol"].values()),
        "ctx_involuntary": sum(acc["ctx_invol"].values()),
    }
    for e in PERF_EVENTS:
        row[col(e)] = totals[e]
        for i, v in enumerate(per_sec[e], 1):
            row[f"{col(e)}_s{i}"] = v
    for i, (c, t) in enumerate(zip(per_sec["cycles"], per_sec["task-clock"]), 1):
        row[f"cpu_freq_mhz_s{i}"] = perf_freq_mhz(c, t)

    # energy of the whole run (-> outputs later) and of the first 5 s (only for comparison)
    run_j, win_j = rapl_joules(e_start, e_end), rapl_joules(e_start, e_window)
    row["duration_s"] = duration
    row["energy_j"] = package_joules(run_j)
    row["avg_power_w"] = row["energy_j"] / duration
    row["window_power_w"] = package_joules(win_j) / (t_window - t_start)
    for name in domains:
        row[f"rapl_{name}_avg_w"] = run_j[name] / duration
    if proc.returncode != 0:
        print("   error:", err.decode(errors="ignore").strip()[:300])
    return row


def measure_stress_speed():
    """stress-ng bogo-ops per second for one worker (run once, in normal mode)."""
    r = subprocess.run(["stress-ng", "--cpu", "1", "--timeout", "10s", "--metrics-brief"],
                       capture_output=True, text=True)
    out = r.stdout + r.stderr
    for line in out.splitlines():
        p = line.split()
        if "cpu" in p:
            i = p.index("cpu")
            try:
                return float(p[i + 5])          # "bogo ops/s (real time)" column
            except (IndexError, ValueError):
                continue
    return None


# =================================================================== CSV
def make_columns(domains):
    tags = ["run_id", "timestamp", "machine", "cpu_model", "logical_cpus", "split", "workload", "family",
            "repeat", "battery_status", "battery_pct", "power_profile", "cpu_temp_c", "cpu_temp_after_c",
            "idle_power_w", "background_cpu_pct", "exit_code"]
    feats = ["cpu_util", "system_cpu_pct", "cpu_freq_mhz", "perf_min_counted_pct", "mem_rss_max_mb",
             "threads_max", "procs_max", "io_read_chars", "io_write_chars", "io_read_disk_bytes",
             "io_write_disk_bytes", "io_read_calls", "io_write_calls", "ctx_voluntary", "ctx_involuntary"]
    feats += [col(e) for e in PERF_EVENTS]
    feats += [f"{col(e)}_s{i}" for e in PERF_EVENTS for i in range(1, WINDOW_S + 1)]
    feats += [f"cpu_freq_mhz_s{i}" for i in range(1, WINDOW_S + 1)]
    after = ["duration_s", "energy_j", "avg_power_w", "window_power_w"] + [f"rapl_{n}_avg_w" for n in domains]
    return tags + feats + after


def open_csv(path, columns):
    """Append to the CSV (header only if the file is new). Refuses to mix with an older format."""
    new = not os.path.exists(path) or os.path.getsize(path) == 0
    if not new:
        with open(path) as f:
            if next(csv.reader(f), None) != columns:
                sys.exit(f"{path} has different columns. Rename it or pick another --out-dir.")
    f = open(path, "a", newline="")
    w = csv.DictWriter(f, fieldnames=columns)
    if new:
        w.writeheader()
        f.flush()
    return f, w


# =================================================================== main
def main():
    ap = argparse.ArgumentParser(description="Collect Dataset A (normal + power-saver mode)")
    ap.add_argument("--modes", default="normal,power-saver", help="normal, power-saver or both (default)")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--only", default=None, help="comma-separated job names or programs")
    ap.add_argument("--out-dir", default=".")
    ap.add_argument("--list", action="store_true", help="only print the jobs")
    args = ap.parse_args()

    modes = [m.strip() for m in args.modes.split(",")]
    for m in modes:
        if m not in MODES:
            sys.exit(f"Unknown mode '{m}' (use normal and/or power-saver)")

    rnd, txt = make_base_files()
    make_engineering_files()
    make_app_files(txt)

    if args.list:
        jobs = build_jobs(rnd, txt, stress_ops_per_s=1000)       # dummy speed, just to show them
        for j in jobs:
            print(f"{j['split']:5} {j['family']:18} {j['name']:28} {j['cmd'][:70]}")
        print(f"\n{len(jobs)} jobs, {len({j['family'] for j in jobs})} programs")
        return

    if os.geteuid() != 0:
        sys.exit("Run with sudo (RAPL and perf need root).")
    if not shutil.which("perf"):
        sys.exit("perf not found: sudo apt install linux-tools-common linux-tools-$(uname -r)")
    if not shutil.which("powerprofilesctl"):
        sys.exit("powerprofilesctl not found (needed to switch between normal and power-saver mode).")
    domains = find_rapl_domains()
    if not any(n.startswith("package") for n in domains):
        sys.exit("No RAPL package counter found in /sys/class/powercap.")
    if battery_info()[0] == "Discharging":
        sys.exit("The laptop is on battery. Plug the charger in (all our data is plugged in).")

    machine = machine_info()
    print(f"Machine: {machine['machine']} | {machine['cpu_model']} | RAPL: {', '.join(domains)}")

    # stress-ng speed: measured once, in normal mode, and used for both modes
    stress_speed = None
    if shutil.which("stress-ng"):
        set_power_profile("balanced")
        stress_speed = measure_stress_speed()
        print(f"stress-ng speed: {stress_speed} bogo-ops/s per worker")

    jobs = build_jobs(rnd, txt, stress_speed)
    if args.only:
        keep = set(args.only.split(","))
        jobs = [j for j in jobs if j["name"] in keep or j["family"] in keep]
    columns = make_columns(domains)
    os.makedirs(args.out_dir, exist_ok=True)

    try:
        for mode in modes:
            profile = MODES[mode]
            set_power_profile(profile)
            base = os.path.join(args.out_dir, OUT_NAMES[mode])
            f_train, w_train = open_csv(base + ".csv", columns)
            f_test, w_test = open_csv(base + "_test.csv", columns)

            runs = [(j, r) for j in jobs for r in range(args.repeats)]
            random.Random(SEED).shuffle(runs)       # random order, same in both modes
            print(f"\n=== {mode} mode ({profile}): {len(runs)} runs ===")
            for i, (job, rep_no) in enumerate(runs, 1):
                if power_profile() != profile:      # something switched it back, put it back
                    print("   profile changed, setting it back to", profile)
                    set_power_profile(profile)
                time.sleep(COOLDOWN_S - 5)
                idle_w, bg_cpu = measure_idle(domains, 5)
                temp = cpu_temp()
                status, pct = battery_info()

                print(f"[{i}/{len(runs)}] {job['name']} (repeat {rep_no})", flush=True)
                row = run_job(job, domains)
                row.update(machine)
                row.update({
                    "run_id": f"{datetime.now():%Y%m%d%H%M%S}_{mode}_{i}",
                    "timestamp": datetime.now().isoformat(timespec="seconds"),
                    "split": job["split"], "workload": job["name"], "family": job["family"], "repeat": rep_no,
                    "battery_status": status, "battery_pct": pct, "power_profile": power_profile(),
                    "cpu_temp_c": temp, "cpu_temp_after_c": cpu_temp(),
                    "idle_power_w": idle_w, "background_cpu_pct": bg_cpu,
                })
                f, w = (f_test, w_test) if job["split"] == "test" else (f_train, w_train)
                w.writerow(row)
                f.flush()                           # saved right away
                print(f"   {row['duration_s']:.1f} s, {row['avg_power_w']:.2f} W")
                if row["duration_s"] < 10:
                    print("   warning: shorter than 10 s, this run won't be usable")
            f_train.close()
            f_test.close()
    except KeyboardInterrupt:
        print("\nStopped. Everything collected so far is saved.")
    finally:
        set_power_profile("balanced")               # always leave the laptop as we found it
    print("Done.")


if __name__ == "__main__":
    main()
