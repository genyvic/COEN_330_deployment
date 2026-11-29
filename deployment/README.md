# Power-saver check

Ubuntu's power-saver mode slows the CPU down to save energy. Whether that's worth it
depends on the program. Our model predicts, from the first 5 seconds of a job, how much
energy power-saver mode would save and how much longer the job would take, then gives
one of three answers:

| Answer | When |
|---|---|
| Worth it | saves at least 5 % energy, and the job is at most 15 % slower |
| Worth it if you're not in a hurry | saves at least 5 % energy, but the job is 15 to 100 % slower |
| Not worth it | saves less than 5 %, or the job takes more than twice as long |

There are two ways to try it: the website (examples) and the desktop app (your own programs).

## Website

https://testcoen330deployment.streamlit.app

Pick one of 5 programs we measured but kept out of training, and compare the prediction
with what really happened. To run it on your computer: `pip install -r requirements.txt`,
then `streamlit run app.py`.

## Desktop app (Windows and Linux)

You need [Python 3](https://www.python.org/downloads/). Then, from the top folder of this repo:

- **Windows:** double-click `run_windows.bat`
- **Linux:** run `./run_linux.sh` (on Ubuntu you may first need `sudo apt install python3-tk python3-venv`)

The first start installs the libraries it needs (1 to 2 minutes). Then leave the window
open and use your computer normally. When an app starts working hard (a render, an
export, a big compression...), the app measures the CPU for 5 seconds and shows the
answer, with a small note in the corner of the screen. You can also click **Measure now**.

How it works:

1. **Spotting a job** (`measure.py`, `detect_cpu_spike`): every half second it checks how
   much CPU each app uses. An app above 80 % of one core for 1 second counts as a job.
   System programs (Windows Defender, updates, the desktop itself) are ignored, and the
   same app isn't measured again for 2 minutes.
2. **Measuring** (`get_feature_values`): the CPU speed of each core, once per second for 5
   seconds, weighted by how busy each core is. That's the same thing as the CPU speed in
   our dataset (cycles divided by CPU time).
   - Windows reads it from the same counters as Task Manager (`measure_windows.py`).
   - Linux reads it from `/sys/devices/system/cpu/cpu*/cpufreq/` (`measure_linux.py`).
3. **Predicting** (`model.py`): our Random Forest, trained on the CPU speed only. On the
   15 test runs it gets 13 right answers, the same as the full model with all 23 inputs.

The app doesn't need admin rights. If it closes right away, run
`deployment\.venv\Scripts\python desktop_app.py` (Windows) to see the error.

## Files

| File | What it is |
|---|---|
| `desktop_app.py` | The app window |
| `measure.py` | Spotting a job and measuring the CPU speed (same on both systems) |
| `measure_windows.py`, `measure_linux.py` | Reading each core's speed on that system |
| `model.py` | The model and the 3 answers (full model for the website, CPU-speed model for the app) |
| `app.py` | The website |
| `features.py` | Turns raw measurements into the 23 inputs, like our preprocessing notebook |
| `rf_model.joblib`, `dataset_B_final.csv` | The trained model and the 252 training runs |
| `examples.csv`, `tests/` | The 15 test runs |
| `verify.py` | Checks the code gives the same results as our report |

## Limits

- **One laptop:** all the data comes from a Dell Inspiron 5502 (Intel i7-1165G7). Other
  computers run at different speeds, so the answer is a rough guide there.
- **It's about Ubuntu:** on Windows, the answer is what Ubuntu's power-saver mode would do,
  not Windows' own power modes.
- **One heavy app at a time:** the app measures the whole CPU, so two heavy apps at once
  get one answer for both.
- **First 5 seconds only**, and a small dataset (32 programs).
- **Virtual machines** usually don't report the CPU speed, so the app can't measure there.
