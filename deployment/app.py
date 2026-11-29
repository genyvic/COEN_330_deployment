"""
app.py - the website (Streamlit).

Run it on your computer:  streamlit run app.py
Online at:                https://testcoen330deployment.streamlit.app
"""
import os

import pandas as pd
import streamlit as st

import model as m
from features import FEATURES

DOWNLOAD_URL = "https://github.com/genyvic/COEN_330_deployment/archive/refs/heads/desktop-app.zip"

PROGRAMS = {
    "blender_render": "Blender, rendering a 3D scene",
    "7zip_compress": "7-Zip, compressing files",
    "imagemagick_resize": "ImageMagick, resizing photos",
    "libreoffice_to_pdf": "LibreOffice, converting documents to PDF",
    "mpv_play_video": "mpv, playing a video",
}

st.set_page_config(page_title="Is power-saver mode worth it?", layout="centered")


@st.cache_resource
def get_model():
    return m.load_model()


@st.cache_data
def get_examples():
    return pd.read_csv(os.path.join(m.HERE, "examples.csv"))


def answer_box(title, energy, time):
    """One column: the answer in color, with the two numbers under it."""
    answer, _, _ = m.verdict(energy, time)
    st.caption(title)
    color = {"Worth it": "green", "Not worth it": "red"}.get(answer, "orange")
    st.markdown(f"#### :{color}[{answer}]")
    st.write(f"Energy saved: **{energy:.1f} %**  \nExtra time: **{time:+.1f} %**")


st.title("Is power-saver mode worth it?")
st.write("Ubuntu's power-saver mode slows the CPU down to save energy. Whether that's a good "
         "deal depends on the program. Our model looks at the first 5 seconds of a program "
         "and predicts how much energy you'd save and how much longer it would take.")

tab_examples, tab_app, tab_about = st.tabs(["Examples", "Get the app", "About"])

with tab_examples:
    st.write("We measured these programs on our laptop but kept them out of training, "
             "so you can see how close the prediction gets to what really happened.")
    examples = get_examples()
    program = st.selectbox("Program", list(PROGRAMS), format_func=PROGRAMS.get)
    run = st.radio("Run", [1, 2, 3], horizontal=True)
    row = examples[(examples["workload"] == program) & (examples["run"] == run)].iloc[0]

    energy, time = m.predict(get_model(), {k: float(row[k]) for k in FEATURES})
    left, right = st.columns(2)
    with left:
        answer_box("Our prediction", energy, time)
    with right:
        answer_box("What really happened", row["energy_saved_pct"], row["extra_time_pct"])
    st.caption(f"CPU speed during the first 5 seconds: {row['cpu_freq_mhz_mean']:,.0f} MHz")

with tab_app:
    st.write("The desktop app does the same thing on your own computer (Windows or Linux). "
             "Leave it open and use your apps normally: when one starts working hard, like a "
             "render, an export or a big compression, it measures it for 5 seconds and tells "
             "you if power-saver mode is worth it.")
    st.markdown(f"""
1. [Download the app]({DOWNLOAD_URL}) and unzip it.
2. Start it:
    - **Windows:** double-click `run_windows.bat`
    - **Linux:** run `./run_linux.sh` in a terminal
3. The first start installs what it needs (1 to 2 minutes). You need
   [Python 3](https://www.python.org/downloads/) installed.
""")
    st.caption("The app only reads the CPU speed, so it works without admin rights. It's most "
               "accurate when one heavy app runs at a time. Most virtual machines don't report "
               "the CPU speed, so it won't work there.")

with tab_about:
    st.markdown(f"""
**The model.** A Random Forest trained on 252 runs of 32 programs, all measured on one laptop
(Dell Inspiron 5502, Intel i7-1165G7, Ubuntu, plugged in). On programs it had never seen, it's
off by about {m.TEST_MAE_ENERGY} points for energy and {m.TEST_MAE_TIME} points for time.
The desktop app uses a lighter version that only needs the CPU speed, which is the input
that matters most.

**The answer.**

| Answer | When |
|---|---|
| Worth it | saves at least {m.ENERGY_MIN} % energy, and the program is at most {m.TIME_FREE} % slower |
| Worth it if you're not in a hurry | saves at least {m.ENERGY_MIN} % energy, but the program is {m.TIME_FREE} to {m.TIME_MAX} % slower |
| Not worth it | saves less than {m.ENERGY_MIN} %, or the program takes more than twice as long |

**Limits.** It learned from one laptop, so it's most reliable on similar hardware. It only
sees the first 5 seconds, and our dataset is small (32 programs).
""")
