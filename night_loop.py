#!/usr/bin/env python3
import subprocess,time,datetime,os
LOG=os.path.expanduser("~/workspace/sqli-1b/NIGHT_LOG.md")
def log(s):
    ts=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=1))).strftime("%Y-%m-%d %H:%M")
    open(LOG,"a").write(f"- {ts} CET — night_loop: {s}\n")
while True:
    now=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=1)))
    if now.hour>=8 and now.day>=25: log("08:00 atteint, arrêt boucle."); break
    r=subprocess.run(["python3",os.path.expanduser("~/workspace/custom-connectors/custom.kaggle/bin/kaggle_kernel.py"),"kernel-push","--slug","azertyqwertyyyyyyy/sqli-1b-train-v07","--title","sqli-1b-train-v07","--code",os.path.expanduser("~/workspace/sqli-1b/variants/v07.py"),"--dataset","azertyqwertyyyyyyy/sqli-1b-dataset-v2","--gpu","--internet","--confirm-private"],capture_output=True,text=True)
    out=(r.stdout+r.stderr)[-500:]
    log(f"retest kernel v07 rc={r.returncode} {out.strip()[:300]}")
    if "too new" not in out and r.returncode==0: log("kernel accepté, arrêt retests."); break
    time.sleep(3600)
