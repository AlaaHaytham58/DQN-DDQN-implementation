@echo off
REM ------------------------------------------------------------------
REM  Runs the remaining 12 experiments (MountainCar-v0: DQN + DDQN
REM  baselines and the 10 DDQN hyperparameter runs) in this folder.
REM  Double-click this file. Results go to results\, models\, videos\
REM  and the log to tonight_log.txt. W&B runs are saved offline in
REM  wandb\ and can be uploaded later with:  py -m wandb sync wandb\offline-run-*
REM ------------------------------------------------------------------
cd /d "%~dp0"
echo Checking Python packages (first time may take a few minutes)...
py -m pip install -q -r requirements.txt
REM log to W&B offline so the runs never stop to ask for a login
set WANDB_MODE=offline
set WANDB_SILENT=true
REM run half as many experiments in parallel as there are CPU cores (2..6)
set /a W=%NUMBER_OF_PROCESSORS%/2
if %W% LSS 2 set W=2
if %W% GTR 6 set W=6
echo Running 12 MountainCar-v0 experiments, %W% at a time...
py run_tonight.py --envs MountainCar-v0 --skip_baselines --workers %W%
echo.
echo ALL DONE - you can close this window.
pause
