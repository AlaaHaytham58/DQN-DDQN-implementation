@echo off
REM ------------------------------------------------------------------
REM  Uploads the offline W&B runs in wandb\ (the MountainCar-v0 runs)
REM  to the team project alaa-abdelaziz04-cairo-university/CMPS458-A3-DQN.
REM  Double-click AFTER run_mountaincar.bat has printed "ALL DONE".
REM  When asked, paste YOUR API key (Forge: avatar > User settings > API keys).
REM  The key is typed by you and stored only on this laptop.
REM ------------------------------------------------------------------
cd /d "%~dp0"
py -m wandb login --relogin
REM cmd does not expand * by itself, so loop over the run folders one by one
for /d %%R in (wandb\offline-run-*) do py -m wandb sync --entity alaa-abdelaziz04-cairo-university --project CMPS458-A3-DQN "%%R"
echo.
echo Done. Refresh the CMPS458-A3-DQN project page: it should now show 36 runs.
pause
