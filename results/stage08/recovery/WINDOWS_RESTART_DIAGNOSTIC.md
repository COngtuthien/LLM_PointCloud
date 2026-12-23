# Windows restart diagnostic, 2026-12-13

**Classification: `WINDOWS_RESTART_CAUSE_CONFIRMED`**: Windows Update restarted the machine as a planned restart.

Read-only investigation: event logs, Reliability records, a registry *read* of the Windows Update UX settings, and a text search of project scripts and Claude session logs. Nothing was modified. No administrator rights were used. Time zone: SE Asia Standard Time (UTC+07:00).

## 1. The restart that interrupted the Stage 08 session

| Item | Evidence |
|---|---|
| Initiated | **2026-12-13 12:22:11**: `User32` event **1074** (RecordId 66047) |
| Initiating process | `C:\WINDOWS\uus\AMD64\MoUsoCoreWorker.exe` (Windows Update Orchestrator worker), on behalf of `NT AUTHORITY\SYSTEM` |
| Reason | "Operating System: Service pack (**Planned**)", reason code 0x80020010, shutdown type *restart* |
| Shutdown | `EventLog` 6006 at 12:22:19 (clean), `Kernel-Power` 109 "Power Action Reboot, Reason: Kernel API" at 12:22:22, `Kernel-General` 13 at 12:22:24 |
| Back up | `Kernel-General` 12 / `EventLog` 6005: true time **12:25:59** (`LastBootUpTime`). These events are stamped 05:25:59 because the RTC was read 7 h behind until the time service corrected it at 12:27:09 (`Kernel-General` 1, +25 200 146 ms) |
| Update | **KB5143899** (2026-12 Update, build 26300.10253): install started 06:30:45, `WindowsUpdateClient` 19 "Installation Successful" at 12:27:17, right after the restart |
| Why at noon | Active hours are set to **15:00 to 09:00**. 12:22 falls outside them, which is when Windows Update may restart automatically |
| Unexpected-shutdown markers | **None**: no `Kernel-Power` 41, no `EventLog` 6008, no BugCheck, no WHEA-Logger, no `Display` 4101, no disk/StorPort/Ntfs errors in 7 days; `Kernel-Boot` 20 reports last shutdown success = true |
| Crash dumps | `C:\Windows\Minidump` empty, no `MEMORY.DMP` |
| Was Claude running? | Yes. Session `75635a22` (Stage 08) was **passively monitoring** the server log over ssh (last tool call 12:00:34, a `Monitor` running `tail -F`; last message 12:17:52) |

## 2. An earlier restart the same day

The logs show a second, earlier restart. Its raw timestamps are misleading because of the same 7 h clock skew. RecordId order and the 12:00:00 uptime counter (21 560 s, so boot at 06:00:40) reconstruct it:

- **05:14:33 to 05:14:38**: clean shutdown (`EventLog` 6006, `Kernel-Power` 109 Reboot / Kernel API, `Kernel-General` 13). **No `User32` 1074 was recorded**, so the initiator is unknown.
- **06:00:39**: boot (logged as 2026-12-12 23:00:39). `WindowsUpdateClient` 19 at 06:03:06 reports **KB5143579** installed successfully.
- Cause: **likely Windows Update servicing**, not confirmed. Claude session `58fb51d7` was idle; its last tool call was at 03:13:35.

This restart happened before Stage 08 started (11:51:35), so it did not affect Stage 08.

## 3. Did Claude or the project cause it?

| Question | Answer |
|---|---|
| Does a reboot/shutdown command exist in project scripts? | **No**. A regex search of `*.py, *.sh, *.ps1, *.bat, *.cmd, *.ipynb, *.yaml, *.json, *.md` for shutdown, Restart-Computer, Stop-Computer, reboot, poweroff, systemctl, schtasks and Register-ScheduledTask found nothing |
| Evidence that such a command was executed? | **No**. Every `tool_use` input in Claude sessions 58fb51d7, 1b9a8e84 and 75635a22 was scanned. The only regex hit is a false positive: text inside a Python file written on 2026-12-12 |
| Did Windows record a process initiating the restart? | **Yes**: `MoUsoCoreWorker.exe` (Windows Update), as SYSTEM |
| Was the restart unexpected (crash or power loss)? | **No**. It was planned and clean. It was unexpected only from the user's point of view |
| Can the root cause be established? | **Yes**: an automatic Windows Update restart for KB5143899 outside the configured active hours |

## 4. Other observations (not causal)

- `Windows Error Reporting` 1001 **LiveKernelEvent 0x193 / 0x15E** reports are re-queued at each boot with identical parameters. These are live kernel dumps, and the system keeps running when they occur. They are not linked to either restart. Their dates go back to 2026-12-06.
- At both boots the clock started 7 h behind (RTC read as UTC although `RTC time is in UTC: false`) and was corrected about 1 to 5 minutes later. This is cosmetic but makes boot-time log timestamps misleading. A possible cause is a firmware or dual-boot RTC convention mismatch. This was not investigated further (it would need system changes).

## 5. Impact on Stage 08

None on the computation. The controller (PID 985300, tmux `<TMUX_SESSION>`) ran on the GPU server and kept running through the restart. What was lost: the Windows-side Claude monitor and its ssh link. On the server this left an orphaned `tail -F | grep` pipeline under a dead `sshd: notty` session. That pipeline was verified and stopped during recovery (see `RECOVERY_STATUS.json`).

## 6. Recommendations (not applied; they need OS settings changes, which this task does not make)

1. **Settings > Windows Update > Advanced options > Active hours**: cover the hours you run long sessions (maximum span 18 h), or use *Automatically adjust*.
2. **Pause updates** (1 to 5 weeks) before a critical multi-hour session, then resume and install at a convenient time.
3. Turn on **"Notify me when a restart is required to finish updating"**.
4. Keep long computations server-side in tmux, as Stage 08 already does, so a Windows restart can only interrupt monitoring.

## 7. Limitations

- Without administrator rights, the Windows Update ETL logs and `CBS.log` were not read.
- The 05:14 restart has no initiator event, so its classification is only *likely*.
- True boot-time timestamps were reconstructed from RecordId order and the uptime counter.

Files: `WINDOWS_RESTART_TIMELINE.csv` (event-level timeline), `WINDOWS_RESTART_SUMMARY.json` (machine-readable).
