' Hidden launcher for the AETHER Live Cycle scheduled task.
' wscript.exe is a GUI-subsystem process, so Task Scheduler never creates a
' console window; WshShell.Run(..., 0, True) starts PowerShell with a hidden
' window and waits for it so Task Scheduler overlap protection still works.
Option Explicit
Dim fso, sh, base, cmd
Set fso = CreateObject("Scripting.FileSystemObject")
base = fso.GetParentFolderName(WScript.ScriptFullName)
Set sh = CreateObject("WScript.Shell")
cmd = "powershell.exe -NoProfile -ExecutionPolicy Bypass -File """ & base & "\live_daemon.ps1"""
WScript.Quit sh.Run(cmd, 0, True)
