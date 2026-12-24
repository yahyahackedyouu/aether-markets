' Hidden launcher for the AETHER Intraday Loop scheduled task.
' Runs run_intraday.cmd in a hidden window (style 0) and waits for completion,
' so the task still respects the MultipleInstances=IgnoreNew setting.
Option Explicit
Dim fso, sh, base, cmd
Set fso = CreateObject("Scripting.FileSystemObject")
base = fso.GetParentFolderName(WScript.ScriptFullName)
Set sh = CreateObject("WScript.Shell")
cmd = "cmd.exe /c """ & base & "\run_intraday.cmd"""
WScript.Quit sh.Run(cmd, 0, True)
