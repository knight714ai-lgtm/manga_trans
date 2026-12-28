' Start launch_win.bat without showing its console window.
' The console still exists, only hidden, because the program and the tools it
' starts write to it.
Option Explicit

Const HIDDEN = 0
Const VISIBLE = 1
Const EARLY_EXIT_SECONDS = 60

Dim shell, folder, command, argument, startedAt, exitCode
Set shell = CreateObject("WScript.Shell")
folder = CreateObject("Scripting.FileSystemObject").GetParentFolderName(WScript.ScriptFullName)
shell.CurrentDirectory = folder

command = """" & folder & "\launch_win.bat"""
For Each argument In WScript.Arguments
    command = command & " """ & argument & """"
Next
command = "cmd /c """ & command & """"

' A hidden "pause" would wait forever.
shell.Environment("Process")("BALLOONTRANS_NO_PAUSE") = "1"
startedAt = Now
exitCode = shell.Run(command, HIDDEN, True)

If exitCode <> 0 And DateDiff("s", startedAt, Now) < EARLY_EXIT_SECONDS Then
    ' Start again with the console visible so the error can be read.
    shell.Environment("Process").Remove "BALLOONTRANS_NO_PAUSE"
    shell.Run command, VISIBLE, False
End If
