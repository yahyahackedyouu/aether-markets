@echo off
rem Git askpass bridge for the local autonomous live cycle. No secrets are stored here:
rem the token is fetched at runtime from the GitHub CLI keyring.
echo %~1 | findstr /i "Username" >nul
if %errorlevel%==0 (
  echo yahyahackedyouu
) else (
  "C:\Users\aland\scoop\shims\gh.exe" auth token
)
