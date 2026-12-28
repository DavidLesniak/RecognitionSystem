# Przygotowanie wydania Windows x64

Instrukcja dla zespołu. Użytkownik gotowej paczki rozpakowuje ZIP i uruchamia EXE.

W katalogu głównym czystego checkoutu użyj PowerShell 7, uv i Pythona 3.12 x64.
Do budowania potrzebne są biblioteki uruchomieniowe MSVC x64 wymienione w `build.py`.
Wersja wydania pochodzi z `version.py`. Zaktualizuj też odnośniki w README i Start.txt.

```powershell
uv venv --python 3.12.13 --managed-python .venv-build
$python = ".\.venv-build\Scripts\python.exe"
uv pip install --python $python --index https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match -r windows/requirements-cpu.txt
& $python -m unittest discover -s tests -v
& $python -m unittest discover -s modul_weryfikacji/v7 -v
& $python -m windows.build
.\windows\test-zip.ps1 -Folder .\dist\RecognitionSystem
& $python -m windows.build --zip
.\windows\test-zip.ps1 -Zip .\dist\RecognitionSystem-1.0.0-Windows-x64.zip
```

Budowanie odtwarza CNN v7 z dwóch części, jeśli pliku jeszcze nie ma. PyInstaller od nowa tworzy
`dist/RecognitionSystem`. Trzymaj własne pliki poza tym katalogiem.
ZIP zawiera EXE, biblioteki, modele i zasoby oraz cztery zdjęcia.
Pochodzenie materiałów opisuje `Demo/Zrodla.txt`.

Skrypt kontrolny uruchamia gotowe EXE z parametrem `--self-test`, osobnym profilem, systemowym PATH
i pustym katalogiem roboczym. Test używa przycisków Tk, podstawiając ścieżki zamiast okien wyboru pliku.
Sprawdza oba detektory, CNN, weryfikację, Grad-CAM, zapis PNG i JSON, statystyki i SQLite.
Wypisuje położenie katalogu testowego, który można później usunąć. W nim pozostają lista załadowanych
modułów oraz raport w `Nowy użytkownik/LOCALAPPDATA/RecognitionSystem/self-test.json`.
Kod wyjścia 1 oznacza błąd. Szczegóły błędu Pythona trafiają do `self-test-error.txt` w tym samym folderze.
